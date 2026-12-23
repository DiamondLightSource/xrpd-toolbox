"""Indexing: the unit cell and space group of a powder pattern of an unknown
phase, from its peak positions alone.

    result = index_pattern(data)
    result.lattice        # eg. CubicLattice(a=5.4307)
    result.spacegroup     # eg. "Fd-3m"
    HklPhase.from_cell(result.spacegroup, *result.cell)   # then a Le Bail fit

What is used about the data: its x (2theta, Q or d, as data.x_unit says) and
its radiation: the main wavelength (to convert 2theta to d), any other lines
(eg. Ka2, whose peaks are dropped) and whether it is a LabXray (a flat plate,
whose displacement is refined with the cell). Time-of-flight data
needs its d-spacings (x_unit "d"): the data holds no difc / difa to convert
it.

How (the usual steps, as eg. Werner's TREOR and Boultif & Louer's DICVOL):

1. find_peaks: the peak positions, as q2 = 1/d^2, each with a tolerance from
   its width. In q2 every crystal system is linear in a few unknowns:

       cubic          q2 = A (h^2 + k^2 + l^2)
       hexagonal      q2 = A (h^2 + hk + k^2) + C l^2
       tetragonal     q2 = A (h^2 + k^2) + C l^2
       orthorhombic   q2 = A h^2 + B k^2 + C l^2
       monoclinic     q2 = A h^2 + B k^2 + C l^2 + D hl

2. index_peaks: for each crystal system, trial cells from n low angle lines
   given n low index hkl (n equations, n unknowns). Those that also index
   the other low angle lines are refined by least squares, with a zero
   offset (and displacement) for 2theta data, and scored by how much better
   than chance they index the first n_lines lines (see CellSolution.score).
   choose_solution takes the cell of the highest symmetry that describes
   the same lattice as the best: a cell of lower symmetry can always index
   the same lines. Its figure of merit is de Wolff's M20 (J. Appl. Cryst. 1,
   108 (1968)): above ~10 the cell is very likely right.

3. determine_space_group: the space groups of that crystal system whose
   systematic absences forbid none of the observed peaks (in every setting
   of the cell); of those, the one that predicts the fewest lines (the most
   absences), then the most symmetric. Peak positions can't tell apart
   groups with the same absences (eg. Pm-3m, P432, Pm-3, P-43m and P23), nor
   a weak reflection from an absent one: see
   IndexingResult.equivalent_spacegroups and consistent_spacegroups.

Triclinic cells are not searched. The monoclinic search is slower, and only
tried if no cell of higher symmetry indexes the pattern well. A mixture is
indexed as its strongest phase, if the other's lines are few enough (they are
left unindexed).
"""

import itertools
import logging
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from pydantic import Field
from scipy import ndimage, signal
from scipy.optimize import curve_fit

from xrpd_toolbox.core import (
    Parameter,
    SerialisableNDArray,
    XRPDBaseModel,
)
from xrpd_toolbox.fit_engine.background import (
    ChebyshevBackground,
    point_to_point_noise,
)
from xrpd_toolbox.fit_engine.cell_geometry import lattice_to_metric
from xrpd_toolbox.fit_engine.crystal_structure import ITC_TABLES
from xrpd_toolbox.fit_engine.lattice import (
    CrystalSystem,
    CubicLattice,
    HexagonalLattice,
    LatticeParameter,
    LatticeType,
    MonoclinicLattice,
    OrthorhombicLattice,
    TetragonalLattice,
)
from xrpd_toolbox.fit_engine.pattern_refinement import PatternRefinement
from xrpd_toolbox.fit_engine.peak_shape_functions import TCHZ
from xrpd_toolbox.fit_engine.peaks import gaussian
from xrpd_toolbox.fit_engine.phases import HklPhase, Phases
from xrpd_toolbox.fit_engine.profile_corrections import (
    Microstructure,
    SystematicShifts,
)
from xrpd_toolbox.fit_engine.radiation import LabXray
from xrpd_toolbox.fit_engine.reflections import allowed_hkl_box, laue_canonical
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData
from xrpd_toolbox.utils.unit_conversion import q_space_to_d, two_theta_to_q

logger = logging.getLogger(__name__)

# highest symmetry first: the order they are preferred in
CRYSTAL_SYSTEMS: tuple[CrystalSystem, ...] = (
    "cubic",
    "hexagonal",
    "tetragonal",
    "orthorhombic",
    "monoclinic",
)

# the space group tables' crystal classes in each crystal system's cell
_SPACEGROUP_CLASSES: dict[CrystalSystem, tuple[str, ...]] = {
    "cubic": ("cubic",),
    "hexagonal": ("hexagonal", "trigonal", "rhombohedral"),
    "tetragonal": ("tetragonal",),
    "orthorhombic": ("orthorhombic",),
    "monoclinic": ("monoclinic",),
}

# lattice centrings: which hkl each allows
_CENTRINGS: dict[str, Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]] = {
    "P": lambda h, k, l_: np.ones(h.shape, dtype=bool),
    "I": lambda h, k, l_: (h + k + l_) % 2 == 0,
    "F": lambda h, k, l_: ((h + k) % 2 == 0) & ((k + l_) % 2 == 0),
    "C": lambda h, k, l_: (h + k) % 2 == 0,
    "A": lambda h, k, l_: (k + l_) % 2 == 0,
    "B": lambda h, k, l_: (h + l_) % 2 == 0,
    "R": lambda h, k, l_: (-h + k + l_) % 3 == 0,
}

_SYSTEM_CENTRINGS: dict[CrystalSystem, tuple[str, ...]] = {
    "cubic": ("P", "I", "F"),
    "hexagonal": ("P", "R"),
    "tetragonal": ("P", "I"),
    "orthorhombic": ("P", "I", "F", "C", "A", "B"),
    "monoclinic": ("P", "C", "A", "I"),
}

# a solution is good (and the monoclinic search is skipped) above this M20
GOOD_FIGURE_OF_MERIT = 10.0

# and the monoclinic search is skipped above this M20 (with at most one line
# unindexed): a large cell of higher symmetry can reach GOOD_FIGURE_OF_MERIT
SKIP_MONOCLINIC_MERIT = 20.0

# how far a peak is from its line, as a fraction of its tolerance (the
# standard deviation): the right cells of opXRD patterns are ~0.15 off on average
POSITION_ERROR = 0.25

# the trial cells are first ranked on how many of this many lines they index
TRIAL_JUDGED = 12

# the fraction of the lines that are another phase's (or not peaks at all)
IMPURITY_FRACTION = 0.05

# the largest believable peak shifts (degrees 2theta): zero offset, and a
# flat plate's displacement. Beyond them a shift is fitting the wrong cell
MAX_SHIFTS = (0.5, 1.0)


# --------------------------------------------------------------------------
# peaks
# --------------------------------------------------------------------------


class ObservedPeaks(NamedTuple):
    """Peaks found in a pattern, sorted by d (largest first):

    x           position in the data's x unit
    d           d-spacing, Angstrom
    q2          1 / d^2, 1/Angstrom^2
    q2_tolerance how far (in q2) the position may be from its true value
    shifts      d(q2)/d(shift) for each shift of the peaks that can be
                refined with a cell, shape (peaks, shifts): for 2theta data
                a zero offset and a flat plate's displacement (degrees at
                theta = 0, the shift times cos theta, as SystematicShifts'
                sycos); none for Q or d
    intensity   height above the background
    fwhm        in x"""

    x: np.ndarray
    d: np.ndarray
    q2: np.ndarray
    q2_tolerance: np.ndarray
    shifts: np.ndarray
    intensity: np.ndarray
    fwhm: np.ndarray

    def subset(self, mask: np.ndarray) -> "ObservedPeaks":
        """The peaks where mask (a boolean array, or indices)"""
        return ObservedPeaks(*(field[mask] for field in self))


def x_to_d(x: np.ndarray, data: ScatteringData) -> np.ndarray:
    """The d-spacing (Angstrom) of x in the data's unit"""
    x = np.asarray(x, dtype=float)
    if data.x_unit == "tth":
        return np.asarray(q_space_to_d(two_theta_to_q(x, float(data.wavelength))))
    if data.x_unit == "q":
        return np.asarray(q_space_to_d(x))
    if data.x_unit == "d":
        return x
    raise NotImplementedError(
        f"Can't convert {data.x_unit!r} to d without the instrument's "
        "calibration (difc, difa, zero): give the data in d"
    )


def _typical_width(y: np.ndarray) -> float:
    """The median FWHM (in points) of the strongest peaks"""
    span = float(np.ptp(y)) or 1.0
    peaks, _ = signal.find_peaks(y, prominence=0.05 * span)
    if len(peaks) == 0:
        return 3.0
    strongest = peaks[np.argsort(y[peaks])[-10:]]
    widths = signal.peak_widths(y, strongest, rel_height=0.5)[0]
    return float(max(np.median(widths), 1.0))


def _background(y: np.ndarray, window: int) -> np.ndarray:
    """A smooth curve under the peaks: a running minimum, smoothed"""
    window = max(int(window), 3)
    lowest = ndimage.minimum_filter1d(y, window, mode="nearest")
    return ndimage.uniform_filter1d(lowest, window, mode="nearest")


def _fit_position(
    x: np.ndarray, y: np.ndarray, index: int, half_width: int
) -> tuple[float, float]:
    """The centre and FWHM of the peak at index: a Gaussian on a sloping
    background, fitted to the points within half_width of it (the vertex of
    a parabola through the top three points if that fails)"""
    low = max(index - half_width, 0)
    high = min(index + half_width + 1, len(x))
    xs, ys = x[low:high], y[low:high]
    step = float(np.median(np.diff(x))) if len(x) > 1 else 1.0
    fwhm_guess = max((high - low) * step / 2, step)

    def model(xx, height, centre, fwhm, offset, slope):
        line = offset + slope * (xx - x[index])
        return gaussian(xx, height, centre, fwhm, normalised=False) + line

    try:
        if len(xs) < 6:
            raise RuntimeError("too few points")
        start = [y[index] - ys.min(), x[index], fwhm_guess, ys.min(), 0.0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted, _ = curve_fit(model, xs, ys, p0=start, maxfev=2000)
        centre, fwhm = float(fitted[1]), abs(float(fitted[2]))
        if abs(centre - x[index]) < 1.5 * step + 0.5 * fwhm_guess and fwhm > 0:
            return centre, fwhm
    except (RuntimeError, ValueError):
        pass

    if 0 < index < len(x) - 1:
        y0, y1, y2 = y[index - 1], y[index], y[index + 1]
        curvature = y0 - 2 * y1 + y2
        shift = 0.5 * (y0 - y2) / curvature if curvature != 0 else 0.0
        return float(x[index] + np.clip(shift, -1, 1) * step), fwhm_guess
    return float(x[index]), fwhm_guess


def _drop_satellites(
    x: np.ndarray,
    intensity: np.ndarray,
    fwhm: np.ndarray,
    data: ScatteringData,
) -> np.ndarray:
    """Mask of the peaks that are not another line's (eg. Ka2's) copy of a
    stronger peak, by the data's radiation"""
    radiation = data.radiation
    wavelengths = radiation.wavelengths()
    keep = np.ones(len(x), dtype=bool)
    if len(wavelengths) < 2 or data.x_unit != "tth":
        return keep
    d = x_to_d(x, data)
    shares = radiation.intensities()
    relative = shares / shares[0]
    for i in np.argsort(intensity)[::-1]:
        if not keep[i]:
            continue
        satellites = radiation.bragg_two_theta(d[i])[1:, 0]
        for position, ratio in zip(satellites, relative[1:], strict=True):
            close = np.abs(x - position) < np.maximum(fwhm, fwhm[i]) * 0.5
            weaker = intensity < intensity[i] * min(1.0, 2 * ratio)
            keep &= ~(close & weaker & (np.arange(len(x)) != i))
    return keep


def find_peaks(
    data: ScatteringData,
    min_height: float = 0.002,
    significance: float = 8.0,
    tolerance: float = 0.25,
    displacement: bool | None = None,
) -> ObservedPeaks:
    """The peaks of a pattern: those with a prominence (height above the
    higher of the dips either side) at least min_height of the strongest
    and significance times the noise. A bump of noise is about twice as
    prominent as it is high (the dips beside it are noise too).

    Each position is fitted (a Gaussian), and may be off by tolerance times
    its FWHM (at least a step of the data). If the data's radiation has more
    than one wavelength (eg. LabXray with Ka1 + Ka2) the peaks of the other
    lines are dropped.

    The shifts that may be refined with a cell (see ObservedPeaks): for
    2theta data a zero offset, and if displacement (by default for a LabXray:
    a flat plate) a sample displacement. A capillary's
    displacement is too like a change of cell to refine with it."""
    order = np.argsort(data.x)
    x = np.asarray(data.x, dtype=float)[order]
    y = np.asarray(data.y, dtype=float)[order]
    step = float(np.median(np.diff(x)))

    # smoothed over a quarter of a peak width: less noise, the same peaks
    width = _typical_width(y)
    smoothing = width / 4
    smoothed = ndimage.gaussian_filter1d(y, smoothing) if smoothing >= 0.5 else y
    noise = point_to_point_noise(y)
    if smoothing >= 0.5:
        noise /= np.sqrt(2 * np.sqrt(np.pi) * smoothing)

    # prominence (height above the higher of the minima either side) doesn't
    # depend on a background
    indices, properties = signal.find_peaks(
        smoothed, prominence=significance * noise, distance=max(int(width / 3), 1)
    )
    prominence = properties["prominences"]
    strong = prominence >= min_height * float(prominence.max(initial=0.0))
    indices = indices[strong]

    background = _background(smoothed, window=int(20 * width))
    above = smoothed - background
    half_width = max(int(round(width)), 3)
    fitted = [_fit_position(x, above, int(i), half_width) for i in indices]
    centres = np.array([c for c, _ in fitted])
    fwhm = np.array([w for _, w in fitted])
    intensity = above[indices]

    # narrower than any real peak: noise
    real = fwhm >= 0.35 * width * step
    centres, fwhm, intensity = centres[real], fwhm[real], intensity[real]

    if len(centres):
        keep = _drop_satellites(centres, intensity, fwhm, data)
        centres, fwhm, intensity = centres[keep], fwhm[keep], intensity[keep]

    tolerance_x = np.maximum(tolerance * fwhm, step)
    d = x_to_d(centres, data)
    q2 = 1 / d**2
    q2_low = 1 / x_to_d(centres - tolerance_x, data) ** 2
    q2_high = 1 / x_to_d(centres + tolerance_x, data) ** 2
    q2_tolerance = np.abs(q2_high - q2_low) / 2
    dq2_dx = (q2_high - q2_low) / (2 * tolerance_x)
    if displacement is None:
        displacement = isinstance(data.radiation, LabXray)
    if data.x_unit == "tth":
        cos_theta = np.cos(np.radians(centres / 2))
        shifts = np.column_stack([dq2_dx, dq2_dx * cos_theta][: 1 + displacement])
    else:
        shifts = np.zeros((len(centres), 0))

    by_d = np.argsort(q2)
    return ObservedPeaks(
        x=centres[by_d],
        d=d[by_d],
        q2=q2[by_d],
        q2_tolerance=q2_tolerance[by_d],
        shifts=shifts[by_d],
        intensity=intensity[by_d],
        fwhm=fwhm[by_d],
    )


# --------------------------------------------------------------------------
# crystal systems: q2 = coefficients(hkl) . params
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _System:
    name: CrystalSystem
    n_params: int
    coefficients: Callable[[np.ndarray], np.ndarray]
    # which of h, k, l take negative values (the others' sign doesn't matter)
    signed: tuple[bool, bool, bool]
    # the trial cells: how many low angle lines, and hkl up to what index
    trial_lines: int
    basis_index: int
    # params that are the same cell when swapped (eg. orthorhombic A, B, C)
    interchangeable: bool = False
    # the trial cells index the trial lines with hkl up to this (or what a
    # cell up to max_cell_edge needs, if less): more costs more with more params
    check_index: int = 4
    # and may miss this many of the trial lines (impurities' or other
    # phases'): more makes many more trials with more params
    max_missed: int = 1

    def hkl(self, h_max: int, k_max: int, l_max: int) -> np.ndarray:
        ranges = [
            np.arange(-m if s else 0, m + 1)
            for m, s in zip((h_max, k_max, l_max), self.signed, strict=True)
        ]
        hkl = np.array(np.meshgrid(*ranges, indexing="ij")).reshape(3, -1).T
        return hkl[np.any(hkl != 0, axis=1)]


def _squares(*columns: np.ndarray) -> np.ndarray:
    return np.stack(columns, axis=1).astype(float)


_SYSTEMS: dict[CrystalSystem, _System] = {
    "cubic": _System(
        "cubic",
        1,
        lambda m: _squares((m**2).sum(axis=1)),
        (False, False, False),
        4,
        5,
        check_index=12,
        max_missed=2,
    ),
    "hexagonal": _System(
        "hexagonal",
        2,
        lambda m: _squares(
            m[:, 0] ** 2 + m[:, 0] * m[:, 1] + m[:, 1] ** 2, m[:, 2] ** 2
        ),
        (True, True, False),
        6,
        3,
        check_index=12,
        max_missed=2,
    ),
    "tetragonal": _System(
        "tetragonal",
        2,
        lambda m: _squares(m[:, 0] ** 2 + m[:, 1] ** 2, m[:, 2] ** 2),
        (False, False, False),
        6,
        3,
        check_index=12,
        max_missed=2,
    ),
    "orthorhombic": _System(
        "orthorhombic",
        3,
        lambda m: _squares(m[:, 0] ** 2, m[:, 1] ** 2, m[:, 2] ** 2),
        (False, False, False),
        7,
        2,
        interchangeable=True,
        check_index=6,
    ),
    "monoclinic": _System(
        "monoclinic",
        4,
        lambda m: _squares(m[:, 0] ** 2, m[:, 1] ** 2, m[:, 2] ** 2, m[:, 0] * m[:, 2]),
        (True, False, False),
        7,
        2,
    ),
}


def _reciprocal_metric(system: CrystalSystem, p: np.ndarray) -> np.ndarray:
    """G* (q2 = h G* h) from a system's params, shape (..., 3, 3)"""
    p = np.asarray(p, dtype=float)
    g = np.zeros(p.shape[:-1] + (3, 3))
    if system == "cubic":
        for i in range(3):
            g[..., i, i] = p[..., 0]
    elif system in ("tetragonal", "hexagonal"):
        g[..., 0, 0] = g[..., 1, 1] = p[..., 0]
        g[..., 2, 2] = p[..., 1]
        if system == "hexagonal":
            g[..., 0, 1] = g[..., 1, 0] = p[..., 0] / 2
    elif system == "orthorhombic":
        for i in range(3):
            g[..., i, i] = p[..., i]
    else:  # monoclinic, b unique
        g[..., 0, 0], g[..., 1, 1], g[..., 2, 2] = p[..., 0], p[..., 1], p[..., 2]
        g[..., 0, 2] = g[..., 2, 0] = p[..., 3] / 2
    return g


def _cell(system: CrystalSystem, p: np.ndarray) -> tuple[float, ...]:
    """(a, b, c, alpha, beta, gamma) from a system's params"""
    g = np.linalg.inv(_reciprocal_metric(system, p))
    a, b, c = np.sqrt(np.diag(g))
    alpha = np.degrees(np.arccos(g[1, 2] / (b * c)))
    beta = np.degrees(np.arccos(g[0, 2] / (a * c)))
    gamma = np.degrees(np.arccos(g[0, 1] / (a * b)))
    return float(a), float(b), float(c), float(alpha), float(beta), float(gamma)


def _monoclinic_bases(p: np.ndarray) -> list[tuple[float, ...]]:
    """The cells (a, b, c, alpha, beta, gamma) of the same monoclinic
    lattice with the shortest a and c in the ac plane, beta >= 90: the
    reduced cell first, then the others made from a, c, a + c and a - c (in
    which a space group can be eg. P21/c, P21/n or P21/a)"""
    g = np.linalg.inv(_reciprocal_metric("monoclinic", p))
    metric = g[np.ix_([0, 2], [0, 2])]
    b = float(np.sqrt(g[1, 1]))

    def dot(u, v) -> float:
        return float(np.asarray(u) @ metric @ np.asarray(v))

    # Gauss reduction of the a, c plane
    a, c = np.array([1, 0]), np.array([0, 1])
    for _ in range(100):
        if dot(c, c) < dot(a, a):
            a, c = c, a
        m = round(dot(a, c) / dot(a, a))
        if m == 0:
            break
        c = c - m * a

    cells = []
    vectors = [a, c, a + c, a - c]
    for u, v in itertools.permutations(vectors, 2):
        if abs(u[0] * v[1] - u[1] * v[0]) != 1:
            continue
        length_u, length_v = np.sqrt(dot(u, u)), np.sqrt(dot(v, v))
        beta = float(np.degrees(np.arccos(dot(u, v) / (length_u * length_v))))
        cell = (float(length_u), b, float(length_v), 90.0, max(beta, 180 - beta), 90.0)
        if all(not np.allclose(cell, other, rtol=1e-6) for other in cells):
            cells.append(cell)
    return cells


def _real_metric(cell: Sequence[float]) -> np.ndarray:
    """G, the metric tensor of a cell (a, b, c, alpha, beta, gamma)"""
    return lattice_to_metric(*cell)[0]


def _params_of_cell(system: CrystalSystem, cell: Sequence[float]) -> np.ndarray:
    """A system's params of a cell (the inverse of _cell)"""
    gs = np.linalg.inv(_real_metric(cell))
    if system == "cubic":
        return np.array([gs[0, 0]])
    if system in ("tetragonal", "hexagonal"):
        return np.array([gs[0, 0], gs[2, 2]])
    if system == "orthorhombic":
        return np.diag(gs).copy()
    return np.array([gs[0, 0], gs[1, 1], gs[2, 2], 2 * gs[0, 2]])


def _lattice(system: CrystalSystem, cell: Sequence[float]) -> LatticeType:
    a, b, c, _, beta, _ = cell
    if system == "cubic":
        return CubicLattice(a=LatticeParameter(a))
    if system == "tetragonal":
        return TetragonalLattice(a=LatticeParameter(a), c=LatticeParameter(c))
    if system == "hexagonal":
        return HexagonalLattice(a=LatticeParameter(a), c=LatticeParameter(c))
    if system == "orthorhombic":
        return OrthorhombicLattice(
            a=LatticeParameter(a), b=LatticeParameter(b), c=LatticeParameter(c)
        )
    return MonoclinicLattice(
        a=LatticeParameter(a),
        b=LatticeParameter(b),
        c=LatticeParameter(c),
        beta=Parameter(beta),
    )


# --------------------------------------------------------------------------
# indexing
# --------------------------------------------------------------------------


class CellSolution(NamedTuple):
    """An indexing of the peaks by one cell.

    params          the system's q2 coefficients (see the module docstring)
    shifts          the peak shifts refined with it (see ObservedPeaks)
    centring        the lattice centring that gave the best figure of merit
    figure_of_merit de Wolff's M(N), N = n_lines
    n_lines         how many of the lowest angle peaks it was judged on
    n_unindexed     how many of those it doesn't index
    n_predicted     distinct lines it predicts up to the last of them
    mean_error      mean |q2 observed - q2 calculated| of those it indexes,
                    as a fraction of their tolerance
    score           how much better than chance it indexes the lines: the
                    sum over the lines it indexes of
                        log(q2_max / (2 tolerance n_predicted))
                        - (error / tolerance)^2 / 2
                    (how unlikely a line is to be that close to one of
                    n_predicted lines by chance, less its error)
    hkl             each peak's indices (0 0 0 where not indexed)"""

    system: CrystalSystem
    params: np.ndarray
    shifts: np.ndarray
    centring: str
    figure_of_merit: float
    n_lines: int
    n_unindexed: int
    n_predicted: int
    mean_error: float
    score: float
    hkl: np.ndarray

    @property
    def cell(self) -> tuple[float, ...]:
        return _cell(self.system, self.params)

    def summary(self) -> str:
        """eg. cubic F a=5.4307 b=5.4307 c=5.4307 Å α=90.00 β=90.00 γ=90.00°,
        M20 = 85.2, 0 unindexed"""
        a, b, c, alpha, beta, gamma = self.cell
        return (
            f"{self.system} {self.centring} a={a:.4f} b={b:.4f} c={c:.4f} Å "
            f"α={alpha:.2f} β={beta:.2f} γ={gamma:.2f}°, "
            f"M{self.n_lines} = {self.figure_of_merit:.1f}, "
            f"{self.n_unindexed} unindexed"
        )


def _basis(system: _System) -> np.ndarray:
    """Distinct coefficient rows of the low index hkl the trial cells are
    made from, lowest first"""
    m = system.basis_index
    hkl = system.hkl(m, m, m)
    if system.name == "monoclinic":
        # the hkl with |h| + k + l <= 3: more would be too many trials
        hkl = hkl[np.abs(hkl).sum(axis=1) <= 3]
    rows = np.unique(system.coefficients(hkl), axis=0)
    return rows[np.argsort(rows.sum(axis=1), kind="stable")]


def _trial_params(
    system: _System,
    q2: np.ndarray,
    tolerance: np.ndarray,
    max_cell_edge: float,
) -> np.ndarray:
    """The distinct cells that put n of the lines q2 (the first
    system.trial_lines of them) at n distinct basis hkl (n = the number of
    params), and index all but system.max_missed of the others of those
    lines, shape (trials, n)"""
    n = system.n_params
    basis = _basis(system)
    lines = q2[: system.trial_lines]
    tolerance = tolerance[: system.trial_lines]
    if len(lines) < n:
        return np.zeros((0, n))

    rows = np.array(list(itertools.permutations(range(len(basis)), n)))
    matrices = basis[rows]  # (P, n, n)
    usable = np.abs(np.linalg.det(matrices)) > 1e-9
    inverses = np.linalg.inv(matrices[usable])
    # the hkl that can index those lines in a cell up to max_cell_edge
    m = int(np.ceil(max_cell_edge * np.sqrt(lines[-1] + tolerance[-1])))
    m = min(m, system.check_index)
    small = np.unique(system.coefficients(system.hkl(m, m, m)), axis=0)

    kept = []
    for combination in itertools.combinations(range(len(lines)), n):
        params = inverses @ lines[list(combination)]  # (P, n)
        params = params[_plausible(system.name, params, max_cell_edge)]
        if len(params) == 0:
            continue
        for part in np.array_split(params, -(-len(params) * len(small) // 10**7)):
            calculated = part @ small.T  # (P, R)
            missed = np.zeros(len(part), dtype=int)
            for line, tol in zip(lines, tolerance, strict=True):
                missed += ~(np.abs(calculated - line) <= tol).any(axis=1)
            kept.append(part[missed <= system.max_missed])
    if not kept:
        return np.zeros((0, n))
    return _unique(system, np.concatenate(kept))


def _plausible(
    system: CrystalSystem, p: np.ndarray, max_cell_edge: float
) -> np.ndarray:
    """Mask of params that are a real cell with edges below max_cell_edge"""
    if system == "monoclinic":
        positive = (p[:, :3] > 0).all(axis=1)
        # |cos beta*| < 0.9: beta within ~25-155 degrees
        positive &= np.abs(p[:, 3]) < 1.8 * np.sqrt(np.abs(p[:, 0] * p[:, 2]))
    else:
        positive = (p > 0).all(axis=1)
    positive = np.asarray(positive, dtype=bool)
    smallest = np.min(
        np.where(positive[:, None], p, np.inf)[:, : min(3, p.shape[1])], axis=1
    )
    return positive & (smallest > 1 / max_cell_edge**2)


def _unique(system: _System, p: np.ndarray, rtol: float = 0.001) -> np.ndarray:
    """The distinct cells of p (to about rtol), the first of each in order"""
    key = np.log(np.abs(p) + 1e-12)
    if system.interchangeable:
        key = np.sort(key, axis=1)
    if system.name == "monoclinic":
        key[:, 3] = np.log(np.abs(p[:, 3]) + 1e-6)
    _, first = np.unique(np.round(key / rtol), axis=0, return_index=True)
    return p[np.sort(first)]


def _grid(system: _System, p: np.ndarray, q2_max: float, cap: int = 40) -> np.ndarray:
    """Distinct coefficient rows of every hkl that can reach q2_max for any
    of the cells p"""
    g_inverse = np.linalg.inv(_reciprocal_metric(system.name, p))
    # |h| <= a sqrt(q2_max)
    edges = np.sqrt(np.max(np.diagonal(g_inverse, axis1=-2, axis2=-1), axis=0))
    h_max, k_max, l_max = np.minimum(np.ceil(edges * np.sqrt(q2_max)), cap).astype(int)
    return np.unique(system.coefficients(system.hkl(h_max, k_max, l_max)), axis=0)


def _count_indexed(
    system: _System,
    p: np.ndarray,
    q2: np.ndarray,
    tolerance: np.ndarray,
    chunk: int = 2000,
) -> tuple[np.ndarray, np.ndarray]:
    """For each line of q2 and cell of p, shape (lines, cells): whether the
    cell indexes the line, and how many hkl it puts up to the line"""
    indexed = np.zeros((len(q2), len(p)), dtype=bool)
    predicted = np.zeros((len(q2), len(p)), dtype=int)
    limits = q2 + tolerance
    for start in range(0, len(p), chunk):
        part = p[start : start + chunk]
        rows = _grid(system, part, float(limits.max()), cap=12)
        calculated = rows @ part.T  # (R, T)
        for i, (line, tol) in enumerate(zip(q2, tolerance, strict=True)):
            below = calculated <= limits[i]
            predicted[i, start : start + chunk] = below.sum(axis=0)
            hit = (np.abs(calculated - line) <= tol) & below
            indexed[i, start : start + chunk] = hit.any(axis=0)
    return indexed, predicted


def _ranked(
    indexed: np.ndarray, predicted: np.ndarray, q2_max: float, tolerance: float
) -> np.ndarray:
    """The trial cells best first (see _count_indexed for indexed and
    predicted), taking in turn from two rankings: most of the first
    TRIAL_JUDGED lines indexed, then fewest lines predicted; and the evidence
    of all the lines (as _line_evidence: a line indexed is worth more the
    fewer lines are predicted, and one not indexed costs an impurity)"""
    n = min(len(indexed), TRIAL_JUDGED)
    first = np.lexsort((predicted[n - 1], -indexed[:n].sum(axis=0)))
    worth = np.log(q2_max / (tolerance * np.maximum(predicted[-1], 1)))
    evidence = indexed.sum(axis=0) * (worth - np.log(IMPURITY_FRACTION))
    order = np.column_stack([first, np.argsort(-evidence, kind="stable")]).ravel()
    _, seen = np.unique(order, return_index=True)
    return order[np.sort(seen)]


def _nearest(lines: np.ndarray, q2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each q2: the index (into lines, sorted) of the nearest line, and
    the distance to it"""
    i = np.clip(np.searchsorted(lines, q2), 1, len(lines) - 1)
    below = np.abs(q2 - lines[i - 1]) < np.abs(lines[i] - q2)
    i = np.where(below, i - 1, i)
    return i, np.abs(lines[i] - q2)


def _within_tolerance(
    q2: np.ndarray, lines: np.ndarray, tolerance: np.ndarray
) -> np.ndarray:
    """Mask of q2 within tolerance of one of lines"""
    if len(lines) < 2:
        return np.abs(q2 - lines[0]) <= tolerance if len(lines) else q2 < 0
    return _nearest(np.sort(lines), q2)[1] <= tolerance


def _count_distinct_lines(
    q2: np.ndarray, peaks: ObservedPeaks, resolution: float = 1.0
) -> int:
    """How many lines q2 makes: those closer than resolution times the
    peaks' tolerance (at that q2) can't be told apart"""
    q2 = np.sort(q2)
    if len(q2) < 2:
        return len(q2)
    tolerance = resolution * np.interp(q2[1:], peaks.q2, peaks.q2_tolerance)
    return 1 + int((np.diff(q2) > tolerance).sum())


def _line_evidence(
    q2: np.ndarray, tolerance: np.ndarray, lines: np.ndarray, q2_max: float
) -> np.ndarray:
    """For each observed line q2: the log likelihood ratio of the cell (whose
    lines up to q2_max are lines) to lines anywhere. A line is the cell's
    (with probability 1 - IMPURITY_FRACTION), at one of its distinct lines
    with a Gaussian error (POSITION_ERROR of its tolerance), or another
    phase's, anywhere: so a line the cell doesn't index costs
    log(IMPURITY_FRACTION), and lines closer than the error share theirs"""
    distinct = np.unique(np.round(lines / q2_max, 9)) * q2_max
    sigma = POSITION_ERROR * tolerance[:, None]
    density = np.exp(-(((q2[:, None] - distinct) / sigma) ** 2) / 2) / sigma
    density = density.sum(axis=1) / (np.sqrt(2 * np.pi) * max(len(distinct), 1))
    cell = (1 - IMPURITY_FRACTION) * density * q2_max
    return np.log(cell + IMPURITY_FRACTION)


def _refine(
    system: _System,
    p: np.ndarray,
    peaks: ObservedPeaks,
    n_lines: int,
    n_used: int,
    cycles: int = 10,
) -> CellSolution:
    """Least squares on the n_used lowest angle peaks the cell indexes (with
    the peaks' shifts), then de Wolff's figure of merit M(n_lines) for the
    best centring"""
    q2, tol, columns = (
        a[:n_used] for a in (peaks.q2, peaks.q2_tolerance, peaks.shifts)
    )
    n_shifts = columns.shape[1]
    shifts = np.zeros(n_shifts)

    def lines(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """the hkl up to the last peak, sorted by q2, and their q2"""
        g_inverse = np.linalg.inv(_reciprocal_metric(system.name, p))
        limits = np.ceil(np.sqrt(np.diag(g_inverse) * q2[-1] * 1.05))
        hkl = system.hkl(*np.minimum(limits, 60).astype(int))
        calculated = system.coefficients(hkl) @ p
        order = np.argsort(calculated)
        return hkl[order], calculated[order]

    def fit(n_used_shifts: int, design: np.ndarray, weights: np.ndarray, rhs):
        """least squares with the first n_used_shifts shifts: params, shifts"""
        design = design[:, : system.n_params + n_used_shifts]
        solution, *_ = np.linalg.lstsq(
            design * weights[:, None], rhs * weights, rcond=None
        )
        fitted = np.zeros(n_shifts)
        fitted[:n_used_shifts] = solution[system.n_params :]
        return solution[: system.n_params], fitted

    hkl, calculated = lines(p)
    for _ in range(cycles):
        nearest, error = _nearest(calculated, q2 - columns @ shifts)
        inliers = error <= 2 * tol
        if inliers.sum() <= system.n_params:
            break
        design = np.column_stack(
            [system.coefficients(hkl[nearest[inliers]]), columns[inliers]]
        )
        weights = 1 / tol[inliers]
        # the shifts only with plenty of lines to spare, and only if they
        # are believable: fewer of them if not
        n_try = n_shifts if inliers.sum() > 2 * (system.n_params + n_shifts) else 0
        new_p, new_shifts = fit(0, design, weights, q2[inliers])
        for n_used_shifts in range(n_try, 0, -1):
            trial = fit(n_used_shifts, design, weights, q2[inliers])
            if (np.abs(trial[1]) <= np.array(MAX_SHIFTS[:n_shifts])).all():
                new_p, new_shifts = trial
                break
        if (new_p[: min(3, system.n_params)] <= 0).any():
            break
        converged = np.allclose(new_p, p, rtol=1e-7, atol=0) and np.allclose(
            new_shifts, shifts, atol=1e-6
        )
        p, shifts = new_p, new_shifts
        hkl, calculated = lines(p)
        if converged:
            break

    corrected = q2 - columns @ shifts
    first = slice(0, n_lines)
    q2_max = float(corrected[n_lines - 1] + tol[n_lines - 1])

    best: CellSolution | None = None
    for centring in _SYSTEM_CENTRINGS[system.name]:
        allowed = _CENTRINGS[centring](hkl[:, 0], hkl[:, 1], hkl[:, 2])
        if allowed.sum() < 2:
            continue
        nearest, error = _nearest(calculated[allowed], corrected)
        indexed = error <= tol
        n_indexed = int(indexed[first].sum())
        if n_indexed == 0:
            continue
        # de Wolff's M from the lines indexed (score penalises the others)
        mean_error = float(np.mean(error[first][indexed[first]]))
        allowed_q2 = calculated[allowed]
        below = allowed_q2[allowed_q2 <= q2_max]
        n_predicted = _count_distinct_lines(below, peaks)
        merit = q2_max / (2 * max(mean_error, 1e-12) * max(n_predicted, 1))
        relative = (error / tol)[first][indexed[first]]
        gain = _line_evidence(corrected[first], tol[first], below, q2_max)
        # the fitted params (and shifts) can put as many lines anywhere, from
        # unindexed to indexed: only the lines beyond them are evidence
        n_fitted = system.n_params + int(np.count_nonzero(shifts))
        per_param = np.mean(gain[indexed[first]]) - np.log(IMPURITY_FRACTION)
        score = float(np.sum(gain) - n_fitted * per_param)
        solution = CellSolution(
            system=system.name,
            params=p,
            shifts=shifts,
            centring=centring,
            figure_of_merit=merit,
            n_lines=n_lines,
            n_unindexed=n_lines - n_indexed,
            n_predicted=n_predicted,
            mean_error=float(relative.mean()),
            score=score,
            hkl=np.where(indexed[:, None], hkl[allowed][nearest], 0),
        )
        if best is None or solution.score > best.score + 1e-6:
            best = solution
    if best is None:  # indexes nothing
        best = CellSolution(
            system=system.name,
            params=p,
            shifts=shifts,
            centring="P",
            figure_of_merit=0.0,
            n_lines=n_lines,
            n_unindexed=n_lines,
            n_predicted=0,
            mean_error=1.0,
            score=-np.inf,
            hkl=np.zeros((len(q2), 3), dtype=int),
        )
    return best


def index_peaks(
    peaks: ObservedPeaks,
    crystal_systems: Sequence[CrystalSystem] = CRYSTAL_SYSTEMS,
    n_lines: int = 20,
    max_cell_edge: float = 50.0,
    n_refined: int = 1000,
    min_trial_intensity: float = 0.25,
) -> list[CellSolution]:
    """The best cell of each crystal system (highest symmetry first) that
    indexes the peaks, judged on their n_lines lowest angle ones and refined
    against all of them. Monoclinic is only searched if no other system
    finds a very good cell (SKIP_MONOCLINIC_MERIT, with at most one of the
    lines unindexed). Peaks with a d-spacing over max_cell_edge (eg. the
    direct beam) can't be indexed by those cells, and are left out.

    The trial cells are made from the lowest angle peaks at least
    min_trial_intensity of the median of the n_lines peaks: a weak peak at
    low angle may be another phase's, or not a peak at all, and spoil the
    trials. (The median, not the strongest: that may be another phase's,
    eg. the sample holder's.)"""
    peaks = peaks.subset(peaks.d <= max_cell_edge)
    n_lines = min(n_lines, len(peaks.q2))
    if n_lines < 3:
        raise ValueError(f"Too few peaks to index: {len(peaks.q2)}")
    q2 = peaks.q2[:n_lines]
    # the trial cells are judged without the peaks' shifts: a looser tolerance
    loose = 2 * peaks.q2_tolerance[:n_lines]
    intensity = peaks.intensity[:n_lines]
    strong = intensity >= min_trial_intensity * np.median(intensity)

    solutions: list[CellSolution] = []
    for name in crystal_systems:
        if name == "monoclinic" and any(
            s.figure_of_merit >= SKIP_MONOCLINIC_MERIT and s.n_unindexed <= 1
            for s in solutions
        ):
            logger.info("monoclinic: skipped, a cell of higher symmetry fits well")
            continue
        start = time.perf_counter()
        logger.info(f"{name}: making trial cells")
        system = _SYSTEMS[name]
        trials = _trial_params(system, q2[strong], loose[strong], max_cell_edge)
        if len(trials) == 0:
            logger.info(f"{name}: no trial cells")
            continue
        indexed, predicted = _count_indexed(system, trials, q2, loose)
        q2_max = float(q2[-1] + loose[-1])
        ranked = _ranked(indexed, predicted, q2_max, 2 * float(np.mean(loose)))
        # skipping those within 0.5% of one ranked higher
        chosen = _unique(system, trials[ranked], rtol=0.005)[:n_refined]
        logger.info(f"{name}: refining the best {len(chosen)} of {len(trials)} cells")
        refined = [_refine(system, p, peaks, n_lines, n_lines) for p in chosen]
        best = max(refined, key=lambda s: s.score)
        params = best.params
        if name == "monoclinic":
            params = _params_of_cell(name, _monoclinic_bases(params)[0])
        # then against every peak, for the most accurate cell
        final = _refine(system, params, peaks, n_lines, len(peaks.q2))
        solutions.append(final if final.score >= best.score else best)
        elapsed = time.perf_counter() - start
        logger.info(f"{name}: {solutions[-1].summary()} ({elapsed:.1f} s)")
    return solutions


def choose_solution(
    solutions: Sequence[CellSolution],
    precision: float = 0.5,
    extra_lines: float = 1.2,
) -> CellSolution:
    """The solution of the highest symmetry that describes the same lattice
    as the best scoring one: it indexes as many lines, as closely as the
    peaks are measured (a mean error at most precision of their tolerance,
    or twice the best's), predicting about as few lines (at most extra_lines
    times as many; more would be a supercell). A cell of lower symmetry can
    always index the same lines, and its extra parameters fit them a little
    closer, so it scores a little higher."""
    best = max(solutions, key=lambda s: s.score)
    order = {name: i for i, name in enumerate(CRYSTAL_SYSTEMS)}
    for solution in sorted(solutions, key=lambda s: order[s.system]):
        same_lines = solution.n_unindexed <= best.n_unindexed
        precise = solution.mean_error <= max(precision, 2 * best.mean_error)
        compact = solution.n_predicted <= extra_lines * best.n_predicted
        good = solution.figure_of_merit >= GOOD_FIGURE_OF_MERIT
        if same_lines and precise and compact and good:
            return solution
    return best


# --------------------------------------------------------------------------
# space groups
# --------------------------------------------------------------------------


class SpaceGroupCandidate(NamedTuple):
    """A space group's fit to the observed peaks, in a setting of the cell"""

    spacegroup: str
    cell: tuple[float, ...]
    n_forbidden: int  # observed peaks that it forbids
    n_predicted: int  # lines it predicts up to the last observed one
    n_operations: int


def _allowed_q2(
    cell: Sequence[float],
    rotations: np.ndarray,
    translations: np.ndarray,
    q2_max: float,
) -> np.ndarray:
    """q2 = 1/d^2 of the reflections the symmetry allows, up to q2_max"""
    g_star = np.linalg.inv(_real_metric(cell))
    # |h| <= a / d_min
    limits = np.ceil(np.sqrt(np.diag(_real_metric(cell)) * q2_max)).astype(int)
    hkl = allowed_hkl_box(tuple(limits), rotations, translations)
    q2 = np.einsum("ni,ij,nj->n", hkl, g_star, hkl)
    return q2[q2 <= q2_max]


def _assign_hkl(
    cell: Sequence[float], spacegroup: str, peaks: ObservedPeaks, shifts: np.ndarray
) -> np.ndarray:
    """Each peak's indices: of the nearest reflection the space group allows
    (0 0 0 if none is within its tolerance)"""
    q2 = peaks.q2 - peaks.shifts @ shifts
    q2_max = float(q2.max() + peaks.q2_tolerance.max())
    g = _real_metric(cell)
    limits = np.ceil(np.sqrt(np.diag(g) * q2_max)).astype(int)
    group = ITC_TABLES[spacegroup].get_rotations_and_translations()
    hkl = allowed_hkl_box(tuple(limits), *group)
    calculated = np.einsum("ni,ij,nj->n", hkl, np.linalg.inv(g), hkl)
    order = np.argsort(calculated)
    nearest, error = _nearest(calculated[order], q2)
    indexed = error <= peaks.q2_tolerance
    # named by the same one of its equivalents as HklPhase's peaks
    assigned = laue_canonical(hkl[order][nearest], group[0])
    return np.where(indexed[:, None], assigned, 0)


def _settings(system: CrystalSystem, cell: tuple[float, ...]):
    """The settings of the cell to try each space group in"""
    a, b, c, alpha, beta, gamma = cell
    if system == "orthorhombic":
        for order in itertools.permutations((a, b, c)):
            yield (*order, 90.0, 90.0, 90.0)
    elif system == "monoclinic":
        yield from _monoclinic_bases(_params_of_cell(system, cell))
    else:
        yield cell


def determine_space_group(
    system: CrystalSystem,
    cell: tuple[float, ...],
    peaks: ObservedPeaks,
    shifts: np.ndarray | None = None,
    n_lines: int | None = None,
) -> list[SpaceGroupCandidate]:
    """Every space group of the crystal system, in each setting of the cell,
    best first: the fewest observed peaks forbidden, then the fewest lines
    predicted (the most systematic absences), then the most symmetric.

    A peak is forbidden if the lattice indexes it but none of the
    reflections the group allows do. The n_lines lowest angle peaks are
    used (all by default): shifts are the peak shifts refined with the cell.
    """
    n_lines = len(peaks.q2) if n_lines is None else min(n_lines, len(peaks.q2))
    shifts = np.zeros(peaks.shifts.shape[1]) if shifts is None else shifts
    q2 = (peaks.q2 - peaks.shifts @ shifts)[:n_lines]
    tolerance = peaks.q2_tolerance[:n_lines]
    q2_max = float(q2[-1] + tolerance[-1])

    candidates = []
    identity = ITC_TABLES["P1"].get_rotations_and_translations()
    for setting in _settings(system, cell):
        lattice_q2 = _allowed_q2(setting, *identity, q2_max)
        indexed = _within_tolerance(q2, lattice_q2, tolerance)

        for group in ITC_TABLES.values():
            if group.crystal_class not in _SPACEGROUP_CLASSES[system]:
                continue
            rotations, translations = group.get_rotations_and_translations()
            allowed_q2 = _allowed_q2(setting, rotations, translations, q2_max)
            forbidden = indexed & ~_within_tolerance(q2, allowed_q2, tolerance)
            candidates.append(
                SpaceGroupCandidate(
                    spacegroup=group.spacegroup,
                    cell=tuple(setting),
                    n_forbidden=int(forbidden.sum()),
                    n_predicted=_count_distinct_lines(allowed_q2, peaks),
                    n_operations=len(rotations),
                )
            )
    # stable: of equally good settings, the first (the reduced cell)
    candidates.sort(key=lambda c: (c.n_forbidden, c.n_predicted, -c.n_operations))
    return candidates


# --------------------------------------------------------------------------
# the whole thing
# --------------------------------------------------------------------------


class IndexingResult(XRPDBaseModel):
    """The cell and space group of an indexed pattern.

    lattice                 the cell, in the space group's setting
    spacegroup              the most likely space group (see
                            determine_space_group)
    equivalent_spacegroups  every space group with the same absences (that
                            peak positions can't tell apart), best first
    consistent_spacegroups  every space group that forbids none of the
                            observed peaks (as few as any can), best first.
                            Weak reflections can't be told from absent ones,
                            so the true one may be any of these
    crystal_system          of the cell searched (trigonal and rhombohedral
                            space groups are in a "hexagonal" cell)
    centring                the lattice centring of the best figure of merit
    figure_of_merit         de Wolff's M(N), N = n_lines. Above ~10 the cell
                            is very likely right
    n_unindexed             of the n_lines peaks, how many the cell does not
                            index (impurities, or a wrong cell)
    zero_offset, displacement the peak shifts refined with the cell (2theta
                            data only, degrees): a zero offset, and a flat
                            plate's displacement (the shift is displacement *
                            cos theta, as SystematicShifts' sycos)
    peak_x, peak_d, peak_hkl the peaks found, and their indices in the
                            lattice's setting (0 0 0 if not indexed)
    other_solutions         the best cell of each other crystal system:
                            system, cell, M(N)"""

    lattice: LatticeType
    spacegroup: str
    equivalent_spacegroups: list[str]
    consistent_spacegroups: list[str]
    crystal_system: CrystalSystem
    centring: str
    figure_of_merit: float
    n_lines: int
    n_unindexed: int
    zero_offset: float
    displacement: float
    peak_x: SerialisableNDArray = Field(repr=False)
    peak_d: SerialisableNDArray = Field(repr=False)
    peak_hkl: SerialisableNDArray = Field(repr=False)
    other_solutions: list[tuple[str, tuple[float, ...], float]] = Field(
        default_factory=list
    )

    @property
    def cell(self) -> tuple[float, ...]:
        return tuple(self.lattice.cell())

    def display(self) -> None:

        a, b, c, alpha, beta, gamma = self.cell
        print(f"crystal system:  {self.crystal_system} ({self.centring})")
        print(f"cell:            a={a:.4f} b={b:.4f} c={c:.4f} Å")
        print(f"                 α={alpha:.2f} β={beta:.2f} γ={gamma:.2f}°")
        print(f"space group:     {self.spacegroup}")
        print(f"  equivalent:    {', '.join(self.equivalent_spacegroups)}")
        print(f"  consistent:    {', '.join(self.consistent_spacegroups)}")
        print(f"M{self.n_lines}:             {self.figure_of_merit:.1f}")
        print(f"unindexed peaks: {self.n_unindexed}")
        print(f"zero offset:     {self.zero_offset:.3f}°")
        print(f"displacement:    {self.displacement:.3f}°")

        print("\n    2θ        d     hkl")
        for x, d, hkl in zip(self.peak_x, self.peak_d, self.peak_hkl, strict=True):
            label = "unindexed" if not hkl.any() else " ".join(map(str, hkl))
            print(f"{x:8.3f} {d:8.4f}   {label}")


def index_pattern(
    data: ScatteringData,
    crystal_systems: Sequence[CrystalSystem] = CRYSTAL_SYSTEMS,
    n_lines: int = 20,
    max_cell_edge: float = 50.0,
    peaks: ObservedPeaks | None = None,
) -> IndexingResult:
    """Index a pattern: find its peaks, the cell that indexes them, and the
    space group. peaks: found already (eg. by find_peaks with other
    settings)."""
    if peaks is None:
        peaks = find_peaks(data)
    logger.info(f"Indexing {len(peaks.q2)} peaks")
    solutions = index_peaks(
        peaks,
        crystal_systems=crystal_systems,
        n_lines=n_lines,
        max_cell_edge=max_cell_edge,
    )
    if not solutions:
        raise ValueError("No cell indexes the peaks")
    chosen = choose_solution(solutions)
    logger.info(f"Chosen: {chosen.summary()}")
    if chosen.figure_of_merit < GOOD_FIGURE_OF_MERIT:
        warnings.warn(
            f"The best cell's figure of merit is low (M{chosen.n_lines} = "
            f"{chosen.figure_of_merit:.1f}): it may be wrong",
            stacklevel=2,
        )

    logger.info(f"Finding the {chosen.system} space group")
    candidates = determine_space_group(chosen.system, chosen.cell, peaks, chosen.shifts)
    best = candidates[0]
    equivalent = [
        c.spacegroup
        for c in candidates
        if (c.n_forbidden, c.n_predicted) == (best.n_forbidden, best.n_predicted)
    ]
    consistent = [c.spacegroup for c in candidates if c.n_forbidden == best.n_forbidden]
    logger.info(
        f"Space group: {best.spacegroup} ({best.n_forbidden} peaks forbidden; "
        f"{len(dict.fromkeys(equivalent))} with the same absences)"
    )
    return IndexingResult(
        lattice=_lattice(chosen.system, best.cell),
        spacegroup=best.spacegroup,
        equivalent_spacegroups=list(dict.fromkeys(equivalent)),
        consistent_spacegroups=list(dict.fromkeys(consistent)),
        crystal_system=chosen.system,
        centring=chosen.centring,
        figure_of_merit=chosen.figure_of_merit,
        n_lines=chosen.n_lines,
        n_unindexed=chosen.n_unindexed,
        zero_offset=float(chosen.shifts[0]) if len(chosen.shifts) else 0.0,
        displacement=float(chosen.shifts[1]) if len(chosen.shifts) > 1 else 0.0,
        peak_x=peaks.x,
        peak_d=peaks.d,
        peak_hkl=_assign_hkl(best.cell, best.spacegroup, peaks, chosen.shifts),
        other_solutions=[
            (s.system, s.cell, s.figure_of_merit) for s in solutions if s is not chosen
        ],
    )


def index_and_refine(data: ScatteringData) -> PatternRefinement:
    """Index the pattern, then Le Bail fit its cell step by step, every peak
    at each of the data's wavelengths (eg. Ka1 and Ka2, see
    Radiation.emission_lines)"""
    result = index_pattern(data)
    result.display()

    microstructure = Microstructure()

    phase = HklPhase.from_cell(
        result.spacegroup, *result.cell, corrections=[microstructure]
    )

    irf = TCHZ()
    shifts = SystematicShifts(sycos=Parameter(value=result.displacement))
    model = PatternRefinement(
        data=data,
        background=ChebyshevBackground.estimate(data.x, data.y, degree=12),
        phases=Phases([phase]),
        irf=irf,
        corrections=[shifts],
        zero_offset=Parameter(value=result.zero_offset, bounds=[-10, 10]),
    )
    model.refine_none()
    assert phase.intensities is not None  # indexed when the model was made

    # freeze at their last values
    # model.fix_parameters(phase.intensities)

    # extract (Le Bail) or refine (Pawley) again
    # model.refine_parameters(phase.intensities)

    # the displacement (sycos) stays where indexing put it: over a wide 2θ
    # range the zero offset, sycos and the cell move the peaks almost alike,
    # and refined together they wander off to large, opposite shifts

    for parameters in (
        (phase.intensities, model.background, irf.w),
        (phase.lattice, model.zero_offset),
        (irf.u, irf.x, irf.y),
        (microstructure.size, microstructure.strain),
        # then the low-angle asymmetry from axial divergence
        (irf.x, irf.y),
    ):
        model.refine_parameters(*parameters)
        model.refine_model(verbose=False, plot=False, max_nfev=20)
        print(f"\nLe Bail Rwp: {model.rwp:.2f}%")
        print(f"{float(microstructure.size):.0f} nm across it")

    return model


if __name__ == "__main__":
    from pathlib import Path

    from xrpd_toolbox.opxrd import OpxrdPattern

    logging.basicConfig(level=logging.INFO)
    REPO = Path(__file__).resolve().parents[3]

    # # a laboratory Cu Kα pattern of gadolinium formate, of unknown cell
    # data = ScatteringData.from_xye(
    #     REPO / "tests" / "data" / "cw_xrd" / "GdFm.xy",
    #     x_unit="tth",
    #     radiation=LabXray.from_anode("Cu", ka2=False),
    # )

    OPXRD = REPO.parent / "outputs" / "opxrd"

    for file in OPXRD.rglob("*.json"):
        print(str(file))
        if "EMPA" in str(file):
            continue

        file.resolve()
        opxrd_pattern = OpxrdPattern.load(file)
        data = opxrd_pattern.to_scattering_data(title=str(file))
        try:
            model = index_and_refine(data=data)

            print(model.phases[0].lattice)  # type: ignore
            print(opxrd_pattern.label.phases[0].lattice)
            model.plot()

        except (ValueError, IndexError):
            data.plot()

    # print(model.phases[0].lattice)
