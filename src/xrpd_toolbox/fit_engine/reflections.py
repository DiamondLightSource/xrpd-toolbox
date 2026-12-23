"""Which reflections exist and where: hkl generation within a q range,
systematic absences from the space group symmetry, Laue reduction, merging
of coincident peaks, and the Reflections model that stores the result."""

import numpy as np

# from numba import njit
from pydantic import Field, model_validator

from xrpd_toolbox.core import (
    SerialisableNDArray,
    XRPDBaseModel,
)


def merge_peaks(
    two_theta: np.ndarray, hkl: np.ndarray, *summed: np.ndarray, tol: float = 1e-5
) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """Merge reflections at the same 2theta (within tol) into one peak.

    Returns each peak's 2theta, the hkl that contribute to it, and each of
    the summed arrays (eg. intensity, multiplicity) summed over the peak.
    """
    order, group_starts, merged_tth, merged_hkl = peak_groups(two_theta, hkl, tol)
    return merged_tth, merged_hkl, sum_peak_groups(order, group_starts, *summed)


def peak_groups(
    two_theta: np.ndarray, hkl: np.ndarray, tol: float = 1e-5
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[np.ndarray]]:
    """How merge_peaks groups reflections into peaks, which depends only on
    their angles: the order that sorts them by 2theta, where each peak starts
    in that order, each peak's 2theta and each peak's hkl. Sum values over the
    peaks with sum_peak_groups."""
    # Sort by 2θ
    order = np.argsort(two_theta, kind="stable")
    tth = two_theta[order]
    hkl_sorted = hkl[order]

    # Find group boundaries
    new_group = np.concatenate(([True], np.diff(tth) > tol))
    group_starts = np.flatnonzero(new_group)

    # Representative 2θ (take first in each group)
    merged_tth = tth[group_starts]

    group_indices = np.split(np.arange(len(tth)), group_starts[1:])
    merged_hkl = [hkl_sorted[idx] for idx in group_indices]

    return order, group_starts, merged_tth, merged_hkl


def sum_peak_groups(
    order: np.ndarray, group_starts: np.ndarray, *summed: np.ndarray
) -> list[np.ndarray]:
    """Each array summed over the peaks of peak_groups"""
    return [np.add.reduceat(array[order], group_starts) for array in summed]


# @njit
# @timeit
def hkl_laue_reduction(
    hkl: np.ndarray, rotations: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce reflections to one per set of equivalents, with the number of
    them in hkl (its multiplicity, if hkl holds every allowed reflection in a
    sphere of Q).

    The equivalents of h are h R for every rotation R of the space group (the
    convention of allowed_reflections: Miller indices transform as row
    vectors), and their opposites: powder data obey Friedel's law, so the
    Laue group includes the inversion. Each set is represented by its
    lexicographically largest member, which, as an equivalent, has the same
    |Q|."""
    unique, counts = np.unique(
        laue_canonical(hkl, rotations), axis=0, return_counts=True
    )

    return unique, counts


def laue_canonical(hkl: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """Each reflection's representative among its equivalents (see
    hkl_laue_reduction): its lexicographically largest equivalent"""
    equiv = np.einsum("nj,rji->nri", hkl, rotations, optimize=True)
    equiv = np.rint(equiv).astype(int)  # (N, R, 3)
    equiv = np.concatenate([equiv, -equiv], axis=1)  # (N, 2R, 3)

    order = np.lexsort((equiv[:, :, 2], equiv[:, :, 1], equiv[:, :, 0]))
    return equiv[np.arange(len(equiv)), order[:, -1]]


def equivalent_reflections(hkl: np.ndarray, rotations: np.ndarray) -> np.ndarray:
    """Every reflection equivalent to hkl by the rotations or Friedel's law,
    each once, shape (m, 3): the reflections of hkl's peak (see
    laue_canonical). An allowed reflection's equivalents are all allowed, and
    all have the same |Q|"""
    equivalents = np.rint(np.einsum("j,rji->ri", hkl, rotations)).astype(int)
    return np.unique(np.concatenate([equivalents, -equivalents]), axis=0)


####### calculate peak positions
def allowed_reflections_simple(hkl: np.ndarray, centering: str):
    """for a given array of hkl value it returns a mask of
    hkls which are forbidden by centering"""

    h, k, l = hkl[:, 0], hkl[:, 1], hkl[:, 2]  # noqa - crystallogrpahic nomenclature

    if centering == "P":
        # Primitive: no centering → all allowed
        return np.ones(len(hkl), dtype=bool)

    elif centering == "I":
        # Body-centred: (0,0,0) + (1/2,1/2,1/2)
        # h+k+l = 2n
        return (h + k + l) % 2 == 0

    elif centering == "F":
        # Face-centred: (0,0,0), (1/2,1/2,0), (1/2,0,1/2), (0,1/2,1/2)
        # all even or all odd
        even = (h % 2 == 0) & (k % 2 == 0) & (l % 2 == 0)
        odd = (h % 2 != 0) & (k % 2 != 0) & (l % 2 != 0)
        return even | odd

    elif centering == "C":
        # C-centred: centering on ab faces → (1/2,1/2,0)
        # h + k = 2n
        return (h + k) % 2 == 0

    elif centering == "A":
        # A-centred: centering on bc faces → (0,1/2,1/2)
        # k + l = 2n
        return (k + l) % 2 == 0

    elif centering == "B":
        # B-centred: centering on ac faces → (1/2,0,1/2)
        # h + l = 2n
        return (h + l) % 2 == 0

    elif centering == "R":
        # Rhombohedral (hex setting)
        # -h + k + l = 3n
        # Rhombohedral - my fave - magnets baby
        return (-h + k + l) % 3 == 0

    else:
        raise ValueError(f"Unknown centering: {centering}")


def generate_h_k_l(hkl_max: np.ndarray) -> np.ndarray:
    """generate hkl and filter forbidden beam centre hkl = 0 0 0"""

    hmax = hkl_max[0]
    kmax = hkl_max[1]
    lmax = hkl_max[2]

    h_range = np.arange(-hmax, hmax + 1)
    k_range = np.arange(-kmax, kmax + 1)
    l_range = np.arange(-lmax, lmax + 1)

    hkl = np.array(np.meshgrid(h_range, k_range, l_range)).reshape(3, -1).T
    return hkl[np.any(hkl != 0, axis=1)]


def hkl_bounds(
    reciprocal_lattice_matrix: np.ndarray, q_max: float
) -> tuple[int, int, int]:
    """max |h|, |k|, |l| needed to reach q_max: |h| <= |a| q_max / 2 pi, as
    h = a . q / 2 pi, with a the real space axis (and so for k and l). The
    rows of reciprocal_lattice_matrix are a*, b*, c* (q = hkl @ it), so the
    real axes are 2 pi times the columns of its inverse"""
    lengths = np.linalg.norm(np.linalg.inv(reciprocal_lattice_matrix), axis=0)
    hmax, kmax, lmax = (int(np.ceil(q_max * length)) for length in lengths)
    return hmax, kmax, lmax


def filter_hkl_by_q(
    hkl: np.ndarray, reciprocal_lattice_matrix: np.ndarray, q_max: float
) -> np.ndarray:
    q_vec = hkl @ reciprocal_lattice_matrix
    q = np.linalg.norm(q_vec, axis=1)

    return hkl[q <= q_max]


def generate_hkl(reciprocal_lattice_matrix: np.ndarray, q_max: float) -> np.ndarray:
    hkl_max = hkl_bounds(reciprocal_lattice_matrix, q_max)
    hkl = generate_h_k_l(np.array(hkl_max))

    return filter_hkl_by_q(hkl, reciprocal_lattice_matrix, q_max)


def allowed_reflections(
    hkl: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
    tol: float = 1e-6,
) -> np.ndarray:
    """Mask of reflections that are NOT systematically absent.

    A symmetry operation (R, t) maps fractional coordinates x -> R x + t, so it
    contributes exp(2πi (h R)·x) exp(2πi h·t) to the structure factor.
    The operations with h R = h form a subgroup (the stabiliser of h) and their
    phases exp(2πi h·t) form a character of it, so the phase sum over that
    subgroup is either its order (allowed) or exactly 0 (systematically absent).

    hkl: (N, 3), rotations: (S, 3, 3), translations: (S, 3)
    """
    # h R for every operation: (S, N, 3)
    hkl_rot = np.einsum("nj,rji->rni", hkl, rotations, optimize=True)
    invariant = np.all(np.abs(hkl_rot - hkl[None]) < tol, axis=2)  # (S, N)

    phase = 2 * np.pi * (translations @ hkl.T)  # (S, N)
    real = np.where(invariant, np.cos(phase), 0.0).sum(axis=0)
    imag = np.where(invariant, np.sin(phase), 0.0).sum(axis=0)

    extinct = np.hypot(real, imag) < tol
    return ~extinct


_ALLOWED_HKL_CACHE: dict[tuple, np.ndarray] = {}
_ALLOWED_HKL_CACHE_SIZE = 64


def allowed_hkl_box(
    hkl_max: tuple[int, int, int],
    rotations: np.ndarray,
    translations: np.ndarray,
) -> np.ndarray:
    """All hkl in the box |h|<=hmax, |k|<=kmax, |l|<=lmax that are not
    systematically absent.

    Systematic absences depend only on the integer hkl and the symmetry
    operations - not on the lattice parameters - so the (expensive) check is
    cached. During a refinement hkl_max only changes if the lattice moves far
    enough to need another shell of reflections, so this is almost always a
    cache hit. The returned array is read-only."""

    rotations = np.ascontiguousarray(rotations)
    translations = np.ascontiguousarray(translations)

    key = (
        tuple(int(v) for v in hkl_max),
        rotations.shape,
        rotations.dtype.str,
        rotations.tobytes(),
        translations.shape,
        translations.dtype.str,
        translations.tobytes(),
    )

    allowed = _ALLOWED_HKL_CACHE.get(key)

    if allowed is None:
        hkl = generate_h_k_l(np.array(hkl_max))
        allowed = hkl[allowed_reflections(hkl, rotations, translations)]
        allowed.setflags(write=False)

        if len(_ALLOWED_HKL_CACHE) >= _ALLOWED_HKL_CACHE_SIZE:
            # drop the oldest entry
            _ALLOWED_HKL_CACHE.pop(next(iter(_ALLOWED_HKL_CACHE)))

        _ALLOWED_HKL_CACHE[key] = allowed

    return allowed


# pydantic models to store the data


class Reflections(XRPDBaseModel):
    """The reflections (peaks) of a phase in a calculated pattern.

    hkl[i] holds every hkl that contributes to peak i, shape (m, 3) - the
    symmetry equivalents that fall at the same position, eg. all 8 of
    (+-1, +-1, +-1) for Si 111. positions[i] is where peak i is, in the
    data's x units (eg. 2theta in degrees, including any zero offset).
    """

    hkl: list[SerialisableNDArray] = Field(repr=False)
    positions: SerialisableNDArray = Field(repr=False)

    @model_validator(mode="after")
    def check_lengths(self):
        if len(self.hkl) != len(self.positions):
            raise ValueError(
                f"{len(self.hkl)} hkl groups but {len(self.positions)} positions"
            )
        return self

    def __len__(self) -> int:
        return len(self.positions)

    @property
    def labels(self) -> list[str]:
        """A representative hkl for each peak, eg. "1 1 1": the equivalent
        with the largest indices first (prefers positive, descending)"""
        labels = []
        for group in self.hkl:
            group = np.asarray(group, dtype=int)
            best = max(group.tolist(), key=lambda h: (sorted(h, reverse=True), h))
            labels.append(" ".join(str(i) for i in best))
        return labels

    def in_range(self, x_min: float, x_max: float) -> "Reflections":
        """Only the reflections with x_min <= position <= x_max"""
        mask = (self.positions >= x_min) & (self.positions <= x_max)
        return Reflections(
            hkl=[group for group, keep in zip(self.hkl, mask, strict=True) if keep],
            positions=self.positions[mask],
        )
