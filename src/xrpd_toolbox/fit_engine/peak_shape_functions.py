from abc import abstractmethod
from collections.abc import Callable
from typing import Annotated, ClassVar, Literal

import numpy as np
from numba import njit
from scipy import sparse, special

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.fitting_core import Component, ComponentOf

# a peak can't be infinitely sharp (its shape would divide by zero)
MIN_FWHM = 1e-6  # degrees


def caglioti_fwhm(
    two_theta: np.ndarray | float,  # in degrees
    u: float | int,
    v: float | int,
    w: float | int,
) -> np.ndarray:
    """
    Compute FWHM using the Caglioti function.

    Parameters
    ----------
    two_theta : float or array
        2θ in degrees
    u, v, w : float
        Caglioti parameters

    """
    theta = np.radians(two_theta / 2.0)
    tan_theta = np.tan(theta)

    # u and v may be negative, as long as the width squared is not. If a
    # refinement steps somewhere it is, that peak has no Gaussian broadening
    # (rather than a NaN width, which would stop the refinement)
    fwhm_squared = u * tan_theta**2 + v * tan_theta + w
    return np.sqrt(np.maximum(fwhm_squared, 0.0))


@njit(cache=True)
def extended_caglioti_fwhm(
    two_theta: np.ndarray | float,
    u: float,
    v: float,
    w: float,
    x: float,
    y: float,
) -> np.ndarray:
    theta = np.radians(two_theta / 2.0)
    tan_theta = np.tan(theta)
    sec_theta = 1.0 / np.cos(theta)

    # as caglioti_fwhm: only the total width squared must be >= 0
    fwhm_squared = (
        u * tan_theta**2 + v * tan_theta + w + x * sec_theta + y * np.cos(theta)
    )
    return np.sqrt(np.maximum(fwhm_squared, 0.0))


@njit(cache=True)
def lorentzian_fwhm(
    two_theta: np.ndarray | float,
    x: float,
    y: float,
) -> np.ndarray:
    theta = np.radians(two_theta / 2.0)

    return x / np.cos(theta) + y * np.tan(theta)


@njit(cache=True)
def tchz_fwhm(
    two_theta: np.ndarray,
    u: float,
    v: float,
    w: float,
    x: float,
    y: float,
):
    hg = caglioti_fwhm(two_theta, u, v, w)
    hl = lorentzian_fwhm(two_theta, x, y)

    return hg, hl


class IRF(Component):
    """An instrument resolution function: the peak shape and width against
    angle. Subclass it for your own (see Component, and IRF.md):
    calculate_peak_widths, and calculate_peaks, usually a unit-area shape
    function given to windowed_peaks (see Cagloti)."""

    type_field: ClassVar[str] = "irf_type"

    wdt: float | int = 10.0  # window for peak calculation. 5 = 5 * fwhm

    @abstractmethod
    def calculate_peak_widths(self, peak_centres: np.ndarray):
        raise NotImplementedError(
            "calculate_peak_widths method must be implemented for subclasses"
        )

    @abstractmethod
    def calculate_peaks(
        self, x: np.ndarray, peak_centres: np.ndarray
    ) -> sparse.csc_array:
        """Each peak at unit intensity, as the columns of a sparse (x, peak)
        matrix (see windowed_peaks)"""
        raise NotImplementedError(
            "calculate_peaks method must be implemented for subclasses"
        )

    def calculate_profile(
        self,
        x: np.ndarray,
        peak_centres: np.ndarray,
        peak_intensities: np.ndarray,
        **broadening: np.ndarray,
    ) -> np.ndarray:
        """The sum of the peaks, each at its intensity. broadening (eg.
        gaussian, lorentzian) is passed on to calculate_peaks"""
        return self.calculate_peaks(x, peak_centres, **broadening) @ peak_intensities


# Peak shapes all have unit area, so a reflection's intensity is its integrated
# intensity, whatever its width or shape


def gaussian_shape(dx: np.ndarray, fwhm: np.ndarray | float) -> np.ndarray:
    """Gaussian of unit area"""
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    return np.exp(-(dx**2) / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))


def lorentzian_shape(dx: np.ndarray, fwhm: np.ndarray | float) -> np.ndarray:
    """Lorentzian of unit area"""
    gamma = fwhm / 2.0
    return gamma / (np.pi * (dx**2 + gamma**2))


def pseudo_voigt_shape(
    dx: np.ndarray, fwhm: np.ndarray | float, eta: np.ndarray | float
) -> np.ndarray:
    """Pseudo-Voigt of unit area: eta * Lorentzian + (1 - eta) * Gaussian"""
    return eta * lorentzian_shape(dx, fwhm) + (1 - eta) * gaussian_shape(dx, fwhm)


def berar_baldinozzi_asymmetry(
    dx: np.ndarray,
    fwhm: np.ndarray | float,
    two_theta: np.ndarray | float,
    p1: float,
    p2: float,
    p3: float,
    p4: float,
) -> np.ndarray:
    """Berar-Baldinozzi asymmetry (J. Appl. Cryst. 26, 128 (1993)): the factor
    a symmetric peak is multiplied by,

        1 + (p1 Fa(z) + p2 Fb(z)) / tan(theta) + (p3 Fa(z) + p4 Fb(z)) / tan(2theta)

    with z = dx / fwhm, Fa(z) = 2z exp(-z^2), Fb(z) = 2(2z^2 - 3) Fa(z).
    Fa and Fb are odd, so the peak area is unchanged. Axial divergence makes
    low-angle peaks asymmetric (a tail to low angle below 90 degrees 2theta,
    p1 < 0), which the 1/tan terms make fade with angle."""
    z = dx / fwhm
    fa = 2 * z * np.exp(-(z**2))
    fb = 2 * (2 * z**2 - 3) * fa

    theta = np.radians(two_theta / 2)

    return (
        1
        + (p1 * fa + p2 * fb) / np.tan(theta)
        + (p3 * fa + p4 * fb) / np.tan(2 * theta)
    )


def windowed_peaks(
    x: np.ndarray,
    peak_centres: np.ndarray,
    fwhm: np.ndarray,
    wdt: float,
    shape: Callable[..., np.ndarray],
    *shape_parameters: np.ndarray,
) -> sparse.csc_array:
    """Each peak at unit intensity, calculated only within wdt * fwhm of its
    centre (x sorted), as the columns of a sparse (x, peak) matrix: the
    pattern is matrix @ intensities.

    shape(dx, *parameters) gives the unit-area shape at dx = x - centre, with
    each of shape_parameters (one value per peak, eg. fwhm) for that peak."""
    start = np.searchsorted(x, peak_centres - wdt * fwhm)
    end = np.searchsorted(x, peak_centres + wdt * fwhm, side="right")
    # every (point, peak) pair, peak by peak: i the peak, j the point
    counts = np.maximum(end - start, 0)
    i = np.repeat(np.arange(len(peak_centres)), counts)
    j = np.arange(len(i)) - np.repeat(np.cumsum(counts) - counts - start, counts)

    values = shape(x[j] - peak_centres[i], *(p[i] for p in shape_parameters))
    column_starts = np.concatenate([[0], np.cumsum(counts)])
    return sparse.csc_array(
        (values, j, column_starts), shape=(len(x), len(peak_centres))
    )


def combine_peaks(
    peaks: sparse.csc_array, into: np.ndarray, weights: np.ndarray, n_peaks: int
) -> sparse.csc_array:
    """peaks (columns, see windowed_peaks) added together into n_peaks: column
    k into column into[k], times weights[k] (eg. a peak at each wavelength,
    or at each point of a quadrature, into one)"""
    adding = sparse.csc_array(
        (weights, (np.arange(len(into)), into)), shape=(len(into), n_peaks)
    )
    return sparse.csc_array(peaks @ adding)


class Cagloti(IRF):
    """Gaussian peaks with the Caglioti width (Rietveld, 1969)"""

    irf_type: Literal["Cagloti"] = "Cagloti"

    # FWHM^2 = u tan^2(theta) + v tan(theta) + w. u and v can be negative;
    # only the total must be >= 0, which caglioti_fwhm enforces. w is the
    # width^2 as theta -> 0, so is >= 0
    u: Parameter = Parameter(value=0.002)
    v: Parameter = Parameter(value=0.0, refine=False)
    w: Parameter = Parameter(value=0.0006, bounds=[0, np.inf])

    def calculate_peak_widths(self, peak_centres: np.ndarray) -> np.ndarray:
        fwhm = caglioti_fwhm(
            two_theta=peak_centres, u=float(self.u), v=float(self.v), w=float(self.w)
        )
        return np.maximum(fwhm, MIN_FWHM)

    def calculate_peaks(
        self, x: np.ndarray, peak_centres: np.ndarray
    ) -> sparse.csc_array:
        fwhm = self.calculate_peak_widths(peak_centres)
        return windowed_peaks(x, peak_centres, fwhm, self.wdt, gaussian_shape, fwhm)


class ExtendedCaglioti(IRF):
    """Gaussian peaks with an extended Caglioti width, which adds sec(theta)
    and cos(theta) terms"""

    irf_type: Literal["ExtendedCaglioti"] = "ExtendedCaglioti"

    # FWHM^2 = u tan^2 + v tan + w + x sec + y cos (of theta). As for Cagloti,
    # only the total must be >= 0, which extended_caglioti_fwhm enforces
    u: Parameter = Parameter(value=0.002)
    v: Parameter = Parameter(value=0.0, refine=False)
    w: Parameter = Parameter(value=0.0006, bounds=[0, np.inf])
    x: Parameter = Parameter(value=0.0, refine=False)
    y: Parameter = Parameter(value=0.0, refine=False)

    def calculate_peak_widths(self, peak_centres: np.ndarray) -> np.ndarray:
        fwhm = extended_caglioti_fwhm(
            peak_centres,
            float(self.u),
            float(self.v),
            float(self.w),
            float(self.x),
            float(self.y),
        )
        return np.maximum(fwhm, MIN_FWHM)

    def calculate_peaks(
        self, x: np.ndarray, peak_centres: np.ndarray
    ) -> sparse.csc_array:
        fwhm = self.calculate_peak_widths(peak_centres)
        return windowed_peaks(x, peak_centres, fwhm, self.wdt, gaussian_shape, fwhm)


@njit(cache=True)
def tchz_combine_fwhm(hg, hl):
    return (
        hg**5
        + 2.69269 * hg**4 * hl
        + 2.42843 * hg**3 * hl**2
        + 4.47163 * hg**2 * hl**3
        + 0.07842 * hg * hl**4
        + hl**5
    ) ** (1 / 5)


@njit(cache=True)
def tchz_eta(hg, hl, h):
    r = hl / h
    return 1.36603 * r - 0.47719 * r**2 + 0.11116 * r**3


class ThompsonCoxHastingsWidths(IRF):
    """Pseudo-Voigt peaks whose Gaussian and Lorentzian widths are combined
    as Thompson, Cox & Hastings (J. Appl. Cryst. 20, 79 (1987)). Subclasses
    add the asymmetry."""

    # Gaussian FWHM^2 = u tan^2(theta) + v tan(theta) + w (Caglioti). u and v
    # can be negative (v usually is); only the total must be >= 0, which
    # caglioti_fwhm enforces. w is the width^2 as theta -> 0, so is >= 0
    u: Parameter = Parameter(value=0.002)
    v: Parameter = Parameter(value=0.0, refine=False)
    w: Parameter = Parameter(value=0.0006, bounds=[0, np.inf])

    # Lorentzian FWHM = x / cos(theta) + y tan(theta): size and strain
    # broadening, each of which can only add width
    x: Parameter = Parameter(value=0.003, bounds=[0, np.inf])
    y: Parameter = Parameter(value=0.01, bounds=[0, np.inf])

    def calculate_peak_widths(
        self,
        peak_centres: np.ndarray,
        *,
        gaussian: np.ndarray | float = 0.0,
        lorentzian: np.ndarray | float = 0.0,
    ):
        """FWHM and Lorentzian fraction eta of each peak. gaussian and
        lorentzian are sample broadening (FWHM) added to the instrument's"""
        hg = caglioti_fwhm(peak_centres, float(self.u), float(self.v), float(self.w))
        hl = lorentzian_fwhm(peak_centres, float(self.x), float(self.y))
        hg = np.hypot(hg, gaussian)
        hl = hl + lorentzian

        fwhm = np.maximum(tchz_combine_fwhm(hg, hl), MIN_FWHM)
        eta = tchz_eta(hg, hl, fwhm)

        return fwhm, eta


class TCHZ(ThompsonCoxHastingsWidths):
    """Thompson-Cox-Hastings pseudo-Voigt with Berar-Baldinozzi asymmetry
    (as FullProf's profile 7)"""

    irf_type: Literal["TCHZ"] = "TCHZ"

    # asymmetry, see berar_baldinozzi_asymmetry. 0 is a symmetric peak; the
    # sign sets which side the tail is on, so they are unbounded
    p1: Parameter = Parameter(value=0.0)
    p2: Parameter = Parameter(value=0.0)
    p3: Parameter = Parameter(value=0.0, refine=False)
    p4: Parameter = Parameter(value=0.0, refine=False)

    def calculate_peaks(
        self, x: np.ndarray, peak_centres: np.ndarray, **broadening: np.ndarray
    ) -> sparse.csc_array:
        """broadening: gaussian and/or lorentzian sample broadening, passed on
        to calculate_peak_widths"""
        fwhm, eta = self.calculate_peak_widths(peak_centres, **broadening)
        return windowed_peaks(
            x,
            peak_centres,
            fwhm,
            self.wdt,
            self.calculate_shape,
            fwhm,
            eta,
            peak_centres,
        )

    def calculate_shape(
        self, dx: np.ndarray, fwhm: np.ndarray, eta: np.ndarray, two_theta: np.ndarray
    ) -> np.ndarray:
        """The unit-area shape of a peak at two_theta, at dx from it"""
        p1, p2, p3, p4 = (float(p) for p in (self.p1, self.p2, self.p3, self.p4))
        peak = pseudo_voigt_shape(dx, fwhm, eta)
        if p1 == p2 == p3 == p4 == 0:  # symmetric
            return peak
        return peak * berar_baldinozzi_asymmetry(dx, fwhm, two_theta, p1, p2, p3, p4)


# the number of points of the FCJ quadrature (see fcj_axial_divergence)
FCJ_MIN_POINTS = 8
FCJ_MAX_POINTS = 64


def _gauss_legendre_table(max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Row n: the nodes and weights of the n-point Gauss-Legendre rule, padded
    with zeros to max_points"""
    nodes = np.zeros((max_points + 1, max_points))
    weights = np.zeros((max_points + 1, max_points))
    for n in range(1, max_points + 1):
        nodes[n, :n], weights[n, :n] = np.polynomial.legendre.leggauss(n)
    return nodes, weights


_GL_NODES, _GL_WEIGHTS = _gauss_legendre_table(FCJ_MAX_POINTS)


def fcj_axial_divergence(
    two_theta: np.ndarray | float, fwhm: np.ndarray | float, s_l: float, h_l: float
) -> tuple[np.ndarray, np.ndarray]:
    """Axial divergence of Finger, Cox & Jephcoat (J. Appl. Cryst. 27, 892
    (1994)) as a quadrature: a symmetric peak at two_theta[i] becomes
    sum_k weights[i, k] * peak(x - offsets[i, k]) (offsets in degrees,
    weights summing to 1, so the area is unchanged; shape (peaks,
    FCJ_MAX_POINTS), the points a peak doesn't need with weight 0).

    s_l and h_l are the sample and detector half-heights over the
    diffractometer radius. Below 90 degrees 2theta intensity is spread to
    lower angles (from 2phi_min up to 2theta, the Bragg angle), above it to
    higher angles, and the spread shrinks to nothing at 90 degrees.

    The FCJ weight has an integrable 1 / sqrt singularity at the Bragg angle;
    integrating over u, with offset = u^2, removes it, so Gauss-Legendre
    quadrature in u converges quickly."""
    two_theta = np.atleast_1d(np.asarray(two_theta, dtype=float))
    fwhm = np.atleast_1d(np.asarray(fwhm, dtype=float))
    # above 90 degrees the asymmetry mirrors to the high-angle side
    angle = np.minimum(two_theta, 180.0 - two_theta)[:, None]
    side = np.where(two_theta > 90.0, 1.0, -1.0)[:, None]

    cos_2theta = np.cos(np.radians(angle))
    cos_two_phi_min = np.minimum(cos_2theta * np.sqrt(1.0 + (h_l + s_l) ** 2), 1.0)
    max_offset = angle - np.degrees(np.arccos(cos_two_phi_min))
    symmetric = (s_l + h_l <= 0.0) | (max_offset < 1e-3 * fwhm[:, None])

    # enough points to sample the spread finely compared with the peak width
    n = np.ceil(4.0 * max_offset[:, 0] / fwhm) + 4
    n = np.where(symmetric[:, 0], 1, np.clip(n, FCJ_MIN_POINTS, FCJ_MAX_POINTS))
    n = n.astype(int)
    u = np.sqrt(max_offset) * (_GL_NODES[n] + 1.0) / 2.0
    offsets = u**2
    cos_2phi = np.cos(np.radians(angle - offsets))

    # h: the height (over L) on the detector that scatters at 2phi
    h = np.sqrt(np.maximum((cos_2phi / cos_2theta) ** 2 - 1.0, 0.0))
    # FCJ eq. 7, divided by min(H, S): 2 near the Bragg angle, falling to 0 at
    # 2phi_min. With S or H = 0 the first region is empty
    smaller = min(s_l, h_l)
    tail = (h_l + s_l - h) / smaller if smaller > 0.0 else np.zeros_like(h)
    weights = np.maximum(np.where(h > abs(h_l - s_l), tail, 2.0), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):  # only where symmetric
        weights = weights / (h * cos_2phi) * u * _GL_WEIGHTS[n]  # d(offset) = 2u du

    weights = np.where(symmetric, _GL_WEIGHTS[n] / 2.0, weights)  # [1, 0, ...]
    offsets = np.where(symmetric | (weights == 0), 0.0, side * offsets)
    return offsets, weights / weights.sum(axis=1, keepdims=True)


class FCJPseudoVoigt(ThompsonCoxHastingsWidths):
    """Thompson-Cox-Hastings pseudo-Voigt with Finger-Cox-Jephcoat axial
    divergence asymmetry (as GSAS-II's constant wavelength profile)"""

    irf_type: Literal["FCJ"] = "FCJ"

    # sample and detector half-heights over the diffractometer radius. They
    # set the axial divergence: 0 is a symmetric peak. Strongly correlated
    # with each other, so h_l is fixed by default
    s_l: Parameter = Parameter(value=0.005, bounds=[0, np.inf])
    h_l: Parameter = Parameter(value=0.005, refine=False, bounds=[0, np.inf])
    # h_l / s_l, in [0, 1], when both heights are refined: unused (None) unless
    # PatternRefinement.refine_axial_heights constrains h_l = s_l * h_l_ratio.
    # The profile is the same with s_l and h_l swapped, so the data cannot say
    # which height is which; keeping h_l <= s_l stops the refinement wandering
    # between the two equivalent solutions
    h_l_ratio: Parameter | None = None

    def calculate_peaks(
        self, x: np.ndarray, peak_centres: np.ndarray, **broadening: np.ndarray
    ) -> sparse.csc_array:
        """broadening: gaussian and/or lorentzian sample broadening, passed on
        to calculate_peak_widths"""
        fwhm, eta = self.calculate_peak_widths(peak_centres, **broadening)
        offsets, weights = fcj_axial_divergence(
            peak_centres, fwhm, float(self.s_l), float(self.h_l)
        )
        # each peak spread over its quadrature points: a pseudo-Voigt at each,
        # added together by their weights
        peak, k = np.nonzero(weights)
        points = windowed_peaks(
            x,
            peak_centres[peak] + offsets[peak, k],
            fwhm[peak],
            self.wdt,
            pseudo_voigt_shape,
            fwhm[peak],
            eta[peak],
        )
        return combine_peaks(points, peak, weights[peak, k], len(peak_centres))


# the Pearson VII tails only have a finite area for m > 0.5
MIN_PEARSON_EXPONENT = 0.6


def pearson_vii_shape(
    dx: np.ndarray, fwhm: np.ndarray | float, m: np.ndarray | float
) -> np.ndarray:
    """Pearson VII of unit area: m = 1 is a Lorentzian, m -> inf a Gaussian"""
    gamma = fwhm / (2 * np.sqrt(2 ** (1.0 / m) - 1))
    # integral of (1 + (dx/gamma)^2)^-m is gamma sqrt(pi) Gamma(m - 1/2) / Gamma(m)
    log_ratio = special.gammaln(m - 0.5) - special.gammaln(m)
    area = gamma * np.sqrt(np.pi) * np.exp(log_ratio)
    return (1.0 + (dx / gamma) ** 2) ** (-m) / area


class ModifiedPearsonVII(IRF):
    """Modified Pearson VII: a Pearson VII peak with the Caglioti width and an
    exponent that varies with angle,

        m = m0 + m1 / 2theta + m2 / 2theta^2

    so peaks can go from Lorentzian-like (m ~ 1) to Gaussian-like (large m)
    across the pattern."""

    irf_type: Literal["MPV"] = "MPV"

    # Caglioti width, as for Cagloti
    u: Parameter = Parameter(value=0.002)
    v: Parameter = Parameter(value=0.0, refine=False)
    w: Parameter = Parameter(value=0.0006, bounds=[0, np.inf])

    # shape exponent. Like u and v, m1 and m2 can be negative: only the total
    # must be > 0.5, which calculate_exponents enforces
    m0: Parameter = Parameter(value=1.5)
    m1: Parameter = Parameter(value=0.0, refine=False)
    m2: Parameter = Parameter(value=0.0, refine=False)

    def calculate_peak_widths(self, peak_centres: np.ndarray) -> np.ndarray:
        fwhm = caglioti_fwhm(peak_centres, float(self.u), float(self.v), float(self.w))
        return np.maximum(fwhm, MIN_FWHM)

    def calculate_exponents(self, peak_centres: np.ndarray) -> np.ndarray:
        two_theta = np.asarray(peak_centres, dtype=float)
        m = float(self.m0) + float(self.m1) / two_theta + float(self.m2) / two_theta**2
        return np.maximum(m, MIN_PEARSON_EXPONENT)

    def calculate_peaks(
        self, x: np.ndarray, peak_centres: np.ndarray
    ) -> sparse.csc_array:
        fwhm = self.calculate_peak_widths(peak_centres)
        m = self.calculate_exponents(peak_centres)
        return windowed_peaks(
            x, peak_centres, fwhm, self.wdt, pearson_vii_shape, fwhm, m
        )


# any IRF, your own included (see Component)
IntrumentResolutionFunction = Annotated[IRF, ComponentOf(IRF)]
