import math
from abc import abstractmethod
from collections.abc import Callable
from functools import cache
from typing import Annotated, Literal

import numpy as np
from numba import njit
from pydantic import Field

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.fitting_core import RefinementBaseModel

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


class IRF(RefinementBaseModel):
    wdt: float | int = 8.0  # window for peak calculation. 5 = 5 * fwhm

    @abstractmethod
    def calculate_peak_widths(self, peak_centres: np.ndarray):
        raise NotImplementedError(
            "calculate_peak_widths method must be implemented for subclasses"
        )

    @abstractmethod
    def calculate_profile(
        self, x: np.ndarray, peak_centres: np.ndarray, peak_intensities: np.ndarray
    ) -> np.ndarray:
        """Calculates the profile of peaks with the stored values,
        and for the given peak_centres/intensities"""
        raise NotImplementedError(
            "calculate_profile method must be implemented for subclasses"
        )


# Peak shapes all have unit area, so a reflection's intensity is its integrated
# intensity, whatever its width or shape


def gaussian_shape(dx: np.ndarray, fwhm: float) -> np.ndarray:
    """Gaussian of unit area"""
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    return np.exp(-(dx**2) / (2 * sigma**2)) / (sigma * np.sqrt(2 * np.pi))


def lorentzian_shape(dx: np.ndarray, fwhm: float) -> np.ndarray:
    """Lorentzian of unit area"""
    gamma = fwhm / 2.0
    return gamma / (np.pi * (dx**2 + gamma**2))


def pseudo_voigt_shape(dx: np.ndarray, fwhm: float, eta: float) -> np.ndarray:
    """Pseudo-Voigt of unit area: eta * Lorentzian + (1 - eta) * Gaussian"""
    return eta * lorentzian_shape(dx, fwhm) + (1 - eta) * gaussian_shape(dx, fwhm)


def berar_baldinozzi_asymmetry(
    dx: np.ndarray,
    fwhm: float,
    two_theta: float,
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


def sum_windowed_peaks(
    x: np.ndarray,
    peak_centres: np.ndarray,
    peak_intensities: np.ndarray,
    fwhm: np.ndarray,
    wdt: float,
    shape: Callable[[np.ndarray, int], np.ndarray],
) -> np.ndarray:
    """Sum peaks, each calculated only within wdt * fwhm of its centre.

    shape(dx, i) gives the unit-area shape of peak i at dx = x - centre."""
    y = np.zeros_like(x, dtype=float)

    for i, centre in enumerate(peak_centres):
        start = np.searchsorted(x, centre - wdt * fwhm[i])
        end = np.searchsorted(x, centre + wdt * fwhm[i], side="right")

        if end <= start:
            continue

        y[start:end] += peak_intensities[i] * shape(x[start:end] - centre, i)

    return y


class Cagloti(IRF):
    """Gaussian peaks with the Caglioti width (Rietveld, 1969)"""

    irf_type: Literal["Cagloti"] = "Cagloti"

    # FWHM^2 = u tan^2(theta) + v tan(theta) + w. u and v can be negative;
    # only the total must be >= 0, which caglioti_fwhm enforces. w is the
    # width^2 as theta -> 0, so is >= 0
    u: float | Parameter = Field(default=Parameter(value=0.002))
    v: float | Parameter = Field(default=Parameter(value=0.0, refine=False))
    w: float | Parameter = Field(default=Parameter(value=0.0006, bounds=[0, np.inf]))

    def calculate_peak_widths(self, peak_centres: np.ndarray) -> np.ndarray:
        fwhm = caglioti_fwhm(
            two_theta=peak_centres, u=float(self.u), v=float(self.v), w=float(self.w)
        )
        return np.maximum(fwhm, MIN_FWHM)

    def calculate_profile(
        self, x: np.ndarray, peak_centres: np.ndarray, peak_intensities: np.ndarray
    ) -> np.ndarray:
        fwhm = self.calculate_peak_widths(peak_centres)
        return sum_windowed_peaks(
            x,
            peak_centres,
            peak_intensities,
            fwhm,
            float(self.wdt),
            lambda dx, i: gaussian_shape(dx, fwhm[i]),
        )


class ExtendedCaglioti(IRF):
    """Gaussian peaks with an extended Caglioti width, which adds sec(theta)
    and cos(theta) terms"""

    irf_type: Literal["ExtendedCaglioti"] = "ExtendedCaglioti"

    # FWHM^2 = u tan^2 + v tan + w + x sec + y cos (of theta). As for Cagloti,
    # only the total must be >= 0, which extended_caglioti_fwhm enforces
    u: float | Parameter = Field(default=Parameter(value=0.002))
    v: float | Parameter = Field(default=Parameter(value=0.0, refine=False))
    w: float | Parameter = Field(default=Parameter(value=0.0006, bounds=[0, np.inf]))
    x: float | Parameter = Field(default=Parameter(value=0.0, refine=False))
    y: float | Parameter = Field(default=Parameter(value=0.0, refine=False))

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

    def calculate_profile(
        self, x: np.ndarray, peak_centres: np.ndarray, peak_intensities: np.ndarray
    ) -> np.ndarray:
        fwhm = self.calculate_peak_widths(peak_centres)
        return sum_windowed_peaks(
            x,
            peak_centres,
            peak_intensities,
            fwhm,
            float(self.wdt),
            lambda dx, i: gaussian_shape(dx, fwhm[i]),
        )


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
    u: float | Parameter = Field(default=Parameter(value=0.002))
    v: float | Parameter = Field(default=Parameter(value=0.0, refine=False))
    w: float | Parameter = Field(default=Parameter(value=0.0006, bounds=[0, np.inf]))

    # Lorentzian FWHM = x / cos(theta) + y tan(theta): size and strain
    # broadening, each of which can only add width
    x: float | Parameter = Field(default=Parameter(value=0.003, bounds=[0, np.inf]))
    y: float | Parameter = Field(default=Parameter(value=0.01, bounds=[0, np.inf]))

    def calculate_peak_widths(self, peak_centres: np.ndarray):
        """FWHM and Lorentzian fraction eta of each peak"""
        hg = caglioti_fwhm(peak_centres, float(self.u), float(self.v), float(self.w))
        hl = lorentzian_fwhm(peak_centres, float(self.x), float(self.y))

        fwhm = np.maximum(tchz_combine_fwhm(hg, hl), MIN_FWHM)
        eta = tchz_eta(hg, hl, fwhm)

        return fwhm, eta


class TCHZ(ThompsonCoxHastingsWidths):
    """Thompson-Cox-Hastings pseudo-Voigt with Berar-Baldinozzi asymmetry
    (as FullProf's profile 7)"""

    irf_type: Literal["TCHZ"] = "TCHZ"

    # asymmetry, see berar_baldinozzi_asymmetry. 0 is a symmetric peak; the
    # sign sets which side the tail is on, so they are unbounded
    p1: float | Parameter = Field(default=Parameter(value=0.0))
    p2: float | Parameter = Field(default=Parameter(value=0.0))
    p3: float | Parameter = Field(default=Parameter(value=0.0, refine=False))
    p4: float | Parameter = Field(default=Parameter(value=0.0, refine=False))

    def calculate_profile(
        self,
        x: np.ndarray,
        peak_centres: np.ndarray,
        peak_intensities: np.ndarray,
    ) -> np.ndarray:
        fwhm, eta = self.calculate_peak_widths(peak_centres)
        p1, p2, p3, p4 = (float(p) for p in (self.p1, self.p2, self.p3, self.p4))
        symmetric = p1 == p2 == p3 == p4 == 0

        def shape(dx: np.ndarray, i: int) -> np.ndarray:
            peak = pseudo_voigt_shape(dx, fwhm[i], eta[i])
            if symmetric:
                return peak
            return peak * berar_baldinozzi_asymmetry(
                dx, fwhm[i], peak_centres[i], p1, p2, p3, p4
            )

        return sum_windowed_peaks(
            x, peak_centres, peak_intensities, fwhm, float(self.wdt), shape
        )


@cache
def _gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    return np.polynomial.legendre.leggauss(n)


def fcj_axial_divergence(
    two_theta: float, fwhm: float, s_l: float, h_l: float
) -> tuple[np.ndarray, np.ndarray]:
    """Axial divergence of Finger, Cox & Jephcoat (J. Appl. Cryst. 27, 892
    (1994)) as a quadrature: a symmetric peak at two_theta becomes
    sum_k weights[k] * peak(x - offsets[k]) (offsets in degrees, weights
    summing to 1, so the area is unchanged).

    s_l and h_l are the sample and detector half-heights over the
    diffractometer radius. Below 90 degrees 2theta intensity is spread to
    lower angles (from 2phi_min up to 2theta, the Bragg angle), above it to
    higher angles, and the spread shrinks to nothing at 90 degrees.

    The FCJ weight has an integrable 1 / sqrt singularity at the Bragg angle;
    integrating over u, with offset = u^2, removes it, so Gauss-Legendre
    quadrature in u converges quickly."""
    # above 90 degrees the asymmetry mirrors to the high-angle side
    if two_theta > 90:
        effective_two_theta, side = 180.0 - two_theta, 1.0
    else:
        effective_two_theta, side = two_theta, -1.0

    cos_2theta = np.cos(np.radians(effective_two_theta))

    def two_phi_where(cos_scale: float) -> float:
        return float(np.degrees(np.arccos(min(cos_2theta * cos_scale, 1.0))))

    two_phi_min = two_phi_where(np.sqrt(1 + (h_l + s_l) ** 2))
    max_offset = effective_two_theta - two_phi_min

    if s_l + h_l <= 0 or max_offset < 1e-3 * fwhm:
        return np.zeros(1), np.ones(1)

    # enough points to sample the spread finely compared with the peak width
    n = int(np.clip(np.ceil(4 * max_offset / fwhm) + 4, 8, 64))
    nodes, node_weights = _gauss_legendre(n)

    u = np.sqrt(max_offset) * (nodes + 1) / 2
    du = np.sqrt(max_offset) / 2 * node_weights
    offset = u**2
    cos_2phi = np.cos(np.radians(effective_two_theta - offset))

    # h: the height (over L) on the detector that scatters at 2phi
    h = np.sqrt(np.maximum(cos_2phi**2 / cos_2theta**2 - 1, 0))

    # FCJ eq. 7, divided by min(H, S): 2 near the Bragg angle, falling to 0
    # at 2phi_min. With S or H = 0 the first region is empty
    smaller = min(s_l, h_l)
    beyond_inflection = h > abs(h_l - s_l)
    if smaller > 0:
        weight = np.where(beyond_inflection, (h_l + s_l - h) / smaller, 2.0)
    else:
        weight = np.where(beyond_inflection, 0.0, 2.0)
    weight = np.maximum(weight, 0.0) / (h * cos_2phi)

    weights = weight * 2 * u * du  # d(offset) = 2u du
    return side * offset, weights / np.sum(weights)


class FCJPseudoVoigt(ThompsonCoxHastingsWidths):
    """Thompson-Cox-Hastings pseudo-Voigt with Finger-Cox-Jephcoat axial
    divergence asymmetry (as GSAS-II's constant wavelength profile)"""

    irf_type: Literal["FCJ"] = "FCJ"

    # sample and detector half-heights over the diffractometer radius. They
    # set the axial divergence: 0 is a symmetric peak. Strongly correlated
    # with each other, so h_l is fixed by default
    s_l: float | Parameter = Field(default=Parameter(value=0.005, bounds=[0, np.inf]))
    h_l: float | Parameter = Field(
        default=Parameter(value=0.005, refine=False, bounds=[0, np.inf])
    )

    def calculate_profile(
        self,
        x: np.ndarray,
        peak_centres: np.ndarray,
        peak_intensities: np.ndarray,
    ) -> np.ndarray:
        fwhm, eta = self.calculate_peak_widths(peak_centres)
        s_l, h_l = float(self.s_l), float(self.h_l)
        wdt = float(self.wdt)

        y = np.zeros_like(x, dtype=float)

        for i, centre in enumerate(peak_centres):
            offsets, weights = fcj_axial_divergence(centre, fwhm[i], s_l, h_l)

            start = np.searchsorted(x, centre + offsets.min() - wdt * fwhm[i])
            end = np.searchsorted(
                x, centre + offsets.max() + wdt * fwhm[i], side="right"
            )
            if end <= start:
                continue

            dx = x[start:end] - centre
            # the symmetric peak at each offset, weighted: (n_offsets, n_x)
            peaks = pseudo_voigt_shape(dx[None, :] - offsets[:, None], fwhm[i], eta[i])
            y[start:end] += peak_intensities[i] * (weights @ peaks)

        return y


# the Pearson VII tails only have a finite area for m > 0.5
MIN_PEARSON_EXPONENT = 0.6


def pearson_vii_shape(dx: np.ndarray, fwhm: float, m: float) -> np.ndarray:
    """Pearson VII of unit area: m = 1 is a Lorentzian, m -> inf a Gaussian"""
    gamma = fwhm / (2 * np.sqrt(2 ** (1.0 / m) - 1))
    # integral of (1 + (dx/gamma)^2)^-m is gamma sqrt(pi) Gamma(m - 1/2) / Gamma(m)
    area = gamma * np.sqrt(np.pi) * np.exp(math.lgamma(m - 0.5) - math.lgamma(m))
    return (1.0 + (dx / gamma) ** 2) ** (-m) / area


class ModifiedPearsonVII(IRF):
    """Modified Pearson VII: a Pearson VII peak with the Caglioti width and an
    exponent that varies with angle,

        m = m0 + m1 / 2theta + m2 / 2theta^2

    so peaks can go from Lorentzian-like (m ~ 1) to Gaussian-like (large m)
    across the pattern."""

    irf_type: Literal["MPV"] = "MPV"

    # Caglioti width, as for Cagloti
    u: float | Parameter = Field(default=Parameter(value=0.002))
    v: float | Parameter = Field(default=Parameter(value=0.0, refine=False))
    w: float | Parameter = Field(default=Parameter(value=0.0006, bounds=[0, np.inf]))

    # shape exponent. Like u and v, m1 and m2 can be negative: only the total
    # must be > 0.5, which calculate_exponents enforces
    m0: float | Parameter = Field(default=Parameter(value=1.5))
    m1: float | Parameter = Field(default=Parameter(value=0.0, refine=False))
    m2: float | Parameter = Field(default=Parameter(value=0.0, refine=False))

    def calculate_peak_widths(self, peak_centres: np.ndarray) -> np.ndarray:
        fwhm = caglioti_fwhm(peak_centres, float(self.u), float(self.v), float(self.w))
        return np.maximum(fwhm, MIN_FWHM)

    def calculate_exponents(self, peak_centres: np.ndarray) -> np.ndarray:
        two_theta = np.asarray(peak_centres, dtype=float)
        m = float(self.m0) + float(self.m1) / two_theta + float(self.m2) / two_theta**2
        return np.maximum(m, MIN_PEARSON_EXPONENT)

    def calculate_profile(
        self,
        x: np.ndarray,
        peak_centres: np.ndarray,
        peak_intensities: np.ndarray,
    ) -> np.ndarray:
        fwhm = self.calculate_peak_widths(peak_centres)
        m = self.calculate_exponents(peak_centres)

        return sum_windowed_peaks(
            x,
            peak_centres,
            peak_intensities,
            fwhm,
            float(self.wdt),
            lambda dx, i: pearson_vii_shape(dx, fwhm[i], m[i]),
        )


IntrumentResolutionFunction = Annotated[
    Cagloti | ExtendedCaglioti | TCHZ | FCJPseudoVoigt | ModifiedPearsonVII,
    Field(discriminator="irf_type"),
]
