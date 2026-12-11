from abc import abstractmethod
from collections.abc import Callable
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


def gaussian_shape(dx: np.ndarray, fwhm: float) -> np.ndarray:
    """Gaussian of unit height"""
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    return np.exp(-(dx**2) / (2 * sigma**2))


def sum_windowed_peaks(
    x: np.ndarray,
    peak_centres: np.ndarray,
    peak_intensities: np.ndarray,
    fwhm: np.ndarray,
    wdt: float,
    shape: Callable[[np.ndarray, int], np.ndarray],
) -> np.ndarray:
    """Sum peaks, each calculated only within wdt * fwhm of its centre.

    shape(dx, i) gives the unit-height shape of peak i at dx = x - centre."""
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


class TCHZ(IRF):
    """Thompson–Cox–Hastings pseudo-Voigt"""

    irf_type: Literal["TCHZ"] = "TCHZ"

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
        hg = caglioti_fwhm(
            peak_centres,
            float(self.u),
            float(self.v),
            float(self.w),
        )

        hl = lorentzian_fwhm(
            peak_centres,
            float(self.x),
            float(self.y),
        )

        fwhm = np.maximum(tchz_combine_fwhm(hg, hl), MIN_FWHM)
        eta = tchz_eta(hg, hl, fwhm)

        return fwhm, eta

    def calculate_shape(self, x: np.ndarray, centre: float, fwhm: float, eta: float):
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        gamma = fwhm / 2.0

        dx = x - centre

        gauss = np.exp(-(dx**2) / (2 * sigma**2))
        lorentz = gamma**2 / (dx**2 + gamma**2)

        return eta * lorentz + (1 - eta) * gauss

    def calculate_profile(
        self,
        x: np.ndarray,
        peak_centres: np.ndarray,
        peak_intensities: np.ndarray,
    ) -> np.ndarray:
        y = np.zeros_like(x, dtype=float)

        fwhm, eta = self.calculate_peak_widths(peak_centres)

        for i, centre in enumerate(peak_centres):
            w = fwhm[i]

            start = np.searchsorted(x, centre - self.wdt * w)
            end = np.searchsorted(x, centre + self.wdt * w, side="right")

            if end <= start:
                continue

            xi = x[start:end]

            peak = self.calculate_shape(
                xi,
                centre,
                w,
                eta[i],
            )

            y[start:end] += peak_intensities[i] * peak

        return y


# the Pearson VII tails only have a finite area for m > 0.5
MIN_PEARSON_EXPONENT = 0.6


def pearson_vii_shape(dx: np.ndarray, fwhm: float, m: float) -> np.ndarray:
    """Pearson VII of unit height: m = 1 is a Lorentzian, m -> inf a Gaussian"""
    gamma = fwhm / (2 * np.sqrt(2 ** (1.0 / m) - 1))
    return (1.0 + (dx / gamma) ** 2) ** (-m)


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


class FCJPseudoVoigt(IRF):
    """
    Finger–Cox–Jephcoat asymmetric pseudo-Voigt (practical approximation)

    Uses:
    - pseudo-Voigt core
    - exponential tailing asymmetry (axial divergence model)
    """

    irf_type: Literal["FCJ_PV"] = "FCJ_PV"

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

    # FCJ asymmetry: an exp(-a dx) tail, which only decays for a >= 0
    a: float | Parameter = Field(default=Parameter(value=0.0, bounds=[0, np.inf]))

    def calculate_peak_widths(self, peak_centres: np.ndarray):
        hg = caglioti_fwhm(peak_centres, float(self.u), float(self.v), float(self.w))
        hl = lorentzian_fwhm(peak_centres, float(self.x), float(self.y))

        fwhm = np.maximum(tchz_combine_fwhm(hg, hl), MIN_FWHM)
        eta = tchz_eta(hg, hl, fwhm)

        return fwhm, eta

    def calculate_shape(self, x, centre, fwhm, eta, alpha):
        dx = x - centre

        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        gamma = fwhm / 2.0

        # symmetric components
        gauss = np.exp(-(dx**2) / (2 * sigma**2))
        lorentz = gamma**2 / (dx**2 + gamma**2)

        pv = eta * lorentz + (1 - eta) * gauss

        # FCJ asymmetry: exponential right-hand tailing
        # (common diffraction approximation)
        asym = np.exp(-alpha * np.clip(dx, 0, None))

        return pv * asym

    def calculate_profile(
        self,
        x: np.ndarray,
        peak_centres: np.ndarray,
        peak_intensities: np.ndarray,
    ) -> np.ndarray:
        y = np.zeros_like(x, dtype=float)

        fwhm, eta = self.calculate_peak_widths(peak_centres)

        alpha = float(self.a)

        for i, centre in enumerate(peak_centres):
            w = fwhm[i]

            start = np.searchsorted(x, centre - self.wdt * w)
            end = np.searchsorted(x, centre + self.wdt * w, side="right")

            if end <= start:
                continue

            xi = x[start:end]

            peak = self.calculate_shape(
                xi,
                centre,
                w,
                eta[i],
                alpha,
            )

            y[start:end] += peak_intensities[i] * peak

        return y


IntrumentResolutionFunction = Annotated[
    Cagloti | ExtendedCaglioti | TCHZ | ModifiedPearsonVII | FCJPseudoVoigt,
    Field(discriminator="irf_type"),
]
