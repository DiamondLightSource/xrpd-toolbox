"""Geometric corrections applied to reflection intensities:
Lorentz-polarisation and absorption."""

import numpy as np

# from numba import njit


# @njit()
def absorption_correction(
    theta: np.ndarray,
    mu: float,
    radius: float,
) -> np.ndarray:
    """
    Debye–Scherrer absorption correction (capillary geometry).

    Parameters
    ----------
    theta : np.ndarray
        Bragg angle in radians
    mu : float
        Linear absorption coefficient (1 / length)
    radius : float
        Capillary radius (same length units as mu^-1)

    Returns
    -------
    np.ndarray
        Absorption correction factor
    """
    x = 2.0 * mu * radius / np.sin(theta)
    return (1.0 - np.exp(-x)) / x


# @njit
def lorentz_polarisation(
    theta: np.ndarray,
    polarisation: float | int = 0.0,
    azimuth: float | int | None = None,
) -> np.ndarray:
    """
    Lorentz–polarisation factor for X-ray diffraction.

    Parameters
    ----------
    theta : np.ndarray
        Bragg angle in radians.
    polarisation : float, optional
        Degree of polarisation (0 = unpolarised, 1 = fully polarised).
    azimuth : float, optional
        Azimuthal angle (radians) between scattering and polarisation planes.
        If None, assumes powder-averaged synchrotron geometry.

    Returns
    -------
    np.ndarray
        Lorentz–polarisation factor.
    """

    return (1 + np.cos(2 * theta) ** 2) / (np.sin(theta) ** 2 * np.cos(theta))

    two_theta = 2 * theta

    cos2theta = np.cos(two_theta) ** 2
    sin2theta = np.sin(two_theta)

    if azimuth is None:
        return (1.0 + cos2theta * (1.0 - 2.0 * polarisation)) / (sin2theta)
    else:
        return (
            (1.0 - polarisation) * (1.0 + cos2theta)
            + polarisation * (1.0 - cos2theta * np.cos(azimuth) ** 2)
        ) / (sin2theta * cos2theta)
