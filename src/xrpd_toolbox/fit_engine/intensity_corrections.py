"""Corrections applied to reflection intensities that depend on the instrument
and sample rather than the crystal structure: Lorentz, polarisation and
absorption."""

import numpy as np


def lorentz_factor(theta: np.ndarray) -> np.ndarray:
    """Lorentz factor for powder (Debye-Scherrer) diffraction, theta in radians:

    L = 1 / (sin^2(theta) cos(theta))
    """
    return 1.0 / (np.sin(theta) ** 2 * np.cos(theta))


def polarisation_factor(theta: np.ndarray, polarisation: float) -> np.ndarray:
    """X-ray polarisation factor, theta in radians:

        P = K + (1 - K) cos^2(2 theta)

    K is the fraction of the beam polarised perpendicular to the scattering
    plane:
        K = 0.5: unpolarised (laboratory tube), P = (1 + cos^2(2 theta)) / 2
        K ~ 1:   synchrotron beam (polarised in the horizontal plane) with a
                 diffractometer scattering in the vertical plane, eg. I11
        K ~ 0:   synchrotron beam with a horizontal scattering plane
    """
    return polarisation + (1.0 - polarisation) * np.cos(2 * theta) ** 2


def lorentz_polarisation(theta: np.ndarray, polarisation: float = 0.5) -> np.ndarray:
    """Lorentz factor times polarisation factor, theta in radians.
    See polarisation_factor for the meaning of polarisation."""
    return lorentz_factor(theta) * polarisation_factor(theta, polarisation)


def capillary_absorption(theta: np.ndarray, mu_r: float) -> np.ndarray:
    """Transmission of a cylindrical (capillary, Debye-Scherrer) sample of
    radius R and linear absorption coefficient mu, theta in radians:

        A = exp(-(1.7133 - 0.0368 sin^2 theta) muR
                + (0.0927 + 0.375 sin^2 theta) muR^2)

    (Hewat, Acta Cryst. A35, 248 (1979)), accurate for muR up to ~1.
    Absorption reduces low-angle intensities more than high-angle ones;
    muR = 0 is no absorption.
    """
    sin2 = np.sin(theta) ** 2
    return np.exp(-(1.7133 - 0.0368 * sin2) * mu_r + (0.0927 + 0.375 * sin2) * mu_r**2)
