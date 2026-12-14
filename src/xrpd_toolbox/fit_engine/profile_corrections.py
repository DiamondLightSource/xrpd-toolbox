"""Corrections to a calculated pattern from the instrument and sample rather
than the crystal structure, eg. polarisation, absorption and sample
displacement.

Each is a ProfileCorrection, held in ReitveldRefinement.corrections.
calculate_profile builds a Profile of every phase's reflections, then calls
each correction's apply(profile) in turn, and then calculates the peaks from
the corrected reflections.

To add a new kind of correction, subclass ProfileCorrection and override
correct_intensities / correct_positions (for per-reflection corrections) or
apply (to change anything else in the Profile). Give it a unique
correction_type and add it to ProfileCorrectionType, so saved refinements
load back as the right class.
"""

from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.fitting_core import RefinementBaseModel
from xrpd_toolbox.fit_engine.intensity_corrections import (
    capillary_absorption,
    polarisation_factor,
)
from xrpd_toolbox.fit_engine.profile import Profile


class ProfileCorrection(RefinementBaseModel):
    """Modifies a Profile before its peaks are calculated.

    apply(profile) calls correct_intensities and correct_positions for every
    phase; each leaves the reflections unchanged unless overridden. two_theta
    is the Bragg angle of each reflection, in degrees (so corrections don't
    depend on each other's shifts)."""

    def apply(self, profile: Profile) -> None:
        """Correct the profile's reflections in place"""
        for phase in profile.phases:
            phase.intensities = self.correct_intensities(
                phase.bragg_two_theta, phase.intensities
            )
            phase.positions = phase.positions + self.correct_positions(
                phase.bragg_two_theta
            )

    def correct_intensities(
        self, two_theta: np.ndarray, intensities: np.ndarray
    ) -> np.ndarray:
        """The corrected integrated intensities of the reflections"""
        return intensities

    def correct_positions(self, two_theta: np.ndarray) -> np.ndarray:
        """The shift (degrees) of each reflection from its Bragg angle"""
        return np.zeros_like(two_theta, dtype=float)


class Polarisation(ProfileCorrection):
    """X-ray polarisation: intensities times

        P = K + (1 - K) cos^2(2 theta)

    K (fraction) is the fraction of the beam polarised perpendicular to the
    scattering plane: 0.5 for a laboratory source, ~1 for a synchrotron with a
    vertical scattering plane (eg. I11), ~0 with a horizontal one. Not for
    neutrons."""

    correction_type: Literal["polarisation"] = "polarisation"

    fraction: float | Parameter = Parameter(value=0.95, refine=False, bounds=[0, 1])

    def correct_intensities(
        self, two_theta: np.ndarray, intensities: np.ndarray
    ) -> np.ndarray:
        theta = np.radians(two_theta / 2)
        return intensities * polarisation_factor(theta, float(self.fraction))


class CapillaryAbsorption(ProfileCorrection):
    """Absorption by a cylindrical (capillary) sample, mu * R (linear
    absorption coefficient times radius; see capillary_absorption). The
    formula is accurate up to muR ~ 1. Strongly correlated with B_iso, so
    fixed by default: set mu_r from the sample's composition and packing."""

    correction_type: Literal["capillary_absorption"] = "capillary_absorption"

    mu_r: float | Parameter = Parameter(value=0, refine=False, bounds=[0, 1.5])

    def correct_intensities(
        self, two_theta: np.ndarray, intensities: np.ndarray
    ) -> np.ndarray:
        theta = np.radians(two_theta / 2)
        return intensities * capillary_absorption(theta, float(self.mu_r))


class SampleDisplacement(ProfileCorrection):
    """Peak shifts (degrees 2theta) from a capillary displaced from the
    diffractometer centre:

        shift = perpendicular * cos(2theta) + parallel * sin(2theta)

    perpendicular and parallel are the shifts from a displacement
    perpendicular to and along the beam. They also absorb smooth errors in the
    detector angle calibration (eg. MYTHEN). Strongly correlated with the zero
    offset and the wavelength."""

    correction_type: Literal["sample_displacement"] = "sample_displacement"

    perpendicular: float | Parameter = Parameter(value=0)
    parallel: float | Parameter = Parameter(value=0)

    def correct_positions(self, two_theta: np.ndarray) -> np.ndarray:
        two_theta_radians = np.radians(two_theta)
        return float(self.perpendicular) * np.cos(two_theta_radians) + float(
            self.parallel
        ) * np.sin(two_theta_radians)


ProfileCorrectionType = Annotated[
    Polarisation | CapillaryAbsorption | SampleDisplacement,
    Field(discriminator="correction_type"),
]
