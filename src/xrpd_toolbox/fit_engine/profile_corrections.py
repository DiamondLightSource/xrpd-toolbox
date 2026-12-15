"""Corrections to a calculated pattern from the instrument and sample rather
than the crystal structure, eg. polarisation, absorption and sample
displacement.

Each is a ProfileCorrection, held in ReitveldRefinement.corrections (for
every phase) or a Phase's corrections (for that phase only, eg. its
crystallite size). calculate_profile builds a Profile of every phase's
reflections, then calls each correction's apply(profile) in turn (a phase's
own see a Profile of only that phase), and then calculates the peaks from the
corrected reflections.

To add a new kind of correction, subclass ProfileCorrection and override
correct_intensities / correct_positions (for per-reflection corrections) or
apply (to change anything else in the Profile). Its Parameter fields are
refined like any other parameter, and it is saved and loaded like the
built-in corrections (see Component), eg.

    class IntensityTilt(ProfileCorrection):
        slope: Parameter = Parameter(value=0)

        def correct_intensities(self, bragg_two_theta, peak_intensities):
            return peak_intensities * (1 + float(self.slope) * bragg_two_theta)
"""

from typing import Annotated, ClassVar, Literal

import numpy as np

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.fitting_core import Component, ComponentOf
from xrpd_toolbox.fit_engine.intensity_corrections import (
    capillary_absorption,
    polarisation_factor,
    surface_roughness,
)
from xrpd_toolbox.fit_engine.profile import Profile


class ProfileCorrection(Component):
    """Modifies a Profile before its peaks are calculated. Subclass it for your
    own (see the module docstring).

    apply(profile) calls correct_intensities and correct_positions for every
    phase; each leaves the reflections unchanged unless overridden.
    bragg_two_theta is the Bragg angle of each reflection, in degrees (so
    corrections don't depend on each other's shifts)."""

    type_field: ClassVar[str] = "correction_type"

    def apply(self, profile: Profile) -> None:
        """Correct the profile's reflections in place"""
        for phase in profile.phases:
            phase.peak_intensities = self.correct_intensities(
                phase.bragg_two_theta, phase.peak_intensities
            )
            phase.peak_positions = phase.peak_positions + self.correct_positions(
                phase.bragg_two_theta
            )

    def correct_intensities(
        self, bragg_two_theta: np.ndarray, peak_intensities: np.ndarray
    ) -> np.ndarray:
        """The corrected integrated intensities of the reflections"""
        return peak_intensities

    def correct_positions(self, bragg_two_theta: np.ndarray) -> np.ndarray:
        """The shift (degrees) of each reflection from its Bragg angle"""
        return np.zeros_like(bragg_two_theta, dtype=float)


class Polarisation(ProfileCorrection):
    """X-ray polarisation: intensities times

        P = K + (1 - K) cos^2(2 theta)

    K (fraction) is the fraction of the beam polarised perpendicular to the
    scattering plane: 0.5 for a laboratory source, ~1 for a synchrotron with a
    vertical scattering plane (eg. I11), ~0 with a horizontal one. Not for
    neutrons."""

    correction_type: Literal["polarisation"] = "polarisation"

    fraction: Parameter = Parameter(value=0.95, refine=False, bounds=[0, 1])

    def correct_intensities(
        self, bragg_two_theta: np.ndarray, peak_intensities: np.ndarray
    ) -> np.ndarray:
        theta = np.radians(bragg_two_theta / 2)
        return peak_intensities * polarisation_factor(theta, float(self.fraction))


class CapillaryAbsorption(ProfileCorrection):
    """Absorption by a cylindrical (capillary) sample, mu * R (linear
    absorption coefficient times radius; see capillary_absorption). The
    formula is accurate up to muR ~ 1. Strongly correlated with B_iso, so
    fixed by default: set mu_r from the sample's composition and packing."""

    correction_type: Literal["capillary_absorption"] = "capillary_absorption"

    mu_r: Parameter = Parameter(value=0, refine=False, bounds=[0, 1.5])

    def correct_intensities(
        self, bragg_two_theta: np.ndarray, peak_intensities: np.ndarray
    ) -> np.ndarray:
        theta = np.radians(bragg_two_theta / 2)
        return peak_intensities * capillary_absorption(theta, float(self.mu_r))


class SurfaceRoughness(ProfileCorrection):
    """Surface roughness of a flat plate (Bragg-Brentano) sample (Suortti, see
    surface_roughness), which reduces low-angle intensities most. Strongly
    correlated with B_iso: a rough, strongly absorbing sample otherwise
    refines B too low (even to 0). Starts smooth (q = 0)."""

    correction_type: Literal["surface_roughness"] = "surface_roughness"

    p: Parameter = Parameter(value=0.5, bounds=[0, 1])
    q: Parameter = Parameter(value=0, bounds=[0, np.inf])

    def correct_intensities(
        self, bragg_two_theta: np.ndarray, peak_intensities: np.ndarray
    ) -> np.ndarray:
        theta = np.radians(bragg_two_theta / 2)
        return peak_intensities * surface_roughness(theta, float(self.p), float(self.q))


class SampleDisplacement(ProfileCorrection):
    """Peak shifts (degrees 2theta) from a capillary displaced from the
    diffractometer centre:

        shift = perpendicular * cos(2theta) + parallel * sin(2theta)

    perpendicular and parallel are the shifts from a displacement
    perpendicular to and along the beam. They also absorb smooth errors in the
    detector angle calibration (eg. MYTHEN). Strongly correlated with the zero
    offset and the wavelength."""

    correction_type: Literal["sample_displacement"] = "sample_displacement"

    perpendicular: Parameter = Parameter(value=0)
    parallel: Parameter = Parameter(value=0)

    def correct_positions(self, bragg_two_theta: np.ndarray) -> np.ndarray:
        two_theta_radians = np.radians(bragg_two_theta)
        return float(self.perpendicular) * np.cos(two_theta_radians) + float(
            self.parallel
        ) * np.sin(two_theta_radians)


class SystematicShifts(ProfileCorrection):
    """Constant wavelength 2theta aberrations (degrees), as FullProf's SyCos
    and SySin:

        shift = sycos * cos(theta) + sysin * sin(2 theta)

    sycos is mostly the sample displacement of a flat plate (Bragg-Brentano),
    sysin its transparency. Strongly correlated with the zero offset."""

    correction_type: Literal["systematic_shifts"] = "systematic_shifts"

    sycos: Parameter = Parameter(value=0)
    sysin: Parameter = Parameter(value=0)

    def correct_positions(self, bragg_two_theta: np.ndarray) -> np.ndarray:
        theta = np.radians(bragg_two_theta / 2)
        return float(self.sycos) * np.cos(theta) + float(self.sysin) * np.sin(2 * theta)


class Microstructure(ProfileCorrection):
    """Sample broadening from the crystallite size and microstrain, added to
    the IRF's widths (FWHM, degrees 2theta):

        size:   Lorentzian, K lambda / (size cos(theta))   (Scherrer)
        strain: Gaussian, 4 strain tan(theta)

    size is the crystallite size in nm, strain the (dimensionless) microstrain.
    Needs an IRF with Thompson-Cox-Hastings widths (eg. TCHZ, FCJ), whose x and
    y (and u) are then the instrument's alone: fix them, eg. from a standard."""

    correction_type: Literal["microstructure"] = "microstructure"

    size: Parameter = Parameter(value=1000, bounds=[1, np.inf])
    # not 0, where the Gaussian width doesn't change with it
    strain: Parameter = Parameter(value=1e-4, bounds=[0, np.inf])
    scherrer_constant: float = 0.9

    def apply(self, profile: Profile) -> None:
        if profile.wavelength is None:
            raise ValueError("Microstructure needs the profile's wavelength")
        size_angstrom = 10 * float(self.size)
        for phase in profile.phases:
            theta = np.radians(phase.bragg_two_theta / 2)
            phase.broaden(
                gaussian=np.degrees(4 * float(self.strain) * np.tan(theta)),
                lorentzian=np.degrees(
                    self.scherrer_constant
                    * profile.wavelength
                    / (size_angstrom * np.cos(theta))
                ),
            )


# any ProfileCorrection, your own included (see Component)
ProfileCorrectionType = Annotated[ProfileCorrection, ComponentOf(ProfileCorrection)]
