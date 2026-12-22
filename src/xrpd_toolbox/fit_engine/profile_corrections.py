"""Corrections to a calculated pattern from the instrument and sample rather
than the crystal structure, eg. polarisation, absorption and sample
displacement.

Each is a ProfileCorrection, held in PatternRefinement.corrections (for
every phase) or a phase's corrections (for that phase only, eg. its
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
from xrpd_toolbox.fit_engine.profile import PhaseProfile, Profile
from xrpd_toolbox.utils.caching import array_cache, read_only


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


UnpolarisedXrays = Polarisation(
    fraction=Parameter(value=0.5, refine=False, bounds=[0, 1])
)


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
    refines B too low (even to 0). Starts almost smooth: q just inside its
    bound, not on it (q = 0), where least squares' steps (scaled by the
    distance to the bound) barely move it, so the refinement stops or crawls
    depending on where it started."""

    correction_type: Literal["surface_roughness"] = "surface_roughness"

    p: Parameter = Parameter(value=0.5, bounds=[0, 1])
    q: Parameter = Parameter(value=0.01, bounds=[0, np.inf])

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


def cos_to_axis(
    phase: PhaseProfile, axis: tuple[int, int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """|cos| of the angle between each reflection's scattering vector (every
    hkl of every peak, in order) and the normal to the planes axis, with
    where each peak's reflections start and how many it has: a per-reflection
    quantity f becomes per peak with np.add.reduceat(f, starts) / counts"""
    cos_alpha = axis_cosines(
        np.concatenate(phase.hkl),
        phase.reciprocal_lattice_matrix,
        np.asarray(axis, dtype=float),
    )
    counts = np.fromiter(map(len, phase.hkl), dtype=int, count=len(phase.hkl))
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return cos_alpha, starts, counts


@array_cache()
def axis_cosines(hkl: np.ndarray, matrix: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """|cos| of the angle between each reflection's scattering vector (hkl @
    matrix, the reciprocal lattice vectors as rows) and the normal to the
    planes axis. Cached (see array_cache): it changes only with the cell"""
    normal = axis @ matrix
    q = hkl @ matrix
    cos_alpha = np.abs(q @ normal) / (
        np.linalg.norm(q, axis=1) * np.linalg.norm(normal)
    )
    return read_only(np.minimum(cos_alpha, 1))


class Microstructure(ProfileCorrection):
    """Sample broadening from the crystallite size and microstrain, added to
    the IRF's widths (FWHM, degrees 2theta):

        size:   Lorentzian, K lambda / (size cos(theta))   (Scherrer)
        strain: Gaussian, 4 strain tan(theta)

    size is the crystallite size in nm, strain the (dimensionless) microstrain.

    Each is isotropic unless its along-axis value is given, size_along_axis
    or strain_along_axis: then it is uniaxial, that value along the normal to
    the planes axis and size or strain across it. A reflection at angle phi
    to the axis sees

        1 / size(phi)^2 = cos^2(phi) / size_along_axis^2 + sin^2(phi) / size^2
        strain(phi)^2 = cos^2(phi) strain_along_axis^2 + sin^2(phi) strain^2

    each averaged over a peak's reflections. The size is that of an
    ellipsoid of revolution (needles or plates); the strain's is a special
    case of Stephens' model for a uniaxial cell (Stephens, J. Appl. Cryst. 32,
    281 (1999)). The axis should be a symmetry axis of the phase (eg. c of a
    hexagonal or tetragonal cell): give the correction to that phase's
    corrections.

    Needs an IRF with Thompson-Cox-Hastings widths (eg. TCHZ, FCJ), whose x and
    y (and u) are then the instrument's alone: fix them, eg. from a standard."""

    correction_type: Literal["microstructure"] = "microstructure"

    size: Parameter = Parameter(value=1000, bounds=[1, np.inf])
    # not 0, where the Gaussian width doesn't change with it
    strain: Parameter = Parameter(value=1e-4, bounds=[0, np.inf])
    size_along_axis: Parameter | None = None
    strain_along_axis: Parameter | None = None
    axis: tuple[int, int, int] = (0, 0, 1)
    scherrer_constant: float = 0.9

    def _uniaxial(
        self, phase: PhaseProfile, across: float, along: float | None
    ) -> np.ndarray | float:
        """Each peak's mean of value(phi), with value(phi)^2 = cos^2(phi)
        along^2 + sin^2(phi) across^2 for phi the angle to the axis; across
        for every peak if along is None"""
        if along is None:
            return across
        cos_phi, starts, counts = cos_to_axis(phase, self.axis)
        value = np.sqrt(cos_phi**2 * along**2 + (1 - cos_phi**2) * across**2)
        return np.add.reduceat(value, starts) / counts

    def apply(self, profile: Profile) -> None:
        if profile.wavelength is None:
            raise ValueError("Microstructure needs the profile's wavelength")
        # 1 / size (per Angstrom) and strain follow the same uniaxial law;
        # the widths are proportional to them, so they are what's averaged
        along = self.size_along_axis
        inverse_size_along = None if along is None else 1 / (10 * float(along))
        strain_along = (
            None if self.strain_along_axis is None else float(self.strain_along_axis)
        )
        for phase in profile.phases:
            theta = np.radians(phase.bragg_two_theta / 2)
            inverse_size = self._uniaxial(
                phase, 1 / (10 * float(self.size)), inverse_size_along
            )
            strain = self._uniaxial(phase, float(self.strain), strain_along)
            phase.broaden(
                gaussian=np.degrees(4 * strain * np.tan(theta)),
                lorentzian=np.degrees(
                    self.scherrer_constant
                    * profile.wavelength
                    * inverse_size
                    / np.cos(theta)
                ),
            )


class PreferredOrientation(ProfileCorrection):
    """Texture: crystallites that lie with one direction (axis, the normal to
    the planes hkl) along the scattering vector more often than at random,
    eg. plates in a flat plate sample, needles in a capillary. Each peak's
    intensity is multiplied by the mean of factor(cos alpha) over its
    equivalent reflections, alpha being the angle between a reflection's
    scattering vector and the axis.

    Subclasses implement factor. Best given to the textured phase's
    corrections: the axis is in that phase's reciprocal lattice."""

    axis: tuple[int, int, int] = (0, 0, 1)

    def factor(self, cos_alpha: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def apply(self, profile: Profile) -> None:
        for phase in profile.phases:
            cos_alpha, starts, counts = cos_to_axis(phase, self.axis)
            mean = np.add.reduceat(self.factor(cos_alpha), starts)
            phase.peak_intensities = phase.peak_intensities * mean / counts


class MarchDollase(PreferredOrientation):
    """March-Dollase preferred orientation (Dollase, J. Appl. Cryst. 19, 267
    (1986)):

        factor = (r^2 cos^2 alpha + sin^2 alpha / r)^(-3/2)

    r = 1 is no texture; r < 1 plates (axis their normal) lying flat in a
    flat plate, r > 1 needles along it. Normalised, so it doesn't change the
    phase's total intensity (or its weight fraction). For a cubic phase r = 1
    is stationary (to first order, the texture averages out over each peak's
    equivalent reflections): start r a little off 1 to refine it."""

    correction_type: Literal["march_dollase"] = "march_dollase"

    r: Parameter = Parameter(value=1, bounds=[0.05, 20])

    def factor(self, cos_alpha: np.ndarray) -> np.ndarray:
        r = float(self.r)
        return (r**2 * cos_alpha**2 + (1 - cos_alpha**2) / r) ** -1.5


class RietveldToraya(PreferredOrientation):
    """Modified Rietveld-Toraya preferred orientation (FullProf's model 1):

        factor = g2 + (1 - g2) exp(-g1 alpha^2)    (alpha in radians)

    g1 = 0 is no texture; g1 > 0 enhances the reflections along the axis
    (eg. the normal to plates), g1 < 0 those perpendicular to it. g2 is the
    untextured fraction. Not normalised: correlated with the phase scale."""

    correction_type: Literal["rietveld_toraya"] = "rietveld_toraya"

    g1: Parameter = Parameter(value=0)
    g2: Parameter = Parameter(value=0, bounds=[0, 1])

    def factor(self, cos_alpha: np.ndarray) -> np.ndarray:
        g1, g2 = float(self.g1), float(self.g2)
        return g2 + (1 - g2) * np.exp(-g1 * np.arccos(cos_alpha) ** 2)


# any ProfileCorrection, your own included (see Component)
ProfileCorrectionType = Annotated[ProfileCorrection, ComponentOf(ProfileCorrection)]
