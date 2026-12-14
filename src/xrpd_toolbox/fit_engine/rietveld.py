"""Rietveld refinement: a whole-pattern model of scattering data from one or
more crystalline phases, an instrument resolution function and a background."""

from pathlib import Path
from typing import Any, TypeVar

import numpy as np

# from numba import njit
from pydantic import Field, computed_field

from xrpd_toolbox.core import (
    Parameter,
    ScatteringData,
)
from xrpd_toolbox.fit_engine.background import (
    Background,
    BackgroundType,
)
from xrpd_toolbox.fit_engine.crystal_structure import Phase, Phases
from xrpd_toolbox.fit_engine.fit_statistics import (
    calculate_chi_squared,
    calculate_expected_r_factor,
    calculate_goodness_of_fit,
    calculate_reduced_chi_squared,
    calculate_rp,
    calculate_rwp,
)
from xrpd_toolbox.fit_engine.fitting_core import (
    Model,
)
from xrpd_toolbox.fit_engine.peak_shape_functions import (
    FCJPseudoVoigt,
    IntrumentResolutionFunction,
)
from xrpd_toolbox.fit_engine.profile import PhaseProfile, Profile
from xrpd_toolbox.fit_engine.profile_corrections import (
    CapillaryAbsorption,
    Polarisation,
    ProfileCorrection,
    ProfileCorrectionType,
    SampleDisplacement,
)
from xrpd_toolbox.plotting import FittedDataPlot
from xrpd_toolbox.utils.unit_conversion import (
    beam_energy_to_wavelength,
)

CorrectionT = TypeVar("CorrectionT", bound=ProfileCorrection)


def _default_corrections(data: ScatteringData) -> list[ProfileCorrectionType]:
    """Polarisation for x-rays (a synchrotron-like 0.95), nothing for neutrons"""
    if data.data_type in ("xray", "lab-xray"):
        return [Polarisation()]
    return []


class ReitveldRefinement(Model[ScatteringData]):
    """A whole-pattern model of the data:

        y_calc = sum_i(S_i * peaks_i) + background

    where peaks_i is the pattern of phase i and S_i its scale. There is no
    separate overall scale (it would be 100% correlated with the phase scales).
    weight_fractions gives the amount of each phase."""

    phases: Phases
    zero_offset: int | float | Parameter = Parameter(value=0, bounds=[-10, 10])

    # instrument and sample corrections (polarisation, absorption, sample
    # displacement...), applied to every phase. By default x-ray data are
    # corrected for polarisation, see _default_corrections
    corrections: list[ProfileCorrectionType] = Field(
        default_factory=lambda validated: _default_corrections(validated["data"])
    )

    irf: IntrumentResolutionFunction = Field(default=FCJPseudoVoigt())
    background: np.ndarray | float | int | BackgroundType | Parameter = Parameter(
        value=0
    )
    profile: Profile | None = Field(
        default=None, repr=False
    )  # the calculated pattern, updated each time calculate_profile is run

    def model_post_init(self, __context: Any):
        super().model_post_init(__context)

        # the absolute scale of the calculated intensities depends on the
        # structures and the counting time, so the starting phase scales can be
        # many orders of magnitude out. Before anything has been calculated,
        # scale them to fit the data (keeping their ratios, so the weight
        # fractions are unchanged). A saved refinement keeps its scales.
        if self.profile is None and len(self.phases) > 0:
            self.estimate_scale()

    def add_cif(
        self, cif_filepath: str | Path, weight_fraction: float | None = None
    ) -> Phase:
        """Add a phase from a cif file at weight_fraction of the sample, eg.
        0.1 for 10%, keeping the ratios of the existing phases."""
        return self.phases.add_cif(cif_filepath, weight_fraction=weight_fraction)

    def get_correction(self, correction_type: type[CorrectionT]) -> CorrectionT:
        """The first correction of this type, eg.
        model.get_correction(SampleDisplacement).parallel.refine = False"""
        for correction in self.corrections:
            if isinstance(correction, correction_type):
                return correction

        raise KeyError(
            f"No {correction_type.__name__} in corrections: "
            f"{[type(c).__name__ for c in self.corrections]}"
        )

    def save_cif(self, output_path: str | Path):
        """Saves the structures to CIF files."""
        raise NotImplementedError("CIF writing not implemented yet")

    def estimate_scale(self) -> float:
        """Multiply every phase scale by the least-squares best factor to fit
        the calculated peaks to the background-subtracted data, keeping their
        ratios (so the weight fractions) and everything else fixed.

        Returns the factor the scales were multiplied by."""
        profile = self._calculate()
        peaks = profile.intensity - profile.background

        y_minus_background = self.data.y - profile.background
        denominator = float(np.dot(peaks, peaks))
        scale = (
            float(np.dot(peaks, y_minus_background)) / denominator if denominator else 0
        )

        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0  # no peaks in range, or nothing above background

        for phase in self.phases:
            if isinstance(phase.scale, Parameter):
                phase.scale.value = float(phase.scale) * scale
            else:
                phase.scale = float(phase.scale) * scale

        return scale

    def _calculate_background(self) -> np.ndarray | float | int:
        if isinstance(self.background, Background):
            return self.background.calculate(x=self.data.x)
        if isinstance(self.background, Parameter):
            return float(self.background)
        return self.background

    def _build_profile(self) -> Profile:
        """Every phase's reflections, scaled, at their Bragg angles (plus the
        zero offset), before any corrections; and the background"""
        if len(self.phases) == 0:
            raise ValueError("The refinement has no phases")

        x = np.asarray(self.data.x, dtype=float)
        zero_offset = float(self.zero_offset)

        phase_profiles = []
        for phase in self.phases:
            reflections = phase.structure.calculate_reflections(
                float(self.data.wavelength), radiation=self.data.data_type
            )
            phase_profiles.append(
                PhaseProfile(
                    name=phase.name,
                    hkl=reflections.hkl,
                    bragg_two_theta=reflections.two_theta,
                    structure_factors=reflections.structure_factors,
                    multiplicities=reflections.multiplicities,
                    positions=reflections.two_theta + zero_offset,
                    intensities=float(phase.scale) * reflections.intensities,
                    pattern=np.zeros_like(x),
                )
            )

        background = np.broadcast_to(
            np.asarray(self._calculate_background(), dtype=float), x.shape
        ).copy()

        return Profile(x=x, background=background, phases=phase_profiles)

    def _calculate_peaks(self, profile: Profile) -> None:
        """Each phase's pattern (and peak widths) from its reflections"""
        # the peak shape depends on the true angle, without the zero offset
        zero_offset = float(self.zero_offset)
        x = profile.x - zero_offset

        for phase in profile.phases:
            centres = phase.positions - zero_offset
            phase.pattern = self.irf.calculate_profile(
                x=x, peak_centres=centres, peak_intensities=phase.intensities
            )
            widths = self.irf.calculate_peak_widths(centres)
            phase.fwhm = widths[0] if isinstance(widths, tuple) else widths

    def _calculate(self) -> Profile:
        """Build the profile, apply every correction to it, then calculate
        the peaks"""
        profile = self._build_profile()

        for correction in self.corrections:
            correction.apply(profile)

        self._calculate_peaks(profile)

        return profile

    def calculate_profile(self) -> np.ndarray:
        """The calculated pattern at each data x. The Profile it came from
        (reflections, intensities, each phase's pattern...) is kept as
        self.profile."""
        self.profile = self._calculate()
        return self.profile.intensity

    def peak_positions(self) -> np.ndarray | None:
        if self.profile is None:
            return None
        return self.profile.peak_positions

    @computed_field
    @property
    def weight_fractions(self) -> list[float]:
        """Mass fraction of each phase, in the same order as phases
        (see Phases.weight_fractions)"""
        if len(self.phases) == 0:
            return []
        try:
            return self.phases.weight_fractions.tolist()
        except ValueError:  # every scale is zero
            return [np.nan] * len(self.phases)

    @computed_field
    @property
    def chi_squared(self) -> float:
        if self.profile is None:
            return np.inf

        return calculate_chi_squared(
            y_calc=self.profile.intensity, y_obs=self.data.y, y_obs_error=self.data.e
        )

    @computed_field
    @property
    def reduced_chi_squared(self) -> float:
        """chi-squared / (N observations - P refined parameters)"""
        if self.profile is None:
            return np.inf

        return calculate_reduced_chi_squared(
            y_calc=self.profile.intensity,
            y_obs=self.data.y,
            n_parameters=len(self.get_refinement_parameters()),
            y_obs_error=self.data.e,
        )

    @computed_field
    @property
    def rwp(self) -> float:
        """Weighted profile R-factor, in % (inf before a profile is calculated)"""
        if self.profile is None:
            return np.inf

        return 100 * calculate_rwp(
            y_calc=self.profile.intensity,
            y_obs=self.data.y,
            y_obs_error=self.data.e,
        )

    @computed_field
    @property
    def rp(self) -> float:
        """Profile R-factor, in % (inf before a profile is calculated)"""
        if self.profile is None:
            return np.inf

        return 100 * calculate_rp(
            y_calc=self.profile.intensity,
            y_obs=self.data.y,
        )

    @computed_field
    @property
    def rexp(self) -> float:
        """Expected R-factor, in %: the best Rwp the counting statistics allow
        with this many refined parameters"""
        return 100 * calculate_expected_r_factor(
            y_obs=self.data.y,
            n_parameters=len(self.get_refinement_parameters()),
            y_obs_error=self.data.e,
        )

    @computed_field
    @property
    def goof(self) -> float:
        """Goodness of fit, Rwp / Rexp = sqrt(reduced chi-squared). 1 is a fit
        as good as the counting statistics allow (inf before a profile is
        calculated)"""
        if self.profile is None:
            return np.inf

        return calculate_goodness_of_fit(
            y_calc=self.profile.intensity,
            y_obs=self.data.y,
            n_parameters=len(self.get_refinement_parameters()),
            y_obs_error=self.data.e,
        )

    def calculate_residual(self) -> np.ndarray:
        # http://pd.chem.ucl.ac.uk/pdnn/refine1/practice.htm

        return self.data.y - self.calculate_profile()

    def plot(self):
        calculated_intensity = self.calculate_profile()

        if isinstance(self.background, Background):
            background = self.background.calculate(self.data.x)
        else:
            background = float(self.background)

        plot_data = FittedDataPlot(
            **self.data.model_dump(),
            calc=calculated_intensity,
            diff=self.data.y - calculated_intensity,
            background=background,
        )
        plot_data.plot()


if __name__ == "__main__":
    output_name = "/workspaces/outputs/test.toml"

    # from xrpd_toolbox.fit_engine.fitting_core import refine_model

    def test_refine_silicon():
        cif_filepath = "/workspaces/XRPD-Toolbox/cifs/Si.cif"

        beam_energy = 15
        wavelength = beam_energy_to_wavelength(beam_energy)

        # below ~3 deg the data is direct beam / beamstop scatter, which no
        # smooth background can follow (it dominated chi^2). Si 111 is at ~15 deg.
        two_theta_min = 5.0

        data = ScatteringData.from_xye(
            "/workspaces/XRPD-Toolbox/tests/data/i11/1410696_summed_mythen3.xye",
            #  "/workspaces/outputs/1429744_summed_mythen3.xye",
            x_unit="tth",
            data_type="xray",
            wavelength=Parameter(value=wavelength, refine=True, bounds=[0, np.inf]),
        )
        data = data.trim_data(x_min=two_theta_min)

        from xrpd_toolbox.fit_engine.background import ChebyshevBackground

        background = ChebyshevBackground.estimate(data.x, data.y, degree=12)

        model = ReitveldRefinement(
            data=data,
            background=background,
            phases=Phases.from_cif(cif_filepath),
            # I11 scatters in the vertical plane, perpendicular to the
            # (horizontal) polarisation of the synchrotron beam
            corrections=[Polarisation(fraction=1.0)],
        )

        # Si is the wavelength standard: for a cubic cell the peak positions only
        # depend on wavelength / a, so the two cannot both be refined.
        # Fix a (at the value in the CIF - set it to the certified value of the Si
        # standard used) and refine the wavelength instead.
        model.get_param_by_path("phases[0].structure.lattice.a").refine = False

        # Refine in stages - refining everything at once from the starting
        # values falls into a false minimum (Rwp ~40%)

        # 1. scale, wavelength, zero and background with the peak shape fixed
        model.irf.refine_none()
        model.refine(plot=True, verbose=False, block=False)

        # 2. + peak widths (Gaussian u, w and Lorentzian x, y)
        model.irf.refine_none(keep_refined=["u", "w", "x", "y"])
        model.refine(plot=True, verbose=False, block=False)

        # 3. + axial divergence asymmetry (S/L; H/L is fixed as the two are
        # strongly correlated), sample displacement and the Si displacement
        # parameter.
        # The MYTHEN angle calibration is known to be imperfect, and the
        # displacement terms also absorb that (so the refined wavelength is
        # only as good as the calibration)
        model.irf.refine_none(keep_refined=["u", "w", "x", "y", "s_l"])
        model.corrections.append(SampleDisplacement())
        model.corrections.append(CapillaryAbsorption())

        print(model.corrections)

        model.phases[0].structure.atoms.b_iso[0].refine = True

        print(model.get_refinement_parameters())

        model.refine(plot=True, verbose=False)

        model.save(output_name)

        return model

    def test_load_refinement_and_refine():
        loaded_refinement = ReitveldRefinement.load(output_name)

        loaded_refinement.calculate_profile()
        loaded_refinement.plot()

        # refine_model(loaded_refinement)

    model = test_refine_silicon()
    # test_load_refinement_and_refine()
