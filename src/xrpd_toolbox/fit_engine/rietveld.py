"""Rietveld refinement: a whole-pattern model of scattering data from one or
more crystalline phases, an instrument resolution function and a background."""

from pathlib import Path
from typing import Any

import numpy as np

# from numba import njit
from pydantic import Field, computed_field

from xrpd_toolbox.core import (
    Parameter,
    ScatteringData,
    SerialisableNDArray,
    XRPDBaseModel,
)
from xrpd_toolbox.fit_engine.background import (
    Background,
    BackgroundType,
)
from xrpd_toolbox.fit_engine.crystal_structure import Phase, Phases, Structure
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
from xrpd_toolbox.fit_engine.reflections import Reflections
from xrpd_toolbox.plotting import FittedDataPlot
from xrpd_toolbox.utils.unit_conversion import (
    beam_energy_to_wavelength,
)


class Profile(XRPDBaseModel):
    """The calculated pattern: what ReitveldRefinement.calculate_profile produced.

    intensity is the calculated y at each data x (all phases + background).
    reflections are each phase's peaks (hkl and positions) inside the data
    range, in the same order as the phases."""

    intensity: SerialisableNDArray = Field(repr=False)
    reflections: list[Reflections] = Field(repr=False)


class ReitveldRefinement(Model[ScatteringData]):
    """A whole-pattern model of the data:

        y_calc = sum_i(S_i * peaks_i) + background

    where peaks_i is the pattern of phase i and S_i its scale. There is no
    separate overall scale (it would be 100% correlated with the phase scales).
    weight_fractions gives the amount of each phase."""

    phases: Phases
    zero_offset: int | float | Parameter = Parameter(value=0, bounds=[-10, 10])

    # peak shifts (degrees) from a capillary displaced from the diffractometer
    # centre: perpendicular to the beam shifts peaks by
    # displacement_perpendicular * cos(2theta), along the beam by
    # displacement_parallel * sin(2theta). They also absorb smooth errors in
    # the detector angle calibration. Strongly correlated with zero_offset and
    # the wavelength, so fixed by default.
    displacement_perpendicular: float | Parameter = Parameter(value=0, refine=False)
    displacement_parallel: float | Parameter = Parameter(value=0, refine=False)

    # fraction of the x-ray beam polarised perpendicular to the scattering
    # plane: 0.5 for a laboratory source, ~1 for a synchrotron with a vertical
    # scattering plane (eg. I11). Ignored for neutrons
    polarisation: float | Parameter = Parameter(value=0.95, refine=False, bounds=[0, 1])
    # absorption of a capillary sample, mu * R (0 for none). The formula
    # (see capillary_absorption) is accurate up to ~1
    mu_r: float | Parameter = Parameter(value=0, refine=False, bounds=[0, 1.5])

    irf: IntrumentResolutionFunction = Field(default=FCJPseudoVoigt())
    background: np.ndarray | float | int | BackgroundType | Parameter = Parameter(
        value=0
    )
    intensity_modifiers: Parameter | None = None
    position_modifiers: Parameter | None = None
    shape_modifiers: Parameter | None = None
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

    def save_cif(self, output_path: str | Path):
        """Saves the structures to CIF files."""
        raise NotImplementedError("CIF writing not implemented yet")

    def estimate_scale(self) -> float:
        """Multiply every phase scale by the least-squares best factor to fit
        the calculated peaks to the background-subtracted data, keeping their
        ratios (so the weight fractions) and everything else fixed.

        Returns the factor the scales were multiplied by."""
        peaks, _ = self._calculate_peak_profile()

        y_minus_background = self.data.y - self._calculate_background()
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

    def _calculate_phase_peaks(
        self, structure: Structure
    ) -> tuple[np.ndarray, Reflections]:
        """One phase's unscaled peak intensity at each data x, and its
        reflections inside the data range."""
        hkl, _, peak_centres_tthdeg, intensity = structure.calculate_reflections(
            float(self.data.wavelength),
            radiation=self.data.data_type,
            polarisation=float(self.polarisation),
            mu_r=float(self.mu_r),
        )

        two_theta = np.radians(peak_centres_tthdeg)
        peak_centres_tthdeg = (
            peak_centres_tthdeg
            + float(self.displacement_perpendicular) * np.cos(two_theta)
            + float(self.displacement_parallel) * np.sin(two_theta)
        )

        zero_offset = float(self.zero_offset)

        # peak centres are calculated on the zero-corrected axis, so shift them
        # back onto the data axis, and keep only those inside the data range
        reflections = Reflections(
            hkl=hkl, positions=peak_centres_tthdeg + zero_offset
        ).in_range(float(np.min(self.data.x)), float(np.max(self.data.x)))

        peaks = self.irf.calculate_profile(
            x=self.data.x - zero_offset,
            peak_centres=peak_centres_tthdeg,
            peak_intensities=intensity,
        )

        return peaks, reflections

    def _calculate_peak_profile(self) -> tuple[np.ndarray, list[Reflections]]:
        """The fraction-weighted sum of every phase's peaks (everything but the
        background), and each phase's reflections."""
        if len(self.phases) == 0:
            raise ValueError("The refinement has no phases")

        total = np.zeros_like(self.data.x, dtype=float)
        reflections = []

        for phase in self.phases:
            peaks, phase_reflections = self._calculate_phase_peaks(phase.structure)
            total += float(phase.scale) * peaks
            reflections.append(phase_reflections)

        return total, reflections

    def calculate_profile(self) -> np.ndarray:
        calculated_intensity, reflections = self._calculate_peak_profile()

        intensity = calculated_intensity + self._calculate_background()

        self.profile = Profile(intensity=intensity, reflections=reflections)

        return intensity

    def peak_positions(self) -> np.ndarray | None:
        if self.profile is None:
            return None
        return np.concatenate([r.positions for r in self.profile.reflections])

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
            polarisation=Parameter(value=1.0, refine=False, bounds=[0, 1]),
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
        model.refine(plot=True, verbose=False)

        # 2. + peak widths (Gaussian u, w and Lorentzian x, y)
        model.irf.refine_none(keep_refined=["u", "w", "x", "y"])
        model.refine(plot=True, verbose=False)

        # 3. + axial divergence asymmetry (S/L; H/L is fixed as the two are
        # strongly correlated), sample displacement and the Si displacement
        # parameter.
        # The MYTHEN angle calibration is known to be imperfect, and the
        # displacement terms also absorb that (so the refined wavelength is
        # only as good as the calibration)
        model.irf.refine_none(keep_refined=["u", "w", "x", "y", "s_l"])
        model.get_param_by_path("displacement_perpendicular").refine = True
        model.get_param_by_path("displacement_parallel").refine = True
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
