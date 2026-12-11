"""Rietveld refinement: a whole-pattern model of scattering data from a
crystal structure, instrument resolution function and background."""

from collections.abc import Collection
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
from xrpd_toolbox.fit_engine.crystal_structure import Structure
from xrpd_toolbox.fit_engine.fit_statistics import (
    calculate_chi_squared,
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

    intensity is the calculated y at each data x (peaks * scale + background).
    reflections are the peaks (hkl and positions) inside the data range."""

    intensity: SerialisableNDArray = Field(repr=False)
    reflections: Reflections = Field(repr=False)


class ReitveldRefinement(Model[ScatteringData]):
    phase_scale: int | float | Parameter = Parameter(value=1, bounds=[0, np.inf])
    structure: Structure | list[Structure]
    zero_offset: int | float | Parameter = Parameter(value=0, bounds=[-10, 10])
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

    """How can we divide down a reitveld refinement -
    peaks pos/intensity, peak width function, background, detecor parameters
    """

    def load_cif(self, cif_filepath: str | Path) -> Structure | list[Structure]:
        new_structure = Structure.load_from_cif(cif_filepath)

        if isinstance(self.structure, Structure):
            self.structure = [self.structure, new_structure]
        elif isinstance(self.structure, list):
            self.structure.append(new_structure)
        else:
            self.structure = new_structure

        return self.structure

    def save_cif(self, output_path: str | Path):
        """Saves the structure to a CIF file."""
        assert self.structure is not None
        raise NotImplementedError("CIF writing not implemented yet")

    def calculate_peaks(self):
        if isinstance(self.structure, Structure):
            return self.structure.calculate_reflections()
        elif isinstance(self.structure, Collection):
            raise NotImplementedError("Multiple phase calculation not implemented yet")
        else:
            raise Exception("Unknown structure")

    def model_post_init(self, __context: Any):
        super().model_post_init(__context)

        # the absolute scale of the calculated intensities depends on the
        # structure and the counting time, so a fixed default can be many
        # orders of magnitude out. Start from a least-squares estimate instead,
        # unless the scale was given (or loaded from a saved refinement).
        if "phase_scale" not in self.model_fields_set and isinstance(
            self.structure, Structure
        ):
            self.estimate_phase_scale()

    def estimate_phase_scale(self) -> float:
        """Set phase_scale to the least-squares best scale of the calculated
        peaks to the background-subtracted data, keeping everything else fixed.

        Returns the new scale."""
        peaks, _ = self._calculate_peak_profile()

        y_minus_background = self.data.y - self._calculate_background()
        denominator = float(np.dot(peaks, peaks))
        scale = (
            float(np.dot(peaks, y_minus_background)) / denominator if denominator else 0
        )

        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0  # no peaks in range, or nothing above background

        if isinstance(self.phase_scale, Parameter):
            self.phase_scale.value = scale
        else:
            self.phase_scale = scale

        return scale

    def _calculate_background(self) -> np.ndarray | float | int:
        if isinstance(self.background, Background):
            return self.background.calculate(x=self.data.x)
        if isinstance(self.background, Parameter):
            return float(self.background)
        return self.background

    def _calculate_peak_profile(self) -> tuple[np.ndarray, Reflections]:
        """The unscaled peak intensity at each data x, and the reflections
        inside the data range."""
        if not isinstance(self.structure, Structure):
            raise NotImplementedError("Not yet implemented for mullti-phase patterns")

        hkl, f_abs, peak_centres_tthdeg, intensity = (
            self.structure.calculate_reflections(float(self.data.wavelength))
        )

        zero_offset = float(self.zero_offset)
        zero_offset_x = self.data.x - zero_offset

        # peak centres are calculated on the zero-corrected axis, so shift them
        # back onto the data axis, and keep only those inside the data range
        reflections = Reflections(
            hkl=hkl, positions=peak_centres_tthdeg + zero_offset
        ).in_range(float(np.min(self.data.x)), float(np.max(self.data.x)))

        calculated_intensity = self.irf.calculate_profile(
            x=zero_offset_x,
            peak_centres=peak_centres_tthdeg,
            peak_intensities=intensity,
        )

        return calculated_intensity, reflections

    def calculate_profile(self) -> np.ndarray:
        calculated_intensity, reflections = self._calculate_peak_profile()

        intensity = (
            calculated_intensity * float(self.phase_scale)
        ) + self._calculate_background()

        self.profile = Profile(intensity=intensity, reflections=reflections)

        return intensity

    def peak_positions(self) -> np.ndarray | None:
        if self.profile is None:
            return None
        return self.profile.reflections.positions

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
        si_structure = Structure.load_from_cif(cif_filepath)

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
            data=data, background=background, structure=si_structure
        )

        # Si is the wavelength standard: for a cubic cell the peak positions only
        # depend on wavelength / a, so the two cannot both be refined.
        # Fix a (at the value in the CIF - set it to the certified value of the Si
        # standard used) and refine the wavelength instead.
        model.get_param_by_path("structure.lattice.a").refine = False

        # Refine in stages - refining everything at once from the starting
        # values falls into a false minimum (Rwp ~40%)

        # 1. scale, wavelength, zero and background with the peak shape fixed
        model.irf.refine_none()
        model.refine(plot=True, verbose=False)

        # 2. + peak widths (Gaussian u, w and Lorentzian x, y)
        model.irf.refine_all(keep_fixed=["v", "a"])
        model.refine(plot=True, verbose=False)

        # 3. + FCJ asymmetry
        model.irf.refine_all(keep_fixed=["v"])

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

    # two_theta = np.linspace(1, 70, 1000)

    # width = FCJPseudoVoigt().calculate_peak_widths(two_theta)[0]

    # plt.plot(two_theta, width)
    # plt.show()
