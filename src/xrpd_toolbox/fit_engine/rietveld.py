"""Rietveld refinement: a whole-pattern model of scattering data from a
crystal structure, instrument resolution function and background."""

from collections.abc import Collection
from pathlib import Path

import numpy as np

# from numba import njit
from pydantic import Field, computed_field

from xrpd_toolbox.core import (
    Parameter,
    ScatteringData,
    SerialisableNDArray,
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


class ReitveldRefinement(Model[ScatteringData]):
    phase_scale: int | float | Parameter = Parameter(value=1e-2, bounds=[0, np.inf])
    structure: Structure | list[Structure]
    zero_offset: int | float | Parameter = Parameter(value=0, bounds=[-10, 10])
    irf: IntrumentResolutionFunction = Field(default=FCJPseudoVoigt())
    background: np.ndarray | float | int | BackgroundType | Parameter = Parameter(
        value=0
    )
    intensity_modifiers: Parameter | None = None
    position_modifiers: Parameter | None = None
    shape_modifiers: Parameter | None = None
    calculated_intensity: SerialisableNDArray | None = Field(
        default=None, repr=False
    )  # this gets created the first time calc profile is run
    reflections: Reflections | None = Field(
        default=None, repr=False
    )  # the peaks inside the data range, updated each time calc profile is run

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

    def calculate_profile(self) -> np.ndarray:
        if not isinstance(self.structure, Structure):
            raise NotImplementedError("Not yet implemented for mullti-phase patterns")

        hkl, f_abs, peak_centres_tthdeg, intensity = (
            self.structure.calculate_reflections(float(self.data.wavelength))
        )

        zero_offset = float(self.zero_offset)
        zero_offset_x = self.data.x - zero_offset

        # peak centres are calculated on the zero-corrected axis, so shift them
        # back onto the data axis, and keep only those inside the data range
        self.reflections = Reflections(
            hkl=hkl, positions=peak_centres_tthdeg + zero_offset
        ).in_range(float(np.min(self.data.x)), float(np.max(self.data.x)))

        calculated_intensity = self.irf.calculate_profile(
            x=zero_offset_x,
            peak_centres=peak_centres_tthdeg,
            peak_intensities=intensity,
        )

        if isinstance(self.background, Background):
            background = self.background.calculate(x=self.data.x)
        else:
            background = self.background

        self.calculated_intensity = (
            calculated_intensity * float(self.phase_scale)
        ) + background

        return self.calculated_intensity

    def peak_positions(self) -> np.ndarray | None:
        if self.reflections is None:
            return None
        return self.reflections.positions

    @computed_field
    @property
    def chi_squared(self) -> float:
        if self.calculated_intensity is not None:
            chi_squared = calculate_chi_squared(
                self.calculated_intensity, self.data.y, self.data.e
            )

            return chi_squared

        else:
            return np.inf

    @computed_field
    @property
    def reduced_chi_squared(self) -> float:
        """chi-squared / (N observations - P refined parameters)"""
        if self.calculated_intensity is None:
            return np.inf

        return calculate_reduced_chi_squared(
            y_calc=self.calculated_intensity,
            y_obs=self.data.y,
            n_parameters=len(self.get_refinement_parameters()),
            y_obs_error=self.data.e,
        )

    @computed_field
    @property
    def rwp(self) -> float:
        """Weighted profile R-factor, in % (inf before a profile is calculated)"""
        if self.calculated_intensity is None:
            return np.inf

        return 100 * calculate_rwp(
            y_calc=self.calculated_intensity,
            y_obs=self.data.y,
            y_obs_error=self.data.e,
        )

    @computed_field
    @property
    def rp(self) -> float:
        """Profile R-factor, in % (inf before a profile is calculated)"""
        if self.calculated_intensity is None:
            return np.inf

        return 100 * calculate_rp(
            y_calc=self.calculated_intensity,
            y_obs=self.data.y,
        )

    def calculate_residual(self) -> np.ndarray:
        # http://pd.chem.ucl.ac.uk/pdnn/refine1/practice.htm

        self.calculated_intensity = self.calculate_profile()

        _ = self.chi_squared

        return self.data.y - self.calculated_intensity

    def plot(self):
        # if self.calculated_intensity is None:
        self.calculated_intensity = self.calculate_profile()

        if isinstance(self.background, Background):
            background = self.background.calculate(self.data.x)
        else:
            background = float(self.background)

        plot_data = FittedDataPlot(
            **self.data.model_dump(),
            calc=self.calculated_intensity,
            diff=self.data.y - self.calculated_intensity,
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
        assert isinstance(model.structure, Structure)
        lattice_a = model.structure.lattice.a
        assert isinstance(lattice_a, Parameter)
        lattice_a.refine = False

        # Refine in stages - refining everything at once from the starting
        # values falls into a false minimum (Rwp ~40%)
        irf = model.irf

        # 1. scale, wavelength, zero and background with the peak shape fixed
        irf.refine_none()
        model.refine(plot=True, verbose=False)

        # 2. + peak widths (Gaussian u, w and Lorentzian x, y)
        irf.refine_all(keep_fixed=["v", "a"])
        model.refine(plot=True, verbose=False)

        # 3. + FCJ asymmetry
        irf.refine_all(keep_fixed=["v"])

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
