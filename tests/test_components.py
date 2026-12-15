"""Structured models: Refinable fields are always Parameters, components
(IRFs, backgrounds, corrections, peaks) are open to your own subclasses, and
what is refined is chosen with the Parameters themselves"""

from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from xrpd_toolbox.core import (
    VALUES_ONLY,
    Parameter,
    Refinable,
    ScatteringData,
    refinable,
)
from xrpd_toolbox.fit_engine.background import (
    ChebyshevBackground,
    ConstantBackground,
    LinearInterpolationBackground,
)
from xrpd_toolbox.fit_engine.crystal_structure import Phases
from xrpd_toolbox.fit_engine.fitting_core import RefinementBaseModel
from xrpd_toolbox.fit_engine.lattice import LatticeParameter
from xrpd_toolbox.fit_engine.peak_shape_functions import TCHZ, FCJPseudoVoigt
from xrpd_toolbox.fit_engine.peaks import Peak, peak_factory
from xrpd_toolbox.fit_engine.profile_corrections import (
    Polarisation,
    ProfileCorrection,
)
from xrpd_toolbox.fit_engine.rietveld import ReitveldRefinement

CIF_DIR = Path(__file__).resolve().parents[1] / "cifs"


def make_model(**kwargs) -> ReitveldRefinement:
    x = np.linspace(10, 60, 2001)
    y = 100 + 0.5 * x
    data = ScatteringData(title="t", x=x, y=y, x_unit="tth", wavelength=0.8)
    kwargs.setdefault(
        "background", LinearInterpolationBackground.estimate(x, y, points=4)
    )
    return ReitveldRefinement(
        data=data, phases=Phases.from_cif(CIF_DIR / "Si.cif"), **kwargs
    )


# Refinable fields


def test_a_number_becomes_a_fixed_parameter():
    polarisation = Polarisation(fraction=1.0)
    assert isinstance(polarisation.fraction, Parameter)
    assert polarisation.fraction.value == 1.0
    assert polarisation.fraction.refine is False  # a number is a fixed value

    data = ScatteringData(title="t", x=np.arange(3.0), y=np.ones(3), wavelength=0.8)
    assert isinstance(data.wavelength, Parameter)
    assert data.wavelength.refine is False


def test_a_number_keeps_the_bounds_of_the_default():
    polarisation = Polarisation(fraction=1.0)
    assert polarisation.fraction.bounds == [0, 1]
    polarisation.fraction = 0.5
    assert polarisation.fraction.bounds == [0, 1]
    assert polarisation.fraction.refine is False


def test_a_number_keeps_the_class_of_the_default():
    class Lengths(RefinementBaseModel):
        a: Refinable = refinable(4.0, parameter_class=LatticeParameter)

    assert isinstance(Lengths(a=5.0).a, LatticeParameter)


def test_assigning_a_number_replaces_the_parameter():
    irf = FCJPseudoVoigt()
    s_l = irf.s_l

    irf.s_l = 0.02
    assert irf.s_l is not s_l
    assert irf.s_l.value == 0.02
    assert irf.s_l.refine is False  # a number is fixed

    irf.s_l.value = 0.03  # setting the value keeps the Parameter
    assert irf.s_l.value == 0.03

    irf.s_l = Parameter(value=0.03, refine=False)  # a Parameter replaces it
    assert irf.s_l is not s_l and irf.s_l.refine is False


def test_a_refinable_field_never_holds_anything_but_a_parameter():
    with pytest.raises(ValueError):
        Polarisation(fraction="high")  # type: ignore[arg-type]
    irf = TCHZ(u=0.001)
    assert isinstance(irf.u, Parameter)


def test_a_number_or_parameter_background_is_a_constant_background():
    model = make_model(background=50.0)
    background = model.background_as(ConstantBackground)
    assert background.value.value == 50.0
    assert background.value.refine is False

    model = make_model(background=Parameter(value=40.0))
    assert model.background_as(ConstantBackground).value.refine is True


def test_values_only_dumps_plain_numbers():
    polarisation = Polarisation(fraction=0.9)
    assert polarisation.model_dump(context=VALUES_ONLY)["fraction"] == 0.9
    assert polarisation.model_dump()["fraction"]["value"] == 0.9
    background = ChebyshevBackground(coefficients=np.array([1.0, 2.0]))
    dumped = background.model_dump(mode="json", context=VALUES_ONLY)
    assert dumped["coefficients"] == [1.0, 2.0]


# typed access to components


def test_typed_component_access():
    irf = FCJPseudoVoigt()
    model = make_model(irf=irf)
    assert model.irf is irf  # the model keeps the object it was given
    assert model.irf_as(FCJPseudoVoigt) is irf
    with pytest.raises(TypeError, match="is a FCJPseudoVoigt, not a TCHZ"):
        model.irf_as(TCHZ)


def test_refine_only_with_the_models_own_objects():
    irf = FCJPseudoVoigt()
    model = make_model(irf=irf)
    silicon = model.phases[0].structure

    model.refine_only(irf.u, irf.w, model.phases.scales, silicon.atoms[0].b_iso)

    assert set(model.get_refinement_parameters()) == {
        "irf.u",
        "irf.w",
        "phases[0].scale",
        "phases[0].structure.atoms[0].b_iso",
    }


# your own components


class SurfaceRoughness(ProfileCorrection):
    """Suortti's surface roughness correction: a user-defined correction"""

    p: Refinable = refinable(0.1, bounds=[0, 1])
    q: Refinable = refinable(1.0)

    def correct_intensities(self, two_theta, intensities):
        s = np.sin(np.radians(two_theta / 2))
        p, q = float(self.p), float(self.q)
        return intensities * (1 - p * (np.exp(-q / s) - np.exp(-q)))


class WideFCJ(FCJPseudoVoigt):
    """A user's variant of a built-in IRF"""

    scale_widths: Refinable = refinable(2.0, refine=False)

    def calculate_peak_widths(self, peak_centres, **broadening):
        fwhm, eta = super().calculate_peak_widths(peak_centres, **broadening)
        return fwhm * float(self.scale_widths), eta


def test_your_own_correction_is_refined_saved_and_loaded(tmp_path):
    roughness = SurfaceRoughness()
    model = make_model(corrections=[Polarisation(), roughness])
    model.refine_only(roughness.p)
    assert set(model.get_refinement_parameters()) == {"corrections[1].p"}

    roughness.p.value = 0.3
    saved = tmp_path / "model.json"
    model.save(saved)
    loaded = ReitveldRefinement.load(saved)

    assert isinstance(loaded.corrections[1], SurfaceRoughness)
    assert loaded.corrections[1].p.value == 0.3
    assert loaded.corrections[1].p.refine is True
    assert np.array_equal(loaded.calculate_profile(), model.calculate_profile())


def test_a_subclass_of_a_built_in_is_saved_as_itself(tmp_path):
    model = make_model(irf=WideFCJ())
    assert WideFCJ.type_name() == "WideFCJ"
    assert FCJPseudoVoigt.type_name() == "FCJ"

    saved = tmp_path / "model.toml"
    model.save(saved)
    loaded = ReitveldRefinement.load(saved)
    assert type(loaded.irf) is WideFCJ
    assert loaded.irf_as(WideFCJ).scale_widths.value == 2.0


def test_built_in_components_load_from_their_saved_type_names():
    model = make_model()
    dumped = model.model_dump()
    assert dumped["irf"]["irf_type"] == "FCJ"
    assert dumped["corrections"][0]["correction_type"] == "polarisation"
    assert dumped["background"]["background_type"] == "LinearInterpolationBackground"

    loaded = ReitveldRefinement.model_validate(dumped)
    assert type(loaded.irf) is FCJPseudoVoigt


def test_an_unknown_type_name_says_how_to_fix_it():
    dumped = make_model().model_dump()
    dumped["irf"]["irf_type"] = "NotAnIRF"
    with pytest.raises(ValueError, match="import the module that defines it"):
        ReitveldRefinement.model_validate(dumped)


def test_two_classes_cannot_share_a_type_name():
    with pytest.raises(TypeError, match="is already"):

        class AnotherPolarisation(ProfileCorrection):
            correction_type: Literal["polarisation"] = "polarisation"


class SquarePeak(Peak):
    """A user-defined peak shape"""

    def calculate(self, x: np.ndarray) -> np.ndarray:
        inside = np.abs(x - float(self.centre)) <= float(self.fwhm) / 2
        return float(self.amplitude) * inside


def test_your_own_peak_is_found_by_peak_factory():
    assert peak_factory("SquarePeak") is SquarePeak
    assert peak_factory("gaussian").__name__ == "GaussianPeak"
    peak = SquarePeak(amplitude=2.0, centre=1.0)
    assert peak.calculate(np.array([0.995, 1.0, 1.5])).tolist() == [2.0, 2.0, 0.0]
