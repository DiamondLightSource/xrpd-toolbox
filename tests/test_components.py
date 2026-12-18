"""Structured models: Parameter fields are always Parameters, components
(IRFs, backgrounds, corrections, peaks) are open to your own subclasses, and
what is refined is chosen with the Parameters themselves"""

from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from xrpd_toolbox.core import (
    VALUES_ONLY,
    Parameter,
    ParameterArray,
)
from xrpd_toolbox.fit_engine.background import (
    ChebyshevBackground,
    LinearInterpolationBackground,
)
from xrpd_toolbox.fit_engine.pattern_refinement import PatternRefinement
from xrpd_toolbox.fit_engine.peak_shape_functions import TCHZ, FCJPseudoVoigt
from xrpd_toolbox.fit_engine.peaks import Peak, peak_factory
from xrpd_toolbox.fit_engine.phases import Phases, RietveldPhase
from xrpd_toolbox.fit_engine.profile_corrections import (
    Polarisation,
    ProfileCorrection,
)
from xrpd_toolbox.fit_engine.radiation import SynchrotronXray
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData

CIF_DIR = Path(__file__).resolve().parents[1] / "cifs"


def make_model(**kwargs) -> PatternRefinement:
    x = np.linspace(10, 60, 2001)
    y = 100 + 0.5 * x
    data = ScatteringData(
        title="t",
        x=x,
        y=y,
        x_unit="tth",
        radiation=SynchrotronXray.from_wavelength(0.8),
    )
    kwargs.setdefault(
        "background", LinearInterpolationBackground.estimate(x, y, points=4)
    )
    return PatternRefinement(
        data=data, phases=Phases.from_cif(CIF_DIR / "Si.cif"), **kwargs
    )


# Parameter fields


def test_a_parameter_field_only_takes_a_parameter():
    with pytest.raises(ValueError):
        Polarisation(fraction=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Polarisation(fraction="high")  # type: ignore[arg-type]


def test_a_default_is_a_new_parameter_for_each_model():
    first, second = Polarisation(), Polarisation()
    assert first.fraction is not second.fraction
    first.fraction.set_value(0.5)
    assert second.fraction.value == 0.95
    assert first.fraction.bounds == [0, 1]


def test_set_value_keeps_the_parameter():
    irf = FCJPseudoVoigt()
    s_l = irf.s_l
    s_l.esd = 0.001

    irf.s_l.set_value(0.02)
    assert irf.s_l is s_l
    assert s_l.value == s_l.initial_value == 0.02
    assert s_l.esd is None  # it belonged to the old value
    assert s_l.bounds == [0, np.inf]

    irf.s_l = Parameter(value=0.03, refine=False)  # a Parameter replaces it
    assert irf.s_l is not s_l and irf.s_l.refine is False


def test_values_only_dumps_plain_numbers():
    polarisation = Polarisation(fraction=Parameter(0.9, refine=False))
    assert polarisation.model_dump(context=VALUES_ONLY)["fraction"] == 0.9
    assert polarisation.model_dump()["fraction"]["value"] == 0.9
    background = ChebyshevBackground(coefficients=ParameterArray.from_array([1.0, 2.0]))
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
    silicon = model.phase_as(0, RietveldPhase).structure

    model.refine_only(irf.u, irf.w, model.phases.scales, silicon.atoms[0].b_iso)

    assert set(model.get_refinement_parameters()) == {
        "irf.u",
        "irf.w",
        "phases[0].scale",
        "phases[0].structure.atoms[0].b_iso",
    }


# your own components


class MyRoughness(ProfileCorrection):
    """A user-defined surface roughness correction"""

    p: Parameter = Parameter(0.1, bounds=[0, 1])
    q: Parameter = Parameter(1.0)

    def correct_intensities(self, bragg_two_theta, peak_intensities):
        s = np.sin(np.radians(bragg_two_theta / 2))
        p, q = float(self.p), float(self.q)
        return peak_intensities * (1 - p * (np.exp(-q / s) - np.exp(-q)))


class WideFCJ(FCJPseudoVoigt):
    """A user's variant of a built-in IRF"""

    scale_widths: Parameter = Parameter(2.0, refine=False)

    def calculate_peak_widths(self, peak_centres, **broadening):
        fwhm, eta = super().calculate_peak_widths(peak_centres, **broadening)
        return fwhm * float(self.scale_widths), eta


def test_your_own_correction_is_refined_saved_and_loaded(tmp_path):
    roughness = MyRoughness()
    model = make_model(corrections=[Polarisation(), roughness])
    model.refine_only(roughness.p)
    assert set(model.get_refinement_parameters()) == {"corrections[1].p"}

    roughness.p.value = 0.3
    saved = tmp_path / "model.json"
    model.save(saved)
    loaded = PatternRefinement.load(saved)

    assert isinstance(loaded.corrections[1], MyRoughness)
    assert loaded.corrections[1].p.value == 0.3
    assert loaded.corrections[1].p.refine is True
    assert np.array_equal(loaded.calculate_profile(), model.calculate_profile())


def test_a_subclass_of_a_built_in_is_saved_as_itself(tmp_path):
    model = make_model(irf=WideFCJ())
    assert WideFCJ.type_name() == "WideFCJ"
    assert FCJPseudoVoigt.type_name() == "FCJ"

    saved = tmp_path / "model.toml"
    model.save(saved)
    loaded = PatternRefinement.load(saved)
    assert type(loaded.irf) is WideFCJ
    assert loaded.irf_as(WideFCJ).scale_widths.value == 2.0


def test_built_in_components_load_from_their_saved_type_names():
    model = make_model()
    dumped = model.model_dump()
    assert dumped["irf"]["irf_type"] == "FCJ"
    assert dumped["corrections"][0]["correction_type"] == "polarisation"
    assert dumped["background"]["background_type"] == "LinearInterpolationBackground"

    loaded = PatternRefinement.model_validate(dumped)
    assert type(loaded.irf) is FCJPseudoVoigt


def test_an_unknown_type_name_says_how_to_fix_it():
    dumped = make_model().model_dump()
    dumped["irf"]["irf_type"] = "NotAnIRF"
    with pytest.raises(ValueError, match="import the module that defines it"):
        PatternRefinement.model_validate(dumped)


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
    peak = SquarePeak(
        amplitude=Parameter(2.0, refine=False), centre=Parameter(1.0, refine=False)
    )
    assert peak.calculate(np.array([0.995, 1.0, 1.5])).tolist() == [2.0, 2.0, 0.0]
