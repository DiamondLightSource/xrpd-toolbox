from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import ScatteringData
from xrpd_toolbox.fit_engine.crystal_structure import Phases, Structure
from xrpd_toolbox.fit_engine.intensity_corrections import (
    capillary_absorption,
    lorentz_factor,
    lorentz_polarisation,
    polarisation_factor,
)
from xrpd_toolbox.fit_engine.rietveld import ReitveldRefinement

SI = Path(__file__).resolve().parents[1] / "cifs" / "Si.cif"
THETA = np.radians(np.array([5.0, 20.0, 45.0, 60.0]))


def test_polarisation_factor():
    cos2 = np.cos(2 * THETA) ** 2
    np.testing.assert_allclose(polarisation_factor(THETA, 0.5), (1 + cos2) / 2)
    np.testing.assert_allclose(polarisation_factor(THETA, 1.0), 1.0)
    np.testing.assert_allclose(polarisation_factor(THETA, 0.0), cos2)


def test_lorentz_polarisation_is_the_product():
    np.testing.assert_allclose(
        lorentz_polarisation(THETA, 0.7),
        lorentz_factor(THETA) * polarisation_factor(THETA, 0.7),
    )


def test_capillary_absorption():
    np.testing.assert_allclose(capillary_absorption(THETA, 0.0), 1.0)

    transmission = capillary_absorption(THETA, 0.5)
    assert np.all((transmission > 0) & (transmission < 1))
    # absorption reduces low angles most
    assert np.all(np.diff(transmission) > 0)
    # Hewat's expansion at theta -> 0, muR = 0.5
    assert capillary_absorption(np.array([0.0]), 0.5)[0] == pytest.approx(
        np.exp(-1.7133 * 0.5 + 0.0927 * 0.25)
    )


def test_polarisation_only_applies_to_x_rays():
    structure = Structure.load_from_cif(SI)

    def intensities(radiation, polarisation):
        return structure.calculate_reflections(
            0.8, radiation=radiation, polarisation=polarisation
        )[3]

    assert not np.allclose(intensities("xray", 0.5), intensities("xray", 1.0))
    np.testing.assert_allclose(
        intensities("cw-neutron", 0.5), intensities("cw-neutron", 1.0)
    )


def make_model(**kwargs) -> ReitveldRefinement:
    x = np.linspace(10, 80, 7001)
    data = ScatteringData(
        title="test", x=x, y=np.ones_like(x), x_unit="tth", wavelength=0.8
    )
    return ReitveldRefinement(data=data, phases=Phases.from_cif(SI), **kwargs)


def test_displacement_shifts_peaks_by_cos_and_sin_two_theta():
    model = make_model()
    model.calculate_profile()
    assert model.profile is not None
    positions = model.profile.reflections[0].positions

    model.displacement_perpendicular = 0.01
    model.displacement_parallel = 0.02
    model.calculate_profile()
    assert model.profile is not None
    shifted = model.profile.reflections[0].positions

    two_theta = np.radians(positions)
    np.testing.assert_allclose(
        shifted - positions,
        0.01 * np.cos(two_theta) + 0.02 * np.sin(two_theta),
        atol=1e-9,
    )


def test_new_parameters_are_fixed_by_default_and_can_be_refined():
    model = make_model()
    refined = model.get_refinement_parameters()
    for name in [
        "displacement_perpendicular",
        "displacement_parallel",
        "polarisation",
        "mu_r",
        "phases[0].structure.atoms.b_iso[0]",
    ]:
        assert name not in refined
        model.get_param_by_path(name).refine = True

    assert {
        "displacement_perpendicular",
        "displacement_parallel",
        "polarisation",
        "mu_r",
        "phases[0].structure.atoms.b_iso[0]",
    } <= set(model.get_refinement_parameters())


def test_b_iso_is_a_non_negative_parameter_that_survives_save_and_load(tmp_path):
    model = make_model()
    b_iso = model.phases[0].structure.atoms.b_iso[0]
    assert b_iso.bounds == [0, np.inf]
    b_iso.value = 0.47
    b_iso.refine = True

    saved = tmp_path / "model.yaml"
    model.save(saved)
    reloaded = ReitveldRefinement.load(saved).phases[0].structure.atoms.b_iso[0]

    assert reloaded.value == pytest.approx(0.47)
    assert reloaded.refine is True


def test_b_iso_lowers_high_angle_intensities():
    model = make_model()
    model.calculate_profile()
    atoms = model.phases[0].structure.atoms

    def intensities(b):
        atoms.b_iso[0].value = b
        return model.phases[0].structure.calculate_reflections(0.8)[3]

    ratio = intensities(1.0) / intensities(0.0)
    assert np.all(np.diff(ratio) < 0)  # Debye-Waller: exp(-B s^2)
