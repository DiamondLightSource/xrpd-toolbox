from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.background import Background, LinearInterpolationBackground
from xrpd_toolbox.fit_engine.fit_statistics import calculate_rwp
from xrpd_toolbox.fit_engine.fitting_core import ScatteringData, refine_model
from xrpd_toolbox.fit_engine.pattern_refinement import PatternRefinement
from xrpd_toolbox.fit_engine.peak_shape_functions import (
    TCHZ,
    Cagloti,
    ExtendedCaglioti,
    ModifiedPearsonVII,
)
from xrpd_toolbox.fit_engine.phases import Phases, RietveldPhase
from xrpd_toolbox.utils.unit_conversion import beam_energy_to_wavelength

# Paths relative to this test file
TEST_DIR = Path(__file__).parent
REPO_ROOT = TEST_DIR.parent
CIF_DIR = REPO_ROOT / "cifs"
TEST_DATA_DIR = TEST_DIR / "data" / "i11"

# Data file - use test data directory
DATA_FILE = TEST_DATA_DIR / "1410696_summed_mythen3.xye"


def lattice_a(model: PatternRefinement) -> float:
    return float(model.phase_as(0, RietveldPhase).structure.lattice.a)


def rwp(model: PatternRefinement) -> float:
    y_calc = model.calculate_profile()
    return calculate_rwp(y_calc=y_calc, y_obs=model.data.y, y_obs_error=model.data.e)


@pytest.mark.skipif(
    not DATA_FILE.exists(),
    reason="Test data file not available (expected in local dev environment)",
)
def test_refine_silicon_save_reload_and_refine_again(tmp_path: Path):
    si_cif = CIF_DIR / "Si.cif"
    assert si_cif.exists(), f"CIF file not found: {si_cif}"

    beam_energy = 15
    wavelength = beam_energy_to_wavelength(beam_energy)

    data = ScatteringData.from_xye(
        str(DATA_FILE),
        x_unit="tth",
        radiation_type="xray",
        wavelength=Parameter(value=wavelength, refine=False),
    )

    background = LinearInterpolationBackground.estimate(data.x, data.y, points=5)

    model = PatternRefinement(
        data=data, background=background, phases=Phases.from_cif(si_cif)
    )

    assert isinstance(model.background, Background)
    model.background.refine_none()

    model.irf.refine_none()

    starting_rwp = rwp(model)
    model.refine_model(plot=False)
    refined_rwp = rwp(model)
    refined_profile = np.asarray(model.calculate_profile())
    refined_a = lattice_a(model)

    assert refined_rwp < starting_rwp
    assert refined_rwp < 0.5

    # Si is 5.4311 A, but the wavelength is the nominal 15 keV rather than a
    # refined one, so the lattice parameter soaks up the difference
    assert refined_a == pytest.approx(5.4311, abs=0.2)

    output_filepath = tmp_path / "refinement.yaml"
    model.save(output_filepath)

    loaded_refinement = PatternRefinement.load(output_filepath)

    # reloading should give back exactly the refined model
    assert lattice_a(loaded_refinement) == refined_a
    np.testing.assert_allclose(loaded_refinement.calculate_profile(), refined_profile)

    # it is already refined, so refining again shouldn't make the fit worse
    refine_model(loaded_refinement)

    assert rwp(loaded_refinement) <= refined_rwp + 1e-6


@pytest.mark.skipif(
    not DATA_FILE.exists(),
    reason="Test data file not available (expected in local dev environment)",
)
def test_profile_is_stored_and_saved(tmp_path: Path):
    data = ScatteringData.from_xye(
        DATA_FILE, x_unit="tth", radiation_type="xray", wavelength=0.8266
    ).trim_data(x_min=5)
    model = PatternRefinement(
        data=data,
        background=LinearInterpolationBackground.estimate(data.x, data.y),
        phases=Phases.from_cif(CIF_DIR / "Si.cif"),
    )
    assert model.profile is None
    assert model.rwp == np.inf
    assert model.goof == np.inf

    y_calc = model.calculate_profile()
    assert model.profile is not None
    np.testing.assert_array_equal(model.profile.intensity, y_calc)

    # GoF = Rwp / Rexp = sqrt(reduced chi-squared)
    assert model.goof == pytest.approx(model.rwp / model.rexp)
    assert model.goof == pytest.approx(np.sqrt(model.reduced_chi_squared))
    assert len(model.profile.reflections) == 1  # one per phase
    assert len(model.profile.reflections[0]) > 0
    peak_positions = model.peak_positions()
    assert peak_positions is not None
    assert np.all((peak_positions >= data.x.min()) & (peak_positions <= data.x.max()))

    saved = tmp_path / "model.json"
    model.save(saved)
    reloaded = PatternRefinement.load(saved)
    assert reloaded.profile is not None
    np.testing.assert_allclose(reloaded.profile.intensity, y_calc)


@pytest.mark.skipif(
    not DATA_FILE.exists(),
    reason="Test data file not available (expected in local dev environment)",
)
def test_two_phase_refinement(tmp_path: Path):
    data = ScatteringData.from_xye(
        DATA_FILE, x_unit="tth", radiation_type="xray", wavelength=0.8266
    ).trim_data(x_min=5)
    model = PatternRefinement(
        data=data,
        background=LinearInterpolationBackground.estimate(data.x, data.y),
        phases=Phases.from_cif(
            CIF_DIR / "Si.cif", CIF_DIR / "CeO2.cif", weight_fractions=[0.9, 0.1]
        ),
    )

    # the starting scales are fitted to the data, keeping the weight fractions
    np.testing.assert_allclose(model.weight_fractions, [0.9, 0.1])
    assert {
        "phases[0].scale",
        "phases[1].scale",
    } <= set(model.get_refinement_parameters())

    model.calculate_profile()
    assert model.profile is not None
    assert len(model.profile.reflections) == 2
    peak_positions = model.peak_positions()
    assert peak_positions is not None
    assert len(peak_positions) == sum(len(r) for r in model.profile.reflections)

    model.add_cif(CIF_DIR / "Si.cif", weight_fraction=0.5)
    assert len(model.phases) == 3
    np.testing.assert_allclose(model.weight_fractions, [0.45, 0.05, 0.5])

    saved = tmp_path / "model.json"
    model.save(saved)
    assert "weight_fractions" in saved.read_text()
    reloaded = PatternRefinement.load(saved)
    np.testing.assert_allclose(reloaded.weight_fractions, model.weight_fractions)


@pytest.mark.skipif(
    not DATA_FILE.exists(),
    reason="Test data file not available (expected in local dev environment)",
)
@pytest.mark.parametrize(
    "irf_cls", [Cagloti, ExtendedCaglioti, TCHZ, ModifiedPearsonVII]
)
def test_refine_silicon_with_other_peak_shapes(tmp_path: Path, irf_cls):
    data = ScatteringData.from_xye(
        DATA_FILE, x_unit="tth", radiation_type="xray", wavelength=0.8266
    ).trim_data(x_min=5)
    model = PatternRefinement(
        data=data,
        background=LinearInterpolationBackground.estimate(data.x, data.y),
        phases=Phases.from_cif(CIF_DIR / "Si.cif"),
        irf=irf_cls(),
    )
    starting_rwp = rwp(model)

    model.refine_model(plot=False, verbose=False)

    assert rwp(model) < starting_rwp
    assert np.isfinite(model.goof) and model.goof > 0
    assert type(model.irf) is irf_cls

    saved = tmp_path / "model.yaml"
    model.save(saved)
    assert type(PatternRefinement.load(saved).irf) is irf_cls
