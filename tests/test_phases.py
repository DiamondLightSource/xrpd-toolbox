from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.atom import Atom
from xrpd_toolbox.fit_engine.fitting_core import RefinementBaseModel
from xrpd_toolbox.fit_engine.phases import HklPhase, Phases, RietveldPhase

CIF_DIR = Path(__file__).resolve().parents[1] / "cifs"
SI = CIF_DIR / "Si.cif"
CEO2 = CIF_DIR / "CeO2.cif"


def test_phases_from_cif_with_fractions():
    phases = Phases.from_cif(SI, CEO2, weight_fractions=[0.7, 0.3])

    assert len(phases) == 2
    assert all(isinstance(p.scale, Parameter) for p in phases.of_type(RietveldPhase))
    np.testing.assert_allclose(phases.weight_fractions, [0.7, 0.3])


def test_phases_from_cif_defaults_to_equal_fractions():
    phases = Phases.from_cif(SI, CEO2)
    np.testing.assert_allclose(phases.weight_fractions, [0.5, 0.5])


def test_phases_from_cif_rejects_mismatched_fractions():
    with pytest.raises(ValueError):
        Phases.from_cif(SI, CEO2, weight_fractions=[1.0])


def test_each_phase_has_its_own_fraction_parameter():
    si, ceo2 = Phases.from_cif(SI, CEO2).of_type(RietveldPhase)
    assert si.scale is not ceo2.scale
    assert RietveldPhase.from_cif(SI).scale is not RietveldPhase.from_cif(SI).scale


class Sample(RefinementBaseModel):
    """A model holding phases, as PatternRefinement does"""

    phases: Phases


def test_refine_none_and_refine_all_act_on_every_phase():
    phases = Phases.from_cif(SI, CEO2)

    phases.refine_none()
    assert all(phase.get_refinement_parameters() == {} for phase in phases)

    for phase in phases.of_type(RietveldPhase):
        phase.refine_parameters(phase.scale)
    assert all(set(phase.get_refinement_parameters()) == {"scale"} for phase in phases)

    phases.refine_all()
    for phase in phases.of_type(RietveldPhase):
        phase.fix_parameters(phase.scale)
    for phase in phases:
        refined = phase.get_refinement_parameters()
        assert "scale" not in refined
        assert "structure.lattice.a" in refined


def test_parameter_paths_index_the_phases_directly():
    sample = Sample(phases=Phases.from_cif(SI, CEO2))
    sample.refine_only(
        sample.phases.scales,
        [phase.structure.lattice.a for phase in sample.phases.of_type(RietveldPhase)],
    )

    assert set(sample.get_refinement_parameters()) == {
        "phases[0].scale",
        "phases[0].structure.lattice.a",
        "phases[1].scale",
        "phases[1].structure.lattice.a",
    }
    assert (
        sample.resolve_path("phases[1].scale")
        is sample.phases.get_phase(1, RietveldPhase).scale
    )


def test_add_cif_and_get_phase_by_name_or_index():
    phases = Phases.from_cif(SI)
    added = phases.add_cif(CEO2, weight_fraction=0.75)

    assert len(phases) == 2
    assert phases.get_phase(1, RietveldPhase) is added
    assert added.name == "CeO2"  # no name in the cif, so the file name is used
    assert phases.get_phase("CeO2", RietveldPhase) is added
    np.testing.assert_allclose(phases.weight_fractions, [0.25, 0.75])

    with pytest.raises(KeyError):
        phases.get_phase("not a phase", RietveldPhase)
    with pytest.raises(TypeError, match="is a RietveldPhase, not a HklPhase"):
        phases.get_phase(0, HklPhase)


@pytest.mark.parametrize("extension", [".json", ".toml", ".yaml"])
def test_phases_save_and_load(tmp_path, extension):
    sample = Sample(phases=Phases.from_cif(SI, CEO2, weight_fractions=[0.7, 0.3]))
    sample.phases.get_phase(1, RietveldPhase).scale.refine = False

    assert isinstance(sample.model_dump()["phases"], list)

    saved = tmp_path / f"sample{extension}"
    sample.save(saved)
    loaded = Sample.load(saved).phases

    assert isinstance(loaded, Phases)
    assert len(loaded) == 2
    assert [p.name for p in loaded] == [p.name for p in sample.phases]
    np.testing.assert_allclose(loaded.weight_fractions, [0.7, 0.3])
    si, ceo2 = loaded.of_type(RietveldPhase)
    assert si.scale.refine is True
    assert ceo2.scale.refine is False


LAB6 = CIF_DIR / "Lab6.cif"
TUNGSTEN = CIF_DIR / "Tungsten.cif"


@pytest.mark.parametrize(
    "cif, z_times_m",
    [
        (SI, 8 * 28.0855),
        (CEO2, 4 * (140.116 + 2 * 15.999)),
        (LAB6, 138.905 + 6 * 10.81),
        (TUNGSTEN, 2 * 183.84),
    ],
)
def test_cell_mass_is_z_times_formula_mass(cif, z_times_m):
    assert RietveldPhase.from_cif(cif).structure.cell_mass == pytest.approx(
        z_times_m, rel=1e-3
    )


def test_cell_mass_follows_occupancy():
    phase = RietveldPhase.from_cif(SI)
    full = phase.structure.cell_mass
    phase.structure.atoms[0].occupancy.value *= 0.5
    assert phase.structure.cell_mass == pytest.approx(full / 2)


def test_mixed_occupancy_site_keeps_both_elements():
    """Two elements sharing a site must both be in the expanded cell"""
    structure = RietveldPhase.from_cif(SI).structure
    silicon = structure.atoms[0]
    silicon.occupancy.set_value(0.5)
    x, y, z = silicon.xyz
    germanium = Atom(
        label="Ge1",
        element="Ge",
        x=Parameter(x, refine=False),
        y=Parameter(y, refine=False),
        z=Parameter(z, refine=False),
        occupancy=Parameter(0.5, refine=False),
    )
    structure.atoms.append(germanium)

    assert structure.cell_mass == pytest.approx(8 * 0.5 * (28.0855 + 72.630), rel=1e-3)


def test_weight_fractions_of_the_same_phase_follow_the_scale():
    phases = Phases.from_cif(SI, SI)
    first, second = phases.of_type(RietveldPhase)
    first.scale.set_value(1.0)
    second.scale.set_value(3.0)
    np.testing.assert_allclose(phases.weight_fractions, [0.25, 0.75])


def test_weight_fractions_use_zmv():
    phases = Phases.from_cif(SI, CEO2)
    si, ceo2 = phases.of_type(RietveldPhase)
    si.scale.set_value(2.0)
    ceo2.scale.set_value(1.0)

    si_zmv = si.zmv
    ceo2_zmv = ceo2.zmv
    expected_si = 2 * si_zmv / (2 * si_zmv + ceo2_zmv)

    np.testing.assert_allclose(phases.weight_fractions, [expected_si, 1 - expected_si])
    assert si_zmv == pytest.approx(si.structure.cell_mass * si.structure.volume)


def test_scales_set_from_weight_fractions_are_inversely_proportional_to_zmv():
    si, ceo2 = Phases.from_cif(SI, CEO2, weight_fractions=[0.5, 0.5]).of_type(
        RietveldPhase
    )
    assert float(si.scale) / float(ceo2.scale) == pytest.approx(ceo2.zmv / si.zmv)


def test_add_cif_rejects_impossible_weight_fraction():
    phases = Phases.from_cif(SI)
    with pytest.raises(ValueError):
        phases.add_cif(CEO2, weight_fraction=1.0)


def test_an_hkl_phase_has_no_weight_fraction():
    """Only a RietveldPhase has a mass: the fractions are among them"""
    phases = Phases.from_cif(SI, CEO2, weight_fractions=[0.7, 0.3])
    phases.insert(1, HklPhase.from_cell("P 21 21 21", 7.03, 4.86, 8.47))
    np.testing.assert_allclose(phases.weight_fractions, [0.7, np.nan, 0.3])
    assert phases.scales == [p.scale for p in phases.of_type(RietveldPhase)]


@pytest.mark.parametrize("extension", [".json", ".toml", ".yaml"])
def test_mixed_phases_save_and_load(tmp_path, extension):
    phases = Phases.from_cif(SI)
    phases.append(HklPhase.from_cell("Fd-3m", 5.41, method="pawley"))
    sample = Sample(phases=phases)

    saved = tmp_path / f"sample{extension}"
    sample.save(saved)
    loaded = Sample.load(saved).phases

    assert [type(p) for p in loaded] == [RietveldPhase, HklPhase]
    assert loaded.get_phase(1, HklPhase).method == "pawley"
