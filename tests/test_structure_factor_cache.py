"""Reuse of the structure factors, reflection list and expanded atoms while
their inputs are unchanged (crystal_structure.reuse_if_unchanged)"""

from pathlib import Path

import numpy as np
import pytest

import xrpd_toolbox.fit_engine.crystal_structure as crystal_structure
from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.background import LinearInterpolationBackground
from xrpd_toolbox.fit_engine.crystal_structure import Structure
from xrpd_toolbox.fit_engine.lattice import LatticeParameter
from xrpd_toolbox.fit_engine.pattern_refinement import PatternRefinement
from xrpd_toolbox.fit_engine.phases import Phases, RietveldPhase
from xrpd_toolbox.fit_engine.radiation import SynchrotronXray
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData

CIF_DIR = Path(__file__).resolve().parents[1] / "cifs"


@pytest.fixture
def no_reuse(monkeypatch):
    """Recalculate the structure factors every time"""
    monkeypatch.setattr(crystal_structure, "_same_inputs", lambda *_: False)


def silicon() -> Structure:
    return Structure.load_from_cif(CIF_DIR / "Si.cif")


def assert_same_reflections(a, b):
    assert np.array_equal(a.two_theta, b.two_theta)
    assert np.array_equal(a.intensities, b.intensities)
    assert np.array_equal(a.structure_factors, b.structure_factors)


def test_structure_factors_are_reused_when_only_the_wavelength_changes():
    structure = silicon()
    structure.calculate_reflections(wavelength=0.8)
    first = structure._structure_factor_cache["result"]

    # a finite-difference step in the wavelength: the same reflections, so F
    # is unchanged, though the peak positions move
    reflections = structure.calculate_reflections(wavelength=0.8 * (1 + 1e-8))
    assert structure._structure_factor_cache["result"] is first
    assert not first.flags.writeable

    fresh = silicon().calculate_reflections(wavelength=0.8 * (1 + 1e-8))
    assert_same_reflections(reflections, fresh)


def test_a_large_wavelength_change_recalculates():
    # which reflections are in range changes, so F must be recalculated
    structure = silicon()
    structure.calculate_reflections(wavelength=0.8)
    first = structure._structure_factor_cache["result"]

    reflections = structure.calculate_reflections(wavelength=0.9)
    assert structure._structure_factor_cache["result"] is not first
    assert_same_reflections(reflections, silicon().calculate_reflections(0.9))


def set_lattice(structure: Structure):
    structure.lattice.a.value = float(structure.lattice.a) * 1.01  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "change",
    [
        # in place, as a refinement does
        lambda s: setattr(s.atoms[0].b_iso, "value", 1.5),
        set_lattice,
        lambda s: setattr(s.atoms[0].x, "value", float(s.atoms[0].x) + 0.01),
        lambda s: setattr(s.atoms[0].occupancy, "value", 0.5),
    ],
    ids=["b_iso", "lattice", "position", "occupancy"],
)
def test_changing_the_structure_is_never_hidden_by_the_cache(change):
    structure = silicon()
    before = structure.calculate_reflections(wavelength=0.8)

    change(structure)
    cached = structure.calculate_reflections(wavelength=0.8)

    changed = silicon()
    change(changed)
    assert_same_reflections(cached, changed.calculate_reflections(wavelength=0.8))
    assert not np.array_equal(cached.intensities, before.intensities) or not (
        np.array_equal(cached.two_theta, before.two_theta)
    )


def refined_silicon() -> PatternRefinement:
    x = np.linspace(10, 60, 3001)
    y = 100 + 0.5 * x
    model = PatternRefinement(
        data=ScatteringData(
            title="t",
            x=x,
            y=y,
            x_unit="tth",
            radiation=SynchrotronXray.from_wavelength(0.8),
        ),
        phases=Phases.from_cif(CIF_DIR / "Si.cif"),
        background=LinearInterpolationBackground.estimate(x, y, points=4),
    )
    # data from a slightly different structure, then refine the parameters
    # that change F (B_iso, the lattice) with ones that don't
    b_iso = model.phase_as(0, RietveldPhase).structure.atoms[0].b_iso
    b_iso.value = 0.8
    model.data.y = np.asarray(model.calculate_profile()) + 0
    b_iso.value = 0.4

    structure = model.phase_as(0, RietveldPhase).structure
    model.refine_only(
        structure.lattice.a,
        model.phase_as(0, RietveldPhase).scale,
        model.zero_offset,
        b_iso,
    )
    model.refine_model(verbose=False, max_nfev=30)
    return model


def test_a_refinement_is_identical_with_and_without_reuse(request):
    cached = refined_silicon()
    request.getfixturevalue("no_reuse")
    recalculated = refined_silicon()

    assert (
        cached.get_refinement_parameters() == recalculated.get_refinement_parameters()
    )
    assert np.array_equal(cached.calculate_profile(), recalculated.calculate_profile())
    assert cached.phase_as(0, RietveldPhase).structure.atoms[
        0
    ].b_iso.value == pytest.approx(0.8, rel=1e-3)


# the reflection list (positions, hkl, merging into peaks) and the expanded
# atoms are reused in the same way, see reuse_if_unchanged


def test_reflections_are_reused_until_the_wavelength_or_lattice_changes():
    structure = silicon()
    structure.calculate_reflections(wavelength=0.8)
    geometry = structure._reflection_cache["result"]

    # an atom change leaves the reflection list alone, but not the atoms
    atoms = structure._atom_cache["result"]
    structure.atoms[0].b_iso.value = 1.2
    structure.calculate_reflections(wavelength=0.8)
    assert structure._reflection_cache["result"] is geometry
    assert structure._atom_cache["result"] is not atoms

    # any change in the wavelength or the lattice rebuilds it
    structure.calculate_reflections(wavelength=0.8 * (1 + 1e-12))
    assert structure._reflection_cache["result"] is not geometry
    geometry = structure._reflection_cache["result"]
    set_lattice(structure)
    structure.calculate_reflections(wavelength=0.8 * (1 + 1e-12))
    assert structure._reflection_cache["result"] is not geometry


def test_shared_results_cannot_be_changed_by_a_caller():
    structure = silicon()
    reflections = structure.calculate_reflections(wavelength=0.8)
    with pytest.raises(ValueError, match="read-only"):
        reflections.two_theta[0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        reflections.hkl[0][0, 0] = 9
    reflections.hkl.clear()  # the caller's own list
    assert len(structure.calculate_reflections(wavelength=0.8).hkl) > 0


def low_symmetry_structures() -> dict[str, Structure]:
    from xrpd_toolbox.fit_engine.atom import Atom, Atoms
    from xrpd_toolbox.fit_engine.lattice import HexagonalLattice, MonoclinicLattice

    def atoms(elements, xyz):
        return Atoms(
            Atom(
                label=f"{e}{i}",
                element=e,
                x=Parameter(x, refine=False),
                y=Parameter(y, refine=False),
                z=Parameter(z, refine=False),
            )
            for i, (e, (x, y, z)) in enumerate(zip(elements, xyz, strict=True))
        )

    return {
        "P21/c": Structure(
            spacegroup="P21/c",
            lattice=MonoclinicLattice(
                a=LatticeParameter(5.1),
                b=LatticeParameter(6.2),
                c=LatticeParameter(7.3),
                beta=Parameter(101.0, refine=False),
            ),
            atoms=atoms(["Zr", "O"], [[0.27, 0.04, 0.21], [0.07, 0.33, 0.34]]),
        ),
        "P63/mmc": Structure(
            spacegroup="P63/mmc",
            lattice=HexagonalLattice(a=LatticeParameter(3.2), c=LatticeParameter(5.2)),
            atoms=atoms(["Mg"], [[1 / 3, 2 / 3, 0.25]]),
        ),
    }


@pytest.mark.parametrize("name", ["P21/c", "P63/mmc"])
@pytest.mark.parametrize("multiplicity_method", [False, True])
def test_reused_reflections_equal_recalculated_ones(
    name, multiplicity_method, monkeypatch
):
    def calculate(structure: Structure):
        results = []
        for wavelength in (0.8, 0.8, 1.2, 1.2):
            results.append(
                structure.calculate_reflections(
                    wavelength, multiplicity_method=multiplicity_method
                )
            )
        structure.atoms[0].b_iso.value = 0.9
        results.append(
            structure.calculate_reflections(
                1.2, multiplicity_method=multiplicity_method
            )
        )
        return results

    reused = calculate(low_symmetry_structures()[name])
    monkeypatch.setattr(crystal_structure, "_same_inputs", lambda *_: False)
    recalculated = calculate(low_symmetry_structures()[name])

    for a, b in zip(reused, recalculated, strict=True):
        assert np.array_equal(a.two_theta, b.two_theta)
        assert np.array_equal(a.intensities, b.intensities)
        assert np.array_equal(a.multiplicities, b.multiplicities)
        assert all(np.array_equal(p, q) for p, q in zip(a.hkl, b.hkl, strict=True))
