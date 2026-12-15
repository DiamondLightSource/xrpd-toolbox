"""Refinable atoms (positions, occupancies, anisotropic U) with site-symmetry
constraints, and the Sycos/Sysin and microstructure corrections"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import Parameter, ScatteringData
from xrpd_toolbox.fit_engine.atom import Atom, Atoms
from xrpd_toolbox.fit_engine.background import ChebyshevBackground
from xrpd_toolbox.fit_engine.crystal_structure import Phases, Structure
from xrpd_toolbox.fit_engine.lattice import CubicLattice
from xrpd_toolbox.fit_engine.peak_shape_functions import TCHZ
from xrpd_toolbox.fit_engine.profile_corrections import (
    Microstructure,
    SystematicShifts,
)
from xrpd_toolbox.fit_engine.rietveld import ReitveldRefinement

CIF_DIR = Path(__file__).parent.parent / "cifs"


def cubic(xyz, u_aniso=None, spacegroup="Pm-3m") -> Structure:
    """Si atoms at xyz, each with u_aniso"""
    return Structure(
        spacegroup=spacegroup,
        lattice=CubicLattice(a=4.0),
        atoms=Atoms(
            Atom(label=f"A{i}", element="Si", x=x, y=y, z=z, u_aniso=u_aniso)
            for i, (x, y, z) in enumerate(xyz)
        ),
    )


def free(parameters) -> list[bool]:
    return [p.expr is None for p in parameters]


def xyz(atom: Atom) -> list[Parameter]:
    return [atom.x, atom.y, atom.z]


def test_atoms_are_fixed_parameters():
    atoms = Structure.load_from_cif(CIF_DIR / "CeO2.cif").atoms
    assert len(atoms) == 2
    for atom in atoms:
        for parameter in (*xyz(atom), atom.occupancy, atom.b_iso):
            assert not parameter.refine
        assert atom.occupancy.bounds == [0, 1]


def test_a_fixed_site_is_fixed():
    """Ce at 0, 0, 0 and O at 1/4, 1/4, 1/4 in Fm-3m: nothing to refine"""
    structure = Structure.load_from_cif(CIF_DIR / "CeO2.cif")
    assert not any(free(xyz(structure.atoms[0]) + xyz(structure.atoms[1])))
    np.testing.assert_allclose(structure.positions, [[0, 0, 0], [0.25] * 3])


def test_lab6_boron_keeps_x():
    """B at x, 1/2, 1/2"""
    boron = Structure.load_from_cif(CIF_DIR / "Lab6.cif").atoms[1]
    assert free(xyz(boron)) == [True, False, False]


def test_dependent_coordinates_follow_the_free_one():
    """x, x, x (site 3m in Pm-3m)"""
    structure = cubic([[0.2, 0.2, 0.2]])
    atom = structure.atoms[0]
    assert free(xyz(atom)) == [True, False, False]
    atom.x.value = 0.3
    structure.apply_constraints()
    np.testing.assert_allclose(atom.xyz, [0.3, 0.3, 0.3])


def test_a_general_position_is_free():
    structure = cubic([[0.1, 0.2, 0.35]], spacegroup="P1")
    assert free(xyz(structure.atoms[0])) == [True, True, True]


def test_atoms_refine_one_kind_of_parameter_of_every_atom():
    """LaB6: La at 0, 0, 0 and B at x, 1/2, 1/2"""
    atoms = Structure.load_from_cif(CIF_DIR / "Lab6.cif").atoms
    lanthanum, boron = atoms

    atoms.refine_xyz()
    # only the coordinates the site symmetry leaves free
    assert [p.refine for p in xyz(lanthanum)] == [False, False, False]
    assert [p.refine for p in xyz(boron)] == [True, False, False]
    assert not any(atom.b_iso.refine or atom.occupancy.refine for atom in atoms)

    atoms.refine_b_isos()
    atoms.refine_occupancies()
    assert all(atom.b_iso.refine and atom.occupancy.refine for atom in atoms)

    atoms.refine_xyz(False)
    assert not boron.x.refine

    # La's site (m-3m) makes U isotropic: only U11 is free
    lanthanum.u_aniso = [0.01, 0.01, 0.01, 0, 0, 0]
    atoms.refine_u_aniso()
    u_aniso = lanthanum.u_aniso
    assert u_aniso is not None
    assert [p.refine for p in u_aniso] == [True] + [False] * 5


def test_a_site_slightly_off_its_special_position_is_moved_onto_it():
    structure = cubic([[0.3333, 0.5, 0.5]], spacegroup="P6/mmm")
    np.testing.assert_allclose(structure.atoms[0].xyz[1:], [0.5, 0.5])


def test_constraints_are_saved():
    structure = cubic([[0.2, 0.2, 0.2]])
    loaded = Structure.model_validate(structure.model_dump())
    loaded.atoms[0].x.value = 0.3
    loaded.apply_constraints()
    np.testing.assert_allclose(loaded.atoms[0].xyz, [0.3, 0.3, 0.3])


def test_isotropic_u_is_b_iso():
    """U11 = U22 = U33 = U, B = 8 pi^2 U"""
    u = 0.01
    iso = cubic([[0.1, 0.2, 0.3]], spacegroup="P1")
    iso.atoms[0].b_iso.value = 8 * np.pi**2 * u
    aniso = cubic([[0.1, 0.2, 0.3]], u_aniso=[u, u, u, 0, 0, 0], spacegroup="P1")
    aniso.atoms[0].b_iso.value = 0
    np.testing.assert_allclose(
        aniso.calculate_reflections(0.8).intensities,
        iso.calculate_reflections(0.8).intensities,
        rtol=1e-10,
    )


def test_anisotropic_u_is_rotated_with_the_atom():
    """In P-1 x and -x are equivalent, so any U gives the same intensities as
    the P1 structure with both atoms and the same U"""
    u = [0.01, 0.02, 0.015, 0.003, -0.002, 0.001]
    p1 = cubic([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]], u, spacegroup="P1")
    p_1 = cubic([[0.1, 0.2, 0.3]], u, spacegroup="P-1")
    np.testing.assert_allclose(
        p_1.calculate_reflections(0.8).intensities,
        p1.calculate_reflections(0.8).intensities,
        rtol=1e-10,
    )


def test_an_atom_without_u_is_isotropic():
    """(as one with U = 0), whatever the others"""
    u = [0.01, 0.02, 0.015, 0.003, -0.002, 0.001]
    sites = [[0.1, 0.2, 0.3], [0.4, 0.1, 0.2]]
    mixed = cubic(sites, spacegroup="P1")
    mixed.atoms[0].u_aniso = u
    zero = cubic(sites, u_aniso=[0] * 6, spacegroup="P1")
    zero.atoms[0].u_aniso = u
    np.testing.assert_allclose(
        mixed.calculate_reflections(0.8).intensities,
        zero.calculate_reflections(0.8).intensities,
        rtol=1e-12,
    )


def test_u_follows_the_site_symmetry():
    """At 0, 0, 0 in Pm-3m U is isotropic: U11 = U22 = U33, no U12..."""
    structure = cubic([[0, 0, 0]], u_aniso=[0.01, 0.02, 0.03, 0.01, 0, 0])
    u = structure.atoms[0].u_aniso
    assert u is not None
    assert free(u) == [True, False, False, False, False, False]
    u[0].value = 0.05
    structure.apply_constraints()
    np.testing.assert_allclose(u.value, [0.05, 0.05, 0.05, 0, 0, 0], atol=1e-12)


def rietveld(*corrections) -> ReitveldRefinement:
    x = np.linspace(10, 60, 2001)
    y = 100 + 0.5 * x
    data = ScatteringData(
        title="test", x=x, y=y, x_unit="tth", wavelength=Parameter(0.8)
    )
    return ReitveldRefinement(
        data=data,
        phases=Phases.from_cif(CIF_DIR / "Lab6.cif"),
        background=ChebyshevBackground.estimate(x, y, degree=3),
        irf=TCHZ(),
        corrections=list(corrections),
    )


def test_systematic_shifts():
    correction = SystematicShifts(sycos=0.01, sysin=0.02)
    two_theta = np.array([20.0, 90.0])
    theta = np.radians(two_theta / 2)
    np.testing.assert_allclose(
        correction.correct_positions(two_theta),
        0.01 * np.cos(theta) + 0.02 * np.sin(2 * theta),
    )


def test_microstructure_broadens_the_peaks():
    plain = rietveld()
    plain.calculate_profile()
    broadened = rietveld(Microstructure(size=50, strain=1e-3))
    broadened.calculate_profile()
    assert plain.profile is not None and broadened.profile is not None
    before = plain.profile.phases[0].fwhm
    after = broadened.profile.phases[0].fwhm
    assert before is not None and after is not None
    assert np.all(after > before)


def test_microstructure_size_is_scherrer():
    """Lorentzian FWHM = K lambda / (L cos theta)"""
    model = rietveld(Microstructure(size=100, strain=0))
    model.calculate_profile()
    assert model.profile is not None
    phase = model.profile.phases[0]
    theta = np.radians(phase.bragg_two_theta / 2)
    np.testing.assert_allclose(
        phase.lorentzian_broadening,  # type: ignore[arg-type]
        np.degrees(0.9 * 0.8 / (1000 * np.cos(theta))),
    )
    np.testing.assert_allclose(phase.gaussian_broadening, 0)  # type: ignore[arg-type]


def peak_scale() -> float:
    """a phase scale giving peaks ~1000 over the background of 100"""
    plain = rietveld()
    plain.phases[0].scale.value = 1.0
    peaks = plain.calculate_profile() - plain.background.calculate(plain.data.x)
    return 1000 / peaks.max()


def test_a_free_coordinate_refines():
    """LaB6: B at x, 1/2, 1/2. The constrained coordinates stay put"""
    scale = peak_scale()
    truth = rietveld()
    truth.phases[0].scale.value = scale
    model = rietveld()
    model.phases[0].scale.value = scale
    model.data.y = truth.calculate_profile()
    boron = model.phases[0].structure.atoms[1]
    boron.x.value = 0.21
    model.refine_none()
    for parameter in xyz(boron):
        parameter.refine = True
    model.refine_model(verbose=False)
    np.testing.assert_allclose(boron.xyz, [0.19853, 0.5, 0.5], atol=1e-5)


@pytest.mark.parametrize("size", [20.0, 80.0])
def test_microstructure_size_refines(size):
    scale = peak_scale()
    truth = rietveld(Microstructure(size=size, strain=1e-4))
    truth.phases[0].scale.value = scale
    model = rietveld(Microstructure(size=200, strain=1e-4))
    model.phases[0].scale.value = scale
    model.data.y = truth.calculate_profile()
    model.refine_none()
    correction = model.corrections[0]
    model.refine_parameters(correction.size)  # type: ignore[attr-defined]
    model.refine_model(verbose=False)
    assert float(correction.size) == pytest.approx(size, rel=1e-4)  # type: ignore[attr-defined]


def test_u_aniso_is_read_from_the_cif():
    """LaB6 has an _atom_site_aniso loop: its atoms' displacement is there,
    not in b_iso"""
    lanthanum, boron = Structure.load_from_cif(CIF_DIR / "Lab6.cif").atoms
    assert lanthanum.u_aniso is not None and boron.u_aniso is not None
    np.testing.assert_allclose(lanthanum.u_aniso.value, [0.00338] * 3 + [0] * 3)
    np.testing.assert_allclose(boron.u_aniso.value, [0.00535] + [0] * 5)
    assert lanthanum.b_iso.value == boron.b_iso.value == 0


def test_a_cif_without_u_aniso_is_isotropic():
    for atom in Structure.load_from_cif(CIF_DIR / "CeO2.cif").atoms:
        assert atom.u_aniso is None


def test_u_set_later_follows_the_site_symmetry():
    structure = cubic([[0, 0, 0]])
    atom = structure.atoms[0]
    atom.u_aniso = [0.01, 0.02, 0.03, 0.01, 0, 0]
    u = atom.u_aniso
    assert u is not None
    assert free(u) == [True, False, False, False, False, False]
    np.testing.assert_allclose(u.value, [0.02, 0.02, 0.02, 0, 0, 0], atol=1e-12)


def test_constrained_u_is_saved_and_loaded(tmp_path):
    structure = cubic([[0.2, 0.2, 0.2]], u_aniso=[0.01, 0.01, 0.01, 0.002, 0.002, 0])
    path = tmp_path / "structure.toml"
    structure.save(path)
    loaded = Structure.load(path)
    u = loaded.atoms[0].u_aniso
    assert u is not None
    assert free(u) == free(structure.atoms[0].u_aniso)  # type: ignore[arg-type]
    np.testing.assert_allclose(u.value, structure.atoms[0].u_aniso.value)  # type: ignore[union-attr]


@pytest.mark.parametrize(
    "add",
    [
        lambda atoms, atom: atoms.append(atom),
        lambda atoms, atom: atoms.insert(0, atom),
        lambda atoms, atom: atoms.extend([atom]),
    ],
    ids=["append", "insert", "extend"],
)
def test_an_added_atom_is_constrained(add):
    """x, x, x (site 3m in Pm-3m)"""
    structure = cubic([[0.1, 0.2, 0.3]])
    atom = Atom(label="B", element="O", x=0.2, y=0.2, z=0.2)
    add(structure.atoms, atom)
    assert free(xyz(atom)) == [True, False, False]


def test_an_atom_added_to_a_copy_is_constrained():
    copied = deepcopy(cubic([[0.1, 0.2, 0.3]]))
    atom = Atom(label="B", element="O", x=0.2, y=0.2, z=0.2)
    copied.atoms.append(atom)
    assert free(xyz(atom)) == [True, False, False]


def test_every_hermann_mauguin_symbol_is_its_own_space_group():
    """eg. "P 21 21 21" is P212121, not P21212"""
    from xrpd_toolbox.fit_engine.symmetry import get_symmetry_tables

    table = get_symmetry_tables()
    for name, group in table.spacegroups.items():
        assert table[group.hermann_mauguin].spacegroup == name


def test_gdohco3_loads():
    """P 21 21 21, and ions without their own form factor (C4+)"""
    structure = Structure.load_from_cif(CIF_DIR / "GdOHCO3.cif")
    assert structure.spacegroup == "P212121"
    assert len(structure.calculate_reflections(1.5406).two_theta) > 0
