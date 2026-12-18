"""Refinable atoms (positions, occupancies, anisotropic U) with site-symmetry
constraints, and the Sycos/Sysin and microstructure corrections"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import Parameter, ParameterArray
from xrpd_toolbox.fit_engine.atom import Atom, Atoms
from xrpd_toolbox.fit_engine.background import ChebyshevBackground
from xrpd_toolbox.fit_engine.crystal_structure import Structure
from xrpd_toolbox.fit_engine.lattice import CubicLattice, LatticeParameter
from xrpd_toolbox.fit_engine.pattern_refinement import PatternRefinement
from xrpd_toolbox.fit_engine.peak_shape_functions import TCHZ
from xrpd_toolbox.fit_engine.phases import HklPhase, Phases, RietveldPhase
from xrpd_toolbox.fit_engine.profile_corrections import (
    Microstructure,
    SystematicShifts,
)
from xrpd_toolbox.fit_engine.radiation import SynchrotronXray
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData
from xrpd_toolbox.utils.cif_reader import read_b_iso

CIF_DIR = Path(__file__).parent.parent / "cifs"


def cubic(xyz, u_aniso=None, spacegroup="Pm-3m") -> Structure:
    """Si atoms at xyz, each with u_aniso"""
    return Structure(
        spacegroup=spacegroup,
        lattice=CubicLattice(a=LatticeParameter(4.0)),
        atoms=Atoms(
            Atom(
                label=f"A{i}",
                element="Si",
                x=Parameter(x, refine=False),
                y=Parameter(y, refine=False),
                z=Parameter(z, refine=False),
                u_aniso=None
                if u_aniso is None
                else ParameterArray.from_array(u_aniso, refine=False),
            )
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
    lanthanum.u_aniso = ParameterArray.from_array(
        [0.01, 0.01, 0.01, 0, 0, 0], refine=False
    )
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
    mixed.atoms[0].u_aniso = ParameterArray.from_array(u, refine=False)
    zero = cubic(sites, u_aniso=[0] * 6, spacegroup="P1")
    zero.atoms[0].u_aniso = ParameterArray.from_array(u, refine=False)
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


def rietveld(*corrections) -> PatternRefinement:
    x = np.linspace(10, 60, 2001)
    y = 100 + 0.5 * x
    data = ScatteringData(
        title="test",
        x=x,
        y=y,
        x_unit="tth",
        radiation=SynchrotronXray.from_wavelength(0.8),
    )
    return PatternRefinement(
        data=data,
        phases=Phases.from_cif(CIF_DIR / "Lab6.cif"),
        background=ChebyshevBackground.estimate(x, y, degree=3),
        irf=TCHZ(),
        corrections=list(corrections),
    )


def test_systematic_shifts():
    correction = SystematicShifts(
        sycos=Parameter(0.01, refine=False), sysin=Parameter(0.02, refine=False)
    )
    two_theta = np.array([20.0, 90.0])
    theta = np.radians(two_theta / 2)
    np.testing.assert_allclose(
        correction.correct_positions(two_theta),
        0.01 * np.cos(theta) + 0.02 * np.sin(2 * theta),
    )


def test_microstructure_broadens_the_peaks():
    plain = rietveld()
    plain.calculate_profile()
    broadened = rietveld(
        Microstructure(
            size=Parameter(50, refine=False, bounds=[1, np.inf]),
            strain=Parameter(1e-3, refine=False, bounds=[0, np.inf]),
        )
    )
    broadened.calculate_profile()
    assert plain.profile is not None and broadened.profile is not None
    before = plain.profile.phases[0].peak_fwhm
    after = broadened.profile.phases[0].peak_fwhm
    assert before is not None and after is not None
    assert np.all(after > before)


def test_microstructure_size_is_scherrer():
    """Lorentzian FWHM = K lambda / (L cos theta)"""
    model = rietveld(
        Microstructure(
            size=Parameter(100, refine=False, bounds=[1, np.inf]),
            strain=Parameter(0, refine=False, bounds=[0, np.inf]),
        )
    )
    model.calculate_profile()
    assert model.profile is not None
    phase = model.profile.phases[0]
    theta = np.radians(phase.bragg_two_theta / 2)
    np.testing.assert_allclose(
        phase.lorentzian_broadening,  # type: ignore[arg-type]
        np.degrees(0.9 * 0.8 / (1000 * np.cos(theta))),
    )
    np.testing.assert_allclose(phase.gaussian_broadening, 0)  # type: ignore[arg-type]


def hexagonal(*corrections) -> PatternRefinement:
    """A hexagonal phase (c the unique axis): peaks 00l, hk0 and between"""
    x = np.linspace(10, 80, 3501)
    data = ScatteringData(
        title="test",
        x=x,
        y=100 + 0 * x,
        radiation=SynchrotronXray.from_wavelength(0.8),
    )
    model = PatternRefinement(
        data=data,
        phases=Phases([HklPhase.from_cell("P6/mmm", 3.0, c=5.0, gamma=120)]),
        irf=TCHZ(),
        corrections=list(corrections),
    )
    model.calculate_profile()
    return model


def size(value: float) -> Parameter:
    return Parameter(value, refine=False, bounds=[1, np.inf])


def no_strain() -> Parameter:
    return Parameter(0, refine=False, bounds=[0, 1])


def test_a_uniaxial_size_is_scherrer_along_and_across_its_axis():
    """00l see size_along_axis, hk0 size, the others between"""
    model = hexagonal(
        Microstructure(size=size(200), size_along_axis=size(20), strain=no_strain())
    )
    assert model.profile is not None
    phase = model.profile.phases[0]
    theta = np.radians(phase.bragg_two_theta / 2)
    broadening = np.asarray(phase.lorentzian_broadening)
    l_only = np.array([np.all(h[:, :2] == 0) for h in phase.hkl])
    hk_only = np.array([np.all(h[:, 2] == 0) for h in phase.hkl])
    assert l_only.any() and hk_only.any() and (~l_only & ~hk_only).any()

    def scherrer(size_nm):
        return np.degrees(0.9 * 0.8 / (10 * size_nm * np.cos(theta)))

    np.testing.assert_allclose(broadening[l_only], scherrer(20)[l_only])
    np.testing.assert_allclose(broadening[hk_only], scherrer(200)[hk_only])
    between = ~l_only & ~hk_only
    assert np.all(broadening[between] < scherrer(20)[between])
    assert np.all(broadening[between] > scherrer(200)[between])


def test_equal_uniaxial_sizes_are_the_isotropic_size():
    uniaxial = hexagonal(
        Microstructure(size=size(50), size_along_axis=size(50), strain=no_strain())
    )
    isotropic = hexagonal(Microstructure(size=size(50), strain=no_strain()))
    assert uniaxial.profile is not None and isotropic.profile is not None
    np.testing.assert_allclose(
        np.asarray(uniaxial.profile.phases[0].lorentzian_broadening),
        np.asarray(isotropic.profile.phases[0].lorentzian_broadening),
    )


def test_uniaxial_sizes_refine():
    truth = hexagonal(
        Microstructure(size=size(80), size_along_axis=size(30), strain=no_strain())
    )
    model = hexagonal(
        Microstructure(size=size(100), size_along_axis=size(100), strain=no_strain())
    )
    model.data.y = truth.calculate_profile()
    phase = model.phase_as(0, HklPhase)
    truth_phase = truth.phase_as(0, HklPhase)
    assert phase.intensities is not None and truth_phase.intensities is not None
    phase.intensities.value[:] = truth_phase.intensities.value
    correction = model.get_correction(Microstructure)
    assert correction.size_along_axis is not None
    model.refine_only(correction.size, correction.size_along_axis)

    model.refine_model(verbose=False)

    assert float(correction.size) == pytest.approx(80, rel=1e-4)
    assert float(correction.size_along_axis) == pytest.approx(30, rel=1e-4)


def test_a_uniaxial_strain_is_along_and_across_its_axis():
    """Gaussian 4 strain tan(theta): 00l see strain_along_axis, hk0 strain,
    the others between"""
    model = hexagonal(
        Microstructure(
            size=size(1e6),
            strain=Parameter(1e-3, refine=False, bounds=[0, 1]),
            strain_along_axis=Parameter(4e-3, refine=False, bounds=[0, 1]),
        )
    )
    assert model.profile is not None
    phase = model.profile.phases[0]
    tan_theta = np.tan(np.radians(phase.bragg_two_theta / 2))
    broadening = np.asarray(phase.gaussian_broadening)
    l_only = np.array([np.all(h[:, :2] == 0) for h in phase.hkl])
    hk_only = np.array([np.all(h[:, 2] == 0) for h in phase.hkl])
    between = ~l_only & ~hk_only

    def width(strain):
        return np.degrees(4 * strain * tan_theta)

    np.testing.assert_allclose(broadening[l_only], width(4e-3)[l_only])
    np.testing.assert_allclose(broadening[hk_only], width(1e-3)[hk_only])
    assert np.all(broadening[between] < width(4e-3)[between])
    assert np.all(broadening[between] > width(1e-3)[between])


def test_equal_uniaxial_strains_are_the_isotropic_strain():
    strain = Parameter(2e-3, refine=False, bounds=[0, 1])
    uniaxial = hexagonal(
        Microstructure(size=size(50), strain=strain, strain_along_axis=strain)
    )
    isotropic = hexagonal(Microstructure(size=size(50), strain=strain))
    assert uniaxial.profile is not None and isotropic.profile is not None
    np.testing.assert_allclose(
        np.asarray(uniaxial.profile.phases[0].gaussian_broadening),
        np.asarray(isotropic.profile.phases[0].gaussian_broadening),
    )


def test_uniaxial_strains_refine():
    def model_with(strain: float, along: float) -> PatternRefinement:
        return hexagonal(
            Microstructure(
                size=size(1e6),
                strain=Parameter(strain, bounds=[0, 1]),
                strain_along_axis=Parameter(along, bounds=[0, 1]),
            )
        )

    truth = model_with(1e-3, 3e-3)
    model = model_with(2e-3, 2e-3)
    model.data.y = truth.calculate_profile()
    phase = model.phase_as(0, HklPhase)
    truth_phase = truth.phase_as(0, HklPhase)
    assert phase.intensities is not None and truth_phase.intensities is not None
    phase.intensities.value[:] = truth_phase.intensities.value
    correction = model.get_correction(Microstructure)
    assert correction.strain_along_axis is not None
    model.refine_only(correction.strain, correction.strain_along_axis)

    model.refine_model(verbose=False)

    assert float(correction.strain) == pytest.approx(1e-3, rel=1e-4)
    assert float(correction.strain_along_axis) == pytest.approx(3e-3, rel=1e-4)


def peak_scale() -> float:
    """a phase scale giving peaks ~1000 over the background of 100"""
    plain = rietveld()
    plain.phase_as(0, RietveldPhase).scale.value = 1.0
    peaks = plain.calculate_profile() - plain.background.calculate(plain.data.x)
    return 1000 / peaks.max()


def test_a_free_coordinate_refines():
    """LaB6: B at x, 1/2, 1/2. The constrained coordinates stay put"""
    scale = peak_scale()
    truth = rietveld()
    truth.phase_as(0, RietveldPhase).scale.value = scale
    model = rietveld()
    model.phase_as(0, RietveldPhase).scale.value = scale
    model.data.y = truth.calculate_profile()
    boron = model.phase_as(0, RietveldPhase).structure.atoms[1]
    boron.x.value = 0.21
    model.refine_none()
    for parameter in xyz(boron):
        parameter.refine = True
    model.refine_model(verbose=False)
    np.testing.assert_allclose(boron.xyz, [0.19853, 0.5, 0.5], atol=1e-5)


@pytest.mark.parametrize("size", [20.0, 80.0])
def test_microstructure_size_refines(size):
    scale = peak_scale()
    truth = rietveld(
        Microstructure(
            size=Parameter(size, refine=False, bounds=[1, np.inf]),
            strain=Parameter(1e-4, refine=False, bounds=[0, np.inf]),
        )
    )
    truth.phase_as(0, RietveldPhase).scale.value = scale
    model = rietveld(
        Microstructure(
            size=Parameter(200, refine=False, bounds=[1, np.inf]),
            strain=Parameter(1e-4, refine=False, bounds=[0, np.inf]),
        )
    )
    model.phase_as(0, RietveldPhase).scale.value = scale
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
    atom.u_aniso = ParameterArray.from_array(
        [0.01, 0.02, 0.03, 0.01, 0, 0], refine=False
    )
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
    atom = Atom(
        label="B",
        element="O",
        x=Parameter(0.2, refine=False),
        y=Parameter(0.2, refine=False),
        z=Parameter(0.2, refine=False),
    )
    add(structure.atoms, atom)
    assert free(xyz(atom)) == [True, False, False]


def test_an_atom_added_to_a_copy_is_constrained():
    copied = deepcopy(cubic([[0.1, 0.2, 0.3]]))
    atom = Atom(
        label="B",
        element="O",
        x=Parameter(0.2, refine=False),
        y=Parameter(0.2, refine=False),
        z=Parameter(0.2, refine=False),
    )
    copied.atoms.append(atom)
    assert free(xyz(atom)) == [True, False, False]


def test_every_hermann_mauguin_symbol_is_its_own_space_group():
    """eg. "P 21 21 21" is P212121, not P21212"""
    from xrpd_toolbox.fit_engine.symmetry import get_symmetry_tables

    table = get_symmetry_tables()
    for name, group in table.spacegroups.items():
        assert table[group.hermann_mauguin].spacegroup == name


def test_gdohco3_loads():
    """P 21 21 21, ions without their own form factor (C4+), and a B column
    that holds U (from ICSD)"""
    with pytest.warns(UserWarning, match="reading them as U"):
        structure = Structure.load_from_cif(CIF_DIR / "GdOHCO3.cif")
    assert structure.spacegroup == "P212121"
    assert len(structure.calculate_reflections(1.5406).two_theta) > 0
    assert float(structure.atoms[0].b_iso) == pytest.approx(8 * np.pi**2 * 0.00813)


@pytest.mark.parametrize(
    "block, b_iso",
    [
        ({"_atom_site_B_iso_or_equiv": ["0.5", "1.2(1)"]}, [0.5, 1.2]),
        (
            {"_atom_site_U_iso_or_equiv": ["0.01", "0.02"]},
            [0.08 * np.pi**2, 0.16 * np.pi**2],
        ),
        ({}, [0.5, 0.5]),
        ({"_atom_site_B_iso_or_equiv": ["0", "0"]}, [0, 0]),  # not U-sized
    ],
)
def test_isotropic_displacements_are_read_as_b(block, b_iso):
    np.testing.assert_allclose(read_b_iso(block, 2), b_iso)
