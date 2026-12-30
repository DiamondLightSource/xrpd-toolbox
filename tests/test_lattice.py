from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.crystal_structure import Structure
from xrpd_toolbox.fit_engine.lattice import (
    CubicLattice,
    HexagonalLattice,
    Lattice,
    LatticeParameter,
    MonoclinicLattice,
    OrthorhombicLattice,
    RhombohedralLattice,
    TetragonalLattice,
    TriclinicLattice,
    crystal_lattice_factory,
)

SI_CIF = Path(__file__).resolve().parents[1] / "cifs" / "Si.cif"


def test_cubic_lattice():
    cl = CubicLattice(a=LatticeParameter(5))
    params = cl.get_refinement_parameters()
    params["a"] = 5.5
    cl.set_refinement_parameters(params)

    params = cl.get_refinement_parameters()

    assert params["a"] == 5.5

    cl2 = CubicLattice(**cl.model_dump())
    assert cl2.cell() == (5.5, 5.5, 5.5, 90, 90, 90)


def test_base_lattice_cannot_be_instantiated():
    with pytest.raises(TypeError):
        Lattice()  # type: ignore[abstract]


def test_lattice_radian_conversions_and_matrix():
    lattice = TriclinicLattice(
        a=LatticeParameter(3.0),
        b=LatticeParameter(4.0),
        c=LatticeParameter(5.0),
        alpha=Parameter(60.0, refine=False),
        beta=Parameter(70.0, refine=False),
        gamma=Parameter(80.0, refine=False),
    )

    assert np.allclose(lattice.cell_radians()[3:], np.deg2rad([60.0, 70.0, 80.0]))
    assert lattice.cell_radians()[:3] == (3.0, 4.0, 5.0)

    matrix = lattice.matrix
    assert matrix.shape == (3, 3)
    assert np.isclose(matrix[0, 0], 3.0)
    assert matrix[1, 0] == pytest.approx(4.0 * np.cos(np.deg2rad(80.0)))
    assert matrix[1, 1] == pytest.approx(4.0 * np.sin(np.deg2rad(80.0)))
    assert matrix[2, 2] >= 0.0


@pytest.mark.parametrize(
    "lattice, expected_cell",
    [
        (
            OrthorhombicLattice(
                a=LatticeParameter(2.0),
                b=LatticeParameter(3.0),
                c=LatticeParameter(4.0),
            ),
            (2.0, 3.0, 4.0, 90, 90, 90),
        ),
        (
            TetragonalLattice(a=LatticeParameter(2.5), c=LatticeParameter(6.0)),
            (2.5, 2.5, 6.0, 90, 90, 90),
        ),
        (
            HexagonalLattice(a=LatticeParameter(2.0), c=LatticeParameter(5.0)),
            (2.0, 2.0, 5.0, 90, 90, 120),
        ),
        (
            RhombohedralLattice(
                a=LatticeParameter(4.0), alpha=Parameter(100.0, refine=False)
            ),
            (4.0, 4.0, 4.0, 100, 100, 100),
        ),
        (
            MonoclinicLattice(
                a=LatticeParameter(3.0),
                b=LatticeParameter(4.0),
                c=LatticeParameter(5.0),
                beta=Parameter(110.0, refine=False),
            ),
            (3.0, 4.0, 5.0, 90, 110.0, 90),
        ),
        (CubicLattice(a=LatticeParameter(5.43)), (5.43, 5.43, 5.43, 90, 90, 90)),
    ],
)
def test_cell_applies_symmetry_constraints(lattice: Lattice, expected_cell):
    assert lattice.cell() == pytest.approx(expected_cell)


def test_only_free_parameters_are_stored():
    """Tied and fixed cell parameters are not fields, so they can never be
    refined independently or drift out of sync."""
    cubic = CubicLattice(a=LatticeParameter(5.43))
    assert set(cubic.model_dump()) == {"crystal_system", "a"}
    assert not hasattr(cubic, "b")


@pytest.mark.parametrize(
    "crystal_class,expected_type",
    [
        ("cubic", CubicLattice),
        ("hexagonal", HexagonalLattice),
        ("monoclinic", MonoclinicLattice),
        ("orthorhombic", OrthorhombicLattice),
        ("rhombohedral", HexagonalLattice),
        ("tetragonal", TetragonalLattice),
        ("trigonal", HexagonalLattice),
        ("triclinic", TriclinicLattice),
    ],
)
def test_crystal_lattice_factory_returns_expected_class(crystal_class, expected_type):
    lattice_cls = crystal_lattice_factory(crystal_class.upper())
    assert lattice_cls is expected_type


@pytest.mark.parametrize(
    "gamma,expected_type",
    [(None, HexagonalLattice), (120.0, HexagonalLattice), (80.0, RhombohedralLattice)],
)
def test_rhombohedral_cells_are_on_hexagonal_axes_unless_gamma_says_not(
    gamma, expected_type
):
    assert crystal_lattice_factory("rhombohedral", gamma) is expected_type


def test_crystal_lattice_factory_raises_for_unknown_class():
    with pytest.raises(ValueError, match="unknown"):
        crystal_lattice_factory("unknown-crystal")


LATTICE_CASES = [
    (CubicLattice, {"a": 5.43}, ["a"]),
    (TetragonalLattice, {"a": 3.0, "c": 5.0}, ["a", "c"]),
    (HexagonalLattice, {"a": 3.0, "c": 5.0}, ["a", "c"]),
    (RhombohedralLattice, {"a": 4.0, "alpha": 80.0}, ["a", "alpha"]),
    (OrthorhombicLattice, {"a": 2.0, "b": 3.0, "c": 4.0}, ["a", "b", "c"]),
    (
        MonoclinicLattice,
        {"a": 2.0, "b": 3.0, "c": 4.0, "beta": 100.0},
        ["a", "b", "beta", "c"],
    ),
    (
        TriclinicLattice,
        {"a": 2.0, "b": 3.0, "c": 4.0, "alpha": 80.0, "beta": 85.0, "gamma": 95.0},
        ["a", "alpha", "b", "beta", "c", "gamma"],
    ),
]


@pytest.mark.parametrize("lattice_cls, kwargs, refined", LATTICE_CASES)
@pytest.mark.parametrize("extension", [".json", ".toml", ".yaml"])
def test_lattice_constraints_survive_save_and_load(
    tmp_path, lattice_cls, kwargs, refined, extension
):
    """Regression: a saved cubic lattice used to reload as a plain Lattice
    with a, b, c untied, so they refined independently and broke symmetry."""
    structure = Structure.load_from_cif(SI_CIF)
    structure.lattice = lattice_cls(
        **{
            name: LatticeParameter(value) if name in "abc" else Parameter(value)
            for name, value in kwargs.items()
        }
    )
    expected_cell = structure.lattice.cell()
    assert sorted(structure.lattice.get_refinement_parameters()) == refined

    saved = tmp_path / f"structure{extension}"
    structure.save(saved)
    reloaded = Structure.load(saved).lattice

    assert type(reloaded) is lattice_cls
    assert reloaded.cell() == pytest.approx(expected_cell)
    assert sorted(reloaded.get_refinement_parameters()) == refined


def test_assigning_a_number_keeps_a_refinable_parameter():
    cubic = CubicLattice(a=LatticeParameter(5.43))
    cubic.a.set_value(5.5)

    assert isinstance(cubic.a, LatticeParameter)
    assert cubic.cell() == (5.5, 5.5, 5.5, 90, 90, 90)
    assert list(cubic.get_refinement_parameters()) == ["a"]
