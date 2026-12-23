"""Laue reduction (calculate_reflections(multiplicity_method=True)): one
reflection per set of equivalents, with its multiplicity, must give the same
peaks as keeping every reflection, in every crystal system"""

from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.atom import Atom, Atoms
from xrpd_toolbox.fit_engine.crystal_structure import Structure
from xrpd_toolbox.fit_engine.lattice import (
    HexagonalLattice,
    LatticeParameter,
    MonoclinicLattice,
    OrthorhombicLattice,
    TetragonalLattice,
    TriclinicLattice,
)
from xrpd_toolbox.fit_engine.reflections import hkl_laue_reduction

CIF_DIR = Path(__file__).resolve().parents[1] / "cifs"


def atoms(elements, xyz) -> Atoms:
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


STRUCTURES = {
    "triclinic P-1": lambda: Structure(
        spacegroup="P-1",
        lattice=TriclinicLattice(
            a=LatticeParameter(5.1),
            b=LatticeParameter(6.2),
            c=LatticeParameter(7.3),
            alpha=Parameter(95, refine=False),
            beta=Parameter(101, refine=False),
            gamma=Parameter(88, refine=False),
        ),
        atoms=atoms(["Zr", "O"], [[0.27, 0.04, 0.21], [0.07, 0.33, 0.34]]),
    ),
    "monoclinic P21/c": lambda: Structure(
        spacegroup="P21/c",
        lattice=MonoclinicLattice(
            a=LatticeParameter(5.1),
            b=LatticeParameter(6.2),
            c=LatticeParameter(7.3),
            beta=Parameter(101.0, refine=False),
        ),
        atoms=atoms(["Zr", "O"], [[0.27, 0.04, 0.21], [0.07, 0.33, 0.34]]),
    ),
    "orthorhombic Pnma": lambda: Structure(
        spacegroup="Pnma",
        lattice=OrthorhombicLattice(
            a=LatticeParameter(5.5), b=LatticeParameter(7.7), c=LatticeParameter(5.4)
        ),
        atoms=atoms(
            ["Ca", "Ti", "O"], [[0.0, 0.25, 0.99], [0, 0, 0.5], [0.48, 0.25, 0.07]]
        ),
    ),
    "tetragonal I41/amd": lambda: Structure(
        spacegroup="I41/amd",
        lattice=TetragonalLattice(a=LatticeParameter(3.8), c=LatticeParameter(9.5)),
        atoms=atoms(["Ti", "O"], [[0, 0.75, 0.125], [0, 0.75, 0.33]]),
    ),
    "trigonal R-3m": lambda: Structure(
        spacegroup="R-3m",
        lattice=HexagonalLattice(a=LatticeParameter(2.5), c=LatticeParameter(17.0)),
        atoms=atoms(["Bi"], [[0, 0, 0.23]]),
    ),
    "hexagonal P63/mmc": lambda: Structure(
        spacegroup="P63/mmc",
        lattice=HexagonalLattice(a=LatticeParameter(3.2), c=LatticeParameter(5.2)),
        atoms=atoms(["Mg"], [[1 / 3, 2 / 3, 0.25]]),
    ),
    "cubic Fd-3m": lambda: Structure.load_from_cif(CIF_DIR / "Si.cif"),
}


@pytest.mark.parametrize("name", list(STRUCTURES))
@pytest.mark.parametrize("wavelength", [0.8265, 1.5406])
def test_reduced_reflections_give_the_same_peaks(name, wavelength):
    structure = STRUCTURES[name]()
    every = structure.calculate_reflections(wavelength, multiplicity_method=False)
    reduced = structure.calculate_reflections(wavelength, multiplicity_method=True)

    assert np.all(np.isfinite(reduced.intensities))
    assert len(reduced.two_theta) == len(every.two_theta)
    assert np.allclose(reduced.two_theta, every.two_theta, rtol=1e-12, atol=1e-9)
    assert np.array_equal(reduced.multiplicities, every.multiplicities)
    # atoms are placed to 1e-10 (see expand_asymmetric_unit), so equivalent
    # reflections' |F| agree to about 1e-9
    assert np.allclose(reduced.intensities, every.intensities, rtol=1e-7)


def test_representatives_are_equivalents():
    # in a monoclinic cell (h k l) and (h k -l) are not equivalent (different
    # d), so taking absolute values of the indices is wrong
    structure = STRUCTURES["monoclinic P21/c"]()
    rotations, _ = structure.get_symmetry_operations()
    hkl = np.array([[1, 2, 3], [1, 2, -3], [-1, -2, -3], [1, -2, 3]])

    unique, counts = hkl_laue_reduction(hkl, rotations)

    # 2/m: (1 2 3) ~ (-1 -2 -3) ~ (1 -2 3), but (1 2 -3) is its own set
    assert sorted(counts.tolist()) == [1, 3]
    assert [1, 2, -3] in unique.tolist() or [-1, -2, 3] in unique.tolist()


@pytest.mark.parametrize(
    "spacegroup, cell",
    [
        ("R-3m", (10.49, 10.49, 3.99, 90, 90, 120)),
        ("P21/c", (5.1, 7.3, 9.2, 90, 101.3, 90)),
        ("P-1", (5.0, 6.0, 7.0, 80, 95, 105)),
    ],
)
def test_every_equivalent_within_q_max_is_found_on_any_axes(spacegroup, cell):
    """Up to q_max, the reflections hold every equivalent of each: on axes
    that are not orthogonal, hkl_bounds must reach |h| = |a| q_max / 2 pi"""
    from xrpd_toolbox.fit_engine.cell_geometry import reciprocal_lattice_matrix
    from xrpd_toolbox.fit_engine.crystal_structure import (
        ITC_TABLES,
        sorted_reflections,
    )
    from xrpd_toolbox.fit_engine.reflections import equivalent_reflections

    matrix = reciprocal_lattice_matrix(*cell[:3], *np.radians(cell[3:]))
    rotations, translations = ITC_TABLES[spacegroup].get_rotations_and_translations()
    q_max = 4 * np.pi / 1.54
    hkl, _, _ = sorted_reflections(matrix, rotations, translations, q_max, False)

    found = set(map(tuple, hkl))
    for reflection in hkl:
        assert set(map(tuple, equivalent_reflections(reflection, rotations))) <= found
