"""Unit cell lattices for each crystal system.

Each crystal system stores only its free (refinable) cell parameters, eg. a cubic
lattice stores just a, a tetragonal one a and c. The full cell (a, b, c, alpha,
beta, gamma) is derived from them by cell(), so symmetry constraints such as
a = b = c hold by construction - there is nothing to keep in sync, and a saved
lattice contains exactly its free parameters.
"""

from abc import abstractmethod
from typing import Annotated, Literal, TypeAlias

import numpy as np
from pydantic import Field

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.fitting_core import RefinementBaseModel

MIN_POSSIBLE_LATTICE = (
    0.53  # Single hydrogen atom is 0.53 angstroms so it can never be smaller than this
)

CrystalSystem: TypeAlias = Literal[
    "cubic",
    "hexagonal",
    "rhombohedral",
    "tetragonal",
    "orthorhombic",
    "monoclinic",
    "triclinic",
]


class LatticeParameter(Parameter):
    """A cell length in Angstrom: by default no smaller than a hydrogen atom.
    (Cell angles are Parameters, in degrees.)"""

    __slots__ = ()
    default_bounds = (MIN_POSSIBLE_LATTICE, np.inf)


CellParameters = tuple[float, float, float, float, float, float]


class Lattice(RefinementBaseModel):
    """A unit cell lattice. Subclasses (one per crystal system) hold only their
    free parameters and implement cell().

    Lengths a, b, c in Angstrom; angles alpha, beta, gamma in degrees. Each
    subclass's crystal_system (one of CrystalSystem) tells them apart when a
    lattice is loaded (see LatticeType)."""

    @abstractmethod
    def cell(self) -> CellParameters:
        """(a, b, c, alpha, beta, gamma): lengths in Angstrom, angles in degrees"""

    def cell_radians(self) -> CellParameters:
        """(a, b, c, alpha, beta, gamma) with the angles in radians"""
        a, b, c, alpha, beta, gamma = self.cell()
        return (
            a,
            b,
            c,
            float(np.deg2rad(alpha)),
            float(np.deg2rad(beta)),
            float(np.deg2rad(gamma)),
        )

    @property
    def matrix(self) -> np.ndarray:
        """
        Returns 3x3 lattice matrix (fractional → Cartesian)
        """
        a, b, c, alpha, beta, gamma = self.cell_radians()

        # lattice vectors
        a_vec = np.array([a, 0.0, 0.0])
        b_vec = np.array([b * np.cos(gamma), b * np.sin(gamma), 0.0])

        cx = c * np.cos(beta)
        cy = c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
        cz = np.sqrt(max(c**2 - cx**2 - cy**2, 0.0))

        c_vec = np.array([cx, cy, cz])

        return np.vstack([a_vec, b_vec, c_vec])


class TriclinicLattice(Lattice):
    """The most general lattice: a, b, c, alpha, beta, gamma all independent"""

    crystal_system: Literal["triclinic"] = "triclinic"
    a: LatticeParameter
    b: LatticeParameter
    c: LatticeParameter
    alpha: Parameter
    beta: Parameter
    gamma: Parameter

    def cell(self) -> CellParameters:
        return (
            float(self.a),
            float(self.b),
            float(self.c),
            float(self.alpha),
            float(self.beta),
            float(self.gamma),
        )


class MonoclinicLattice(Lattice):
    """alpha = gamma = 90"""

    crystal_system: Literal["monoclinic"] = "monoclinic"
    a: LatticeParameter
    b: LatticeParameter
    c: LatticeParameter
    beta: Parameter

    def cell(self) -> CellParameters:
        return float(self.a), float(self.b), float(self.c), 90.0, float(self.beta), 90.0


class OrthorhombicLattice(Lattice):
    """alpha = beta = gamma = 90"""

    crystal_system: Literal["orthorhombic"] = "orthorhombic"
    a: LatticeParameter
    b: LatticeParameter
    c: LatticeParameter

    def cell(self) -> CellParameters:
        return float(self.a), float(self.b), float(self.c), 90.0, 90.0, 90.0


class TetragonalLattice(Lattice):
    """a = b and alpha = beta = gamma = 90"""

    crystal_system: Literal["tetragonal"] = "tetragonal"
    a: LatticeParameter
    c: LatticeParameter

    def cell(self) -> CellParameters:
        a = float(self.a)
        return a, a, float(self.c), 90.0, 90.0, 90.0


class HexagonalLattice(Lattice):
    """a = b and alpha = beta = 90, gamma = 120: hexagonal axes, the lattice
    of hexagonal, trigonal and (as the symmetry tables give them, eg.
    "R -3 m :H") rhombohedral space groups"""

    crystal_system: Literal["hexagonal"] = "hexagonal"
    a: LatticeParameter
    c: LatticeParameter

    def cell(self) -> CellParameters:
        a = float(self.a)
        return a, a, float(self.c), 90.0, 90.0, 120.0


class RhombohedralLattice(Lattice):
    """a = b = c and alpha = beta = gamma: rhombohedral axes, only for a cell
    given on them (the symmetry tables put R groups on hexagonal axes)"""

    crystal_system: Literal["rhombohedral"] = "rhombohedral"
    a: LatticeParameter
    alpha: Parameter

    def cell(self) -> CellParameters:
        a, alpha = float(self.a), float(self.alpha)
        return a, a, a, alpha, alpha, alpha


class CubicLattice(Lattice):
    """a = b = c and alpha = beta = gamma = 90"""

    crystal_system: Literal["cubic"] = "cubic"
    a: LatticeParameter

    def cell(self) -> CellParameters:
        a = float(self.a)
        return a, a, a, 90.0, 90.0, 90.0


LatticeType = Annotated[
    TriclinicLattice
    | MonoclinicLattice
    | OrthorhombicLattice
    | TetragonalLattice
    | HexagonalLattice
    | RhombohedralLattice
    | CubicLattice,
    Field(discriminator="crystal_system"),
]


def crystal_lattice_factory(crystal_class: str, gamma: float | None = None):
    """The Lattice class of a crystal class. Trigonal and rhombohedral (R)
    cells are on hexagonal axes, as the symmetry tables give them, unless
    gamma says the cell is on rhombohedral axes (gamma != 120)"""
    class_str = str(crystal_class).lower()
    on_rhombohedral_axes = gamma is not None and not np.isclose(gamma, 120)

    if class_str == "cubic":
        return CubicLattice
    elif class_str in ("hexagonal", "trigonal"):
        return HexagonalLattice
    elif class_str == "monoclinic":
        return MonoclinicLattice
    elif class_str == "orthorhombic":
        return OrthorhombicLattice
    elif class_str == "rhombohedral":
        return RhombohedralLattice if on_rhombohedral_axes else HexagonalLattice
    elif class_str == "tetragonal":
        return TetragonalLattice
    elif class_str == "triclinic":
        return TriclinicLattice
    else:
        raise ValueError(f"{crystal_class} unknown")


if __name__ == "__main__":
    CubicLattice(a=LatticeParameter(5.4))
