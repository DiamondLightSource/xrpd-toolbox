"""Unit cell lattices for each crystal system.

Each crystal system stores only its free (refinable) cell parameters, eg. a cubic
lattice stores just a, a tetragonal one a and c. The full cell (a, b, c, alpha,
beta, gamma) is derived from them by cell(), so symmetry constraints such as
a = b = c hold by construction - there is nothing to keep in sync, and a saved
lattice contains exactly its free parameters.
"""

from abc import abstractmethod
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import BeforeValidator, Field

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.fitting_core import RefinementBaseModel

MIN_POSSIBLE_LATTICE = (
    0.53  # Single hydrogen atom is 0.53 angstroms so it can never be smaller than this
)


class LatticeParameter(Parameter):
    bounds: list[float] = [MIN_POSSIBLE_LATTICE, np.inf]


def _as_parameter(parameter_cls: type[Parameter]):
    """Accept a number (or another Parameter) and store it as parameter_cls,
    so every cell parameter of a lattice is refinable, even one given as a number"""

    def convert(value: Any) -> Any:
        if isinstance(value, parameter_cls):
            return value
        if isinstance(value, Parameter):
            return parameter_cls(**value.model_dump())
        if isinstance(value, (int, float, np.integer, np.floating)):
            return parameter_cls(value=float(value))
        return value  # eg. a dict from a saved file

    return BeforeValidator(convert)


# a cell length in Angstrom, given as a number or a Parameter and stored as a
# LatticeParameter
Length = Annotated[float | Parameter, _as_parameter(LatticeParameter)]
# a cell angle in degrees, given as a number or a Parameter and stored as a Parameter
Angle = Annotated[float | Parameter, _as_parameter(Parameter)]

CellParameters = tuple[float, float, float, float, float, float]


class Lattice(RefinementBaseModel):
    """A unit cell lattice. Subclasses (one per crystal system) hold only their
    free parameters and implement cell().

    Lengths a, b, c in Angstrom; angles alpha, beta, gamma in degrees."""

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

    lattice_type: Literal["triclinic"] = "triclinic"
    a: Length
    b: Length
    c: Length
    alpha: Angle
    beta: Angle
    gamma: Angle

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

    lattice_type: Literal["monoclinic"] = "monoclinic"
    a: Length
    b: Length
    c: Length
    beta: Angle

    def cell(self) -> CellParameters:
        return float(self.a), float(self.b), float(self.c), 90.0, float(self.beta), 90.0


class OrthorhombicLattice(Lattice):
    """alpha = beta = gamma = 90"""

    lattice_type: Literal["orthorhombic"] = "orthorhombic"
    a: Length
    b: Length
    c: Length

    def cell(self) -> CellParameters:
        return float(self.a), float(self.b), float(self.c), 90.0, 90.0, 90.0


class TetragonalLattice(Lattice):
    """a = b and alpha = beta = gamma = 90"""

    lattice_type: Literal["tetragonal"] = "tetragonal"
    a: Length
    c: Length

    def cell(self) -> CellParameters:
        a = float(self.a)
        return a, a, float(self.c), 90.0, 90.0, 90.0


class TrigonalLattice(Lattice):
    """a = b and alpha = beta = 90, gamma = 120 (hexagonal axes)"""

    lattice_type: Literal["trigonal"] = "trigonal"
    a: Length
    c: Length

    def cell(self) -> CellParameters:
        a = float(self.a)
        return a, a, float(self.c), 90.0, 90.0, 120.0


class HexagonalLattice(Lattice):
    """a = b and alpha = beta = 90, gamma = 120"""

    lattice_type: Literal["hexagonal"] = "hexagonal"
    a: Length
    c: Length

    def cell(self) -> CellParameters:
        a = float(self.a)
        return a, a, float(self.c), 90.0, 90.0, 120.0


class RhombohedralLattice(Lattice):
    """a = b = c and alpha = beta = gamma (rhombohedral axes)"""

    lattice_type: Literal["rhombohedral"] = "rhombohedral"
    a: Length
    alpha: Angle

    def cell(self) -> CellParameters:
        a, alpha = float(self.a), float(self.alpha)
        return a, a, a, alpha, alpha, alpha


class CubicLattice(Lattice):
    """a = b = c and alpha = beta = gamma = 90"""

    lattice_type: Literal["cubic"] = "cubic"
    a: Length

    def cell(self) -> CellParameters:
        a = float(self.a)
        return a, a, a, 90.0, 90.0, 90.0


LatticeType = Annotated[
    TriclinicLattice
    | MonoclinicLattice
    | OrthorhombicLattice
    | TetragonalLattice
    | TrigonalLattice
    | HexagonalLattice
    | RhombohedralLattice
    | CubicLattice,
    Field(discriminator="lattice_type"),
]


def crystal_lattice_factory(crystal_class: str):
    class_str = str(crystal_class).lower()

    if class_str == "cubic":
        return CubicLattice
    elif class_str == "hexagonal":
        return HexagonalLattice
    elif class_str == "monoclinic":
        return MonoclinicLattice
    elif class_str == "orthorhombic":
        return OrthorhombicLattice
    elif class_str == "rhombohedral":
        return RhombohedralLattice
    elif class_str == "tetragonal":
        return TetragonalLattice
    elif class_str == "trigonal":
        return TrigonalLattice
    elif class_str == "triclinic":
        return TriclinicLattice
    else:
        raise ValueError(f"{crystal_class} unknown")


if __name__ == "__main__":
    CubicLattice(a=5.4)
