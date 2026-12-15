from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Self, SupportsIndex, cast

import numpy as np
from pydantic import BeforeValidator, GetCoreSchemaHandler, PrivateAttr, model_validator
from pydantic_core import core_schema

from xrpd_toolbox.core import (
    Expression,
    Parameter,
    ParameterArray,
    Refinable,
    RefinableAttribute,
    XRPDBaseModel,
    refinable,
)
from xrpd_toolbox.fit_engine.structure_factor import SYMMETRIC_INDICES


def _fixed_parameters(value: Any) -> Any:
    """Numbers (eg. from a cif) become fixed Parameters; None, a
    ParameterArray or a saved one is left for pydantic to validate"""
    if value is None or isinstance(value, ParameterArray | dict):
        return value
    return ParameterArray.from_array(
        np.asarray(value, dtype=float).reshape(-1), refine=False
    )


if TYPE_CHECKING:
    OptionalParameters = RefinableAttribute[
        ParameterArray | None, ParameterArray | np.ndarray | Sequence[float] | None
    ]
else:
    OptionalParameters = Annotated[
        ParameterArray | None, BeforeValidator(_fixed_parameters)
    ]


def linear_constraints(
    projector: np.ndarray, point: np.ndarray
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """The values allowed by a symmetry, point + projector @ v for any v, as
    values = matrix @ values[free] + offset: returns free, matrix, offset"""
    free: list[int] = []
    for i in range(len(point)):
        trial = [*free, i]
        minor = projector[np.ix_(trial, trial)]
        if np.linalg.matrix_rank(minor, tol=1e-6) == len(trial):
            free = trial
    matrix = projector[:, free] @ np.linalg.inv(projector[np.ix_(free, free)])
    return free, matrix, point - matrix @ point[free]


def constrain(
    parameters: Sequence[Parameter], projector: np.ndarray, point: np.ndarray
) -> None:
    """Link every parameter that is not free to the free ones (see
    linear_constraints), and move them all onto point + projector @ v"""
    free, matrix, offset = linear_constraints(projector, point)
    for i, parameter in enumerate(parameters):
        if i in free:
            parameter.value = round(float(point[i]), 10)
            continue
        terms: list[Any] = [
            parameters[j] if coefficient == 1 else float(coefficient) * parameters[j]
            for j, coefficient in zip(free, np.round(matrix[i], 10), strict=True)
            if coefficient != 0
        ]
        constant = round(float(offset[i]), 10)
        if constant != 0 or not terms:
            terms.append(constant)
        link = Expression("+", terms[0])
        for term in terms[1:]:
            link = link + term
        parameter.link(link)


class Atom(XRPDBaseModel):
    """One atom of the asymmetric unit.

    Everything refinable is fixed by default: refine eg. with
    atom.x.refine = True. Coordinates (and U) on special positions are
    constrained by the Structure's symmetry."""

    label: str  # eg. Si1
    element: str  # eg. Si
    # fractional coordinates
    x: Refinable = refinable(0.0, refine=False)
    y: Refinable = refinable(0.0, refine=False)
    z: Refinable = refinable(0.0, refine=False)
    # isotropic displacement (Debye-Waller) parameter, in Angstrom^2
    b_iso: Refinable = refinable(0.5, refine=False, bounds=[0, np.inf])
    occupancy: Refinable = refinable(1.0, refine=False, bounds=[0, 1])
    # anisotropic displacement U11, U22, U33, U12, U13, U23 (cif convention),
    # in Angstrom^2, in addition to b_iso (so set b_iso to 0 with U). None:
    # isotropic only
    u_aniso: OptionalParameters = cast("OptionalParameters", None)

    # the site symmetry's projector for U (see constrain_special_positions),
    # set by the Structure; None until then
    _u_projector: np.ndarray | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _constrain_u_when_set(self) -> "Atom":
        self._constrain_u()
        return self

    def set_u_symmetry(self, projector: np.ndarray) -> None:
        """Constrain U (now, and whenever it is set) to values = projector @ v:
        see constrain_special_positions"""
        self._u_projector = projector
        self._constrain_u()

    def _constrain_u(self) -> None:
        # nothing to do before the Structure sets the site symmetry
        projector = self._u_projector if self.__pydantic_private__ else None
        if projector is not None and self.u_aniso is not None:
            values = projector @ np.asarray(self.u_aniso, dtype=float)
            constrain(list(self.u_aniso), projector, values)

    @property
    def xyz(self) -> np.ndarray:
        """Fractional coordinates"""
        return np.array([float(self.x), float(self.y), float(self.z)])

    # refine (or with refine=False, fix) these parameters. Those constrained
    # by the site symmetry are left as they are

    def refine_xyz(self, refine: bool = True) -> None:
        _refine([self.x, self.y, self.z], refine)

    def refine_b_iso(self, refine: bool = True) -> None:
        _refine([self.b_iso], refine)

    def refine_occupancy(self, refine: bool = True) -> None:
        _refine([self.occupancy], refine)

    def refine_u_aniso(self, refine: bool = True) -> None:
        """Nothing without anisotropic U"""
        if self.u_aniso is not None:
            _refine(self.u_aniso, refine)


def site_symmetry(
    rotations: np.ndarray, translations: np.ndarray, xyz: np.ndarray, tol=1e-3
) -> tuple[np.ndarray, np.ndarray]:
    """The rotations of the operations that leave the site xyz where it is
    (R xyz + t = xyz, modulo a lattice vector), and the site exactly on its
    special position (the mean of those images of xyz)"""
    images = np.einsum("sij,j->si", rotations, xyz) + translations
    images -= np.round(images - xyz)
    on_site = np.all(np.abs(images - xyz) < tol, axis=1)
    return rotations[on_site], images[on_site].mean(axis=0)


def _u_rotation(rotation: np.ndarray, n: np.ndarray) -> np.ndarray:
    """The 6x6 matrix taking U (U11, U22, U33, U12, U13, U23) to the U of the
    atom moved by rotation (beta -> R beta R^T, beta = 2 pi^2 N U N)"""
    i, j = SYMMETRIC_INDICES
    n_inverse = np.diag(1 / np.diag(n))
    columns = []
    for k in range(6):
        u = np.zeros((3, 3))
        u[i[k], j[k]] = u[j[k], i[k]] = 1
        moved = n_inverse @ rotation @ n @ u @ n @ rotation.T @ n_inverse
        columns.append(moved[i, j])
    return np.array(columns).T


def constrain_special_positions(
    atoms: Sequence[Atom],
    rotations: np.ndarray,
    translations: np.ndarray,
    reciprocal_lattice_matrix: np.ndarray,
) -> None:
    """Constrain the coordinates (and U, now and whenever it is set: see
    Atom.set_u_symmetry) of each atom on a special position to those its
    site symmetry allows, eg. x, x, x or 1/4, 1/4, 1/4: the others follow
    (or are fixed) whether or not they are refined"""
    n = np.diag(np.linalg.norm(reciprocal_lattice_matrix, axis=1) / (2 * np.pi))
    for atom in atoms:
        site, point = site_symmetry(rotations, translations, atom.xyz)
        constrain([atom.x, atom.y, atom.z], site.mean(axis=0), point)
        atom.set_u_symmetry(np.mean([_u_rotation(r, n) for r in site], axis=0))


class Atoms(list[Atom]):
    """The atoms of a Structure's asymmetric unit: a list of Atom which
    constrains atoms added to it to the site symmetry (see
    Structure.constrain_special_positions)"""

    # the space group's rotations and translations and the reciprocal lattice
    # matrix, set by the Structure: None until then
    symmetry: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        # validate and serialise as list[Atom], then wrap the list in Atoms
        return core_schema.no_info_after_validator_function(cls, handler(list[Atom]))

    def constrain(self) -> None:
        """Constrain each atom to its site symmetry (see
        constrain_special_positions)"""
        if self.symmetry is not None:
            constrain_special_positions(self, *self.symmetry)

    def _added(self) -> None:
        self.constrain()

    def append(self, atom: Atom) -> None:
        super().append(atom)
        self._added()

    def insert(self, index: SupportsIndex, atom: Atom) -> None:
        super().insert(index, atom)
        self._added()

    def extend(self, atoms: Iterable[Atom]) -> None:
        super().extend(atoms)
        self._added()

    def __iadd__(self, atoms: Iterable[Atom]) -> Self:  # type: ignore[override]
        super().__iadd__(atoms)
        self._added()
        return self

    def __setitem__(self, index: Any, atom: Any) -> None:
        super().__setitem__(index, atom)
        self._added()

    # refine (or with refine=False, fix) one kind of parameter of every atom
    # (see Atom.refine_xyz etc.)

    def refine_xyz(self, refine: bool = True) -> None:
        for atom in self:
            atom.refine_xyz(refine)

    def refine_b_isos(self, refine: bool = True) -> None:
        for atom in self:
            atom.refine_b_iso(refine)

    def refine_occupancies(self, refine: bool = True) -> None:
        for atom in self:
            atom.refine_occupancy(refine)

    def refine_u_aniso(self, refine: bool = True) -> None:
        for atom in self:
            atom.refine_u_aniso(refine)


def _refine(parameters: Iterable[Parameter], refine: bool) -> None:
    for parameter in parameters:
        if not parameter.is_constrained:
            parameter.refine = refine
