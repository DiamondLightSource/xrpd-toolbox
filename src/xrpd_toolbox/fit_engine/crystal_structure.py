"""The crystal structure: lattice, atoms and space group, expansion of the
asymmetric unit by symmetry, CIF loading, and calculation of reflection
positions and intensities."""

import re
from collections.abc import Callable, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeAlias, TypeVar

import matplotlib.pyplot as plt
import numpy as np
from pydantic import (
    Field,
    GetCoreSchemaHandler,
    PrivateAttr,
    model_validator,
)
from pydantic_core import core_schema

# from numba import njit
from xrpd_toolbox.constants.constants import (
    ELEMENT_ATOMIC_NUMBER,
    get_atomic_mass,
)
from xrpd_toolbox.core import (
    DataType,
    Parameter,
    ParameterArray,
)
from xrpd_toolbox.fit_engine.atom import Atom, Atoms
from xrpd_toolbox.fit_engine.background import (
    Background,
)
from xrpd_toolbox.fit_engine.cell_geometry import (
    q_magnitude,
    q_vectors_from_hkl,
    reciprocal_lattice_matrix,
    unit_cell_volume,
)
from xrpd_toolbox.fit_engine.fitting_core import (
    RefinementBaseModel,
)
from xrpd_toolbox.fit_engine.intensity_corrections import (
    lorentz_factor,
)
from xrpd_toolbox.fit_engine.lattice import (
    LatticeParameter,
    LatticeType,
    crystal_lattice_factory,
)
from xrpd_toolbox.fit_engine.peaks import (
    PeakProfile,
    peak_factory,
)
from xrpd_toolbox.fit_engine.profile_corrections import ProfileCorrectionType
from xrpd_toolbox.fit_engine.reflections import (
    allowed_hkl_box,
    filter_hkl_by_q,
    hkl_bounds,
    hkl_laue_reduction,
    peak_groups,
    sum_peak_groups,
)
from xrpd_toolbox.fit_engine.structure_factor import (
    calculate_structure_factor,
    displacement_tensors,
)
from xrpd_toolbox.fit_engine.symmetry import (
    SpaceGroup,
    get_symmetry_tables,
)
from xrpd_toolbox.utils.cif_reader import read_cif
from xrpd_toolbox.utils.unit_conversion import (
    q_space_to_theta,
)

CrystalType: TypeAlias = Literal["powder", "single-crystal"]


ITC_TABLES = get_symmetry_tables()


def expand_asymmetric_unit(
    xyz: np.ndarray,
    occupancies: np.ndarray,
    b_iso: np.ndarray,
    elements: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand asymmetric unit → full unit cell (vectorised).

    Returns the positions, occupancies, b_iso and elements of every atom in the
    cell. b_iso may instead be a beta tensor per atom (n, 3, 3), see
    displacement_tensors: each copy's is R beta R^T."""

    positions = (
        np.einsum("sij,aj->sai", rotations, xyz, optimize=True)
        + translations[:, None, :]
    )

    # round before wrapping, so a coordinate like 0.99999999999 becomes 0, not 1
    positions = np.round(positions, 10) % 1.0

    positions = positions.reshape(-1, 3)
    occupancies = np.tile(occupancies, len(rotations))
    b_iso = np.asarray(b_iso, dtype=float)
    if b_iso.ndim == 3:
        b_iso = np.einsum("sij,ajk,slk->sail", rotations, b_iso, rotations)
        b_iso = b_iso.reshape(-1, 3, 3)
    else:
        b_iso = np.tile(b_iso, len(rotations))
    elements = np.tile(elements, len(rotations))
    atom_index = np.tile(np.arange(len(xyz)), len(rotations))

    # an atom on a special position is generated more than once by the
    # symmetry operations, so keep one copy of each. Duplicates are found per
    # asymmetric-unit atom: different atoms sharing a site (eg. a mixed
    # occupancy site) are all kept.
    _, idx = np.unique(
        np.column_stack([atom_index, positions]), axis=0, return_index=True
    )

    return positions[idx], occupancies[idx], b_iso[idx], elements[idx]


def _same_inputs(stored: tuple, inputs: tuple) -> bool:
    """Every input identical: the same object, arrays of the same shape,
    dtype and values (nan never matches), anything else equal"""
    if len(stored) != len(inputs):
        return False
    for old, new in zip(stored, inputs, strict=True):
        if old is new:
            continue
        if isinstance(old, np.ndarray) or isinstance(new, np.ndarray):
            if not (
                isinstance(old, np.ndarray)
                and isinstance(new, np.ndarray)
                and old.shape == new.shape
                and old.dtype == new.dtype
                and np.array_equal(old, new)
            ):
                return False
        elif old != new:
            return False
    return True


def _snapshot(value: Any) -> Any:
    """What to keep of an input to compare with later ones: a copy of a
    writeable array (so changing it in place is noticed), anything else as it
    is (read-only arrays, numbers, strings and tuples of them can't change)"""
    if isinstance(value, np.ndarray) and value.flags.writeable:
        return value.copy()
    return value


Result = TypeVar("Result")


def reuse_if_unchanged(
    cache: dict, inputs: tuple, calculate: Callable[[], Result]
) -> Result:
    """calculate(), or its last result (kept in cache) if every one of inputs
    is identical to last time.

    The result is exactly what calculate() would give, provided inputs holds
    everything calculate depends on - so give calculate nothing else. There is
    nothing to invalidate: any change to any input recalculates. Keep the
    result's arrays read-only, as it is shared between calls.

    During a refinement most evaluations repeat most of the calculation: a
    finite-difference Jacobian moves one parameter at a time, so eg. the
    reflection list only changes with the lattice and wavelength."""
    if "inputs" in cache and _same_inputs(cache["inputs"], inputs):
        return cache["result"]
    result = calculate()
    cache["inputs"] = tuple(_snapshot(value) for value in inputs)
    cache["result"] = result
    return result


def _read_only(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


def structure_factors(
    cache: dict,
    hkl: np.ndarray,
    positions: np.ndarray,
    occupancies: np.ndarray,
    b_iso: np.ndarray,
    elements: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """calculate_structure_factor, reusing the last result (kept in cache) if
    every input is identical (see reuse_if_unchanged): only the lattice and
    the atoms change F, not the wavelength, background, peak shape, scale...
    The result is read-only."""
    return reuse_if_unchanged(
        cache,
        (hkl, positions, occupancies, b_iso, elements, q),
        lambda: _read_only(
            calculate_structure_factor(
                hkl=hkl,
                positions=positions,
                occupancy=occupancies,
                b_iso=b_iso,
                elements=elements,
                q=q,
            )
        ),
    )


def sorted_reflections(
    reciprocal_lattice_matrix: np.ndarray,
    rotations: np.ndarray,
    translations: np.ndarray,
    q_max: float,
    laue_reduce: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The allowed hkl with |Q| <= q_max, sorted by |Q|.

    Returns hkl (n, 3), |Q| (n,) and multiplicity (n,). If laue_reduce, the
    equivalent reflections are reduced to one, with their multiplicity;
    otherwise every reflection is kept (multiplicity 1)."""

    # systematic absences are independent of the lattice parameters,
    # so they are looked up from a cache rather than recomputed each call
    hkl_max = hkl_bounds(reciprocal_lattice_matrix, q_max)
    hkl = allowed_hkl_box(hkl_max, rotations, translations)
    hkl = filter_hkl_by_q(hkl, reciprocal_lattice_matrix, q_max)

    if laue_reduce:
        hkl, multiplicity = hkl_laue_reduction(hkl, rotations)
    else:
        multiplicity = np.ones(len(hkl))
    multiplicity = np.asarray(multiplicity, dtype=float)

    q = q_magnitude(q_vectors_from_hkl(hkl, reciprocal_lattice_matrix))

    sort_index = np.argsort(q)
    return hkl[sort_index], q[sort_index], multiplicity[sort_index]


class ReflectionGeometry(NamedTuple):
    """Where a structure's reflections are, and how they merge into peaks:
    everything about them that depends on the cell, the symmetry and the
    wavelength but not on the atoms. Arrays are read-only (see
    reflection_geometry). Per reflection, sorted by |Q|:

        hkl, q, multiplicity, lorentz (the Lorentz factor: ones unless a
        powder)

    the cell volume

    and per peak (see reflections.peak_groups):

        order, group_starts, two_theta, peak_hkl
    """

    hkl: np.ndarray
    q: np.ndarray
    multiplicity: np.ndarray
    lorentz: np.ndarray
    volume: float
    order: np.ndarray
    group_starts: np.ndarray
    two_theta: np.ndarray
    peak_hkl: tuple[np.ndarray, ...]


def reflection_geometry(
    cell: tuple[float, ...],
    rotations: np.ndarray,
    translations: np.ndarray,
    wavelength: float,
    mode: CrystalType,
    laue_reduce: bool,
) -> ReflectionGeometry:
    """The reflections with |Q| <= 4 pi / wavelength, their positions and
    how they merge into peaks: a function of its arguments only, so its result
    can be reused while they are unchanged (see Structure.calculate_reflections).

    A modulated (incommensurate) structure would need its own version, with
    the modulation vectors and the largest satellite order among its
    arguments, and hkl with an index per modulation vector."""
    a, b, c, alpha, beta, gamma = cell  # Angstrom and degrees
    lattice_matrix = reciprocal_lattice_matrix(
        a=a,
        b=b,
        c=c,
        alpha=float(np.deg2rad(alpha)),
        beta=float(np.deg2rad(beta)),
        gamma=float(np.deg2rad(gamma)),
    )
    hkl, q, multiplicity = sorted_reflections(
        lattice_matrix,
        rotations,
        translations,
        q_max=4 * np.pi / wavelength,
        laue_reduce=laue_reduce,
    )

    theta = q_space_to_theta(q, wavelength=wavelength)  # in radians still
    volume = float(
        unit_cell_volume(
            a=a, b=b, c=c, alpha=alpha, beta=beta, gamma=gamma, degrees=True
        )
    )
    lorentz = lorentz_factor(theta) if mode == "powder" else np.ones(len(q))

    # reflections at the same angle (symmetry equivalents, and accidental
    # overlaps such as Si 333 / 511) make one peak
    order, group_starts, two_theta, peak_hkl = peak_groups(np.degrees(2 * theta), hkl)

    for array in (hkl, q, multiplicity, lorentz, order, group_starts):
        _read_only(array)
    for array in (two_theta, *peak_hkl):
        _read_only(array)
    return ReflectionGeometry(
        hkl,
        q,
        multiplicity,
        lorentz,
        volume,
        order,
        group_starts,
        two_theta,
        tuple(peak_hkl),
    )


class CalculatedReflections(NamedTuple):
    """A structure's reflections, merged into peaks (reflections at the same
    angle, eg. symmetry equivalents). Per peak i:

        hkl[i]                every hkl in the peak, shape (n, 3)
        two_theta[i]          the Bragg angle, degrees
        intensities[i]        integrated intensity: multiplicity * |F|^2 / V^2,
                              times the Lorentz factor for powders
        structure_factors[i]  |F|: the multiplicity-weighted rms of the
                              reflections' |F| (|F| itself for equivalents)
        multiplicities[i]     the number of reflections in the peak
    """

    hkl: list[np.ndarray]
    two_theta: np.ndarray
    intensities: np.ndarray
    structure_factors: np.ndarray
    multiplicities: np.ndarray


class Structure(RefinementBaseModel):
    """This should contain everything needed to calculate the structure factor,
    peak intensities and peak position of the diffraction peeaks
    lattice: Lattice
    atoms: Atoms
    spacegroup_symbol: str = "P1"
    symmetry_operations: np.ndarray
    """

    spacegroup: str = "P1"
    lattice: LatticeType
    # given as any list of Atom; held as Atoms, so added atoms are constrained
    atoms: Atoms
    name: str | None = None
    source: str | None = None
    # symmetry_operations: npt.NDArray[np.str_] | None = None

    # the last result of each step of calculate_reflections, and its inputs:
    # reused while the inputs are identical (see reuse_if_unchanged)
    _reflection_cache: dict = PrivateAttr(default_factory=dict)
    _atom_cache: dict = PrivateAttr(default_factory=dict)
    _structure_factor_cache: dict = PrivateAttr(default_factory=dict)

    @model_validator(mode="after")
    def _constrain_on_creation(self) -> "Structure":
        self.constrain_special_positions()
        return self

    def constrain_special_positions(self) -> None:
        """Constrain each atom's coordinates and U to its site symmetry (see
        Atoms.constrain). Done when the Structure is made or changed, and
        when an atom is added"""
        rotations, translations = self.get_symmetry_operations()
        if not isinstance(self.atoms, Atoms):  # eg. a list assigned in place
            raise TypeError("Structure.atoms must be Atoms")
        self.atoms.symmetry = (
            rotations,
            translations,
            self.reciprocal_lattice_matrix(),
        )
        self.atoms.constrain()

    @classmethod
    def load_from_cif(cls, cif_filepath: str | Path) -> "Structure":
        return cif_to_structure(cif_filepath)

    @cached_property
    def spacegroup_class(self) -> SpaceGroup:
        sg = ITC_TABLES[self.spacegroup]
        return sg

    @cached_property
    def spacegroup_number(self) -> int:
        sg = ITC_TABLES[self.spacegroup]
        return int(sg["number"])

    # the atoms as arrays, for the calculation
    @property
    def element_array(self) -> np.ndarray:
        return np.array([atom.element for atom in self.atoms])

    @property
    def positions(self) -> np.ndarray:
        """Fractional coordinates, (n_atoms, 3)"""
        return np.array([atom.xyz for atom in self.atoms]).reshape(-1, 3)

    @property
    def occupancies(self) -> np.ndarray:
        return np.array([float(atom.occupancy) for atom in self.atoms])

    @property
    def b_iso_array(self) -> np.ndarray:
        return np.array([float(atom.b_iso) for atom in self.atoms])

    @property
    def atomic_numbers(self) -> np.ndarray:
        return np.array([ELEMENT_ATOMIC_NUMBER[el] for el in self.element_array])

    @cached_property
    def centering(self):
        return list(self.spacegroup)[0]

    def reciprocal_lattice_matrix(self):
        a, b, c, alpha, beta, gamma = self.lattice.cell_radians()
        return reciprocal_lattice_matrix(
            a=a, b=b, c=c, alpha=alpha, beta=beta, gamma=gamma
        )

    @property
    def volume(self) -> float:
        """Unit cell volume in cubic Angstrom"""
        a, b, c, alpha, beta, gamma = self.lattice.cell()
        return float(
            unit_cell_volume(
                a=a, b=b, c=c, alpha=alpha, beta=beta, gamma=gamma, degrees=True
            )
        )

    @property
    def cell_mass(self) -> float:
        """Mass of the unit cell contents in g/mol (atomic mass units): Z * M,
        the number of formula units per cell times the formula mass.

        Summed over every atom in the full cell, weighted by occupancy, so it
        follows refined occupancies."""
        _, occupancies, _, elements = self.expanded_atoms()
        masses = np.array([get_atomic_mass(element_symbol(e)) for e in elements])
        return float(np.sum(occupancies * masses))

    def displacements(self) -> np.ndarray:
        """B_iso of each atom, or with any anisotropic U a beta tensor per atom
        (see displacement_tensors)"""
        b_iso = self.b_iso_array
        if all(atom.u_aniso is None for atom in self.atoms):
            return b_iso
        u_aniso = [
            np.zeros(6) if atom.u_aniso is None else np.asarray(atom.u_aniso)
            for atom in self.atoms
        ]
        return displacement_tensors(
            b_iso, np.array(u_aniso), self.reciprocal_lattice_matrix()
        )

    def expanded_atoms(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """positions, occupancies, displacements (see displacements) and
        elements of every atom in the cell"""
        rotations, translations = self.get_symmetry_operations()
        return expand_asymmetric_unit(
            self.positions,
            self.occupancies,
            self.displacements(),
            self.element_array,
            rotations,
            translations,
        )

    # TODO: Make this read from the cif file if provided
    def get_symmetry_operations(self):
        # if self.symmetry_operations is None:
        sg = ITC_TABLES[self.spacegroup]
        sym_ops = sg.get_rotations_and_translations()

        # else:
        #     sym_ops = self.symmetry_operations

        return sym_ops

    def generate_structure_hkls(
        self,
        reciprocal_lattice_matrix: np.ndarray,
        rotations: np.ndarray,
        translations: np.ndarray,
        q_max: float,
    ) -> np.ndarray:
        """HKL generator with systematic absence filtering
        based on symmetry operations."""

        # systematic absences are independent of the lattice parameters,
        # so they are looked up from a cache rather than recomputed each call
        hkl_max = hkl_bounds(reciprocal_lattice_matrix, q_max)
        hkl = allowed_hkl_box(hkl_max, rotations, translations)

        return filter_hkl_by_q(hkl, reciprocal_lattice_matrix, q_max)

    # @timeit
    def calculate_reflections(
        self,
        wavelength: float | int = 1.5406,
        mode: CrystalType = "powder",
        radiation: DataType = "xray",
        multiplicity_method: bool = False,
    ) -> "CalculatedReflections":
        """The reflections, merged into peaks: see CalculatedReflections.

        Intensities include the Lorentz factor for powders, but no instrument
        or sample corrections (polarisation, absorption...): see
        profile_corrections."""

        rotations, translations = self.get_symmetry_operations()

        # each step reuses its last result while its inputs are unchanged:
        # during a refinement the reflection list only changes with the
        # lattice and wavelength, the expanded atoms with the atoms
        geometry_inputs = (
            self.lattice.cell(),
            rotations,
            translations,
            float(wavelength),
            mode,
            mode == "powder" and multiplicity_method,
        )
        geometry = reuse_if_unchanged(
            self._reflection_cache,
            geometry_inputs,
            lambda: reflection_geometry(*geometry_inputs),
        )

        atom_inputs = (
            self.positions,
            self.occupancies,
            self.displacements(),
            self.element_array,
            rotations,
            translations,
        )
        positions, occupancies, b_iso, elements = reuse_if_unchanged(
            self._atom_cache,
            atom_inputs,
            lambda: tuple(_read_only(a) for a in expand_asymmetric_unit(*atom_inputs)),
        )

        structure_factor = structure_factors(
            self._structure_factor_cache,
            geometry.hkl,
            positions,
            occupancies,
            b_iso,
            elements,
            geometry.q,
        )

        # |F|^2 of each reflection, times its multiplicity (1 unless the
        # equivalents were reduced to one with multiplicity_method)
        weighted_f_squared = geometry.multiplicity * np.abs(structure_factor) ** 2
        intensity = weighted_f_squared / (geometry.volume**2)
        if mode == "powder":
            intensity = intensity * geometry.lorentz

        intensity, weighted_f_squared, multiplicity = sum_peak_groups(
            geometry.order,
            geometry.group_starts,
            intensity,
            weighted_f_squared,
            geometry.multiplicity,
        )

        return CalculatedReflections(
            hkl=list(geometry.peak_hkl),
            two_theta=geometry.two_theta,
            intensities=intensity,
            # the multiplicity-weighted rms |F| of the peak: |F| itself for
            # symmetry equivalents, so that intensity ~ multiplicity * |F|^2
            structure_factors=np.sqrt(weighted_f_squared / multiplicity),
            multiplicities=multiplicity,
        )

    def to_peaks(
        self,
        wavelength: float | int = 1.5406,
        mode: CrystalType = "powder",
        peak_type: str = "gaussian",
        radiation: DataType = "xray",
    ):
        reflections = self.calculate_reflections(wavelength=wavelength, mode=mode)
        peak_centres_two_theta_degrees = reflections.two_theta
        intensity = reflections.intensities

        peak_func = peak_factory(peak_type)

        peaks = []

        for inten, tth in zip(intensity, peak_centres_two_theta_degrees, strict=True):
            peaks.append(
                peak_func(
                    amplitude=Parameter(inten, refine=False, bounds=[0, np.inf]),
                    centre=Parameter(tth, refine=False),
                )
            )

        return peaks

    def calculate_profile(
        self,
        x: np.ndarray,
        wavelength: float | int = 1.5406,
        backround: int | float | np.ndarray | Background = 0,
        mode: CrystalType = "powder",
        peak_type: str = "gaussian",
        phase_scale: int | float = 1,
        wdt: int | float = 5,
        radiation: DataType = "xray",
    ) -> np.ndarray:
        reflections = self.calculate_reflections(
            wavelength=wavelength, mode=mode, radiation=radiation
        )
        two_theta_degrees = reflections.two_theta
        intensity = reflections.intensities

        peak_func = peak_factory(peak_type)

        peaks = []

        for inten, tth in zip(intensity, two_theta_degrees, strict=True):
            peaks.append(
                peak_func(
                    amplitude=Parameter(inten, refine=False, bounds=[0, np.inf]),
                    centre=Parameter(tth, refine=False),
                )
            )

        profile = PeakProfile(
            x=x,
            peaks=peaks,
            background=backround,
            phase_scale=Parameter(phase_scale, refine=False, bounds=[0, np.inf]),
            wdt=wdt,
        )

        return profile.calculate_profile()

    def plot_unit_cell(
        self,
    ):
        """
        Plot full unit cell (symmetry-expanded).
        """

        positions, occupancies, _, elements = self.expanded_atoms()

        for el, pos in zip(elements, positions, strict=True):
            print(f"{el}: {pos}")

        shifts = np.array(
            [
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
                [0, 1, 1],
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, 0],
                [1, 1, 1],
            ],
            dtype=float,
        )

        n_atoms = positions.shape[0]
        n_shifts = shifts.shape[0]

        positions = positions[:, None, :] + shifts[None, :, :]
        positions = positions.reshape(n_atoms * n_shifts, 3)

        elements = np.repeat(elements, len(shifts))
        occupancies = np.repeat(occupancies, len(shifts))

        mask = (
            (positions[:, 0] >= 0)
            & (positions[:, 0] <= 1)
            & (positions[:, 1] >= 0)
            & (positions[:, 1] <= 1)
            & (positions[:, 2] >= 0)
            & (positions[:, 2] <= 1)
        )

        positions = positions[mask]
        elements = elements[mask]
        occupancies = occupancies[mask]

        for el, pos in zip(elements, positions, strict=True):
            print(f"{el}: {pos}")

        coords = positions
        xlabel, ylabel, zlabel = "a", "b", "c"

        # Colors
        unique_elements = np.unique(elements)
        cmap = plt.cm.get_cmap("tab10", len(unique_elements))

        element_to_color = {el: cmap(i) for i, el in enumerate(unique_elements)}

        colors = np.array([element_to_color[el] for el in elements])

        # Sizes
        sizes = 100 * np.array([ELEMENT_ATOMIC_NUMBER[el] for el in elements])

        # Plot
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.set_aspect("equal")
        ax.set_aspect("equal")

        ax.scatter(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],  # type: ignore
            c=colors,
            s=sizes,  # type: ignore
            depthshade=True,
            # label=unique_elements,
        )

        # Formatting
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_zlabel(zlabel)

        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        max_range = (maxs - mins).max()
        mid = (maxs + mins) / 2

        ax.set_xlim(mid[0] - max_range / 2, mid[0] + max_range / 2)
        ax.set_ylim(mid[1] - max_range / 2, mid[1] + max_range / 2)
        ax.set_zlim(mid[2] - max_range / 2, mid[2] + max_range / 2)

        plt.xlim(0, 1)
        plt.ylim(0, 1)
        ax.set_zlim(0, 1)
        # plt.legend()
        plt.title(f"Unit Cell ({self.spacegroup})")
        plt.tight_layout()
        plt.show()


def _atom(site: dict[str, Any]) -> Atom:
    """An Atom from a site read from a cif (see read_cif)"""
    atom = Atom(label=site["label"], element=site["element"])
    for name in ("x", "y", "z", "b_iso", "occupancy"):
        getattr(atom, name).set_value(site[name])
    if site["u_aniso"] is not None:
        atom.u_aniso = ParameterArray.from_array(site["u_aniso"], refine=False)
    return atom


def cif_to_structure(cif_filepath: str | Path) -> Structure:
    spacegroup_symbol, lattice, atoms, symmetry_operations, name = read_cif(
        str(cif_filepath)
    )

    # the table's name for it (eg. "P 21 21 21" -> "P212121")
    sg = ITC_TABLES[spacegroup_symbol]
    spacegroup = sg.spacegroup
    crystal_class = sg["crystal_class"]

    # the cell is refined, the atoms fixed (see Atom)
    latticecls = crystal_lattice_factory(crystal_class)
    lattice = latticecls.model_validate(
        {
            name: LatticeParameter(value) if name in "abc" else Parameter(value)
            for name, value in lattice.items()
        }
    )

    structure = Structure(
        spacegroup=spacegroup,
        lattice=lattice,
        atoms=Atoms(_atom(site) for site in atoms),
        source=str(cif_filepath),
        name=name,
        # symmetry_operations=symmetry_operations,
    )

    return structure


def element_symbol(label: str) -> str:
    """The element symbol from an atom or ion label, eg. "Ce4+" -> "Ce" """
    match = re.match(r"[A-Z][a-z]?", str(label))
    if match is None:
        raise ValueError(f"No element symbol in {label!r}")
    return match.group(0)


def _scale_parameter(value: float = 1.0, refine: bool = True) -> Parameter:
    return Parameter(value=value, refine=refine, bounds=[0, np.inf])


class Phase(RefinementBaseModel):
    """One crystalline phase in the sample: its structure and its Rietveld
    scale factor, which sets how strongly it diffracts. The amount of each
    phase follows from the scales of all of them: see Phases.weight_fractions.

    corrections apply to this phase only (eg. its crystallite size), after
    the refinement's corrections, which apply to every phase."""

    structure: Structure
    scale: Parameter = Parameter(1.0, bounds=[0, np.inf])
    corrections: list[ProfileCorrectionType] = Field(default_factory=list)

    @classmethod
    def from_cif(
        cls,
        cif_filepath: str | Path,
        scale: float = 1.0,
        refine: bool = True,
    ) -> "Phase":
        return cls(
            structure=cif_to_structure(cif_filepath),
            scale=_scale_parameter(scale, refine),
        )

    @property
    def name(self) -> str | None:
        """The structure's name, or the cif file name if the cif has no name"""
        if self.structure.name is not None:
            return self.structure.name
        if self.structure.source is not None:
            return Path(self.structure.source).stem
        return None

    @property
    def zmv(self) -> float:
        """Z * M * V: formula units per cell * formula mass * cell volume.
        A phase's weight is proportional to scale * zmv."""
        return self.structure.cell_mass * self.structure.volume


class Phases(list[Phase]):
    """All the phases in a sample: a list of Phase, saved as a plain list, so a
    refinement's parameters are eg. phases[0].structure.lattice.a

    refine_all() / refine_none() act on every parameter of every phase. To
    refine only the scales of a model:
        model.refine_only(*model.phases.scales)
    """

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        # validate and serialise as list[Phase], then wrap the list in Phases
        return core_schema.no_info_after_validator_function(cls, handler(list[Phase]))

    @classmethod
    def from_cif(
        cls,
        *cif_filepaths: str | Path,
        weight_fractions: Sequence[float] | None = None,
    ) -> "Phases":
        """eg. Phases.from_cif("Si.cif", "LaB6.cif", weight_fractions=[0.7, 0.3])

        The scales are set so the phases have these weight fractions (equal
        if not given). Only their ratios matter: a refinement fits the overall
        size of the scales to the data."""
        if weight_fractions is None:
            weight_fractions = [1.0 / len(cif_filepaths)] * len(cif_filepaths)

        if len(weight_fractions) != len(cif_filepaths):
            raise ValueError(
                f"{len(cif_filepaths)} cif files but {len(weight_fractions)} "
                "weight fractions"
            )

        phases = cls(Phase.from_cif(cif) for cif in cif_filepaths)

        for phase, weight_fraction in zip(phases, weight_fractions, strict=True):
            phase.scale = _scale_parameter(weight_fraction / phase.zmv)

        return phases

    def add_cif(
        self, cif_filepath: str | Path, weight_fraction: float | None = None
    ) -> Phase:
        """Add a phase at weight_fraction of the new total weight, eg. 0.1
        makes it 10% of the sample, keeping the ratios of the existing phases.
        By default each phase gets an equal share."""
        phase = Phase.from_cif(cif_filepath)

        if len(self) > 0:
            if weight_fraction is None:
                weight_fraction = 1.0 / (len(self) + 1)

            if not 0 < weight_fraction < 1:
                raise ValueError("weight_fraction must be between 0 and 1")

            existing_weight = sum(float(p.scale) * p.zmv for p in self)
            new_weight = existing_weight * weight_fraction / (1 - weight_fraction)
            phase.scale = _scale_parameter(new_weight / phase.zmv)

        self.append(phase)
        return phase

    @property
    def scales(self) -> list[Parameter]:
        """Every phase's scale, eg. model.refine_only(*model.phases.scales)"""
        return [phase.scale for phase in self]

    def refine_all(self) -> None:
        """Refine every parameter of every phase"""
        for phase in self:
            phase.refine_all()

    def refine_none(self) -> None:
        """Fix every parameter of every phase"""
        for phase in self:
            phase.refine_none()

    def get_phase(self, name_or_index: str | int) -> Phase:
        """A phase by position, or by its structure name"""
        if isinstance(name_or_index, int):
            return self[name_or_index]

        for phase in self:
            if phase.name == name_or_index:
                return phase

        raise KeyError(
            f"No phase named {name_or_index}, phases are: "
            f"{[phase.name for phase in self]}"
        )

    @property
    def weight_fractions(self) -> np.ndarray:
        """Mass fraction of each phase, summing to 1 (Hill & Howard, 1987):

            W_p = S_p (Z M V)_p / sum_i S_i (Z M V)_i

        S is the phase's scale, Z the formula units per cell, M the formula
        mass and V the cell volume. Assumes the sample is entirely crystalline
        and the listed phases are all there is (no amorphous content)."""
        weights = np.array([float(phase.scale) * phase.zmv for phase in self])
        total = np.sum(weights)

        if total <= 0:
            raise ValueError("Phase scales must sum to a positive number")

        return weights / total
