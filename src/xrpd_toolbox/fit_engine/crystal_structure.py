"""The crystal structure: lattice, atoms and space group, expansion of the
asymmetric unit by symmetry, CIF loading, and calculation of reflection
positions and intensities."""

import re
from collections.abc import Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, NamedTuple, TypeAlias

import matplotlib.pyplot as plt
import numpy as np
from pydantic import GetCoreSchemaHandler
from pydantic_core import core_schema

# from numba import njit
from xrpd_toolbox.constants.constants import (
    ELEMENT_ATOMIC_NUMBER,
    get_atomic_mass,
)
from xrpd_toolbox.core import (
    DataType,
    Parameter,
)
from xrpd_toolbox.fit_engine.atom import Atoms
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
    LatticeType,
    crystal_lattice_factory,
)
from xrpd_toolbox.fit_engine.peaks import (
    PeakProfile,
    peak_factory,
)
from xrpd_toolbox.fit_engine.reflections import (
    allowed_hkl_box,
    filter_hkl_by_q,
    hkl_bounds,
    hkl_laue_reduction,
    merge_peaks,
)
from xrpd_toolbox.fit_engine.structure_factor import calculate_structure_factor
from xrpd_toolbox.fit_engine.symmetry import (
    SpaceGroup,
    format_space_group_name,
    get_symmetry_tables,
)
from xrpd_toolbox.utils.cif_reader import read_cif
from xrpd_toolbox.utils.unit_conversion import (
    q_space_to_theta,
)

CrystalType: TypeAlias = Literal["powder", "single-crystal"]


ITC_TABLES = get_symmetry_tables()


def apply_symmetry_operations_to_atoms(
    asymmetric_atoms: Atoms, rotations: np.ndarray, translations: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Expand asymmetric unit → full unit cell (vectorised)."""

    # base_pos = np.array([a.xyz for a in asymmetric_atoms])
    # base_occ = np.array([a.occupancy for a in asymmetric_atoms])
    # base_b = np.array([a.b_iso for a in asymmetric_atoms])
    # base_el = np.array([a.element for a in asymmetric_atoms])

    positions = (
        np.einsum("sij,aj->sai", rotations, asymmetric_atoms.xyz, optimize=True)
        + translations[:, None, :]
    )

    # round before wrapping, so a coordinate like 0.99999999999 becomes 0, not 1
    positions = np.round(positions, 10) % 1.0

    positions = positions.reshape(-1, 3)
    occupancies = np.tile(asymmetric_atoms.occupancies, len(rotations))
    b_iso = np.tile(np.asarray(asymmetric_atoms.b_iso, dtype=float), len(rotations))
    elements = np.tile(asymmetric_atoms.elements, len(rotations))
    atom_index = np.tile(np.arange(len(asymmetric_atoms.xyz)), len(rotations))

    # an atom on a special position is generated more than once by the
    # symmetry operations, so keep one copy of each. Duplicates are found per
    # asymmetric-unit atom: different atoms sharing a site (eg. a mixed
    # occupancy site) are all kept.
    _, idx = np.unique(
        np.column_stack([atom_index, positions]), axis=0, return_index=True
    )

    positions = positions[idx]
    occupancies = occupancies[idx]
    b_iso = b_iso[idx]
    elements = elements[idx]

    return positions, occupancies, b_iso, elements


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
    atoms: Atoms
    name: str | None = None
    source: str | None = None
    # symmetry_operations: npt.NDArray[np.str_] | None = None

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

    # @cached_property
    @property
    def element_array(self):
        # element_array = np.array([a.element for a in self.atoms])  # (N_atoms, 3)
        return self.atoms.elements

    @property
    def positions(self):
        """Turns the list of Atoms into a vectorised numpy array
        for fast computation later"""
        # positions = np.stack([a.xyz for a in self.atoms])  # (N_atoms, 3)
        return self.atoms.xyz

    @property
    def occupancies(self):
        # occ_array = np.array([a.occupancy for a in self.atoms])  # (N_atoms,)
        return self.atoms.occupancies

    @property
    def b_iso_array(self):
        # b_iso_array = np.array([a.b_iso for a in self.atoms])  # (N_atoms,)
        return np.asarray(self.atoms.b_iso, dtype=float)

    # @cached_property
    @property
    def atomic_numbers(self):
        atomic_numbers = np.array(
            [ELEMENT_ATOMIC_NUMBER[el] for el in self.atoms.elements]
        )  # (N_atoms,)
        return atomic_numbers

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
        rotations, translations = self.get_symmetry_operations()
        _, occupancies, _, elements = apply_symmetry_operations_to_atoms(
            self.atoms, rotations, translations
        )
        masses = np.array([get_atomic_mass(element_symbol(e)) for e in elements])
        return float(np.sum(occupancies * masses))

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

        reciprocal_lattice_matrix = self.reciprocal_lattice_matrix()
        rotations, translations = self.get_symmetry_operations()

        # g, g_star = lattice_to_metric(
        #     self.lattice.a,
        #     self.lattice.b,
        #     self.lattice.c,
        #     self.lattice.alpha,
        #     self.lattice.beta,
        #     self.lattice.gamma,
        # )

        q_max = 4 * np.pi / wavelength

        hkl = self.generate_structure_hkls(
            reciprocal_lattice_matrix, rotations, translations, q_max
        )

        # hkl, multiplicity = hkl_laue_reduction(hkl, rotations)

        # mask = allowed_reflections_simple(hkl, self.centering)
        # hkl = hkl[mask]

        # d_space = d_spacing(hkl, g_star)
        # Bragg angle
        # theta = np.arcsin(wavelength / (2 * d_space))
        # s = np.sin(theta) / wavelength

        if mode == "powder" and multiplicity_method:
            hkl, multiplicity = hkl_laue_reduction(hkl, rotations)
        else:
            multiplicity = np.ones(len(hkl))
        multiplicity = np.asarray(multiplicity, dtype=float)

        q_vec = q_vectors_from_hkl(hkl, reciprocal_lattice_matrix)
        q = q_magnitude(q_vec)

        # print(q.shape, hkl.shape)
        assert q.shape[0] == hkl.shape[0]

        sort_index = np.argsort(q)
        q = q[sort_index]
        q_vec = q_vec[sort_index]
        hkl = hkl[sort_index]
        multiplicity = multiplicity[sort_index]

        theta = q_space_to_theta(q, wavelength=wavelength)  # in radians still
        two_theta = 2 * theta
        peak_centres_tthdeg = np.degrees(two_theta)

        # positions = self.positions
        # occupancies = self.occupancies
        # b_iso = self.b_iso_array
        # elements = self.element_array

        positions, occupancies, b_iso, elements = apply_symmetry_operations_to_atoms(
            self.atoms, rotations, translations
        )

        structure_factor = calculate_structure_factor(
            hkl=hkl,
            positions=positions,
            occupancy=occupancies,
            b_iso=b_iso,
            elements=elements,
            q=q,
        )

        # |F|^2 of each reflection, times its multiplicity (1 unless the
        # equivalents were reduced to one with multiplicity_method)
        weighted_f_squared = multiplicity * np.abs(structure_factor) ** 2

        intensity = weighted_f_squared / (self.volume**2)

        if mode == "powder":
            intensity = intensity * lorentz_factor(theta)

        # reflections at the same angle (symmetry equivalents, and accidental
        # overlaps such as Si 333 / 511) make one peak
        peak_centres_tthdeg, hkl, (intensity, weighted_f_squared, multiplicity) = (
            merge_peaks(
                peak_centres_tthdeg, hkl, intensity, weighted_f_squared, multiplicity
            )
        )

        return CalculatedReflections(
            hkl=hkl,
            two_theta=peak_centres_tthdeg,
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
            peaks.append(peak_func(amplitude=inten, centre=tth))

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
            peaks.append(peak_func(amplitude=inten, centre=tth))

        profile = PeakProfile(
            x=x, peaks=peaks, background=backround, phase_scale=phase_scale, wdt=wdt
        )

        return profile.calculate_profile()

    def plot_unit_cell(
        self,
    ):
        """
        Plot full unit cell (symmetry-expanded).
        """

        # Apply symmetry
        rotations, translations = self.get_symmetry_operations()

        positions, occupancies, b_iso, elements = apply_symmetry_operations_to_atoms(
            self.atoms,
            rotations,
            translations,
        )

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


def cif_to_structure(cif_filepath: str | Path) -> Structure:
    spacegroup_symbol, lattice, atoms, symmetry_operations, name = read_cif(
        str(cif_filepath)
    )

    spacegroup = format_space_group_name(spacegroup_symbol)

    sg = ITC_TABLES[spacegroup]
    crystal_class = sg["crystal_class"]

    latticecls = crystal_lattice_factory(crystal_class)
    lattice = latticecls.model_validate(lattice)

    structure = Structure(
        spacegroup=spacegroup,
        lattice=lattice,
        atoms=atoms,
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
    phase follows from the scales of all of them: see Phases.weight_fractions."""

    structure: Structure
    scale: float | Parameter = _scale_parameter()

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

    refine_all() / refine_none() act on every parameter of every phase, eg. to
    refine only the scales:
        phases.refine_none(keep_refined=["scale"])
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

    def refine_all(self, keep_fixed: list[str] | None = None):
        """Refine every parameter of every phase, except those named in keep_fixed"""
        for phase in self:
            phase.refine_all(keep_fixed=keep_fixed)

    def refine_none(self, keep_refined: list[str] | None = None):
        """Fix every parameter of every phase, except those named in keep_refined"""
        for phase in self:
            phase.refine_none(keep_refined=keep_refined)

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
