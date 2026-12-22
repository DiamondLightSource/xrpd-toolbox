"""The phases of a PatternRefinement. Each phase gives its reflections, and
says where their intensities come from:

    RietveldPhase   from a crystal structure, times a refined scale
    HklPhase        from its space group and cell alone, with one intensity
                    per peak: extracted from the data (Le Bail) or refined
                    by least squares (Pawley). For a phase whose structure
                    isn't known

Phases of either kind can be mixed in one refinement, eg. a known phase and
an unknown impurity (as TOPAS mixes str and hkl_Is phases). Subclass Phase
for another kind: it is saved and loaded like the built-in ones (see
Component).
"""

from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal, NamedTuple, TypeVar

import numpy as np
from pydantic import Field, GetCoreSchemaHandler
from pydantic_core import core_schema

from xrpd_toolbox.core import Parameter, ParameterArray
from xrpd_toolbox.fit_engine.cell_geometry import (
    reciprocal_lattice_matrix,
    unit_cell_volume,
)
from xrpd_toolbox.fit_engine.crystal_structure import (
    ITC_TABLES,
    Structure,
    cif_to_structure,
    sorted_reflections,
)
from xrpd_toolbox.fit_engine.fitting_core import Component, ComponentOf
from xrpd_toolbox.fit_engine.intensity_corrections import lorentz_factor
from xrpd_toolbox.fit_engine.lattice import (
    LatticeParameter,
    LatticeType,
    crystal_lattice_factory,
)
from xrpd_toolbox.fit_engine.profile import PhaseProfile
from xrpd_toolbox.fit_engine.profile_corrections import ProfileCorrectionType
from xrpd_toolbox.fit_engine.reflections import (
    equivalent_reflections,
    laue_canonical,
)
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData
from xrpd_toolbox.utils.caching import array_cache, read_only
from xrpd_toolbox.utils.unit_conversion import q_space_to_theta


class Phase(Component):
    """One phase in the sample. Subclasses give its reflections and their
    intensities, before any corrections (phase_profile).

    corrections apply to this phase only (eg. its crystallite size or
    texture), after the refinement's, which apply to every phase."""

    type_field: ClassVar[str] = "phase_type"

    name: str | None = None
    corrections: list[ProfileCorrectionType] = Field(default_factory=list)

    def phase_profile(self, data: ScatteringData, zero_offset: float) -> PhaseProfile:
        """The reflections at their Bragg angles (at the data's main
        wavelength) plus zero_offset, with their intensities before any
        corrections"""
        raise NotImplementedError

    def to_cif(self, cif_filepath: str | Path | None = None) -> str:
        """The phase's structure as a cif (see Structure.to_cif)"""
        raise NotImplementedError(f"A {type(self).__name__} has no structure")


PhaseType = Annotated[Phase, ComponentOf(Phase)]
PhaseT = TypeVar("PhaseT", bound=Phase)


def _empty_pattern(data: ScatteringData) -> np.ndarray:
    return np.zeros_like(data.x, dtype=float)


# peaks this far (degrees 2theta) outside the data are indexed too: their
# tails reach into it
INDEX_MARGIN = 1.0


class RietveldPhase(Phase):
    """A phase of known crystal structure, and its scale factor, which sets
    how strongly it diffracts: the amount of each phase follows from the
    scales of all of them (see Phases.weight_fractions)."""

    structure: Structure
    scale: Parameter = Parameter(1.0, bounds=[0, np.inf])

    @classmethod
    def from_cif(cls, cif_filepath: str | Path, scale: float = 1.0) -> "RietveldPhase":
        structure = cif_to_structure(cif_filepath)
        return cls(
            name=structure.name or Path(cif_filepath).stem,
            structure=structure,
            scale=Parameter(scale, bounds=[0, np.inf]),
        )

    def to_cif(self, cif_filepath: str | Path | None = None) -> str:
        """The structure as a cif (see Structure.to_cif)"""
        return self.structure.to_cif(cif_filepath)

    @property
    def zmv(self) -> float:
        """Z * M * V: formula units per cell * formula mass * cell volume.
        A phase's weight is proportional to scale * zmv."""
        return self.structure.cell_mass * self.structure.volume

    def phase_profile(self, data: ScatteringData, zero_offset: float) -> PhaseProfile:
        # only reflections whose peaks can reach the data (see INDEX_MARGIN)
        reflections = self.structure.calculate_reflections(
            data.wavelength,
            radiation=data.radiation.kind,
            two_theta_max=float(np.max(data.x)) + INDEX_MARGIN,
        )
        # built for every evaluation of a refinement, from arrays of matching
        # lengths: unvalidated
        return PhaseProfile.model_construct(
            name=self.name,
            hkl=reflections.hkl,
            bragg_two_theta=reflections.two_theta,
            structure_factors=reflections.structure_factors,
            multiplicities=reflections.multiplicities,
            peak_positions=reflections.two_theta + zero_offset,
            peak_intensities=float(self.scale) * reflections.intensities,
            pattern_intensity=_empty_pattern(data),
            reciprocal_lattice_matrix=self.structure.reciprocal_lattice_matrix(),
        )


class HklPeaks(NamedTuple):
    """An HklPhase's peaks, sorted by 2theta: each a set of symmetry
    equivalent reflections. Reflections that only overlap (eg. by accident of
    the cell) are kept apart, so that a peak keeps its name as the cell
    changes.

        names       each peak's index by its name: its largest equivalent, eg.
                    "1 1 1"
        hkl[i]      every reflection of peak i, shape (multiplicity, 3)
        two_theta   the Bragg angles, degrees
        volume      the cell volume"""

    names: dict[str, int]
    hkl: list[np.ndarray]
    two_theta: np.ndarray
    volume: float


@array_cache()
def hkl_peaks(
    cell: tuple[float, ...],
    rotations: np.ndarray,
    translations: np.ndarray,
    wavelength: float,
) -> HklPeaks:
    """The allowed peaks with |Q| <= 4 pi / wavelength (cached)"""
    a, b, c, alpha, beta, gamma = cell
    matrix = reciprocal_lattice_matrix(
        a, b, c, *(float(np.radians(angle)) for angle in (alpha, beta, gamma))
    )
    hkl, q, _ = sorted_reflections(
        matrix, rotations, translations, 4 * np.pi / wavelength, laue_reduce=False
    )
    canonical, first, inverse, counts = np.unique(
        laue_canonical(hkl, rotations),
        axis=0,
        return_index=True,
        return_inverse=True,
        return_counts=True,
    )
    groups = np.split(
        hkl[np.argsort(inverse.ravel(), kind="stable")], np.cumsum(counts)[:-1]
    )
    order = np.argsort(q[first], kind="stable")
    theta = q_space_to_theta(q[first][order], wavelength=wavelength)
    return HklPeaks(
        names={" ".join(map(str, canonical[i])): n for n, i in enumerate(order)},
        hkl=[groups[i] for i in order],
        two_theta=np.degrees(2 * theta),
        volume=float(unit_cell_volume(*cell, degrees=True)),
    )


@lru_cache(maxsize=16)
def indexed_reflections(
    peaks: tuple[str, ...], spacegroup: str
) -> tuple[np.ndarray, ...]:
    """Every reflection of each peak, by its name (eg. "1 1 1"): its
    equivalents in the space group, shape (multiplicity, 3) each, whatever
    the cell (cached, read-only)"""
    rotations, _ = ITC_TABLES[spacegroup].get_rotations_and_translations()
    return tuple(
        read_only(equivalent_reflections(np.array(name.split(), int), rotations))
        for name in peaks
    )


class HklPhase(Phase):
    """A phase known only by its space group and cell: its peaks (and their
    systematic absences) follow from them, and each has its own intensity, as
    a TOPAS hkl_Is phase or a GSAS-II Pawley/Le Bail phase.

    method chooses how the intensities set to refine are fitted:
        "le_bail"   extracted from the data between the iterations of a
                    refinement (Le Bail, Duroy & Fourquet, Mat. Res. Bull.
                    23, 447 (1988)), never by least squares: see
                    PatternRefinement.after_iteration. Fix them (eg.
                    model.fix_parameters(phase.intensities)) to freeze them
                    at their last values
        "pawley"    refined by least squares, like any other parameter
                    (Pawley, J. Appl. Cryst. 14, 357 (1981)), bounded to be
                    positive

    Either way the intensities are parameters with refine flags, all set when
    the peaks are indexed, and every peak starts from one Le Bail extraction
    when the refinement is made. refine_none, refine_only... fix them like any
    other: refine them too (eg. model.refine_parameters(phase.intensities))
    to keep fitting them.

    The peaks are fixed when the phase is first calculated: those within
    INDEX_MARGIN of the data, at the starting cell. To index them again (eg.
    after a large change of cell), set intensities to None.

    Intensity corrections (polarisation, texture...) make no difference: the
    intensities absorb them. A good start matters: a calculated peak away
    from its observed one gets little intensity, and so no pull towards it.
    Start from an accurate cell (eg. from indexing: within a fraction of a
    peak width at high angle) and broad peaks (eg. irf.w.set_value(0.05)),
    refined with the zero offset and background, then narrow them."""

    spacegroup: str
    lattice: LatticeType
    method: Literal["le_bail", "pawley"] = "le_bail"
    # the indexed peaks by name (see _peak_name) and their intensities (before
    # corrections), in the same order
    peaks: list[str] = Field(default_factory=list)
    intensities: ParameterArray | None = None

    @classmethod
    def from_cell(
        cls,
        spacegroup: str,
        a: float,
        b: float | None = None,
        c: float | None = None,
        alpha: float = 90.0,
        beta: float = 90.0,
        gamma: float = 90.0,
        *,
        method: Literal["le_bail", "pawley"] = "le_bail",
        **kwargs: Any,
    ) -> "HklPhase":
        """eg. HklPhase.from_cell("P 21 21 21", 7.03, 4.86, 8.47), from
        indexing. b and c are a unless given; the lattice holds only the cell
        parameters the space group leaves free, all refined. method: how the
        intensities are fitted, "le_bail" or "pawley". kwargs: the other
        fields, eg. name"""
        space_group = ITC_TABLES[spacegroup]
        cell = {
            "a": a,
            "b": a if b is None else b,
            "c": a if c is None else c,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
        }
        lattice_class = crystal_lattice_factory(space_group["crystal_class"], gamma)
        lattice = lattice_class.model_validate(
            {
                key: LatticeParameter(value) if key in "abc" else Parameter(value)
                for key, value in cell.items()
            }
        )
        return cls(
            spacegroup=space_group.spacegroup, lattice=lattice, method=method, **kwargs
        )

    @classmethod
    def from_cif(
        cls,
        cif_filepath: str | Path,
        *,
        method: Literal["le_bail", "pawley"] = "le_bail",
        **kwargs: Any,
    ) -> "HklPhase":
        """The space group and cell of a cif (its atoms are not used). method:
        how the intensities are fitted, "le_bail" or "pawley" """
        structure = Structure.load_from_cif(cif_filepath)
        return cls(
            name=structure.name or Path(cif_filepath).stem,
            spacegroup=structure.spacegroup,
            lattice=structure.lattice,
            method=method,
            **kwargs,
        )

    def to_cif(self, cif_filepath: str | Path | None = None) -> str:
        """The structure as a cif except this won't work"""
        raise NotImplementedError(
            "HKL Phases cannot be saved to a cif, because they have no structure"
        )

    def all_peaks(self, wavelength: float) -> HklPeaks:
        """Every allowed peak (see HklPeaks), indexed or not"""
        rotations, translations = ITC_TABLES[
            self.spacegroup
        ].get_rotations_and_translations()
        cell = self.lattice.cell()
        return hkl_peaks(cell, rotations, translations, float(wavelength))

    def peak_reflections(self) -> tuple[np.ndarray, ...]:
        """Every reflection of each indexed peak (see peaks, and
        indexed_reflections)"""
        return indexed_reflections(tuple(self.peaks), self.spacegroup)

    def index(self, data: ScatteringData) -> None:
        """Fix the peaks: those within INDEX_MARGIN of the data, each starting
        at intensity 1 and set to refine"""
        peaks = self.all_peaks(data.wavelength)
        low = float(np.min(data.x)) - INDEX_MARGIN
        high = float(np.max(data.x)) + INDEX_MARGIN
        self.peaks = [
            name for name, i in peaks.names.items() if low <= peaks.two_theta[i] <= high
        ]
        self.intensities = ParameterArray.from_array(
            np.ones(len(self.peaks)),
            refine=True,
            bounds=(0, np.inf),
        )

    def reciprocal_lattice_matrix(self) -> np.ndarray:
        a, b, c, alpha, beta, gamma = self.lattice.cell()
        return reciprocal_lattice_matrix(
            a, b, c, *(float(np.radians(angle)) for angle in (alpha, beta, gamma))
        )

    def phase_profile(self, data: ScatteringData, zero_offset: float) -> PhaseProfile:
        if self.intensities is None:
            self.index(data)
        assert self.intensities is not None

        hkl = self.peak_reflections()
        # the peaks' positions at the current cell: the same names, so the same
        # reflections, as the cell changes
        matrix = self.reciprocal_lattice_matrix()
        q = np.linalg.norm(np.array([h[0] for h in hkl]) @ matrix, axis=1)
        with np.errstate(invalid="ignore"):
            two_theta = np.degrees(2 * q_space_to_theta(q, wavelength=data.wavelength))
        if np.any(np.isnan(two_theta)):
            beyond = [
                name
                for name, t in zip(self.peaks, two_theta, strict=True)
                if np.isnan(t)
            ]
            raise ValueError(
                f"{self.name}: peaks {beyond} are beyond 2theta = 180 degrees: "
                "index again (set intensities to None)"
            )
        volume = float(unit_cell_volume(*self.lattice.cell(), degrees=True))
        intensities = np.array(self.intensities.value, dtype=float)
        multiplicities = np.array([len(h) for h in hkl], dtype=float)
        lorentz = lorentz_factor(np.radians(two_theta / 2))
        # intensity = multiplicity * |F|^2 / V^2 * Lorentz, as calculated from
        # a structure (see Structure.calculate_reflections)
        structure_factors = np.sqrt(
            intensities * volume**2 / (multiplicities * lorentz)
        )
        # built for every evaluation of a refinement, from arrays of matching
        # lengths: unvalidated
        return PhaseProfile.model_construct(
            name=self.name,
            hkl=list(hkl),
            bragg_two_theta=two_theta,
            structure_factors=structure_factors,
            multiplicities=multiplicities,
            peak_positions=two_theta + zero_offset,
            peak_intensities=intensities,
            pattern_intensity=_empty_pattern(data),
            reciprocal_lattice_matrix=self.reciprocal_lattice_matrix(),
        )


class Phases(list[Phase]):
    """All the phases in a sample, of any kind: saved as a plain list (each
    with its phase_type), so a refinement's parameters are eg.
    phases[0].structure.lattice.a. Typed as Phase: get a phase as its own
    kind with get_phase, eg. phases.get_phase(0, RietveldPhase).structure

    refine_all() / refine_none() act on every parameter of every phase. To
    refine only the scales of a model:
        model.refine_only(*model.phases.scales)
    """

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        # validate and serialise as a list of phases, then wrap it in Phases
        return core_schema.no_info_after_validator_function(
            cls, handler(list[PhaseType])
        )

    @classmethod
    def from_cif(
        cls,
        *cif_filepaths: str | Path,
        weight_fractions: Sequence[float] | None = None,
    ) -> "Phases":
        """RietveldPhases, eg.
        Phases.from_cif("Si.cif", "LaB6.cif", weight_fractions=[0.7, 0.3])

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

        phases = cls()
        for cif, weight_fraction in zip(cif_filepaths, weight_fractions, strict=True):
            phase = RietveldPhase.from_cif(cif)
            phase.scale.set_value(weight_fraction / phase.zmv)
            phases.append(phase)
        return phases

    def add_cif(
        self, cif_filepath: str | Path, weight_fraction: float | None = None
    ) -> RietveldPhase:
        """Add a RietveldPhase at weight_fraction of the new total weight (of
        the RietveldPhases), eg. 0.1 makes it 10%, keeping the ratios of the
        others. By default each gets an equal share."""
        phase = RietveldPhase.from_cif(cif_filepath)
        existing = self.of_type(RietveldPhase)

        if len(existing) > 0:
            if weight_fraction is None:
                weight_fraction = 1.0 / (len(existing) + 1)

            if not 0 < weight_fraction < 1:
                raise ValueError("weight_fraction must be between 0 and 1")

            existing_weight = sum(float(p.scale) * p.zmv for p in existing)
            new_weight = existing_weight * weight_fraction / (1 - weight_fraction)
            phase.scale.set_value(new_weight / phase.zmv)

        self.append(phase)
        return phase

    def of_type(self, phase_type: type[PhaseT]) -> list[PhaseT]:
        """The phases of this kind, eg. phases.of_type(HklPhase)"""
        return [phase for phase in self if isinstance(phase, phase_type)]

    @property
    def scales(self) -> list[Parameter]:
        """Every RietveldPhase's scale, eg.
        model.refine_only(*model.phases.scales)"""
        return [phase.scale for phase in self.of_type(RietveldPhase)]

    def refine_all(self) -> None:
        """Refine every parameter of every phase"""
        for phase in self:
            phase.refine_all()

    def refine_none(self) -> None:
        """Fix every parameter of every phase"""
        for phase in self:
            phase.refine_none()

    def get_phase(self, name_or_index: str | int, phase_type: type[PhaseT]) -> PhaseT:
        """A phase by position or name, which must be a phase_type: typed as
        one, eg. phases.get_phase("Silicon", RietveldPhase).structure"""
        if isinstance(name_or_index, int):
            phase = self[name_or_index]
        else:
            matches = [phase for phase in self if phase.name == name_or_index]
            if not matches:
                raise KeyError(
                    f"No phase named {name_or_index}, phases are: "
                    f"{[phase.name for phase in self]}"
                )
            phase = matches[0]

        if not isinstance(phase, phase_type):
            raise TypeError(
                f"Phase {name_or_index!r} is a {type(phase).__name__}, "
                f"not a {phase_type.__name__}"
            )
        return phase

    @property
    def weight_fractions(self) -> np.ndarray:
        """Mass fraction of each phase (Hill & Howard, 1987), in the same
        order as the phases:

            W_p = S_p (Z M V)_p / sum_i S_i (Z M V)_i

        S is the phase's scale, Z the formula units per cell, M the formula
        mass and V the cell volume. Only RietveldPhases have a mass, so the
        sum is over them, and an HklPhase's is nan (as in TOPAS). Assumes the
        RietveldPhases are all there is (no amorphous content, no HklPhase)."""
        weights = np.array(
            [
                float(phase.scale) * phase.zmv
                if isinstance(phase, RietveldPhase)
                else np.nan
                for phase in self
            ]
        )
        total = np.nansum(weights)

        if total <= 0:
            raise ValueError("Phase scales must sum to a positive number")

        return weights / total
