"""Whole-pattern refinement of powder data: the phases (Rietveld, Le Bail or
Pawley, mixed as needed: see phases), the zero offset, the instrument
resolution function, the background, and the corrections (to every phase, or
each phase's own), from which each phase's reflections become its pattern
(see Profile); and the fit statistics."""

from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from pydantic import Field, PrivateAttr, computed_field
from scipy import sparse

from xrpd_toolbox.core import Parameter, ParameterArray
from xrpd_toolbox.fit_engine.background import (
    Background,
    BackgroundType,
    ConstantBackground,
)
from xrpd_toolbox.fit_engine.crystal_structure import reuse_if_unchanged
from xrpd_toolbox.fit_engine.fit_statistics import (
    calculate_chi_squared,
    calculate_expected_r_factor,
    calculate_goodness_of_fit,
    calculate_reduced_chi_squared,
    calculate_rp,
    calculate_rwp,
    calculate_weights,
)
from xrpd_toolbox.fit_engine.fitting_core import Model
from xrpd_toolbox.fit_engine.peak_shape_functions import (
    IRF,
    FCJPseudoVoigt,
    IntrumentResolutionFunction,
)
from xrpd_toolbox.fit_engine.phases import (
    HklPhase,
    Phases,
    PhaseT,
    RietveldPhase,
)
from xrpd_toolbox.fit_engine.profile import PhaseProfile, Profile
from xrpd_toolbox.fit_engine.profile_corrections import (
    ProfileCorrection,
    ProfileCorrectionType,
)
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData

CorrectionT = TypeVar("CorrectionT", bound=ProfileCorrection)
IRFT = TypeVar("IRFT", bound=IRF)
BackgroundT = TypeVar("BackgroundT", bound=Background)
ComponentT = TypeVar("ComponentT")


def _as_type(component: Any, expected: type[ComponentT], name: str) -> ComponentT:
    if not isinstance(component, expected):
        raise TypeError(
            f"The {name} is a {type(component).__name__}, not a {expected.__name__}"
        )
    return component


# Le Bail extraction (see le_bail_extraction): iterated until no point of the
# pattern changes by more than this fraction of its standard error, at most
# this often
LE_BAIL_TOLERANCE = 1e-4
LE_BAIL_ITERATIONS = 200
# an extracted intensity is never less than this fraction of the strongest:
# it could never grow back from 0, and only slowly from much less
MIN_INTENSITY_FRACTION = 1e-6
# peaks closer than this fraction of their width are one peak to the data
# (see overlapping_peaks)
OVERLAP_FRACTION = 0.1


def overlapping_peaks(
    positions: np.ndarray, fwhm: np.ndarray, fraction: float = OVERLAP_FRACTION
) -> np.ndarray:
    """A group label for each peak: a peak closer than fraction of its FWHM
    to the next is in its group. The data can't tell such peaks apart, so
    their share of the intensity is not determined (eg. GdOHCO3's 202 and 211,
    0.001 degrees apart): see le_bail_extraction"""
    order = np.argsort(positions)
    widths = np.asarray(fwhm)[order]
    gaps = np.diff(np.asarray(positions)[order]) >= fraction * np.minimum(
        widths[1:], widths[:-1]
    )
    labels = np.empty(len(order), dtype=int)
    labels[order] = np.concatenate([[0], np.cumsum(gaps)])
    return labels


def le_bail_extraction(
    shapes: sparse.csc_array,
    intensities: np.ndarray,
    observed: np.ndarray,
    others: np.ndarray,
    weights: np.ndarray,
    tolerance: np.ndarray | float,
    update: np.ndarray | None = None,
    groups: np.ndarray | None = None,
    max_iterations: int = LE_BAIL_ITERATIONS,
) -> np.ndarray:
    """The intensities of the peaks (the columns of shapes, at unit
    intensity) that share the observed pattern, less the rest of the
    calculated pattern (others: the background and any other phase), in
    proportion to their calculated profiles: Le Bail's partition (Le Bail et
    al. 1988), each point weighted as in the least squares (eg. 1 / sigma^2,
    see calculate_weights),

        I_k <- I_k * sum_i(shape_k(x_i) * weight_i * (observed_i - others_i))
                     / sum_i(shape_k(x_i) * weight_i * peaks_i)

    with peaks = shapes @ I. Its fixed point is the least-squares
    intensities, so alternated with a least-squares refinement the two
    minimise the same chi-squared. Le Bail's formula weights each point by
    1 / peaks_i instead (the Richardson-Lucy iteration), which minimises
    another measure, and the alternation drifts (eg. TbOHCO3's Lorentzian
    width grew, and its background fell, with every refinement).

    Peaks of one group (see overlapping_peaks) are updated as one, keeping
    their ratio: the data can't tell them apart, and the iteration would only
    creep towards one of them. Iterated until no point of the calculated
    pattern changes by more than tolerance (eg. a fraction of its standard
    error), at most max_iterations times. Only the peaks where update (by
    default all) change, and none to less than MIN_INTENSITY_FRACTION of the
    strongest."""
    intensities = np.asarray(intensities, dtype=float)
    n_peaks = len(intensities)
    update = np.ones(n_peaks, dtype=bool) if update is None else update
    groups = np.arange(n_peaks) if groups is None else groups
    floor = MIN_INTENSITY_FRACTION * max(float(np.max(intensities)), 1e-300)
    observed_peaks = shapes.T @ (weights * (observed - others))

    def step(i: np.ndarray, peaks: np.ndarray) -> np.ndarray:
        # each group's observed / calculated, weighted by its peaks' profiles
        found = np.bincount(groups, i * observed_peaks)[groups]
        expected = np.bincount(groups, i * (shapes.T @ (weights * peaks)))[groups]
        share = np.ones_like(i)
        np.divide(found, expected, out=share, where=update & (expected > 0))
        return np.maximum(i * share, floor)

    i = np.maximum(intensities, floor)
    peaks = shapes @ i
    for _ in range(max_iterations):
        new = step(i, peaks)
        new_peaks = shapes @ new
        converged = np.all(np.abs(new_peaks - peaks) <= tolerance)
        i, peaks = new, new_peaks
        if converged:
            break
    return i


# the largest starting h_l / s_l of refine_axial_heights
START_MAX_H_L_RATIO = 0.5


class PatternRefinement(Model[ScatteringData]):
    """A whole-pattern model of powder data:

        y_calc = sum over phases of their peaks + background

    Each phase gives its reflections and their intensities (see phases): a
    RietveldPhase from its structure times its scale (there is no separate
    overall scale: it would be 100% correlated with the phase scales), an
    HklPhase from intensities of its own. weight_fractions gives the amount
    of each RietveldPhase.

    Where an HklPhase overlaps another phase strongly, its intensities and
    the other's scale trade off: they can't both be determined there."""

    phases: Phases

    zero_offset: Parameter = Parameter(value=0, bounds=[-10, 10])

    # instrument and sample corrections (polarisation, absorption, sample
    # displacement...), applied to every phase. By default the data's
    # radiation's (see Radiation.default_corrections): x-rays are corrected
    # for polarisation
    corrections: list[ProfileCorrectionType] = Field(
        default_factory=lambda validated: validated[
            "data"
        ].radiation.default_corrections()
    )

    irf: IntrumentResolutionFunction = Field(default=FCJPseudoVoigt())

    background: BackgroundType = Field(
        default_factory=lambda: ConstantBackground(value=Parameter(value=0))
    )

    profile: Profile | None = Field(
        default=None, repr=False
    )  # the calculated pattern, updated each time calculate_profile is run

    _peak_cache: dict = PrivateAttr(default_factory=dict)

    def model_post_init(self, __context: Any):
        super().model_post_init(__context)

        # the absolute scale of the calculated intensities depends on the
        # structures and the counting time, so the starting phase scales can be
        # many orders of magnitude out. Before anything has been calculated,
        # scale them to fit the data (keeping their ratios, so the weight
        # fractions are unchanged), then share what they leave between the
        # peaks of any HklPhase. A saved refinement keeps its own.
        # The estimate is the starting point, so it is the initial value too.
        if self.profile is None and len(self.phases) > 0:
            self.estimate_scale()
            for phase in self.phases.scales:
                phase.initial_value = phase.value
            # a start for every peak of every HklPhase, Le Bail or Pawley
            if hkl_phases := self.phases.of_type(HklPhase):
                profile = self._calculate()
                self._extract_intensities(profile, hkl_phases, every_peak=True)
                self.profile = profile

    def phase_as(self, name_or_index: str | int, phase_type: type[PhaseT]) -> PhaseT:
        """A phase, which must be a phase_type: typed as one, eg.
        model.phase_as(0, RietveldPhase).structure (see Phases.get_phase).
        (Or keep a reference to the phase you gave the model.)"""
        return self.phases.get_phase(name_or_index, phase_type)

    def add_cif(
        self, cif_filepath: str | Path, weight_fraction: float | None = None
    ) -> RietveldPhase:
        """Add a phase from a cif file at weight_fraction of the sample, eg.
        0.1 for 10%, keeping the ratios of the existing phases."""
        return self.phases.add_cif(cif_filepath, weight_fraction=weight_fraction)

    def estimate_scale(self) -> float:
        """Multiply every RietveldPhase's scale by the least-squares best
        factor to fit their peaks to the background-subtracted data, keeping
        their ratios (so the weight fractions) and everything else fixed.

        Returns the factor the scales were multiplied by."""
        profile = self._calculate()
        peaks = sum(
            (
                phase_profile.pattern_intensity
                for phase, phase_profile in zip(
                    self.phases, profile.phases, strict=True
                )
                if isinstance(phase, RietveldPhase)
            ),
            np.zeros_like(profile.background),
        )

        y_minus_background = self.data.y - profile.background
        # differences at rounding level are nothing above the background
        rounding = 1e-9 * float(np.max(np.abs(self.data.y), initial=0.0))
        y_minus_background[np.abs(y_minus_background) <= rounding] = 0.0
        denominator = float(np.dot(peaks, peaks))
        scale = (
            float(np.dot(peaks, y_minus_background)) / denominator if denominator else 0
        )

        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0  # no peaks in range, or nothing above background

        for parameter in self.phases.scales:
            parameter.value = float(parameter) * scale

        return scale

    @computed_field
    @property
    def weight_fractions(self) -> list[float]:
        """Mass fraction of each phase, in the same order as phases: nan for
        an HklPhase (see Phases.weight_fractions)"""
        if len(self.phases) == 0:
            return []
        try:
            return self.phases.weight_fractions.tolist()
        except ValueError:  # every scale is zero, or no RietveldPhase
            return [np.nan] * len(self.phases)

    def _peak_shapes(self, profile: Profile, phase: PhaseProfile) -> sparse.csc_array:
        """Each of the phase's peaks at unit intensity (at every wavelength,
        each by its share), as the columns of a sparse (x, peak) matrix: the
        phase's pattern is shapes @ intensities"""
        x, centres, shares, broadening = self._peak_inputs(profile, phase)
        lines, n_peaks = centres.shape
        rows, columns, values = [], [], []
        for k in range(n_peaks):
            shape = self.irf.calculate_profile(
                x=x,
                peak_centres=centres[:, k],
                peak_intensities=shares[:, k],
                **{name: np.full(lines, b[k]) for name, b in broadening.items()},
            )
            (inside,) = np.nonzero(shape)
            rows.append(inside)
            columns.append(np.full(len(inside), k))
            values.append(shape[inside])
        return sparse.csc_array(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
            shape=(len(x), n_peaks),
        )

    def _extract_intensities(
        self,
        profile: Profile,
        phases: list[HklPhase] | None = None,
        every_peak: bool = False,
    ) -> None:
        """Share the observed intensity between the peaks of each HklPhase of
        phases (by default those of method "le_bail"), in proportion to their
        calculated profiles, weighted as the refinement's least squares (see
        le_bail_extraction, calculate_weights; peaks the data can't tell
        apart, of any phase, keep their ratio), the peaks set to refine only
        unless every_peak, until no point of the pattern changes by more than
        LE_BAIL_TOLERANCE of its standard error, with everything else fixed.
        The rest of the pattern includes the background and every other
        phase, so a peak overlapping another phase's gets only what that
        doesn't explain. The intensities, and the profile, are updated."""
        if phases is None:
            phases = [
                p
                for p in self.phases.of_type(HklPhase)
                if p.method == "le_bail" and p.intensities is not None
            ]
        position = {id(phase): k for k, phase in enumerate(self.phases)}
        extracted = [(phase, profile.phases[position[id(phase)]]) for phase in phases]
        if not extracted:
            return

        shapes = [self._peak_shapes(profile, pp) for _, pp in extracted]
        update = np.concatenate(
            [
                np.ones(len(pp.peak_intensities), dtype=bool)
                if every_peak or phase.intensities is None
                else np.array(phase.intensities.refine, dtype=bool)
                for phase, pp in extracted
            ]
        )
        start = np.concatenate([pp.peak_intensities for _, pp in extracted])
        others = profile.intensity - sum(pp.pattern_intensity for _, pp in extracted)
        weights = calculate_weights(y_obs=self.data.y, y_obs_error=self.data.e)
        groups = overlapping_peaks(
            np.concatenate([pp.peak_positions for _, pp in extracted]),
            # set with the patterns (see _calculate_peaks)
            np.concatenate([np.asarray(pp.peak_fwhm, float) for _, pp in extracted]),
        )
        found = le_bail_extraction(
            sparse.csc_array(sparse.hstack(shapes)),
            start,
            np.asarray(self.data.y, dtype=float),
            others,
            weights,
            LE_BAIL_TOLERANCE / np.sqrt(weights),
            update,
            groups,
        )

        ends = np.cumsum([len(pp.peak_intensities) for _, pp in extracted])[:-1]
        for (phase, pp), s, i, i0 in zip(
            extracted, shapes, np.split(found, ends), np.split(start, ends), strict=True
        ):
            assert phase.intensities is not None
            total = i / np.maximum(i0, 1e-300)
            phase.intensities.value[:] = phase.intensities.value * total
            pp.peak_intensities = i
            pp.structure_factors = pp.structure_factors * np.sqrt(total)
            pp.pattern_intensity = s @ i

    def refine_axial_heights(self) -> None:
        """Refine both FCJ axial divergence heights, s_l and h_l, with
        h_l <= s_l: h_l is constrained to s_l * irf.h_l_ratio, and the ratio
        (bounded to [0, 1]) is refined in its place.

        Not the default: h_l is usually fixed, as the two are strongly
        correlated. The profile is unchanged by swapping s_l and h_l, so the
        larger refined height is s_l whichever of the sample and detector it
        belongs to. s_l and h_l_ratio are set to refine; to choose again, eg.
        model.refine_only(irf.s_l, irf.h_l_ratio, ...).

        Equal heights are a stationary point (by the symmetry, the profile
        does not change to first order in s_l - h_l), where the refinement
        stays. So the ratio starts at no more than START_MAX_H_L_RATIO,
        keeping s_l + h_l, the combination the data fix best."""
        irf = self.irf_as(FCJPseudoVoigt)

        s_l, h_l = sorted((float(irf.s_l), float(irf.h_l)), reverse=True)
        total = s_l + h_l
        ratio = min(h_l / s_l, START_MAX_H_L_RATIO) if s_l > 0 else 0.0

        irf.s_l = Parameter(value=total / (1 + ratio), bounds=[0, np.inf])
        irf.h_l_ratio = Parameter(value=ratio, bounds=[0, 1])
        irf.h_l = Parameter(bounds=[0, np.inf], expr="irf.s_l * irf.h_l_ratio")
        self.apply_constraints()

    def irf_as(self, irf_type: type[IRFT]) -> IRFT:
        """The irf, which must be an irf_type: typed as one, so that its own
        parameters are, eg. model.irf_as(FCJPseudoVoigt).s_l.refine = False.
        (Or keep a reference to the irf you gave the model.)"""
        return _as_type(self.irf, irf_type, "irf")

    def background_as(self, background_type: type[BackgroundT]) -> BackgroundT:
        """The background, which must be a background_type: typed as one, eg.
        model.background_as(ChebyshevBackground).coefficients"""
        return _as_type(self.background, background_type, "background")

    def get_correction(self, correction_type: type[CorrectionT]) -> CorrectionT:
        """The first correction of this type, eg.
        model.get_correction(SampleDisplacement).parallel.refine = False"""
        for correction in self.corrections:
            if isinstance(correction, correction_type):
                return correction

        raise KeyError(
            f"No {correction_type.__name__} in corrections: "
            f"{[type(c).__name__ for c in self.corrections]}"
        )

    def _calculate_background(self) -> np.ndarray:
        return self.background.calculate(x=self.data.x)

    def _peak_inputs(
        self, profile: Profile, phase: PhaseProfile
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """x and the phase's peak centres for its IRF, one row per wavelength
        of the data's radiation (see Radiation.emission_lines), each
        wavelength's share of every peak,
        and the sample broadening: the peak shape depends on the true angle,
        without the zero offset"""
        zero_offset = float(self.zero_offset)
        # sample broadening, only for an IRF that takes it (see
        # ThompsonCoxHastingsWidths)
        broadening = {}
        if phase.gaussian_broadening is not None:
            broadening["gaussian"] = phase.gaussian_broadening
        if phase.lorentzian_broadening is not None:
            broadening["lorentzian"] = phase.lorentzian_broadening
        offsets, shares = self.data.radiation.emission_lines(phase.bragg_two_theta)
        centres = phase.peak_positions - zero_offset + offsets
        return profile.x - zero_offset, centres, shares, broadening

    def _phase_peaks(self, profile: Profile, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Phase k's pattern, and its peak widths at the main wavelength.

        The last ones are reused while the IRF and the phase's peaks are
        unchanged: eg. while the Jacobian moves the background"""
        x, centres, shares, broadening = self._peak_inputs(profile, profile.phases[k])
        intensities = shares * profile.phases[k].peak_intensities
        inputs: list = [type(self.irf), self.irf.model_dump_json()]
        inputs += [x, centres, intensities]
        for name in sorted(broadening):
            inputs += [name, broadening[name]]

        def calculate() -> tuple[np.ndarray, np.ndarray]:
            pattern = self.irf.calculate_profile(
                x=x,
                peak_centres=centres.ravel(),
                peak_intensities=intensities.ravel(),
                **{name: np.tile(b, len(centres)) for name, b in broadening.items()},
            )
            widths = self.irf.calculate_peak_widths(centres[0], **broadening)
            fwhm = np.asarray(widths[0] if isinstance(widths, tuple) else widths)
            for array in (pattern, fwhm):  # shared between calls
                array.setflags(write=False)
            return pattern, fwhm

        cache = self._peak_cache.setdefault(k, {})
        return reuse_if_unchanged(cache, tuple(inputs), calculate)

    def _calculate_peaks(self, profile: Profile) -> None:
        """Each phase's pattern (and peak widths) from its reflections"""
        for k, phase in enumerate(profile.phases):
            phase.pattern_intensity, phase.peak_fwhm = self._phase_peaks(profile, k)

    def _build_profile(self) -> Profile:
        """Every phase's reflections at their Bragg angles (plus the zero
        offset), before any corrections; and the background"""
        zero_offset = float(self.zero_offset)
        phases = [phase.phase_profile(self.data, zero_offset) for phase in self.phases]
        if len(phases) == 0:
            raise ValueError("The refinement has no phases")

        x = np.asarray(self.data.x, dtype=float)
        background = np.broadcast_to(
            np.asarray(self._calculate_background(), dtype=float), x.shape
        ).copy()
        return Profile(
            x=x,
            background=background,
            phases=phases,
            wavelength=self.data.wavelength,
        )

    def _calculate(self) -> Profile:
        """Build the profile, apply the corrections to every phase, then each
        phase's own, then calculate the peaks"""
        profile = self._build_profile()

        for correction in self.corrections:
            correction.apply(profile)

        for phase, phase_profile in zip(self.phases, profile.phases, strict=True):
            # the same profile holding only this phase
            phase_only = profile.model_copy(update={"phases": [phase_profile]})
            for correction in phase.corrections:
                correction.apply(phase_only)

        self._calculate_peaks(profile)

        return profile

    def extracted_parameters(self) -> list[Parameter | ParameterArray]:
        """The intensities of every "le_bail" HklPhase: extracted from the
        data (those set to refine), never refined by least squares"""
        return [
            phase.intensities
            for phase in self.phases.of_type(HklPhase)
            if phase.method == "le_bail" and phase.intensities is not None
        ]

    def after_iteration(self) -> None:
        """Extract the intensities of every "le_bail" HklPhase that are set
        to refine, at the current values (see Model.after_iteration): they
        follow the refinement, fitted between its iterations. Those fixed
        keep their values"""
        if not any(np.any(leaf.refine) for leaf in self.extracted_parameters()):
            return
        profile = self._calculate()
        self._extract_intensities(profile)
        self.profile = profile

    def calculate_profile(self) -> np.ndarray:
        """The calculated pattern at each data x. The Profile it came from
        (reflections, intensities, each phase's pattern...) is kept as
        self.profile."""
        self.profile = self._calculate()
        return self.profile.intensity

    def peak_positions(self) -> np.ndarray | None:
        if self.profile is None:
            return None
        return self.profile.peak_positions

    @computed_field
    @property
    def chi_squared(self) -> float:
        if self.profile is None:
            return np.inf

        return calculate_chi_squared(
            y_calc=self.profile.intensity, y_obs=self.data.y, y_obs_error=self.data.e
        )

    @computed_field
    @property
    def reduced_chi_squared(self) -> float:
        """chi-squared / (N observations - P refined parameters)"""
        if self.profile is None:
            return np.inf

        return calculate_reduced_chi_squared(
            y_calc=self.profile.intensity,
            y_obs=self.data.y,
            n_parameters=len(self.get_refinement_parameters()),
            y_obs_error=self.data.e,
        )

    @computed_field
    @property
    def rwp(self) -> float:
        """Weighted profile R-factor, in % (inf before a profile is calculated)"""
        if self.profile is None:
            return np.inf

        return 100 * calculate_rwp(
            y_calc=self.profile.intensity,
            y_obs=self.data.y,
            y_obs_error=self.data.e,
        )

    @computed_field
    @property
    def rp(self) -> float:
        """Profile R-factor, in % (inf before a profile is calculated)"""
        if self.profile is None:
            return np.inf

        return 100 * calculate_rp(
            y_calc=self.profile.intensity,
            y_obs=self.data.y,
        )

    @computed_field
    @property
    def rexp(self) -> float:
        """Expected R-factor, in %: the best Rwp the counting statistics allow
        with this many refined parameters"""
        return 100 * calculate_expected_r_factor(
            y_obs=self.data.y,
            n_parameters=len(self.get_refinement_parameters()),
            y_obs_error=self.data.e,
        )

    @computed_field
    @property
    def goof(self) -> float:
        """Goodness of fit, Rwp / Rexp = sqrt(reduced chi-squared). 1 is a fit
        as good as the counting statistics allow (inf before a profile is
        calculated)"""
        if self.profile is None:
            return np.inf

        return calculate_goodness_of_fit(
            y_calc=self.profile.intensity,
            y_obs=self.data.y,
            n_parameters=len(self.get_refinement_parameters()),
            y_obs_error=self.data.e,
        )

    def calculate_residual(self) -> np.ndarray:
        # http://pd.chem.ucl.ac.uk/pdnn/refine1/practice.htm

        return self.data.y - self.calculate_profile()
