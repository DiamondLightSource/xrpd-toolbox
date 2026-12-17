"""Whole-pattern refinement of powder data: the phases (Rietveld, Le Bail or
Pawley, mixed as needed: see phases), the zero offset, the instrument
resolution function, the background, and the corrections (to every phase, or
each phase's own), from which each phase's reflections become its pattern
(see Profile); and the fit statistics."""

from copy import deepcopy
from pathlib import Path
from typing import Any, Self, TypeVar

import numpy as np
from pydantic import Field, computed_field
from scipy import optimize

from xrpd_toolbox.core import Parameter, ScatteringData
from xrpd_toolbox.fit_engine.background import (
    Background,
    BackgroundType,
    ConstantBackground,
)
from xrpd_toolbox.fit_engine.fit_statistics import (
    calculate_chi_squared,
    calculate_expected_r_factor,
    calculate_goodness_of_fit,
    calculate_reduced_chi_squared,
    calculate_rp,
    calculate_rwp,
)
from xrpd_toolbox.fit_engine.fitting_core import Model, RefineMethod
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
    Polarisation,
    ProfileCorrection,
    ProfileCorrectionType,
    UnpolarisedXrays,
)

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


# the largest starting h_l / s_l of refine_axial_heights
START_MAX_H_L_RATIO = 0.5


def _default_corrections(data: ScatteringData) -> list[ProfileCorrectionType]:
    """Polarisation for x-rays: synchrotron-like 0.95, or unpolarised (0.5)
    for a laboratory source; nothing for neutrons"""
    if data.radiation_type == "xray":
        return [Polarisation()]
    if data.radiation_type == "lab-xray":
        return [UnpolarisedXrays.model_copy(deep=True)]
    return []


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
    # displacement...), applied to every phase. By default x-ray data are
    # corrected for polarisation, see _default_corrections
    corrections: list[ProfileCorrectionType] = Field(
        default_factory=lambda validated: _default_corrections(validated["data"])
    )

    irf: IntrumentResolutionFunction = Field(default=FCJPseudoVoigt())

    background: BackgroundType = Field(
        default_factory=lambda: ConstantBackground(value=Parameter(value=0))
    )

    profile: Profile | None = Field(
        default=None, repr=False
    )  # the calculated pattern, updated each time calculate_profile is run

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
            self.extract_intensities()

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

    def extract_intensities(
        self, iterations: int = 5, phases: list[HklPhase] | None = None
    ) -> None:
        """Share the observed intensity above the background between the
        peaks of each HklPhase (of phases: by default all of them), in
        proportion to their calculated profiles (Le Bail et al. 1988):

            I_k <- I_k * sum_i(profile_k(x_i) * (y_obs - bkg) / (y_calc - bkg))
                         / sum_i(profile_k(x_i))

        iterations times, with everything else fixed. y_calc includes every
        phase, so a peak overlapping another phase's gets only what that
        doesn't explain."""
        if phases is None:
            phases = self.phases.of_type(HklPhase)
        if not phases:
            return

        y_obs = np.asarray(self.data.y, dtype=float)
        x_min, x_max = float(np.min(self.data.x)), float(np.max(self.data.x))

        for _ in range(iterations):
            profile = self._calculate()
            peaks = profile.intensity - profile.background
            fitted = peaks > 1e-12 * max(float(peaks.max()), 1e-300)
            ratio = np.zeros_like(peaks)
            ratio[fitted] = (y_obs - profile.background)[fitted] / peaks[fitted]

            for phase, phase_profile in zip(self.phases, profile.phases, strict=True):
                if not any(phase is p for p in phases):
                    continue
                assert isinstance(phase, HklPhase) and phase.intensities is not None
                x, centres, broadening = self._peak_inputs(profile, phase_profile)
                assert phase_profile.peak_fwhm is not None
                reach = 20 * phase_profile.peak_fwhm
                intensities = phase.intensities.value
                for k in np.flatnonzero(
                    (phase_profile.peak_positions + reach >= x_min)
                    & (phase_profile.peak_positions - reach <= x_max)
                ):
                    shape = self.irf.calculate_profile(
                        x=x,
                        peak_centres=centres[k : k + 1],
                        peak_intensities=np.ones(1),
                        **{name: b[k : k + 1] for name, b in broadening.items()},
                    )
                    weight = shape * fitted
                    if weight.sum() <= 0:
                        continue
                    share = float(np.dot(weight, ratio) / weight.sum())
                    # never quite 0: it could never grow back
                    intensities[k] = max(intensities[k] * share, 1e-12)

        self.calculate_profile()

    def refine_model(
        self,
        method: RefineMethod = "least_squares",
        *,
        cycles: int = 3,
        copy_model: bool = False,
        **kwargs: Any,
    ) -> tuple[dict[str, float], Self, optimize.OptimizeResult]:
        """Refine the model (see Model.refine_model for the kwargs).

        With a Le Bail HklPhase, in cycles: extract its intensities, then
        refine the chosen parameters by least squares at those intensities,
        cycles times, and extract them once more at the end. Its intensities
        are never refined by least squares."""
        model = deepcopy(self) if copy_model else self
        model.calculate_profile()  # indexes any new HklPhase
        le_bail = [
            phase
            for phase in model.phases.of_type(HklPhase)
            if phase.method == "le_bail"
        ]
        if not le_bail:
            values, _, result = Model.refine_model(model, method, **kwargs)
            return values, model, result

        for phase in le_bail:
            assert phase.intensities is not None
            phase.intensities.refine[:] = False
        values, result = {}, optimize.OptimizeResult()
        for _ in range(cycles):
            model.extract_intensities(phases=le_bail)
            values, _, result = Model.refine_model(model, method, **kwargs)
        model.extract_intensities(phases=le_bail)
        return values, model, result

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
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """x and the phase's peak centres for its IRF, and its sample
        broadening: the peak shape depends on the true angle, without the
        zero offset"""
        zero_offset = float(self.zero_offset)
        # sample broadening, only for an IRF that takes it (see
        # ThompsonCoxHastingsWidths)
        broadening = {}
        if phase.gaussian_broadening is not None:
            broadening["gaussian"] = phase.gaussian_broadening
        if phase.lorentzian_broadening is not None:
            broadening["lorentzian"] = phase.lorentzian_broadening
        return profile.x - zero_offset, phase.peak_positions - zero_offset, broadening

    def _calculate_peaks(self, profile: Profile) -> None:
        """Each phase's pattern (and peak widths) from its reflections"""
        for phase in profile.phases:
            x, centres, broadening = self._peak_inputs(profile, phase)
            phase.pattern_intensity = self.irf.calculate_profile(
                x=x,
                peak_centres=centres,
                peak_intensities=phase.peak_intensities,
                **broadening,
            )
            widths = self.irf.calculate_peak_widths(centres, **broadening)
            phase.peak_fwhm = widths[0] if isinstance(widths, tuple) else widths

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
            wavelength=float(self.data.wavelength),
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
