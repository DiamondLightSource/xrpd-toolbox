"""Rietveld refinement: a whole-pattern model of scattering data from one or
more crystalline phases, an instrument resolution function and a background."""

from pathlib import Path
from typing import Any, TypeVar

import numpy as np

# from numba import njit
from pydantic import Field, computed_field

from xrpd_toolbox.core import (
    Parameter,
    ParameterArray,
    ScatteringData,
)
from xrpd_toolbox.fit_engine.background import (
    Background,
    BackgroundType,
    ConstantBackground,
)
from xrpd_toolbox.fit_engine.crystal_structure import Phase, Phases
from xrpd_toolbox.fit_engine.fit_statistics import (
    calculate_chi_squared,
    calculate_expected_r_factor,
    calculate_goodness_of_fit,
    calculate_reduced_chi_squared,
    calculate_rp,
    calculate_rwp,
)
from xrpd_toolbox.fit_engine.fitting_core import (
    Model,
)
from xrpd_toolbox.fit_engine.peak_shape_functions import (
    IRF,
    TCHZ,
    FCJPseudoVoigt,
    IntrumentResolutionFunction,
)
from xrpd_toolbox.fit_engine.profile import PhaseProfile, Profile
from xrpd_toolbox.fit_engine.profile_corrections import (
    MarchDollase,
    Microstructure,
    Polarisation,
    ProfileCorrection,
    ProfileCorrectionType,
    SampleDisplacement,
    SurfaceRoughness,
    SystematicShifts,
)
from xrpd_toolbox.utils.unit_conversion import (
    beam_energy_to_wavelength,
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
    """Polarisation for x-rays (a synchrotron-like 0.95), nothing for neutrons"""
    if data.data_type in ("xray", "lab-xray"):
        return [Polarisation()]
    return []


class ReitveldRefinement(Model[ScatteringData]):
    """A whole-pattern model of the data:

        y_calc = sum_i(S_i * peaks_i) + background

    where peaks_i is the pattern of phase i and S_i its scale. There is no
    separate overall scale (it would be 100% correlated with the phase scales).
    weight_fractions gives the amount of each phase."""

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
        # fractions are unchanged). A saved refinement keeps its scales.
        # The estimate is the starting point, so it is the initial value too.
        if self.profile is None and len(self.phases) > 0:
            self.estimate_scale()
            for phase in self.phases:
                phase.scale.initial_value = phase.scale.value

    def add_cif(
        self, cif_filepath: str | Path, weight_fraction: float | None = None
    ) -> Phase:
        """Add a phase from a cif file at weight_fraction of the sample, eg.
        0.1 for 10%, keeping the ratios of the existing phases."""
        return self.phases.add_cif(cif_filepath, weight_fraction=weight_fraction)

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

    def save_cif(self, output_path: str | Path):
        """Saves the structures to CIF files."""
        raise NotImplementedError("CIF writing not implemented yet")

    def estimate_scale(self) -> float:
        """Multiply every phase scale by the least-squares best factor to fit
        the calculated peaks to the background-subtracted data, keeping their
        ratios (so the weight fractions) and everything else fixed.

        Returns the factor the scales were multiplied by."""
        profile = self._calculate()
        peaks = profile.intensity - profile.background

        y_minus_background = self.data.y - profile.background
        denominator = float(np.dot(peaks, peaks))
        scale = (
            float(np.dot(peaks, y_minus_background)) / denominator if denominator else 0
        )

        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0  # no peaks in range, or nothing above background

        for phase in self.phases:
            phase.scale.value = float(phase.scale) * scale

        return scale

    def _calculate_background(self) -> np.ndarray:
        return self.background.calculate(x=self.data.x)

    def _build_profile(self) -> Profile:
        """Every phase's reflections, scaled, at their Bragg angles (plus the
        zero offset), before any corrections; and the background"""
        if len(self.phases) == 0:
            raise ValueError("The refinement has no phases")

        x = np.asarray(self.data.x, dtype=float)
        zero_offset = float(self.zero_offset)

        phase_profiles = []
        for phase in self.phases:
            reflections = phase.structure.calculate_reflections(
                float(self.data.wavelength), radiation=self.data.data_type
            )
            phase_profiles.append(
                PhaseProfile(
                    name=phase.name,
                    hkl=reflections.hkl,
                    bragg_two_theta=reflections.two_theta,
                    structure_factors=reflections.structure_factors,
                    multiplicities=reflections.multiplicities,
                    peak_positions=reflections.two_theta + zero_offset,
                    peak_intensities=float(phase.scale) * reflections.intensities,
                    pattern_intensity=np.zeros_like(x),
                    reciprocal_lattice_matrix=phase.structure.reciprocal_lattice_matrix(),
                )
            )

        background = np.broadcast_to(
            np.asarray(self._calculate_background(), dtype=float), x.shape
        ).copy()

        return Profile(
            x=x,
            background=background,
            phases=phase_profiles,
            wavelength=float(self.data.wavelength),
        )

    def _calculate_peaks(self, profile: Profile) -> None:
        """Each phase's pattern (and peak widths) from its reflections"""
        # the peak shape depends on the true angle, without the zero offset
        zero_offset = float(self.zero_offset)
        x = profile.x - zero_offset

        for phase in profile.phases:
            centres = phase.peak_positions - zero_offset
            # sample broadening, only for an IRF that takes it (see
            # ThompsonCoxHastingsWidths)
            broadening = {}
            if phase.gaussian_broadening is not None:
                broadening["gaussian"] = phase.gaussian_broadening
            if phase.lorentzian_broadening is not None:
                broadening["lorentzian"] = phase.lorentzian_broadening
            phase.pattern_intensity = self.irf.calculate_profile(
                x=x,
                peak_centres=centres,
                peak_intensities=phase.peak_intensities,
                **broadening,
            )
            widths = self.irf.calculate_peak_widths(centres, **broadening)
            phase.peak_fwhm = widths[0] if isinstance(widths, tuple) else widths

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
    def weight_fractions(self) -> list[float]:
        """Mass fraction of each phase, in the same order as phases
        (see Phases.weight_fractions)"""
        if len(self.phases) == 0:
            return []
        try:
            return self.phases.weight_fractions.tolist()
        except ValueError:  # every scale is zero
            return [np.nan] * len(self.phases)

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


if __name__ == "__main__":
    from xrpd_toolbox.fit_engine.background import ChebyshevBackground

    REPO = Path(__file__).resolve().parents[3]
    OUTPUT = REPO.parent / "outputs" / "silicon.toml"

    def refine_silicon() -> ReitveldRefinement:
        """Silicon (I11, MYTHEN, 15 keV) refined step by step, adding a few
        parameters at a time: refining everything at once from the starting
        values falls into a false minimum (Rwp ~11%)"""
        data = ScatteringData.from_xye(
            REPO / "tests" / "data" / "i11" / "1410696_summed_mythen3.xye",
            x_unit="tth",
            data_type="xray",
            wavelength=Parameter(
                value=beam_energy_to_wavelength(15), bounds=[0, np.inf]
            ),
        )
        # below ~3 deg the data is direct beam / beamstop scatter, which no
        # smooth background can follow. Si 111 is at ~15 deg
        data = data.trim_data(x_min=5.0)

        irf = FCJPseudoVoigt()
        model = ReitveldRefinement(
            data=data,
            background=ChebyshevBackground.estimate(data.x, data.y, degree=21),
            phases=Phases.from_cif(REPO / "cifs" / "Si.cif"),
            irf=irf,
            # I11 scatters in the vertical plane, perpendicular to the
            # (horizontal) polarisation of the synchrotron beam
            corrections=[
                Polarisation(fraction=Parameter(0.95, refine=False, bounds=[0, 1])),
                SampleDisplacement(),
            ],
        )
        phase = model.phases[0]
        silicon = phase.structure.atoms[0]

        def step(*parameters) -> None:
            """Refine these too (with everything from the earlier steps)"""
            model.refine_parameters(*parameters)
            model.refine_model(verbose=False)
            print(f"{list(parameters)} Rwp {model.rwp:.3f}%")

        # Si is a wavelength standard: in a cubic cell the peak positions only
        # depend on wavelength / a, so the two can't both be refined. a stays
        # at the CIF's value (set it to the certified value of the standard
        # used) and the wavelength is refined. Si sits on a special position
        # (no coordinates to refine) and its occupancy is 1
        model.refine_none()

        step(phase.scale)
        step(
            model.data.wavelength,
            model.zero_offset,
            model.background,
        )
        step(silicon.b_iso)
        step(irf.u, irf.w, irf.x, irf.y)
        # the asymmetry from axial divergence. H/L is fixed: it is strongly
        # correlated with S/L
        step(irf.s_l)
        # the sample displacement also absorbs smooth errors in the MYTHEN
        # angle calibration, so the wavelength is only as good as that
        displacement = model.get_correction(SampleDisplacement)
        step(
            displacement.perpendicular,
            displacement.parallel,
        )

        # a check: a capillary of a cubic powder has no texture, so the
        # March-Dollase r should refine back to ~1 (for a cubic phase any axis
        # will do). Started off 1, where for a cubic phase it can't move (see
        # MarchDollase). Given to the phase: texture belongs to one phase
        texture = MarchDollase(axis=(0, 0, 1))
        texture.r.set_value(0.9)
        phase.corrections.append(texture)
        step(texture.r)
        model.fix_parameters(texture)

        # a check: a standard has no sample broadening, so with the IRF's
        # Lorentzian widths fixed the crystallites should refine to very large
        # and the strain to ~0 (the instrument is all the width)
        microstructure = Microstructure(
            size=Parameter(10_000, bounds=[1, np.inf]),
            strain=Parameter(1e-5, bounds=[0, np.inf]),
        )
        model.phases[0].corrections.append(microstructure)
        model.fix_parameters(irf.x, irf.y)
        step(microstructure.size, microstructure.strain)
        model.fix_parameters(microstructure)

        # B -> anisotropic U: on Si's site (-43m) U is isotropic, which the
        # site symmetry constraints enforce as soon as U is set (U22 = U33 =
        # U11, U12 = U13 = U23 = 0), so U11 refines to B / 8 pi^2
        b_iso = float(silicon.b_iso)
        silicon.u_aniso = ParameterArray.from_array(
            [b_iso / (8 * np.pi**2)] * 3 + [0, 0, 0], refine=False
        )
        silicon.b_iso.set_value(0.0)
        step(silicon.u_aniso)

        print(model.get_refinement_parameters())
        return model

    # model = refine_silicon()
    # OUTPUT.parent.mkdir(exist_ok=True)
    # model.save(OUTPUT)
    # ReitveldRefinement.load(OUTPUT).plot()

    def refine_GdOHCO3() -> ReitveldRefinement:  # noqa: N802

        OUTPUT = REPO.parent / "outputs" / "GDOHCO3.toml"  # noqa

        """Gadolinium carbonate hydroxide, GdOHCO3 (P212121), from laboratory
        Cu K-alpha1 data (Bragg-Brentano), refined step by step against the
        ICSD structure (Tahara et al., Z. Kristallogr. 222, 326 (2007))"""
        data = ScatteringData.from_xye(
            REPO / "tests" / "data" / "cw_xrd" / "GdOHCO3.xy",
            wavelength=1.5406,  # Cu K-alpha1: a laboratory source, fixed
            x_unit="tth",
            data_type="xray",
        )

        irf = TCHZ()
        model = ReitveldRefinement(
            data=data,
            background=ChebyshevBackground.estimate(data.x, data.y, degree=21),
            phases=Phases.from_cif(REPO / "cifs" / "GdOHCO3.cif"),
            irf=irf,
            corrections=[
                # an unpolarised laboratory beam (no monochromator)
                Polarisation(fraction=Parameter(0.5, refine=False, bounds=[0, 1])),
                # flat plate aberrations: displacement and transparency
                SystematicShifts(),
                SurfaceRoughness(),
            ],
        )
        phase = model.phases[0]
        atoms = phase.structure.atoms
        gadolinium = atoms[0]

        def step(*parameters) -> None:
            """Refine these too (with everything from the earlier steps)"""
            model.refine_parameters(*parameters)
            model.refine_model(verbose=False)
            print(f"{len(model.free_parameters())} free, Rwp {model.rwp:.3f}%")

        model.refine_none()

        step(phase.scale)
        step(model.zero_offset, model.background)
        step(phase.structure.lattice)
        step(irf.u, irf.w, irf.x, irf.y)
        shifts = model.get_correction(SystematicShifts)
        step(shifts.sycos, shifts.sysin)
        # Berar-Baldinozzi asymmetry, mostly from axial divergence
        step(irf.p1, irf.p2)
        # weak preferred orientation in the flat plate, along b* (of [100],
        # [010] and [001], [010] fits best): r > 1 is fewer crystallites than
        # at random with b along the scattering vector
        texture = MarchDollase(axis=(0, 1, 0))
        phase.corrections.append(texture)
        step(texture.r)
        # Gd scatters most of the X-rays (Z = 64): its position first
        gadolinium.refine_xyz()
        step()
        # surface roughness, which in a flat plate of a strongly absorbing
        # sample otherwise drives B to 0. It and B are almost fully
        # correlated: refine it with B at the cif's values, then fix it
        roughness = model.get_correction(SurfaceRoughness)
        step(roughness.p, roughness.q)
        model.fix_parameters(roughness)
        gadolinium.refine_b_iso()
        step()
        # then C and O: X-rays see them much less than Gd, so they are less
        # well determined - compare the shifts with the single crystal structure
        atoms.refine_xyz()
        step()
        atoms.refine_b_isos()
        step()

        print(model.get_refinement_parameters())

        model.save(OUTPUT)

        return model

    # model = refine_silicon()
    # model.plot()

    model = refine_GdOHCO3()
    model.plot()
