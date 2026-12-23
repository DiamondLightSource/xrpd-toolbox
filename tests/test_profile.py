from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.background import LinearInterpolationBackground
from xrpd_toolbox.fit_engine.pattern_refinement import PatternRefinement
from xrpd_toolbox.fit_engine.phases import Phases, RietveldPhase
from xrpd_toolbox.fit_engine.profile import Profile
from xrpd_toolbox.fit_engine.profile_corrections import (
    Polarisation,
    ProfileCorrection,
    SampleDisplacement,
)
from xrpd_toolbox.fit_engine.radiation import SynchrotronXray
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData

CIF_DIR = Path(__file__).resolve().parents[1] / "cifs"


def make_model(**kwargs) -> PatternRefinement:
    x = np.linspace(10, 80, 7001)
    y = 100 + 0.5 * x
    data = ScatteringData(
        title="test",
        x=x,
        y=y,
        x_unit="tth",
        radiation=SynchrotronXray.from_wavelength(0.8),
    )
    return PatternRefinement(
        data=data,
        phases=Phases.from_cif(CIF_DIR / "Si.cif", CIF_DIR / "CeO2.cif"),
        background=LinearInterpolationBackground.estimate(x, y, points=4),
        **kwargs,
    )


def test_profile_holds_everything_the_pattern_was_calculated_from():
    model = make_model(zero_offset=Parameter(0.05))
    y_calc = model.calculate_profile()
    profile = model.profile
    assert profile is not None

    np.testing.assert_array_equal(profile.x, model.data.x)
    assert [p.name for p in profile.phases] == ["Silicon", "CeO2"]

    # the total is the background plus every phase's pattern
    np.testing.assert_allclose(
        y_calc, profile.background + sum(p.pattern_intensity for p in profile.phases)
    )

    for phase_profile in profile.phases:
        n = len(phase_profile)
        assert n > 0
        assert (
            len(phase_profile.bragg_two_theta)
            == len(phase_profile.peak_intensities)
            == n
        )
        assert phase_profile.peak_fwhm is not None and len(phase_profile.peak_fwhm) == n
        assert np.all(phase_profile.peak_fwhm > 0)
        # only polarisation by default, which doesn't move the peaks
        np.testing.assert_allclose(
            phase_profile.peak_positions, phase_profile.bragg_two_theta + 0.05
        )
        # the intensities include the phase scale
        assert np.all(phase_profile.peak_intensities > 0)
        assert phase_profile.pattern_intensity.max() > 0

    # the peak markers are every phase's reflections inside the data range
    positions = model.peak_positions()
    assert positions is not None
    assert len(positions) == sum(len(r) for r in profile.reflections)
    assert np.all((positions >= 10) & (positions <= 80))


def test_each_phase_pattern_has_its_scale():
    model = make_model()
    model.calculate_profile()
    assert model.profile is not None
    si_pattern = model.profile.phases[0].pattern_intensity.copy()

    model.phase_as(0, RietveldPhase).scale.set_value(
        2 * float(model.phase_as(0, RietveldPhase).scale)
    )
    model.calculate_profile()
    np.testing.assert_allclose(
        model.profile.phases[0].pattern_intensity, 2 * si_pattern
    )


def test_corrections_modify_the_profile_before_the_peaks_are_calculated():
    model = make_model(corrections=[])
    model.calculate_profile()
    assert model.profile is not None
    before = model.profile.phases[0].model_copy(deep=True)

    model.corrections = [
        Polarisation(fraction=Parameter(0.5, refine=False)),
        SampleDisplacement(
            perpendicular=Parameter(0.02, refine=False),
            parallel=Parameter(0.0, refine=False),
        ),
    ]
    model.calculate_profile()
    after = model.profile.phases[0]

    two_theta = np.radians(before.bragg_two_theta)
    np.testing.assert_allclose(
        after.peak_positions, before.peak_positions + 0.02 * np.cos(two_theta)
    )
    np.testing.assert_allclose(
        after.peak_intensities,
        before.peak_intensities * (1 + np.cos(two_theta) ** 2) / 2,
    )
    # and the pattern was calculated from the corrected reflections
    assert not np.allclose(after.pattern_intensity, before.pattern_intensity)


def test_a_correction_can_change_anything_in_the_profile():
    class OnlyFirstPhase(ProfileCorrection):
        """eg. a correction that needs the whole profile, not one reflection"""

        def apply(self, profile: Profile) -> None:
            for phase in profile.phases[1:]:
                phase.peak_intensities = np.zeros_like(phase.peak_intensities)

    model = make_model(corrections=[])
    model.corrections.append(OnlyFirstPhase())  # type: ignore[arg-type]
    model.calculate_profile()
    assert model.profile is not None

    assert model.profile.phases[0].pattern_intensity.max() > 0
    np.testing.assert_array_equal(model.profile.phases[1].pattern_intensity, 0)


@pytest.mark.parametrize("extension", [".json", ".yaml"])
def test_a_phase_correction_applies_to_that_phase_only(tmp_path, extension):
    model = make_model(corrections=[])
    model.calculate_profile()
    assert model.profile is not None
    before = model.profile.phases

    model.phases[1].corrections.append(
        SampleDisplacement(perpendicular=Parameter(0.02, refine=False))
    )
    model.calculate_profile()
    assert model.profile is not None
    after = model.profile.phases

    np.testing.assert_allclose(after[0].peak_positions, before[0].peak_positions)
    np.testing.assert_allclose(
        after[1].peak_positions,
        before[1].peak_positions + 0.02 * np.cos(np.radians(before[1].bragg_two_theta)),
    )
    # refined and saved like any other parameter
    assert "phases[1].corrections[0].parallel" in model.free_parameters()
    saved = tmp_path / f"model{extension}"
    model.save(saved)
    reloaded = PatternRefinement.load(saved)
    assert isinstance(reloaded.phases[1].corrections[0], SampleDisplacement)
    np.testing.assert_allclose(reloaded.calculate_profile(), model.profile.intensity)


@pytest.mark.parametrize("extension", [".json", ".yaml"])
def test_the_profile_is_saved_and_loaded_with_the_refinement(tmp_path, extension):
    model = make_model()
    y_calc = model.calculate_profile()

    saved = tmp_path / f"model{extension}"
    model.save(saved)
    reloaded = PatternRefinement.load(saved).profile

    assert reloaded is not None
    np.testing.assert_allclose(reloaded.intensity, y_calc)
    assert [p.name for p in reloaded.phases] == ["Silicon", "CeO2"]
    assert model.profile is not None
    for loaded, original in zip(reloaded.phases, model.profile.phases, strict=True):
        np.testing.assert_allclose(loaded.peak_positions, original.peak_positions)
        np.testing.assert_allclose(loaded.peak_intensities, original.peak_intensities)
        assert [h.tolist() for h in loaded.hkl] == [h.tolist() for h in original.hkl]


def si_peak(reflections, label):
    from xrpd_toolbox.fit_engine.reflections import Reflections

    labels = Reflections(hkl=reflections.hkl, positions=reflections.two_theta).labels
    return labels.index(label)


def test_silicon_merged_peaks_have_the_right_multiplicity_and_structure_factor():
    from xrpd_toolbox.fit_engine.crystal_structure import Structure

    reflections = Structure.load_from_cif(CIF_DIR / "Si.cif").calculate_reflections(0.8)

    expected_multiplicity = {
        "1 1 1": 8,
        "2 2 0": 12,
        "3 1 1": 24,
        "4 0 0": 6,
        "5 1 1": 32,  # 333 (8) and 511 (24) overlap
        "5 3 1": 48,
    }
    for label, multiplicity in expected_multiplicity.items():
        i = si_peak(reflections, label)
        assert reflections.multiplicities[i] == multiplicity, label
        assert len(reflections.hkl[i]) == multiplicity, label

    # diamond structure: |F(111)| = 4 sqrt(2) f, |F(220)| = 8 f, and 222 is
    # absent because of the atom positions (not the space group)
    f_111 = reflections.structure_factors[si_peak(reflections, "1 1 1")]
    f_220 = reflections.structure_factors[si_peak(reflections, "2 2 0")]
    assert 50 < f_111 < 60
    assert 60 < f_220 < 75
    assert reflections.structure_factors[si_peak(reflections, "2 2 2")] == (
        pytest.approx(0, abs=1e-9)
    )


def test_merged_structure_factor_is_the_rms_of_overlapping_reflections():
    from xrpd_toolbox.fit_engine.crystal_structure import Structure
    from xrpd_toolbox.fit_engine.structure_factor import calculate_structure_factor

    # LaB6 300 and 221 overlap, with different |F| (in silicon, 333 and 511
    # also overlap but are both all-odd, so have the same |F|)
    structure = Structure.load_from_cif(CIF_DIR / "Lab6.cif")
    reflections = structure.calculate_reflections(0.8)
    i = si_peak(reflections, "3 0 0")
    hkl = reflections.hkl[i]
    assert reflections.multiplicities[i] == 6 + 24

    # |F| of each reflection in the peak, from scratch
    positions, occupancies, b_iso, elements = structure.expanded_atoms()
    q = np.linalg.norm(hkl @ structure.reciprocal_lattice_matrix(), axis=1)
    f = np.abs(
        calculate_structure_factor(
            hkl=hkl,
            positions=positions,
            occupancy=occupancies,
            b_iso=b_iso,
            elements=elements,
            q=q,
        )
    )
    assert np.ptp(f) > 1  # 300 and 221 really differ

    assert reflections.structure_factors[i] == pytest.approx(np.sqrt(np.mean(f**2)))


def test_intensity_is_multiplicity_times_f_squared_with_the_lorentz_factor():
    from xrpd_toolbox.fit_engine.intensity_corrections import lorentz_factor

    model = make_model(corrections=[])
    model.calculate_profile()
    assert model.profile is not None
    phase_profile = model.profile.phases[0]
    structure = model.phase_as(0, RietveldPhase).structure

    expected = (
        float(model.phase_as(0, RietveldPhase).scale)
        * phase_profile.multiplicities
        * phase_profile.structure_factors**2
        / structure.volume**2
        * lorentz_factor(np.radians(phase_profile.bragg_two_theta / 2))
    )
    np.testing.assert_allclose(phase_profile.peak_intensities, expected, rtol=1e-10)


def test_merge_peaks_sums_each_array_over_a_peak():
    from xrpd_toolbox.fit_engine.reflections import merge_peaks

    two_theta = np.array([20.0, 10.0, 20.0, 30.0])
    hkl = np.array([[2, 0, 0], [1, 0, 0], [0, 2, 0], [3, 0, 0]])

    merged_two_theta, merged_hkl, (counts, values) = merge_peaks(
        two_theta, hkl, np.ones(4), np.array([1.0, 2.0, 3.0, 4.0])
    )

    np.testing.assert_array_equal(merged_two_theta, [10, 20, 30])
    np.testing.assert_array_equal(counts, [1, 2, 1])
    np.testing.assert_array_equal(values, [2, 4, 4])
    assert [len(h) for h in merged_hkl] == [1, 2, 1]


@pytest.mark.parametrize("block", [True, False])
def test_refine_can_leave_the_final_plot_open_without_blocking(monkeypatch, block):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shows = []
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: shows.append(kwargs))

    model = make_model()
    model.refine_none()
    model.refine_parameters(model.phase_as(0, RietveldPhase).scale)

    model.refine_model(plot=True, block=block, verbose=False, max_nfev=5)

    if block:
        assert shows == [{}]
    else:
        assert shows and all(kwargs == {"block": False} for kwargs in shows)
    # the annotated final plot is there either way
    assert plt.gcf().axes[0].get_title() == "test"
    plt.close("all")


def test_the_peaks_are_reused_while_only_intensities_change(monkeypatch):
    """The Jacobian moves one parameter at a time: moving the background or a
    scale must reuse the peaks already calculated, and anything their shapes
    depend on must calculate them again"""
    model = make_model()
    calls = []
    calculate = type(model.irf).calculate_peaks

    def counted(self, *args, **kwargs):
        calls.append(1)
        return calculate(self, *args, **kwargs)

    monkeypatch.setattr(type(model.irf), "calculate_peaks", counted)

    def recalculated() -> bool:
        """Whether calculate_profile calculated any peaks again"""
        before = len(calls)
        model.calculate_profile()
        return len(calls) > before

    recalculated()
    background = model.background_as(LinearInterpolationBackground)
    background.y_sample.value[0] += 10
    assert not recalculated()

    def silicon_pattern() -> np.ndarray:
        assert model.profile is not None
        return model.profile.phases[0].pattern_intensity.copy()

    silicon = model.phases.scales[0]
    before = silicon_pattern()
    silicon.value = 2 * float(silicon)
    assert not recalculated()
    np.testing.assert_allclose(silicon_pattern(), 2 * before)

    model.irf.wdt = 5.0  # not a parameter: it still changes the peaks
    assert recalculated()

    model.zero_offset.value = 0.01
    assert recalculated()
    # back to peaks already calculated: reused (see peak_matrix)
    model.zero_offset.value = 0.0
    assert not recalculated()
