"""HklPhase: reflections from the space group and cell alone, with their
intensities extracted from the data (Le Bail) or refined (Pawley), alone or
with RietveldPhases"""

from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.background import ConstantBackground
from xrpd_toolbox.fit_engine.lattice import (
    CubicLattice,
    HexagonalLattice,
    LatticeParameter,
    OrthorhombicLattice,
)
from xrpd_toolbox.fit_engine.pattern_refinement import (
    PatternRefinement,
    le_bail_extraction,
    overlapping_peaks,
)
from xrpd_toolbox.fit_engine.peak_shape_functions import Cagloti
from xrpd_toolbox.fit_engine.phases import INDEX_MARGIN, HklPhase, Phases, RietveldPhase
from xrpd_toolbox.fit_engine.profile_corrections import Polarisation
from xrpd_toolbox.fit_engine.radiation import SynchrotronXray
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData

CIF_DIR = Path(__file__).resolve().parents[1] / "cifs"
X = np.linspace(10, 80, 3501)


def data(y: np.ndarray) -> ScatteringData:
    return ScatteringData(
        title="t", x=X, y=y, radiation=SynchrotronXray.from_wavelength(0.8)
    )


def rietveld_pattern(*cifs: str) -> PatternRefinement:
    """Calculated from the structures, on a background of 100"""
    model = PatternRefinement(
        data=data(np.ones_like(X)),
        phases=Phases.from_cif(*(CIF_DIR / cif for cif in cifs or ["CeO2.cif"])),
        background=ConstantBackground(value=Parameter(100)),
    )
    for scale in model.phases.scales:
        scale.value = 1e-3
    model.calculate_profile()
    return model


def hkl_model(y: np.ndarray, *phases, **kwargs) -> PatternRefinement:
    return PatternRefinement(
        data=data(y),
        phases=Phases(phases or [HklPhase.from_cif(CIF_DIR / "CeO2.cif")]),
        background=ConstantBackground(value=Parameter(100)),
        **kwargs,
    )


def near(found, positions: np.ndarray) -> np.ndarray:
    """Which of found's peaks are at each position: more than one where
    reflections overlap (eg. CeO2 333 / 511)"""
    return np.abs(positions[:, None] - found.peak_positions[None, :]) < 1e-6


def test_a_phase_from_its_cell_has_the_space_groups_lattice():
    phase = HklPhase.from_cell("P 21 21 21", 7.03, 4.86, 8.47)
    assert phase.spacegroup == "P212121"
    assert isinstance(phase.lattice, OrthorhombicLattice)
    assert phase.lattice.cell() == pytest.approx((7.03, 4.86, 8.47, 90, 90, 90))

    cubic = HklPhase.from_cell("Fd-3m", 5.43)
    assert isinstance(cubic.lattice, CubicLattice)

    # R groups are on hexagonal axes, as the symmetry tables give them
    rhombohedral = HklPhase.from_cell("R-3m", 10.49, c=3.99, gamma=120)
    assert isinstance(rhombohedral.lattice, HexagonalLattice)
    assert rhombohedral.lattice.cell() == pytest.approx(
        (10.49, 10.49, 3.99, 90, 90, 120)
    )


def test_systematic_absences_come_from_the_space_group():
    """Fd-3m: F centring and the d glide forbid 100, 200 and 420. 222 is
    allowed by the space group (only Si's site makes it ~0), so it stays"""
    peaks = HklPhase.from_cell("Fd-3m", 5.43).all_peaks(wavelength=1.0).names
    assert {"1 1 1", "2 2 0", "3 1 1", "2 2 2", "4 0 0"} <= set(peaks)
    assert not {"1 0 0", "2 0 0", "4 2 0"} & set(peaks)


def test_only_the_peaks_near_the_data_are_indexed():
    model = hkl_model(rietveld_pattern().calculate_profile())
    phase = model.phase_as(0, HklPhase)
    assert model.profile is not None
    two_theta = model.profile.phases[0].bragg_two_theta
    assert len(phase.peaks) == len(two_theta) > 10
    assert two_theta.min() >= X.min() - INDEX_MARGIN
    assert two_theta.max() <= X.max() + INDEX_MARGIN


@pytest.mark.parametrize("method", ["le_bail", "pawley"])
def test_fits_a_calculated_pattern(method):
    truth = rietveld_pattern()
    phase = HklPhase.from_cif(CIF_DIR / "CeO2.cif", method=method)
    model = hkl_model(truth.calculate_profile(), phase)
    a = float(phase.lattice.cell()[0])
    phase.lattice.a = LatticeParameter(a + 0.003)
    assert phase.intensities is not None
    model.refine_only(phase.lattice, phase.intensities)

    model.refine_model(verbose=False)

    assert float(phase.lattice.cell()[0]) == pytest.approx(a, abs=1e-6)
    assert model.rwp < 0.01
    # each intensity is the one the pattern was calculated with
    assert model.profile is not None and truth.profile is not None
    found, calculated = model.profile.phases[0], truth.profile.phases[0]
    inside = (calculated.peak_positions > 12) & (calculated.peak_positions < 78)
    at = near(found, calculated.peak_positions[inside])
    np.testing.assert_allclose(
        at @ found.peak_intensities, calculated.peak_intensities[inside], rtol=1e-5
    )
    # and, where no reflections overlap, the |F| are the structure's, on
    # another scale
    single = at.sum(axis=1) == 1
    assert (~single).any() and single.sum() > 10
    ratio = (at[single] @ found.structure_factors) / calculated.structure_factors[
        inside
    ][single]
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-5)


def test_le_bail_intensities_are_extracted_never_refined_by_least_squares():
    model = hkl_model(rietveld_pattern().calculate_profile())
    phase = model.phase_as(0, HklPhase)
    assert phase.intensities is not None
    model.refine_all()

    values, _, result = model.refine_model(verbose=False, max_nfev=5)

    assert phase.intensities.refine.all()
    assert not any("intensities" in name for name in values)
    assert len(result.x) == len(values)


def test_fixed_le_bail_intensities_keep_their_values():
    """as in TOPAS or GSAS-II: only the intensities set to refine are
    extracted, so fixing them freezes them"""
    model = hkl_model(rietveld_pattern().calculate_profile())
    phase = model.phase_as(0, HklPhase)
    assert phase.intensities is not None
    phase.lattice.a = LatticeParameter(float(phase.lattice.cell()[0]) + 0.003)
    model.refine_only(phase.lattice, phase.intensities)
    phase.intensities.value[:] = 1.0
    phase.intensities.refine[0] = False

    model.refine_model(verbose=False)
    assert phase.intensities.value[0] == 1.0
    assert (np.abs(phase.intensities.value[1:] - 1.0) > 0.1).all()

    frozen = phase.intensities.value.copy()
    model.refine_only(phase.lattice)
    model.refine_model(verbose=False)
    np.testing.assert_array_equal(phase.intensities.value, frozen)


def test_only_le_bail_intensities_to_refine_are_extracted():
    model = hkl_model(rietveld_pattern().calculate_profile())
    phase = model.phase_as(0, HklPhase)
    assert phase.intensities is not None
    phase.intensities.value[:] = 1.0
    model.refine_only(phase.intensities)

    values, _, _ = model.refine_model(verbose=False)

    assert values == {}
    assert model.rwp < 0.01


@pytest.mark.parametrize("method", ["le_bail", "pawley"])
def test_a_phase_from_its_cell_or_cif_takes_a_method(method):
    assert HklPhase.from_cell("Fd-3m", 5.43, method=method).method == method
    assert HklPhase.from_cif(CIF_DIR / "CeO2.cif", method=method).method == method


def test_a_rietveld_phase_and_an_hkl_phase_together():
    """CeO2 of unknown structure next to Si: the Si scale is found, and
    CeO2's peaks take what Si leaves"""
    truth = rietveld_pattern("Si.cif", "CeO2.cif")
    silicon = RietveldPhase.from_cif(CIF_DIR / "Si.cif")
    ceria = HklPhase.from_cif(CIF_DIR / "CeO2.cif")
    model = hkl_model(truth.calculate_profile(), silicon, ceria)
    true_scale = float(truth.phase_as(0, RietveldPhase).scale)
    silicon.scale.set_value(3 * true_scale)
    assert ceria.intensities is not None
    model.refine_only(silicon.scale, ceria.intensities)

    model.refine_model(verbose=False)

    assert float(silicon.scale) == pytest.approx(true_scale, rel=1e-4)
    assert model.rwp < 0.01
    assert model.weight_fractions[0] == 1.0
    assert np.isnan(model.weight_fractions[1])


def test_intensity_corrections_are_absorbed_by_the_extracted_intensities():
    y = rietveld_pattern().calculate_profile()
    plain = hkl_model(y, corrections=[])
    polarised = hkl_model(
        y, corrections=[Polarisation(fraction=Parameter(0.3, refine=False))]
    )

    assert plain.profile is not None and polarised.profile is not None
    np.testing.assert_allclose(
        polarised.profile.intensity, plain.profile.intensity, rtol=1e-6
    )


@pytest.mark.parametrize("extension", [".json", ".toml", ".yaml"])
def test_extracted_intensities_are_saved_and_loaded(tmp_path, extension):
    model = hkl_model(rietveld_pattern().calculate_profile())
    saved = tmp_path / f"model{extension}"
    model.save(saved)
    loaded = PatternRefinement.load(saved)

    np.testing.assert_allclose(
        np.asarray(loaded.phase_as(0, HklPhase).intensities),
        np.asarray(model.phase_as(0, HklPhase).intensities),
    )
    np.testing.assert_allclose(loaded.calculate_profile(), model.calculate_profile())


def test_copy_model_leaves_the_model_as_it_is():
    model = hkl_model(rietveld_pattern().calculate_profile())
    phase = model.phase_as(0, HklPhase)
    phase.lattice.a = LatticeParameter(float(phase.lattice.cell()[0]) + 0.003)
    model.refine_only(phase.lattice)
    assert phase.intensities is not None
    before = phase.intensities.value.copy()

    _, refined, _ = model.refine_model(copy_model=True, verbose=False)

    assert refined is not model
    np.testing.assert_array_equal(phase.intensities.value, before)
    assert refined.phase_as(0, HklPhase).lattice.cell() != phase.lattice.cell()


@pytest.mark.parametrize(
    "spacegroup, cell",
    [
        ("Fd-3m", (5.43,)),
        ("R-3m", (10.49, None, 3.99, 90, 90, 120)),
        ("P21/c", (5.1, 7.3, 9.2, 90, 101.3, 90)),
    ],
)
def test_the_indexed_peaks_follow_the_cell(spacegroup, cell):
    """Each indexed peak keeps its reflections (its name's equivalents) as the
    cell changes, at the positions every allowed peak has (see all_peaks)"""
    phase = HklPhase.from_cell(spacegroup, *cell)
    data_ = data(np.ones_like(X))
    phase.index(data_)
    phase.lattice.a = LatticeParameter(float(phase.lattice.cell()[0]) * 1.01)

    profile = phase.phase_profile(data_, 0.0)
    peaks = phase.all_peaks(data_.wavelength)
    order = [peaks.names[name] for name in phase.peaks]
    np.testing.assert_allclose(profile.bragg_two_theta, peaks.two_theta[order])
    for reflections, i in zip(profile.hkl, order, strict=True):
        assert set(map(tuple, reflections)) == set(map(tuple, peaks.hkl[i]))


def extraction(centres, true, start, **kwargs) -> np.ndarray:
    """le_bail_extraction of Gaussian peaks at centres (fwhm 0.1) from their
    noiseless pattern at intensities true, on a background of 100, each point
    weighted as for Poisson counts"""
    irf = Cagloti(u=Parameter(0), w=Parameter(0.01))
    shapes = sparse.csc_array(
        np.column_stack(
            [irf.calculate_profile(X, np.array([c]), np.ones(1)) for c in centres]
        )
    )
    background = np.full_like(X, 100.0)
    observed = background + shapes @ np.asarray(true, dtype=float)
    return le_bail_extraction(
        shapes,
        np.asarray(start, dtype=float),
        observed,
        background,
        weights=1 / observed,
        tolerance=1e-9,
        **kwargs,
    )


def test_le_bail_extraction_finds_the_intensities():
    centres = np.array([30.0, 30.15, 50.0])
    found = extraction(centres, [100, 50, 10], [1, 1, 1], max_iterations=10_000)
    np.testing.assert_allclose(found, [100, 50, 10], rtol=1e-4)


def test_a_peak_driven_down_grows_back_quickly():
    """No intensity goes below MIN_INTENSITY_FRACTION of the strongest, so a
    peak extracted to ~0 (eg. while it was out of place) soon recovers"""
    found = extraction(np.array([30.0, 40.0]), [100, 50], [100, 1e-12])
    np.testing.assert_allclose(found, [100, 50], rtol=1e-6)


def test_peaks_the_data_cannot_tell_apart_keep_their_ratio():
    """0.001 degrees apart, the data can't share their intensity: grouped
    (see overlapping_peaks), they keep the ratio they started with"""
    centres = np.array([30.0, 30.001, 40.0])
    groups = overlapping_peaks(centres, np.full(3, 0.1))
    assert list(groups) == [0, 0, 1]
    found = extraction(centres, [60, 40, 50], [1, 3, 1], groups=groups)
    assert found[1] / found[0] == pytest.approx(3)
    # their total within what 0.0005 degrees between their centroids allows
    np.testing.assert_allclose(found, [25, 75, 50], rtol=1e-4)


def test_overlapping_peaks_are_grouped_in_any_order():
    positions = np.array([50.0, 30.0, 30.005, 40.0, 30.009])
    fwhm = np.array([0.1, 0.1, 0.1, 0.1, 0.05])
    groups = overlapping_peaks(positions, fwhm)
    assert groups[1] == groups[2] == groups[4]
    assert len({groups[0], groups[1], groups[3]}) == 3
