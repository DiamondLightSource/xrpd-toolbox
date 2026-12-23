from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.intensity_corrections import (
    capillary_absorption,
    lorentz_factor,
    lorentz_polarisation,
    polarisation_factor,
    surface_roughness,
)
from xrpd_toolbox.fit_engine.pattern_refinement import PatternRefinement
from xrpd_toolbox.fit_engine.phases import Phases, RietveldPhase
from xrpd_toolbox.fit_engine.profile_corrections import (
    CapillaryAbsorption,
    MarchDollase,
    Polarisation,
    ProfileCorrection,
    RietveldToraya,
    SampleDisplacement,
    SurfaceRoughness,
)
from xrpd_toolbox.fit_engine.radiation import (
    ConstantWavelengthNeutron,
    Monochromatic,
    SynchrotronXray,
)
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData

SI = Path(__file__).resolve().parents[1] / "cifs" / "Si.cif"
THETA = np.radians(np.array([5.0, 20.0, 45.0, 60.0]))


def test_polarisation_factor():
    cos2 = np.cos(2 * THETA) ** 2
    np.testing.assert_allclose(polarisation_factor(THETA, 0.5), (1 + cos2) / 2)
    np.testing.assert_allclose(polarisation_factor(THETA, 1.0), 1.0)
    np.testing.assert_allclose(polarisation_factor(THETA, 0.0), cos2)


def test_lorentz_polarisation_is_the_product():
    np.testing.assert_allclose(
        lorentz_polarisation(THETA, 0.7),
        lorentz_factor(THETA) * polarisation_factor(THETA, 0.7),
    )


def test_capillary_absorption():
    np.testing.assert_allclose(capillary_absorption(THETA, 0.0), 1.0)

    transmission = capillary_absorption(THETA, 0.5)
    assert np.all((transmission > 0) & (transmission < 1))
    # absorption reduces low angles most
    assert np.all(np.diff(transmission) > 0)
    # Hewat's expansion at theta -> 0, muR = 0.5
    assert capillary_absorption(np.array([0.0]), 0.5)[0] == pytest.approx(
        np.exp(-1.7133 * 0.5 + 0.0927 * 0.25)
    )


def test_surface_roughness():
    # a smooth surface, and 1 at 2theta = 180 whatever the roughness
    np.testing.assert_allclose(surface_roughness(THETA, 0.5, 0.0), 1.0)
    np.testing.assert_allclose(surface_roughness(THETA, 1.0, 0.7), 1.0)
    assert surface_roughness(np.array([np.pi / 2]), 0.3, 0.7)[0] == pytest.approx(1)

    rough = surface_roughness(THETA, 0.3, 0.7)
    assert np.all((rough > 0) & (rough < 1))
    # roughness reduces low angles most
    assert np.all(np.diff(rough) > 0)
    np.testing.assert_allclose(
        rough,
        (0.3 + 0.7 * np.exp(-0.7 / np.sin(THETA))) / (0.3 + 0.7 * np.exp(-0.7)),
    )


def test_surface_roughness_starts_inside_its_bound_and_corrects_the_intensities():
    def intensities(model: PatternRefinement) -> np.ndarray:
        model.calculate_profile()
        assert model.profile is not None
        return model.profile.phases[0].peak_intensities

    roughness = SurfaceRoughness()
    start = float(roughness.q)
    assert 0 < start < 0.1  # almost smooth, off its bound
    model = make_model(corrections=[roughness])
    intensities(model)  # the scale is estimated on the first calculation
    roughness.q.value = 0
    smooth = intensities(model)
    for q in (start, 0.5):
        roughness.q.value = q
        rough = intensities(model)
        assert model.profile is not None
        theta = np.radians(model.profile.phases[0].bragg_two_theta / 2)
        np.testing.assert_allclose(rough, smooth * surface_roughness(theta, 0.5, q))


def make_model(
    radiation: type[Monochromatic] = SynchrotronXray, **kwargs
) -> PatternRefinement:
    x = np.linspace(10, 80, 7001)
    data = ScatteringData(
        title="test",
        x=x,
        y=np.ones_like(x),
        x_unit="tth",
        radiation=radiation.from_wavelength(0.8),
    )
    return PatternRefinement(data=data, phases=Phases.from_cif(SI), **kwargs)


def test_x_rays_are_corrected_for_polarisation_by_default_and_neutrons_are_not():
    assert [type(c) for c in make_model().corrections] == [Polarisation]
    assert make_model().get_correction(Polarisation).fraction == 0.95
    assert make_model(ConstantWavelengthNeutron).corrections == []


def test_polarisation_and_absorption_correct_the_intensities():
    two_theta = np.degrees(2 * THETA)
    intensities = np.ones_like(two_theta)

    np.testing.assert_allclose(
        Polarisation(fraction=Parameter(0.7, refine=False)).correct_intensities(
            two_theta, intensities
        ),
        polarisation_factor(THETA, 0.7),
    )
    np.testing.assert_allclose(
        CapillaryAbsorption(mu_r=Parameter(0.4, refine=False)).correct_intensities(
            two_theta, intensities
        ),
        capillary_absorption(THETA, 0.4),
    )
    # neither moves the peaks
    for correction in [
        Polarisation(),
        CapillaryAbsorption(mu_r=Parameter(0.4, refine=False)),
    ]:
        np.testing.assert_array_equal(correction.correct_positions(two_theta), 0)


def test_corrections_are_all_applied_to_the_pattern():
    model = make_model(corrections=[])
    model.calculate_profile()
    assert model.profile is not None
    uncorrected = model.profile.intensity.copy()

    model.corrections = [
        Polarisation(fraction=Parameter(0.5, refine=False)),
        CapillaryAbsorption(mu_r=Parameter(0.5, refine=False)),
    ]
    model.calculate_profile()
    assert model.profile is not None

    # the scale is fixed, so the pattern must be smaller everywhere
    assert np.all(model.profile.intensity <= uncorrected + 1e-12)
    assert np.sum(model.profile.intensity) < np.sum(uncorrected)


def test_a_new_kind_of_correction_only_needs_its_hooks():
    class Halve(ProfileCorrection):
        def correct_intensities(self, bragg_two_theta, peak_intensities):
            return peak_intensities / 2

    model = make_model(corrections=[])
    before = model.calculate_profile().copy()

    model.corrections.append(Halve())  # type: ignore[arg-type]
    np.testing.assert_allclose(model.calculate_profile(), before / 2)


def test_displacement_shifts_peaks_by_cos_and_sin_two_theta():
    model = make_model()
    model.calculate_profile()
    assert model.profile is not None
    positions = model.profile.reflections[0].positions

    model.corrections.append(
        SampleDisplacement(
            perpendicular=Parameter(0.01, refine=False),
            parallel=Parameter(0.02, refine=False),
        )
    )
    model.calculate_profile()
    assert model.profile is not None
    shifted = model.profile.reflections[0].positions

    two_theta = np.radians(positions)
    np.testing.assert_allclose(
        shifted - positions,
        0.01 * np.cos(two_theta) + 0.02 * np.sin(two_theta),
        atol=1e-9,
    )


def test_new_parameters_are_fixed_by_default_and_can_be_refined():
    polarisation, absorption = Polarisation(), CapillaryAbsorption()
    model = make_model(corrections=[polarisation, absorption])
    names = [
        "corrections[0].fraction",
        "corrections[1].mu_r",
        "phases[0].structure.atoms[0].b_iso",
    ]
    refined = model.get_refinement_parameters()
    for name in names:
        assert name not in refined
    model.refine_parameters(
        polarisation.fraction,
        absorption.mu_r,
        model.phase_as(0, RietveldPhase).structure.atoms[0].b_iso,
    )

    assert set(names) <= set(model.get_refinement_parameters())


def test_b_iso_is_a_non_negative_parameter_that_survives_save_and_load(tmp_path):
    model = make_model()
    b_iso = model.phase_as(0, RietveldPhase).structure.atoms[0].b_iso
    assert b_iso.bounds == [0, np.inf]
    b_iso.value = 0.47
    b_iso.refine = True

    saved = tmp_path / "model.yaml"
    model.save(saved)
    reloaded = (
        PatternRefinement.load(saved)
        .phase_as(0, RietveldPhase)
        .structure.atoms[0]
        .b_iso
    )

    assert reloaded.value == pytest.approx(0.47)
    assert reloaded.refine is True


def test_b_iso_lowers_high_angle_intensities():
    model = make_model()
    model.calculate_profile()
    atoms = model.phase_as(0, RietveldPhase).structure.atoms

    def intensities(b):
        atoms[0].b_iso.value = b
        return (
            model.phase_as(0, RietveldPhase)
            .structure.calculate_reflections(0.8)
            .intensities
        )

    ratio = intensities(1.0) / intensities(0.0)
    assert np.all(np.diff(ratio) < 0)  # Debye-Waller: exp(-B s^2)


@pytest.mark.parametrize("extension", [".json", ".toml", ".yaml"])
def test_corrections_save_and_load_as_their_own_classes(tmp_path, extension):
    model = make_model(
        corrections=[
            Polarisation(fraction=Parameter(1.0, refine=False)),
            CapillaryAbsorption(mu_r=Parameter(0.3, refine=False)),
            SampleDisplacement(perpendicular=Parameter(value=0.1)),
        ]
    )
    assert {
        "corrections[2].perpendicular",
        "corrections[2].parallel",
    } <= set(model.get_refinement_parameters())

    saved = tmp_path / f"model{extension}"
    model.save(saved)
    reloaded = PatternRefinement.load(saved)

    assert [type(c) for c in reloaded.corrections] == [
        Polarisation,
        CapillaryAbsorption,
        SampleDisplacement,
    ]
    assert float(reloaded.get_correction(SampleDisplacement).perpendicular) == 0.1
    assert float(reloaded.get_correction(CapillaryAbsorption).mu_r) == 0.3
    np.testing.assert_allclose(reloaded.calculate_profile(), model.calculate_profile())


def test_get_correction_raises_if_there_is_none():
    with pytest.raises(KeyError):
        make_model().get_correction(SampleDisplacement)


# preferred orientation


def peak_intensities(model: PatternRefinement) -> np.ndarray:
    model.calculate_profile()
    assert model.profile is not None
    return model.profile.phases[0].peak_intensities


@pytest.mark.parametrize("texture", [MarchDollase(), RietveldToraya()])
def test_preferred_orientation_starts_untextured(texture):
    untextured = peak_intensities(make_model())
    model = make_model()
    model.phases[0].corrections.append(texture)
    np.testing.assert_allclose(peak_intensities(model), untextured)


def test_march_dollase_is_normalised():
    """its mean over every direction is 1, whatever r"""
    cos_alpha = np.linspace(0, 1, 200001)  # uniform over the sphere
    for r in [0.5, 1.0, 2.0]:
        texture = MarchDollase(r=Parameter(r))
        assert np.mean(texture.factor(cos_alpha)) == pytest.approx(1, rel=1e-4)


def test_preferred_orientation_averages_over_equivalent_reflections():
    """Si with texture along [001]: every 111 equivalent is at
    cos(alpha) = 1/sqrt(3), while the 400 peak mixes 2 along the axis
    (cos = 1) with 4 perpendicular to it (cos = 0)"""
    untextured = peak_intensities(make_model())
    model = make_model()
    texture = MarchDollase(r=Parameter(0.7), axis=(0, 0, 1))
    model.phases[0].corrections.append(texture)
    textured = peak_intensities(model)
    assert model.profile is not None
    hkl = model.profile.phases[0].hkl
    ratio = textured / untextured

    i111 = next(i for i, h in enumerate(hkl) if sorted(np.abs(h[0])) == [1, 1, 1])
    assert ratio[i111] == pytest.approx(texture.factor(np.array([3**-0.5]))[0])
    i400 = next(i for i, h in enumerate(hkl) if sorted(np.abs(h[0])) == [0, 0, 4])
    expected = (
        2 * texture.factor(np.array([1.0])) + 4 * texture.factor(np.array([0.0]))
    ) / 6
    assert ratio[i400] == pytest.approx(expected[0])


def test_rietveld_toraya():
    texture = RietveldToraya(g1=Parameter(1.0), g2=Parameter(0.2))
    cos_alpha = np.array([1.0, 0.0])
    np.testing.assert_allclose(
        texture.factor(cos_alpha), [1.0, 0.2 + 0.8 * np.exp(-((np.pi / 2) ** 2))]
    )


@pytest.mark.parametrize("extension", [".json", ".toml", ".yaml"])
def test_preferred_orientation_is_saved_and_loaded(tmp_path, extension):
    model = make_model()
    model.phases[0].corrections.append(MarchDollase(r=Parameter(0.8), axis=(1, 1, 0)))
    saved = tmp_path / f"model{extension}"
    model.save(saved)
    texture = PatternRefinement.load(saved).phases[0].corrections[0]
    assert isinstance(texture, MarchDollase)
    assert texture.axis == (1, 1, 0) and float(texture.r) == 0.8
