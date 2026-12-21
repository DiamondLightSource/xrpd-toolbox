import numpy as np
import pytest

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.peak_shape_functions import (
    TCHZ,
    Cagloti,
    ExtendedCaglioti,
    FCJPseudoVoigt,
    ModifiedPearsonVII,
    berar_baldinozzi_asymmetry,
    fcj_axial_divergence,
    gaussian_shape,
    lorentzian_shape,
    pearson_vii_shape,
    pseudo_voigt_shape,
    windowed_peaks,
)

ALL_IRFS = [Cagloti, ExtendedCaglioti, TCHZ, FCJPseudoVoigt, ModifiedPearsonVII]


def measured_fwhm(x: np.ndarray, y: np.ndarray) -> float:
    above = x[y >= y.max() / 2]
    return float(above[-1] - above[0])


def widths(irf, centres):
    widths = irf.calculate_peak_widths(centres)
    return widths[0] if isinstance(widths, tuple) else widths


DX = np.linspace(-200, 200, 4_000_001)  # +-2000 FWHM of 0.1: wide for the tails


@pytest.mark.parametrize(
    "shape",
    [
        lambda dx: gaussian_shape(dx, 0.1),
        lambda dx: lorentzian_shape(dx, 0.1),
        lambda dx: pseudo_voigt_shape(dx, 0.1, 0.3),
        lambda dx: pearson_vii_shape(dx, 0.1, 1.0),
        lambda dx: pearson_vii_shape(dx, 0.1, 2.5),
        lambda dx: pearson_vii_shape(dx, 0.1, 50.0),
    ],
    ids=["gauss", "lorentz", "pseudo-voigt", "pvii-1", "pvii-2.5", "pvii-50"],
)
def test_shapes_have_unit_area_and_the_given_fwhm(shape):
    y = shape(DX)
    assert np.trapezoid(y, DX) == pytest.approx(1.0, rel=1e-3)
    assert measured_fwhm(DX, y) == pytest.approx(0.1, abs=2e-4)


@pytest.mark.parametrize("irf_cls", ALL_IRFS)
def test_profile_area_is_the_intensity_whatever_the_width(irf_cls):
    """the integrated intensity of a reflection must not depend on its width,
    or the peak widths would change the refined intensities"""
    x = np.linspace(20, 40, 200001)
    centre = np.array([30.0])

    areas = []
    for w in [0.0006, 0.006]:
        irf = irf_cls(w=Parameter(w), wdt=200)  # a wide window, to include the tails
        profile = irf.calculate_profile(x, centre, np.array([2.0]))
        assert np.all(np.isfinite(profile))
        assert x[np.argmax(profile)] == pytest.approx(30.0, abs=1e-3)
        areas.append(np.trapezoid(profile, x))

    # pseudo-Voigt / Pearson VII tails reach beyond the data range
    np.testing.assert_allclose(areas, 2.0, rtol=2e-2)


# FCJ asymmetry broadens the peak beyond the symmetric width
@pytest.mark.parametrize(
    "irf_cls", [Cagloti, ExtendedCaglioti, TCHZ, ModifiedPearsonVII]
)
def test_profile_has_the_calculated_width(irf_cls):
    irf = irf_cls()
    x = np.linspace(20, 40, 200001)
    centre = np.array([30.0])

    profile = irf.calculate_profile(x, centre, np.array([1.0]))

    step = x[1] - x[0]
    assert measured_fwhm(x, profile) == pytest.approx(
        widths(irf, centre)[0], abs=2 * step
    )


@pytest.mark.parametrize("irf_cls", [Cagloti, ExtendedCaglioti])
def test_caglioti_profiles_are_gaussian(irf_cls):
    irf = irf_cls()
    x = np.linspace(25, 35, 100001)
    profile = irf.calculate_profile(x, np.array([30.0]), np.array([1.0]))

    fwhm = widths(irf, np.array([30.0]))[0]
    expected = gaussian_shape(x - 30, fwhm)
    expected[np.abs(x - 30) > irf.wdt * fwhm] = 0

    np.testing.assert_allclose(profile, expected, atol=1e-9)


def test_pearson_vii_limits():
    dx = np.linspace(-1, 1, 1001)

    # m = 1 is a Lorentzian
    np.testing.assert_allclose(
        pearson_vii_shape(dx, 0.1, 1.0), lorentzian_shape(dx, 0.1)
    )

    # large m tends to a Gaussian
    np.testing.assert_allclose(
        pearson_vii_shape(dx, 0.1, 1e4), gaussian_shape(dx, 0.1), atol=1e-3
    )


def test_modified_pearson_exponent_varies_with_angle():
    irf = ModifiedPearsonVII(
        m0=Parameter(1.0, refine=False),
        m1=Parameter(20.0, refine=False),
        m2=Parameter(0.0, refine=False),
    )
    m = irf.calculate_exponents(np.array([10.0, 100.0]))
    np.testing.assert_allclose(m, [3.0, 1.2])

    # the total exponent is kept where the tails have a finite area
    irf = ModifiedPearsonVII(m0=Parameter(-5.0, refine=False))
    assert np.all(irf.calculate_exponents(np.array([10.0, 100.0])) > 0.5)


def test_modified_pearson_shape_and_width_are_independent():
    irf = ModifiedPearsonVII()
    irf.u.set_value(0.0)
    centres = np.array([30.0])

    width_before = widths(irf, centres)
    irf.m0.set_value(10.0)
    np.testing.assert_allclose(widths(irf, centres), width_before)


def test_berar_baldinozzi_asymmetry_keeps_the_area_and_sets_the_tail_side():
    dx = np.linspace(-2, 2, 400001)
    symmetric = pseudo_voigt_shape(dx, 0.05, 0.2)

    asymmetric = symmetric * berar_baldinozzi_asymmetry(
        dx, 0.05, 15.0, p1=-0.1, p2=0.0, p3=0.0, p4=0.0
    )

    assert np.trapezoid(asymmetric, dx) == pytest.approx(
        np.trapezoid(symmetric, dx), rel=1e-9
    )
    # p1 < 0 moves intensity to low angle: the centroid shifts down
    assert np.trapezoid(dx * asymmetric, dx) < 0


def test_asymmetry_fades_with_angle():
    dx = np.linspace(-0.2, 0.2, 2001)

    def asymmetry(two_theta):
        factor = berar_baldinozzi_asymmetry(dx, 0.05, two_theta, -0.1, 0, 0, 0)
        return np.max(np.abs(factor - 1))

    assert asymmetry(10.0) > asymmetry(40.0) > asymmetry(80.0)


def test_symmetric_tchz_is_a_pseudo_voigt():
    irf = TCHZ()
    x = np.linspace(25, 35, 100001)
    fwhm, eta = irf.calculate_peak_widths(np.array([30.0]))

    profile = irf.calculate_profile(x, np.array([30.0]), np.array([1.0]))

    expected = pseudo_voigt_shape(x - 30, fwhm[0], eta[0])
    expected[np.abs(x - 30) > irf.wdt * fwhm[0]] = 0
    np.testing.assert_allclose(profile, expected, atol=1e-9)


def brute_force_fcj(two_theta, s_l, h_l, n=400_000):
    """FCJ eq. 7 integrated directly over 2phi: (mean, rms) of the offsets"""
    c = np.cos(np.radians(two_theta))
    two_phi_min = np.degrees(np.arccos(min(c * np.sqrt(1 + (h_l + s_l) ** 2), 1)))
    two_phi_infl = np.degrees(np.arccos(min(c * np.sqrt(1 + (h_l - s_l) ** 2), 1)))

    edges = np.linspace(two_phi_min, two_theta, n + 1)
    two_phi = (edges[1:] + edges[:-1]) / 2
    h = np.sqrt(np.maximum(np.cos(np.radians(two_phi)) ** 2 / c**2 - 1, 0))
    w = np.where(two_phi < two_phi_infl, h_l + s_l - h, 2 * min(h_l, s_l)) / (
        2 * h_l * s_l * h * np.cos(np.radians(two_phi))
    )
    w = np.maximum(w, 0) / np.sum(np.maximum(w, 0))

    offset = two_phi - two_theta
    return np.sum(w * offset), np.sqrt(np.sum(w * offset**2))


@pytest.mark.parametrize("two_theta", [5.0, 15.0, 40.0, 80.0])
@pytest.mark.parametrize("s_l, h_l", [(0.01, 0.01), (0.02, 0.005), (0.005, 0.03)])
def test_fcj_quadrature_matches_a_brute_force_integral(two_theta, s_l, h_l):
    offsets, weights = fcj_axial_divergence(two_theta, 0.02, s_l, h_l)
    mean, rms = brute_force_fcj(two_theta, s_l, h_l)

    assert np.sum(weights) == pytest.approx(1.0)
    assert np.sum(weights * offsets) == pytest.approx(mean, rel=5e-3)
    assert np.sqrt(np.sum(weights * offsets**2)) == pytest.approx(rms, rel=5e-3)


def test_fcj_spreads_to_low_angle_below_90_and_high_angle_above():
    low_offsets, low_weights = fcj_axial_divergence(30.0, 0.02, 0.01, 0.01)
    high_offsets, high_weights = fcj_axial_divergence(150.0, 0.02, 0.01, 0.01)

    assert np.all(low_offsets <= 0)
    np.testing.assert_allclose(high_offsets, -low_offsets)
    np.testing.assert_allclose(high_weights, low_weights)


def test_fcj_asymmetry_fades_towards_90_degrees():
    spread = [
        np.ptp(fcj_axial_divergence(two_theta, 0.02, 0.01, 0.01)[0])
        for two_theta in [5.0, 20.0, 50.0, 85.0]
    ]
    assert spread == sorted(spread, reverse=True)
    assert np.ptp(fcj_axial_divergence(90.0, 0.02, 0.01, 0.01)[0]) == 0


def test_fcj_with_no_divergence_is_a_symmetric_pseudo_voigt():
    irf = FCJPseudoVoigt(
        s_l=Parameter(0.0, refine=False), h_l=Parameter(0.0, refine=False)
    )
    x = np.linspace(25, 35, 100001)
    fwhm, eta = irf.calculate_peak_widths(np.array([30.0]))

    profile = irf.calculate_profile(x, np.array([30.0]), np.array([1.0]))

    expected = pseudo_voigt_shape(x - 30, fwhm[0], eta[0])
    expected[np.abs(x - 30) > irf.wdt * fwhm[0]] = 0
    np.testing.assert_allclose(profile, expected, atol=1e-9)


def test_fcj_profile_has_a_low_angle_tail_and_keeps_its_area():
    x = np.linspace(5, 15, 400001)
    irf = FCJPseudoVoigt(
        s_l=Parameter(0.02, refine=False), h_l=Parameter(0.02, refine=False), wdt=200
    )

    profile = irf.calculate_profile(x, np.array([10.0]), np.array([1.0]))

    assert np.trapezoid(profile, x) == pytest.approx(1.0, rel=2e-2)
    centroid = np.trapezoid(x * profile, x) / np.trapezoid(profile, x)
    assert centroid < 10.0
    # the peak can't be shifted beyond the Bragg angle
    assert x[np.argmax(profile)] <= 10.0 + 1e-3


@pytest.mark.parametrize("irf_cls", ALL_IRFS)
def test_each_peak_is_a_column_and_the_profile_their_sum(irf_cls):
    """calculate_peaks gives each peak on its own, at unit intensity, so the
    profile (and the peaks reused while only intensities change) is
    peaks @ intensities"""
    irf = irf_cls()
    x = np.linspace(20, 60, 40001)
    centres = np.array([30.0, 30.05, 45.0])
    intensities = np.array([1.0, 3.0, 2.0])

    peaks = irf.calculate_peaks(x, centres)
    assert peaks.shape == (len(x), len(centres))
    for k, centre in enumerate(centres):
        alone = irf.calculate_profile(x, np.array([centre]), np.ones(1))
        np.testing.assert_allclose(peaks[:, [k]].toarray().ravel(), alone)
    np.testing.assert_allclose(
        irf.calculate_profile(x, centres, intensities), peaks @ intensities
    )


def test_windowed_peaks_are_their_shapes_within_the_window():
    x = np.linspace(20, 40, 2001)
    centres, fwhm = np.array([25.0, 35.0]), np.array([0.1, 0.2])
    peaks = windowed_peaks(x, centres, fwhm, 3.05, gaussian_shape, fwhm).toarray()
    for k in range(2):
        expected = gaussian_shape(x - centres[k], fwhm[k])
        expected[np.abs(x - centres[k]) > 3.05 * fwhm[k]] = 0
        np.testing.assert_allclose(peaks[:, k], expected)
