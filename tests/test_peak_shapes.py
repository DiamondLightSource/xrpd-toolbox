import numpy as np
import pytest

from xrpd_toolbox.fit_engine.peak_shape_functions import (
    TCHZ,
    Cagloti,
    ExtendedCaglioti,
    FCJPseudoVoigt,
    ModifiedPearsonVII,
    pearson_vii_shape,
)

ALL_IRFS = [Cagloti, ExtendedCaglioti, TCHZ, ModifiedPearsonVII, FCJPseudoVoigt]


def measured_fwhm(x: np.ndarray, y: np.ndarray) -> float:
    above = x[y >= y.max() / 2]
    return float(above[-1] - above[0])


def widths(irf, centres):
    widths = irf.calculate_peak_widths(centres)
    return widths[0] if isinstance(widths, tuple) else widths


@pytest.mark.parametrize("irf_cls", ALL_IRFS)
def test_profile_has_a_unit_height_peak_of_the_calculated_width(irf_cls):
    irf = irf_cls()
    x = np.linspace(20, 40, 200001)
    centre = np.array([30.0])

    profile = irf.calculate_profile(x, centre, np.array([2.0]))

    assert np.all(np.isfinite(profile))
    assert profile.max() == pytest.approx(2.0, rel=1e-6)
    assert x[np.argmax(profile)] == pytest.approx(30.0, abs=1e-3)
    if irf_cls is not FCJPseudoVoigt:  # the asymmetry tail broadens the peak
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
    sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
    expected = np.exp(-((x - 30) ** 2) / (2 * sigma**2))
    expected[np.abs(x - 30) > irf.wdt * fwhm] = 0

    np.testing.assert_allclose(profile, expected, atol=1e-12)


def test_pearson_vii_limits():
    dx = np.linspace(-1, 1, 1001)

    # m = 1 is a Lorentzian
    lorentzian = 1 / (1 + (dx / 0.05) ** 2)
    np.testing.assert_allclose(pearson_vii_shape(dx, 0.1, 1.0), lorentzian)

    # large m tends to a Gaussian
    sigma = 0.1 / (2 * np.sqrt(2 * np.log(2)))
    gaussian = np.exp(-(dx**2) / (2 * sigma**2))
    np.testing.assert_allclose(pearson_vii_shape(dx, 0.1, 1e4), gaussian, atol=1e-4)


def test_modified_pearson_exponent_varies_with_angle():
    irf = ModifiedPearsonVII(m0=1.0, m1=20.0, m2=0.0)
    m = irf.calculate_exponents(np.array([10.0, 100.0]))
    np.testing.assert_allclose(m, [3.0, 1.2])

    # the total exponent is kept where the tails have a finite area
    irf = ModifiedPearsonVII(m0=-5.0)
    assert np.all(irf.calculate_exponents(np.array([10.0, 100.0])) > 0.5)


def test_modified_pearson_shape_and_width_are_independent():
    irf = ModifiedPearsonVII()
    irf.u = 0.0  # type: ignore[assignment]
    centres = np.array([30.0])

    width_before = widths(irf, centres)
    irf.m0 = 10.0  # type: ignore[assignment]
    np.testing.assert_allclose(widths(irf, centres), width_before)
