"""Background estimates: under the peaks, however dense they are"""

import numpy as np
import pytest

from xrpd_toolbox.fit_engine.background import (
    ChebyshevBackground,
    LinearInterpolationBackground,
    fit_under_peaks,
    point_to_point_noise,
)

X = np.arange(10, 120, 0.02)
BASELINE = 300 * np.exp(-X / 30) + 100
NOISE = 10.0


def pattern(spacing: float = 0.7, seed: int = 0) -> np.ndarray:
    """The baseline, noise and a peak every ~spacing degrees (by default some
    150, on a third of the points), up to 50 times the noise high"""
    rng = np.random.default_rng(seed)
    centres = np.arange(12, 118, spacing)
    centres = centres + rng.uniform(-0.2, 0.2, len(centres))
    heights = rng.uniform(2, 50, len(centres)) * NOISE
    peaks = sum(
        h * np.exp(-0.5 * ((X - c) / 0.05) ** 2)
        for h, c in zip(heights, centres, strict=True)
    )
    return BASELINE + peaks + rng.normal(0, NOISE, len(X))


def test_point_to_point_noise_ignores_the_peaks():
    assert point_to_point_noise(pattern(spacing=3)) == pytest.approx(NOISE, rel=0.1)


def test_fit_under_peaks_reproduces_a_curve_of_its_basis():
    t = np.linspace(-1, 1, 500)
    basis = np.polynomial.chebyshev.chebvander(t, 3)
    coefficients = np.array([5.0, -2.0, 1.0, 0.5])
    fitted = fit_under_peaks(basis, basis @ coefficients)
    np.testing.assert_allclose(fitted, coefficients, atol=1e-9)


def test_chebyshev_estimate_is_the_baseline_under_dense_peaks():
    y = pattern()
    estimate = ChebyshevBackground.estimate(X, y, degree=12).calculate(X)
    simple = ChebyshevBackground.simple_estimate(X, y, degree=12).calculate(X)

    assert np.max(np.abs(estimate - BASELINE)) < 2 * NOISE
    # through the peaks as well as the baseline
    assert np.max(np.abs(simple - BASELINE)) > 10 * NOISE


def test_linear_interpolation_estimate_is_the_baseline_under_dense_peaks():
    y = pattern()
    background = LinearInterpolationBackground.estimate(X, y, points=20)
    simple = LinearInterpolationBackground.simple_estimate(X, y, points=20)

    estimate = background.calculate(X)
    assert len(background.y_sample) == len(simple.y_sample)
    assert np.max(np.abs(estimate - BASELINE)) < 3 * NOISE
    assert np.mean(estimate - BASELINE) == pytest.approx(0, abs=NOISE)


def test_chebyshev_follows_its_coefficients_range_and_degree():
    """The polynomials are kept between calls: changing the coefficients, the
    range or the degree must still give chebval's background"""
    background = ChebyshevBackground.estimate(X, pattern(), degree=6)

    def expected() -> np.ndarray:
        assert background.x_min is not None and background.x_max is not None
        scaled = 2 * (X - background.x_min) / (background.x_max - background.x_min) - 1
        coefficients = np.asarray(background.coefficients, dtype=float)
        return np.polynomial.chebyshev.chebval(scaled, coefficients)

    np.testing.assert_allclose(background.calculate(X), expected())
    background.coefficients.value[2] += 5
    np.testing.assert_allclose(background.calculate(X), expected())
    background.x_max = 130.0
    np.testing.assert_allclose(background.calculate(X), expected())
    background.add_coefficient(3.0)
    np.testing.assert_allclose(background.calculate(X), expected())
