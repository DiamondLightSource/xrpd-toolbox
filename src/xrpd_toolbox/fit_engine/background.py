from __future__ import annotations

from typing import Annotated, ClassVar, Literal

import numpy as np
from pydantic import Field

from xrpd_toolbox.core import (
    Parameter,
    ParameterArray,
    SerialisableNDArray,
)
from xrpd_toolbox.fit_engine.fitting_core import Component, ComponentOf
from xrpd_toolbox.utils.caching import array_cache, read_only


def point_to_point_noise(y: np.ndarray) -> float:
    """The noise (standard deviation) of y, robust to peaks: from the median
    difference between neighbouring points, most of which differ only by
    noise"""
    differences = np.abs(np.diff(np.asarray(y, dtype=float)))
    return float(1.4826 * np.median(differences) / np.sqrt(2))


def fit_under_peaks(
    basis: np.ndarray, y: np.ndarray, max_iterations: int = 200
) -> np.ndarray:
    """The coefficients c of the curve basis @ c under the peaks of y, by
    iterative clipping: fit by least squares, cap every point at the curve
    plus the noise (see point_to_point_noise), fit again, and repeat until
    the caps stop changing. Peaks then pull the curve up by about the noise,
    not their height; the baseline's noise, mostly under the cap, keeps it at
    the baseline's mean. (The modified polynomial fit: Lieber &
    Mahadevan-Jansen, Appl. Spectrosc. 57, 1363 (2003), with the noise
    margin of Zhao et al., Appl. Spectrosc. 61, 1225 (2007).)

    basis: shape (points, terms), each column a term of the curve at every
    point of y, eg. np.polynomial.chebyshev.chebvander(x, degree)"""
    y = np.asarray(y, dtype=float)
    noise = point_to_point_noise(y)
    tolerance = 1e-3 * noise + 1e-12 * float(np.max(np.abs(y), initial=0.0))
    # the least-squares fit to the same basis every time: factorised once, with
    # the singular-value cut-off of lstsq's rcond=None
    inverse = np.linalg.pinv(basis, rtol=max(basis.shape) * np.finfo(float).eps)
    target = y
    coefficients = inverse @ target
    for _ in range(max_iterations):
        capped = np.minimum(y, basis @ coefficients + noise)
        if np.max(np.abs(capped - target), initial=0.0) <= tolerance:
            break
        target = capped
        coefficients = inverse @ target
    return coefficients


# TODO: Should we store x here too?; If so store it as private
class Background(Component):
    """This describes the background of a profile. Subclass it for your own
    (see Component)."""

    type_field: ClassVar[str] = "background_type"

    # _x: np.ndarray

    def calculate(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the background at the given x values"""
        raise NotImplementedError(
            "Must implement calculate method in Background subclass"
        )

    @classmethod
    def estimate(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> Background:
        """Estimate the background from a profile by taking the minimum value of y"""
        raise NotImplementedError(
            "Must implement estimate method in Background subclass"
        )

    def derivatives(
        self, x: np.ndarray
    ) -> list[tuple[Parameter | ParameterArray, np.ndarray]]:
        """d(background)/d(parameter) at each x, for parameters it is linear in:
        a column for a Parameter, a (x, n) block for a ParameterArray. They
        don't depend on any parameter, so a refinement uses them in place of
        finite differences (see Model.linear_derivatives). None by default"""
        return []

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.calculate(x)


class ConstantBackground(Background):
    """This describes a constant background"""

    background_type: Literal["ConstantBackground"] = "ConstantBackground"
    value: Parameter = Parameter(value=0)

    def calculate(self, x: np.ndarray) -> np.ndarray:
        return np.full_like(x, self.value)

    @classmethod
    def estimate(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> ConstantBackground:
        """Estimate the background from a profile by taking the minimum value of y"""
        value = np.min(y)
        return cls(value=Parameter(value=value))

    def __float__(self):
        return float(self.value)


class LinearBackground(Background):
    background_type: Literal["LinearBackground"] = "LinearBackground"

    slope: Parameter = Parameter(value=0)
    intercept: Parameter = Parameter(value=0)

    def calculate(self, x: np.ndarray) -> np.ndarray:
        return float(self.slope) * x + float(self.intercept)

    @classmethod
    def estimate(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        **kwargs,
    ) -> LinearBackground:
        min_x = np.min(x)
        max_x = np.max(x)

        min_y = np.min(y[x == min_x])
        max_y = np.min(y[x == max_x])

        slope = (max_y - min_y) / (max_x - min_x)
        intercept = min_y - slope * min_x

        return cls(slope=Parameter(value=slope), intercept=Parameter(value=intercept))


@array_cache(maxsize=4)
def chebyshev_polynomials(x: np.ndarray, degree: int) -> np.ndarray:
    """T_0 ... T_degree at each x, shape (x, degree + 1). Cached (see
    array_cache): during a refinement x and the degree stay the same, only
    the coefficients change"""
    return read_only(np.polynomial.chebyshev.chebvander(x, degree))


def scale_to_unit(
    x: np.ndarray, x_min: float | None, x_max: float | None
) -> np.ndarray:
    """x mapped linearly from [x_min, x_max] onto [-1, 1] (x as it is if
    either is None)"""
    if x_min is None or x_max is None:
        return x
    return 2.0 * (x - x_min) / (x_max - x_min) - 1.0


@array_cache(maxsize=4)
def chebyshev_series(
    x: np.ndarray, x_min: float | None, x_max: float | None, coefficients: np.ndarray
) -> np.ndarray:
    """sum_n coefficients[n] T_n at each x, mapped from [x_min, x_max] onto
    [-1, 1] (see scale_to_unit). Cached (see array_cache): during a refinement
    the background is the same for every step that moves anything else"""
    polynomials = chebyshev_polynomials(
        scale_to_unit(x, x_min, x_max), len(coefficients) - 1
    )
    return read_only(polynomials @ coefficients)


class ChebyshevBackground(Background):
    """This describes a Chebyshev polynomial background - GSAS style

    x is mapped linearly from [x_min, x_max] onto [-1, 1] before evaluating
    the polynomial. Chebyshev polynomials are only well behaved on [-1, 1];
    evaluated on raw 2theta (eg. 0-75 deg) T_8 is ~1e17 and the refinement is
    hopelessly ill-conditioned.

    If x_min/x_max are None the polynomial is evaluated on raw x
    (the behaviour of older saved models)."""

    background_type: Literal["ChebyshevBackground"] = "ChebyshevBackground"

    coefficients: ParameterArray  # coefficients of the Chebyshev polynomial
    x_min: float | None = None
    x_max: float | None = None

    def _scale_x(self, x: np.ndarray) -> np.ndarray:
        return scale_to_unit(x, self.x_min, self.x_max)

    def calculate(self, x: np.ndarray) -> np.ndarray:
        return chebyshev_series(
            np.asarray(x, dtype=float),
            self.x_min,
            self.x_max,
            np.asarray(self.coefficients, dtype=float),
        )

    def derivatives(
        self, x: np.ndarray
    ) -> list[tuple[Parameter | ParameterArray, np.ndarray]]:
        """The polynomials T_0 ... T_degree: d(background)/d(coefficients)"""
        scaled = self._scale_x(np.asarray(x, dtype=float))
        return [
            (
                self.coefficients,
                chebyshev_polynomials(scaled, len(self.coefficients) - 1),
            )
        ]

    def add_coefficient(self, new_value: int | float = 0, refine: bool = True):
        self.coefficients.append(new_value, refine=refine)

    def remove_coefficient(self):
        self.coefficients = self.coefficients[0:-1]

    @classmethod
    def estimate(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        degree: int = 8,
        refine: bool = True,
        **kwargs,
    ) -> ChebyshevBackground:
        """The polynomial of degree under the peaks (see fit_under_peaks)"""
        x = np.asarray(x, dtype=float)
        background = cls(
            coefficients=ParameterArray.from_array(np.zeros(degree + 1)),
            x_min=float(np.min(x)),
            x_max=float(np.max(x)),
        )
        basis = np.polynomial.chebyshev.chebvander(background._scale_x(x), degree)
        coefficients = fit_under_peaks(basis, y)
        background.coefficients = ParameterArray.from_array(coefficients, refine=refine)
        return background

    @classmethod
    def simple_estimate(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        degree: int = 8,
        mask: bool = True,
        mask_step: int = 50,
        refine: bool = True,
        **kwargs,
    ) -> ChebyshevBackground:
        """The polynomial fitted through mask_step points evenly across the
        data, peaks and all: above the baseline where the peaks are dense
        (see estimate)"""
        # this is a very simple estimation method that fits
        # a Chebyshev polynomial to the data

        # select points evenly across the x range to fit the background
        # - prevents peaks dominating the fit

        if mask:
            selections_mask = np.arange(
                0, len(x), max(len(x) // mask_step, 1)
            )  # select every mask_step points (20 by default)

            x_selected = x[selections_mask]
            y_selected = y[selections_mask]

        else:
            x_selected = x
            y_selected = y

        x_min = float(np.min(x))
        x_max = float(np.max(x))

        background = cls(
            coefficients=ParameterArray.from_array(np.zeros(degree + 1)),
            x_min=x_min,
            x_max=x_max,
        )

        coefficients = np.polynomial.chebyshev.chebfit(
            background._scale_x(x_selected), y_selected, deg=degree
        )

        # Parameters so that the coefficients can be refined
        background.coefficients = ParameterArray.from_array(coefficients, refine=refine)

        return background


class LinearInterpolationBackground(Background):
    """This is a FullProfs style linear interpolation background
    - also FullProfs default"""

    background_type: Literal["LinearInterpolationBackground"] = (
        "LinearInterpolationBackground"
    )

    x_sample: SerialisableNDArray = Field(repr=False)
    y_sample: ParameterArray = Field(repr=False)

    def calculate(self, x: np.ndarray) -> np.ndarray:
        return np.interp(x, self.x_sample, self.y_sample)

    @classmethod
    def estimate(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        points: int = 20,
        **kwargs,
    ) -> LinearInterpolationBackground:
        """The interpolation under the peaks (see fit_under_peaks), between
        points evenly across x (sorted). kwargs: for the y_sample
        ParameterArray, eg. refine"""
        x = np.asarray(x, dtype=float)
        x_sample = x[np.arange(0, len(x), max(len(x) // points, 1))]
        # each sample point's interpolation weight at every x: the fitted
        # coefficients are the samples' y
        basis = np.column_stack(
            [np.interp(x, x_sample, unit) for unit in np.eye(len(x_sample))]
        )
        y_sample = fit_under_peaks(basis, y)
        return cls(
            x_sample=x_sample, y_sample=ParameterArray.from_array(y_sample, **kwargs)
        )

    @classmethod
    def simple_estimate(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        points: int = 20,
        **kwargs,
    ) -> LinearInterpolationBackground:
        """simple estimate that takes a number of points equal to points,
        spaced evenly across x: above the baseline where they fall on peaks
        (see estimate)"""

        # gradient = np.gradient(y, x)
        # plt.plot(x, gradient)
        # plt.show()

        indices = np.arange(
            0, len(x), len(x) // points
        )  # select every mask_step points (20 by default)

        x_sample = x[indices]
        y_sample = y[indices]

        y_sample_parameter = ParameterArray.from_array(y_sample, **kwargs)

        return cls(x_sample=x_sample, y_sample=y_sample_parameter)


class SplitBackground(Background):
    """This background is basically two linear backgrounds,
    that are split at some point. Before that point is use one background
    and after that point it uses another"""

    background_type: Literal["SplitBackground"] = "SplitBackground"
    split_index: int
    value1: Parameter
    value2: Parameter

    @classmethod
    def estimate(
        cls,
        x: np.ndarray,
        y: np.ndarray,
        rtol: float = 0.1,
        **kwargs,
    ) -> SplitBackground:
        y_min = float(np.min(y))
        threshold = 2.0 * np.abs(y_min)

        mask1 = np.isclose(y, y_min, rtol=rtol)
        idx1 = np.flatnonzero(mask1)

        if idx1.size == 0:
            # fallback: nearest to min
            idx1 = np.argsort(np.abs(y - y_min))[:10]

        split_index = int(np.max(idx1)) + 1

        value1 = float(np.mean(y[idx1]))

        valid = y >= threshold

        if np.any(valid):
            candidates = y[valid]
            min2 = float(np.min(candidates))

            mask2 = np.isclose(y, min2, rtol=rtol)
            idx2 = np.flatnonzero(mask2)

            if idx2.size == 0:
                idx2 = np.argsort(np.abs(y - min2))[:10]

            value2 = float(np.mean(y[idx2]))
        else:
            # fallback: no values above threshold
            value2 = value1

        value1 = Parameter(value=value1)
        value2 = Parameter(value=value2)

        return cls(split_index=split_index, value1=value1, value2=value2)

    def calculate(self, x: np.ndarray):
        bg = np.empty_like(x, dtype=float)
        bg[: self.split_index] = float(self.value1)
        bg[self.split_index :] = float(self.value2)
        return bg


# any Background, your own included (see Component)
BackgroundType = Annotated[Background, ComponentOf(Background)]
