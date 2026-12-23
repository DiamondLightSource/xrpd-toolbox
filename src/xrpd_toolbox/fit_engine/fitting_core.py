"""Refinement utilities for XRPD model fitting.

This module provides an interface for refining parameterised models
against observed data using SciPy optimizers. It supports both
least-squares and general minimization methods, with optional live plotting.
"""

from __future__ import annotations

import os
import time
from abc import abstractmethod
from collections.abc import Callable, Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import (
    Any,
    ClassVar,
    Generic,
    Literal,
    Self,
    TypeVar,
    cast,
)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from pydantic import Field, GetCoreSchemaHandler, model_serializer
from pydantic_core import core_schema
from scipy import optimize
from threadpoolctl import threadpool_limits

from xrpd_toolbox.core import (
    LINK_PATHS,
    Parameter,
    ParameterArray,
    ParameterTable,
    XRPDBaseModel,
    XYEData,
)
from xrpd_toolbox.fit_engine.fit_statistics import (
    calculate_expected_r_factor,
    calculate_reduced_chi_squared,
    calculate_rp,
    calculate_rwp,
    calculate_weights,
)
from xrpd_toolbox.fit_engine.parameter_table import (
    apply_constraints,
    bind_parameters,
    path_to_string,
    unique_leaves,
)

# BLAS threads for a refinement, by the number of refined parameters.
# Threads only pay off for the larger linear algebra of many parameters; for a
# few, the threads cost more than they save and, while they wait between the
# optimiser's calls, slow down the model calculation as well. Measured on a
# 14-core machine with ~17000 points (all 14 threads was always the slowest,
# 2-4x slower than these). Retune for other hardware if needed.
AUTO_THREADS: tuple[tuple[int, int], ...] = (
    # (fewer than this many parameters, threads)
    (16, 1),
    (50, 2),
)
AUTO_MAX_THREADS = 4

# least_squares stops when a step lowers the cost by less than this fraction
# 1e-3 is == to gsas2
REFINE_FTOL = 1e-4


def auto_threads(n_parameters: int) -> int:
    """The number of BLAS threads to refine n_parameters with"""
    for limit, threads in AUTO_THREADS:
        if n_parameters < limit:
            return min(threads, os.cpu_count() or 1)
    return min(AUTO_MAX_THREADS, os.cpu_count() or 1)


# TODO: Expand this to other methods: simulated annealing etc, AI stuff?
RefineMethod = Literal[
    "least_squares",
    "trf",
    "dogbox",
    "lm",
    "nelder-mead",
    "powell",
    "cg",
    "bfgs",
    "l-bfgs-b",
    "tnc",
    "cobyla",
    "slsqp",
    "trust-constr",
    "dogleg",
    "trust-ncg",
    "trust-exact",
    "trust-krylov",
]


def _iter_leaves(
    value: Any, path: tuple
) -> Iterator[tuple[tuple, Parameter | ParameterArray]]:
    if isinstance(value, Parameter | ParameterArray):
        yield path, value
    elif isinstance(value, RefinementBaseModel):
        yield from value.iter_leaves(path)
    elif isinstance(value, XRPDBaseModel):
        # plain models that can still hold Parameters, eg. ScatteringData.radiation
        for name in type(value).model_fields:
            yield from _iter_leaves(getattr(value, name), path + (name,))
    elif isinstance(value, list | tuple):
        for i, item in enumerate(value):
            yield from _iter_leaves(item, path + (i,))
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _iter_leaves(item, path + (key,))


def _settings(value: Any) -> Any:
    """value as a hashable cache key (see RefinementBaseModel.cache_key)"""
    if isinstance(value, Parameter):
        return value.value
    if isinstance(value, ParameterArray):
        return tuple(np.asarray(value, dtype=float).tolist())
    if isinstance(value, RefinementBaseModel):
        return value.cache_key()
    if isinstance(value, XRPDBaseModel):
        return type(value), value.model_dump_json()
    if isinstance(value, list | tuple):
        return tuple(_settings(item) for item in value)
    if isinstance(value, dict):
        return tuple((key, _settings(item)) for key, item in value.items())
    if isinstance(value, np.ndarray):
        return value.shape, value.dtype.str, value.tobytes()
    return value


# class RefinementBaseModel(XRPDBaseModel, extra="allow"):
# ^ dont do this unless you want serualisation to get messy
class RefinementBaseModel(XRPDBaseModel):
    """
    This class is use to contain Parameters, on it's own this class cannot be refined.

    In the RefinementBaseModel ANYTHING that is a Parameter can be refined.
    eg. Therefore if you set cubic lattice angles to refine, you will break symmetry.
    This requires the user to know what they're doing.
    With great power comes great reposibility"""

    def path_to_string(self, path) -> str:
        return path_to_string(path)

    def cache_key(self) -> tuple:
        """The model's type and every field's value (a Parameter's value, a
        sub-model's cache_key...), hashable: what its calculations depend on,
        to cache them by (see array_cache)"""
        return (
            type(self),
            *(_settings(getattr(self, n)) for n in type(self).model_fields),
        )

    def iter_leaves(
        self, prefix=()
    ) -> Iterator[tuple[tuple, Parameter | ParameterArray]]:
        """Every Parameter and ParameterArray in the model (and its sub-models,
        lists and dicts), with its path, eg. (("irf", "u"), Parameter)"""
        for name in type(self).model_fields:
            yield from _iter_leaves(getattr(self, name), prefix + (name,))

    def iter_parameters(self, prefix=()) -> Iterator[tuple[tuple, Parameter]]:
        """Like iter_leaves, but each element of a ParameterArray is given
        separately (as a Parameter), eg. (("atoms", "b_iso", 0), Parameter)"""
        for path, leaf in self.iter_leaves(prefix):
            if isinstance(leaf, ParameterArray):
                for i, view in enumerate(leaf):
                    yield path + (i,), view
            else:
                yield path, leaf

    @model_serializer(mode="wrap")
    def _save_links(self, handler: Any) -> Any:
        """While the outermost model is saved, the paths of its Parameters,
        so linked expressions are saved as constraints (see Expression)"""
        if LINK_PATHS.get() is not None:  # a part of the model being saved
            return handler(self)
        paths: dict[tuple[int, int], str] = {}
        for path, parameter in self.iter_parameters():
            key = (id(parameter.storage), parameter.offset)
            paths.setdefault(key, self.path_to_string(path))
        token = LINK_PATHS.set(paths)
        try:
            return handler(self)
        finally:
            LINK_PATHS.reset(token)

    def resolve_path(self, path: str) -> Any:
        """The object at path, eg. "phases[0].structure.lattice.a" """
        obj: Any = self
        for token in path.split("."):
            name, *indices = token.replace("]", "").split("[")
            obj = getattr(obj, name)
            for index in indices:
                obj = obj[int(index)]
        return obj

    def free_parameters(self) -> dict[str, Parameter]:
        """refined, unconstrained parameters by path (shared ones only once)"""
        free: dict[str, Parameter] = {}
        seen: set[tuple[int, int]] = set()
        for path, p in self.iter_parameters():
            key = (id(p.storage), p.offset)
            if not p.refine or p.expr is not None or key in seen:
                continue
            seen.add(key)
            free[self.path_to_string(path)] = p
        return free

    def get_refinement_parameters(self) -> dict[str, float]:
        """The value of every refined (unconstrained) parameter, by path"""
        return {path: p.value for path, p in self.free_parameters().items()}

    def set_refinement_parameters(self, values: dict[str, float]):
        """Set refined parameters by path, then update the constrained ones"""
        free = self.free_parameters()
        for key, val in values.items():
            free[key].value = float(val)
        self.apply_constraints()

    def apply_constraints(self) -> None:
        """Calculate the value of every Parameter that has an expr.

        Done when a Model is made and after every update in a refinement;
        call it after changing values by hand if the model has constraints"""
        apply_constraints(self)

    def reset_parameters(self) -> None:
        """Set every parameter back to its initial value (and clear the esds)"""
        for _, leaf in unique_leaves(self):
            leaf.reset()
        self.apply_constraints()

    # choosing what is refined: by the Parameters themselves (or ParameterArrays,
    # or sub-models for all their parameters), eg.
    #   model.refine_only(irf.u, irf.w, phase.scale, atoms[0].b_iso)
    # A Parameter that isn't in this model is an error, as is a constrained one

    def refine_none(self) -> None:
        """Fix every parameter"""
        for _, parameter in self.iter_parameters():
            parameter.refine = False

    def refine_all(self) -> None:
        """Refine every parameter"""
        for _, parameter in self.iter_parameters():
            parameter.refine = True

    def refine_only(self, *parameters: Selection) -> None:
        """Refine these parameters and fix every other"""
        selected = self._select(parameters)
        self.refine_none()
        for parameter in selected:
            parameter.refine = True

    def refine_parameters(self, *parameters: Selection) -> None:
        """Refine these parameters too"""
        for parameter in self._select(parameters):
            parameter.refine = True

    def fix_parameters(self, *parameters: Selection) -> None:
        """Fix these parameters"""
        for parameter in self._select(parameters):
            parameter.refine = False

    def _select(self, items: Sequence[Selection]) -> list[Parameter]:
        owned = {
            (id(parameter.storage), parameter.offset): (path, parameter)
            for path, parameter in self.iter_parameters()
        }
        selected: list[Parameter] = []
        for item in _flatten(items):
            # a Parameter named on its own must be free to refine; a
            # ParameterArray or model stands for its unconstrained parameters
            named = isinstance(item, Parameter)
            if isinstance(item, Parameter):
                handles: list[Parameter] = [item]
            elif isinstance(item, ParameterArray):
                handles = list(item)
            elif isinstance(item, RefinementBaseModel):
                handles = [parameter for _, parameter in item.iter_parameters()]
            else:
                raise TypeError(
                    f"Expected a Parameter, ParameterArray or model, "
                    f"got {type(item).__name__}"
                )
            for handle in handles:
                found = owned.get((id(handle.storage), handle.offset))
                if found is None:
                    raise ValueError(f"{handle!r} is not in this {type(self).__name__}")
                path, parameter = found
                if parameter.is_constrained:
                    if not named:
                        continue
                    raise ValueError(
                        f"{self.path_to_string(path)} is constrained "
                        f"({parameter.expr!r}): refine what it depends on instead"
                    )
                selected.append(parameter)
        return selected


# what refine_only, refine_parameters and fix_parameters accept: Parameters,
# ParameterArrays, models (for all their parameters), and lists of them (eg.
# model.phases)
Selection = Parameter | ParameterArray | RefinementBaseModel | Sequence[Any]


def _flatten(items: Sequence[Any]) -> Iterator[Any]:
    for item in items:
        if isinstance(item, list | tuple):
            yield from _flatten(item)
        else:
            yield item


class ComponentOf:
    """The pydantic type of a field holding a Component of a family (see
    Component): any registered subclass of base, saved with its type name
    under base.type_field so that it loads back as the same class.

        irf: Annotated[IRF, ComponentOf(IRF)]"""

    def __init__(self, base: type[Component]) -> None:
        self.base = base

    def validate(self, value: Any) -> Component:
        base = self.base
        if isinstance(value, base):
            return value
        if not isinstance(value, dict):
            raise ValueError(f"Expected a {base.__name__}, got {type(value).__name__}")
        data = dict(value)
        name = data.pop(base.type_field, None)
        cls = base.registry.get(name) if isinstance(name, str) else None
        if cls is None:
            raise ValueError(
                f"Unknown {base.type_field} {name!r}: one of "
                f"{sorted(base.registry)}. For your own {base.__name__}, import "
                f"the module that defines it before loading"
            )
        return cls.model_validate(data)

    def serialise(self, value: Component, info: Any) -> dict[str, Any]:
        dumped = value.model_dump(mode=info.mode, context=info.context)
        dumped.pop(self.base.type_field, None)
        return {self.base.type_field: type(value).type_name(), **dumped}

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return core_schema.no_info_plain_validator_function(
            self.validate,
            serialization=core_schema.plain_serializer_function_ser_schema(
                self.serialise, info_arg=True
            ),
        )


class Component(RefinementBaseModel):
    """A replaceable part of a model - a peak shape, background, correction...
    Subclass the family's base (eg. IRF, Background, ProfileCorrection) to
    make your own: its Parameters are refined like any other, and it is saved
    and loaded like the built-in ones.

    A family's base sets type_field, the key that holds the type name in
    saved files; every subclass is registered under its type name: its own
    default for type_field if it declares one (eg.
    irf_type: Literal["FCJ"] = "FCJ"), else its class name."""

    type_field: ClassVar[str] = ""
    registry: ClassVar[dict[str, type[Component]]] = {}

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        if "type_field" in cls.__dict__:  # a family's base
            cls.registry = {}
            return
        if not cls.type_field:
            return
        name = cls.type_name()
        existing = cls.registry.get(name)
        if existing is not None and (existing.__module__, existing.__qualname__) != (
            cls.__module__,
            cls.__qualname__,
        ):
            raise TypeError(
                f"{cls.__qualname__}: {cls.type_field} {name!r} is already "
                f"{existing.__module__}.{existing.__qualname__}. Give it its own "
                f"{cls.type_field}, or a different class name"
            )
        # a class defined again (eg. in a notebook) replaces itself
        cls.registry[name] = cls

    @classmethod
    def type_name(cls) -> str:
        """The name the class is saved and registered under"""
        if cls.type_field in cls.__dict__.get("__annotations__", {}):
            default = cls.model_fields[cls.type_field].default
            if isinstance(default, str):
                return default
        return cls.__name__


# eg. ScatteringData (see scattering_data)
ModelDataVar = TypeVar("ModelDataVar", bound=XYEData)


class Model(RefinementBaseModel, Generic[ModelDataVar]):
    """A model can be refined by the refiner. It must contain:
    data and a way to calculate_profile

    This class should contain RefinementBaseModel classes or Parameters/Parameter arrays
    """

    data: ModelDataVar

    # BLAS threads (numpy/scipy linear algebra) for refinements,
    # less threads is faster for <20 parameters, and
    # more threads are needed for lots of parameters
    threads: int | None = Field(default=None, ge=1, exclude=True)

    def model_post_init(self, __context: Any):
        super().model_post_init(__context)
        # the model being refined is the root that constraint paths start from
        self.apply_constraints()

    @abstractmethod
    def calculate_profile(self):
        raise NotImplementedError("Must implmenet calculate_profile for Model subclass")

    def after_iteration(self) -> None:
        """Called by refine_model before the solver starts, after each of its
        iterations (at the values it accepted) and at the end: update the
        refined parameters of extracted_parameters, fitted to the data but not
        by least squares (eg. Le Bail intensities, see PatternRefinement).
        Between calls they are fixed, so every evaluation within an iteration
        sees the same. Nothing by default."""

    def extracted_parameters(self) -> list[Parameter | ParameterArray]:
        """Parameters refined by after_iteration, never by least squares:
        their refine flags say which after_iteration updates. None by
        default."""
        return []

    def linear_derivatives(self) -> list[tuple[Parameter | ParameterArray, np.ndarray]]:
        """d(calculate_profile)/d(parameter) for parameters the profile is
        linear in (eg. background coefficients): a column for a Parameter, a
        (points, n) block for a ParameterArray, independent of every parameter.
        refine_model uses them in place of finite differences. None by
        default."""
        return []

    def peak_positions(self) -> np.ndarray | None:
        """Positions (in data x units) to mark as peak ticks on refinement plots.

        Valid after calculate_profile has been called. None means no markers;
        override in subclasses that have peaks (eg. PatternRefinement)."""
        return None

    def plot(self, block: bool = True) -> None:
        """The observed and calculated patterns, their difference, the peak
        positions and the fit statistics: the plot refine_model(plot=True)
        ends with. block: wait until the plot is closed"""
        _show_final_plot(
            self, setup_plot(self), len(self.get_refinement_parameters()), block
        )

    def refine_model(
        self,
        method: RefineMethod = "least_squares",
        *,
        copy_model: bool = False,
        plot: bool = False,
        plot_every: int = 10,
        block: bool = True,
        step_time: float | None = None,
        max_nfev: int = 1000,
        maxiter: int | None = None,
        ftol: float = REFINE_FTOL,
        callback: Callable[[np.ndarray], None] | None = None,
        print_every: int = 10,
        verbose: bool = True,
        weighted: bool = True,
        **kwargs: Any,
    ) -> tuple[dict[str, float], Self, optimize.OptimizeResult]:
        """Refine the model with SciPy.

        method: the optimiser, least_squares (the default) or a minimize method
        copy_model: refine a deep copy, leaving this model as it is
        plot: show the refinement live, updating every plot_every steps;
            block: wait at the end until the plot is closed
        step_time: seconds to pause at each step
        max_nfev, maxiter: limits for least_squares and minimize
        ftol: least_squares stops when a step lowers the cost (chi-squared)
            by less than this fraction; smaller refines further, for longer
        callback: called with the refined values at each step
        print_every: print the fit statistics (reduced chi-squared, Rwp, Rp,
            Rexp, GoF) every print_every steps; 0 never
        verbose: print the refined values with them
        weighted: minimise sqrt(w) (y_obs - y_calc), w = 1 / sigma^2 (or
            Poisson weights, see calculate_weights); else y_obs - y_calc
        kwargs: passed to the optimiser

        Returns the refined values by path, the refined model and the SciPy
        result."""
        model = deepcopy(self) if copy_model else self

        return _refine(
            model,
            method,
            plot,
            plot_every,
            block,
            step_time,
            max_nfev,
            maxiter,
            ftol,
            callback,
            print_every,
            verbose,
            weighted,
            self.threads,
            kwargs,
        )


ModelType = TypeVar("ModelType", bound=Model)


@dataclass
class PlotState:
    fig: Figure
    ax: Axes
    lines: tuple[Line2D, Line2D, Line2D]
    canvas: FigureCanvasAgg
    background: Any
    offset: float
    peak_markers: Line2D | None = None


def _peak_marker_y(diff_curve: np.ndarray, y_obs: np.ndarray) -> float:
    """Height of the peak tick marks: just below the lowest point of the
    difference curve, so the ticks never overlap it"""
    return float(np.min(diff_curve) - 0.03 * np.max(y_obs))


def setup_plot(model: Model) -> PlotState:
    plt.ion()
    fig, ax = plt.subplots()

    x = model.data.x
    y_obs = model.data.y
    y_calc = model.calculate_profile()
    offset = -0.1 * np.max(y_obs)

    (line_obs,) = ax.plot(
        x,
        y_obs,
        linestyle="none",
        marker=".",
        color="black",
        label="Observed",
    )
    (line_calc,) = ax.plot(x, y_calc, color="red", label="Calculated")
    (line_diff,) = ax.plot(
        x,
        y_obs - y_calc + offset,
        color="blue",
        label="Obs - Calc",
    )

    # peak tick marks below the difference curve (standard Rietveld layout)
    peak_marker_y = _peak_marker_y(y_obs - y_calc + offset, y_obs)
    peak_markers = None
    positions = model.peak_positions()
    if positions is not None:
        (peak_markers,) = ax.plot(
            positions,
            np.full(len(positions), peak_marker_y),
            linestyle="none",
            marker="|",
            markersize=10,
            color="magenta",
            label="Peak positions",
        )

    ax.legend()

    x_unit = getattr(model.data, "x_unit", "index")
    ax.set_xlabel(x_unit)
    ax.set_ylabel("Intensity")

    ax.relim()

    canvas = cast(FigureCanvasAgg, fig.canvas)
    canvas.draw()
    background = canvas.copy_from_bbox(ax.bbox)

    return PlotState(
        fig,
        ax,
        (line_obs, line_calc, line_diff),
        canvas,
        background,
        offset,
        peak_markers=peak_markers,
    )


def update_plot(model: Model, plot_state: PlotState) -> None:
    line_obs, line_calc, line_diff = plot_state.lines

    y_obs = model.data.y
    y_calc = model.calculate_profile()

    line_calc.set_ydata(y_calc)
    diff_curve = y_obs - y_calc + plot_state.offset
    line_diff.set_ydata(diff_curve)

    positions = model.peak_positions()
    if plot_state.peak_markers is not None and positions is not None:
        marker_y = _peak_marker_y(diff_curve, y_obs)
        plot_state.peak_markers.set_data(positions, np.full(len(positions), marker_y))

    plot_state.ax.relim()
    plot_state.ax.autoscale_view()

    # Draw axes frame after rescaling
    plot_state.canvas.draw()

    # Explicitly draw animated artists (lines)
    plot_state.ax.draw_artist(line_obs)
    plot_state.ax.draw_artist(line_calc)
    plot_state.ax.draw_artist(line_diff)
    if plot_state.peak_markers is not None:
        plot_state.ax.draw_artist(plot_state.peak_markers)
    plot_state.canvas.blit(plot_state.ax.bbox)

    plot_state.canvas.flush_events()


def _annotate_final_plot(model: Model, plot_state: PlotState, n_parameters: int):
    """Title the plot with the data name and show the fit statistics"""
    data = model.data
    y_calc = np.asarray(model.calculate_profile(), dtype=float)
    y_obs = np.asarray(data.y, dtype=float)
    y_err = getattr(data, "e", None)

    rwp = calculate_rwp(y_calc=y_calc, y_obs=y_obs, y_obs_error=y_err)
    rp = calculate_rp(y_calc=y_calc, y_obs=y_obs)
    reduced_chi_squared = calculate_reduced_chi_squared(
        y_calc=y_calc, y_obs=y_obs, n_parameters=n_parameters, y_obs_error=y_err
    )
    rexp = calculate_expected_r_factor(
        y_obs=y_obs, n_parameters=n_parameters, y_obs_error=y_err
    )

    plot_state.ax.set_title(data.title)
    plot_state.ax.text(
        0.98,
        0.97,
        f"$R_{{wp}}$ = {100 * rwp:.2f}%\n"
        f"$R_p$ = {100 * rp:.2f}%\n"
        f"$R_{{exp}}$ = {100 * rexp:.2f}%\n"
        f"GoF = {rwp / rexp:.3g}\n"
        f"$\\chi^2_{{red}}$ = {reduced_chi_squared:.3g}",
        transform=plot_state.ax.transAxes,
        ha="right",
        va="top",
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )
    plot_state.canvas.draw()


def _show_final_plot(
    model: Model, plot_state: PlotState, n_parameters: int, block: bool
) -> None:
    """Annotate the plot with the fit statistics and show it: if block, until
    the user closes it"""
    _annotate_final_plot(model, plot_state, n_parameters=n_parameters)
    plt.ioff()
    if block:
        plt.show()
    else:
        # shows the window (show(block=False)) and draws it now, as nothing
        # else will until the next plot or plt.show()
        plt.pause(0.001)


def _covariance(result: optimize.OptimizeResult, n_points: int) -> np.ndarray | None:
    """The covariance of the refined parameters, scaled by the reduced
    chi-squared (the usual Rietveld convention), or None if the optimiser
    doesn't give the information needed."""
    n_parameters = len(result.x)
    degrees_of_freedom = n_points - n_parameters
    if degrees_of_freedom <= 0:
        return None

    jacobian = getattr(result, "jac", None)
    if jacobian is not None and np.ndim(jacobian) == 2:  # least_squares
        jacobian = jacobian.toarray() if hasattr(jacobian, "toarray") else jacobian
        jacobian = np.asarray(jacobian, dtype=float)
        sum_squares = 2.0 * float(result.cost)
        inverse = np.linalg.pinv(jacobian.T @ jacobian)
    else:
        # minimize: hess_inv is the inverse Hessian of sum(r^2) = 2 (J^T J)
        hess_inv = getattr(result, "hess_inv", None)
        if hess_inv is None:
            return None
        hess_inv = hess_inv.todense() if hasattr(hess_inv, "todense") else hess_inv
        inverse = 2.0 * np.asarray(hess_inv, dtype=float)
        sum_squares = float(result.fun)

    if inverse.shape != (n_parameters, n_parameters):
        return None
    return inverse * sum_squares / degrees_of_freedom


def _exact_columns(
    model: Model, table: ParameterTable, scale: np.ndarray
) -> dict[int, np.ndarray]:
    """scale * d(profile)/d(x[j]) by position j in the refined values, for
    those the model knows exactly (see Model.linear_derivatives) and no
    constraint depends on"""
    position = {row: j for j, row in enumerate(table.free.tolist())}
    sources = {
        source.row
        for constraint in table.constraints
        for source in constraint.sources
        if isinstance(source, Parameter)
    }
    columns: dict[int, np.ndarray] = {}
    for leaf, block in model.linear_derivatives():
        if isinstance(leaf, ParameterArray):
            rows = leaf.storage.start + np.arange(leaf.storage.length)
            block = np.asarray(block).reshape(len(scale), -1)
        else:
            rows, block = np.array([leaf.row]), np.asarray(block).reshape(-1, 1)
        for row, column in zip(rows.tolist(), block.T, strict=True):
            if row in position and row not in sources:
                columns[position[row]] = scale * column
    return columns


def _steps(x: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """least_squares' 2-point finite-difference steps: sqrt(eps) relative,
    away from a bound that a forward step would cross"""
    h = (
        np.sqrt(np.finfo(float).eps)
        * np.where(x >= 0, 1.0, -1.0)
        * np.maximum(1.0, np.abs(x))
    )
    crosses = (x + h > upper) | (x + h < lower)
    return np.where(crosses, -h, h)


def refine_model(model: Model, *args: Any, **kwargs: Any):
    """model.refine_model(...), see Model.refine_model"""
    return model.refine_model(*args, **kwargs)


def _refine(
    model: ModelType,
    method: RefineMethod,
    plot: bool,
    plot_every: int,
    block: bool,
    step_time: float | None,
    max_nfev: int,
    maxiter: int | None,
    ftol: float,
    callback: Callable[[np.ndarray], None] | None,
    print_every: int,
    verbose: bool,
    weighted: bool,
    threads: int | None,
    kwargs: dict[str, Any],
) -> tuple[dict[str, float], ModelType, optimize.OptimizeResult]:
    """One refinement of every parameter set to refine (see Model.refine_model)"""
    # every parameter of the model in one table: a step is one numpy assignment
    table = bind_parameters(model)
    extracted = [
        leaf.storage.start + np.arange(leaf.storage.length)
        if isinstance(leaf, ParameterArray)
        else np.array([leaf.storage.start + leaf.offset])
        for leaf in model.extracted_parameters()
    ]
    n_extracted = sum(int(table.refine[rows].sum()) for rows in extracted if len(rows))
    if extracted:
        table.free = np.setdiff1d(table.free, np.concatenate(extracted))
    names = table.free_names
    n_parameters = len(names)

    if not n_parameters:
        if not n_extracted:
            raise ValueError("No refinable parameters found")
        # nothing for least squares: only extract
        model.after_iteration()
        model.calculate_profile()
        return {}, model, optimize.OptimizeResult(x=np.empty(0), success=True)

    x0 = table.free_values()
    lower, upper = table.free_bounds()
    model.after_iteration()
    y_obs = np.asarray(model.data.y, dtype=float)

    y_obs_error = getattr(model.data, "e", None)

    if weighted:
        sqrt_weights = np.sqrt(calculate_weights(y_obs, y_obs_error))
    else:
        sqrt_weights = np.ones_like(y_obs)

    plot_state = setup_plot(model) if plot else None
    step = 0

    # depends only on the data and the number of refined parameters
    rexp = calculate_expected_r_factor(
        y_obs=model.data.y,
        n_parameters=n_parameters,
        y_obs_error=model.data.e,
    )

    def _after_iteration(x: np.ndarray) -> None:
        """The solver's callback, at the values it accepted"""
        table.set_free(x)
        model.after_iteration()

    last: dict[str, np.ndarray] = {}

    def _evaluate(x: np.ndarray) -> np.ndarray:
        table.set_free(x)
        if step_time is not None and step_time > 0:
            time.sleep(step_time)

        if callback is not None:
            callback(x)

        nonlocal step
        step += 1
        if plot_state is not None and step % plot_every == 0:
            update_plot(model, plot_state)
        y_calc = model.calculate_profile()
        if print_every > 0 and step % print_every == 0:
            _print_step(y_calc, x)
        last["x"] = x.copy()
        last["residual"] = (y_obs - np.asarray(y_calc, dtype=float)) * sqrt_weights
        return last["residual"]

    # columns of the Jacobian known exactly (see Model.linear_derivatives), by
    # position in x; the rest by finite differences
    exact = _exact_columns(model, table, -sqrt_weights)
    numeric = np.setdiff1d(np.arange(n_parameters), list(exact))

    def _jacobian(x: np.ndarray) -> np.ndarray:
        """least_squares' 2-point finite differences, but for exact columns"""
        same = "x" in last and np.array_equal(last["x"], x)
        residual = last["residual"] if same else _evaluate(x)
        jacobian = np.empty((len(residual), n_parameters))
        for j, column in exact.items():
            jacobian[:, j] = column
        for j, h in zip(
            numeric, _steps(x[numeric], lower[numeric], upper[numeric]), strict=True
        ):
            shifted = x.copy()
            shifted[j] += h
            jacobian[:, j] = (_evaluate(shifted) - residual) / (shifted[j] - x[j])
        table.set_free(x)
        return jacobian

    def _print_step(y_calc: np.ndarray, x: np.ndarray) -> None:
        """The fit statistics, and with verbose the refined values"""
        reduced_chi_squared = calculate_reduced_chi_squared(
            y_calc=y_calc,
            y_obs=model.data.y,
            n_parameters=n_parameters,
            y_obs_error=model.data.e,
        )

        rwp = calculate_rwp(
            y_calc=y_calc,
            y_obs=model.data.y,
            y_obs_error=model.data.e,
        )
        rp = calculate_rp(y_calc=y_calc, y_obs=model.data.y)

        print(f"Reduced chi-squared: {reduced_chi_squared:.3f}")
        print(f"Rwp: {100 * rwp:.3f}%")
        print(f"Rp: {100 * rp:.3f}%")
        print(f"Rexp: {100 * rexp:.3f}%")
        print(f"GoF: {rwp / rexp:.3f}")

        if verbose:
            for path, value in zip(names, x.tolist(), strict=True):
                if abs(float(value)) >= 10000:
                    value_str = f"{value:12.3e}"
                else:
                    value_str = f"{value:12.3f}"

                print(f"{path:<40} : {value_str}")

            print()

    # the solver (and the model evaluations it makes) with a limited number
    # of linear algebra threads, see Model.threads
    threads = threads or auto_threads(n_parameters)
    print(f"Refining {n_parameters} parameters with {threads} thread(s)")

    with threadpool_limits(limits=threads, user_api="blas"):
        if method in {"least_squares", "trf", "dogbox", "lm"}:
            solver_kwargs: dict[str, Any] = {
                "x0": x0,
                "bounds": (lower, upper),
                "max_nfev": max_nfev,
                "ftol": ftol,
                # parameters span many orders of magnitude (eg. irf ~1e-3,
                # background ~1e3, peak amplitudes ~1e8), so scale each by its
                # sensitivity; with x_scale=1 trf takes poor steps
                "x_scale": "jac",
                "jac": _jacobian,
                **kwargs,
            }

            if method != "least_squares":
                solver_kwargs["method"] = method
            if method != "lm":  # which takes no callback
                solver_kwargs["callback"] = _after_iteration

            result = optimize.least_squares(_evaluate, **solver_kwargs)
        else:

            def _objective(x: np.ndarray) -> float:
                residual = _evaluate(x)
                return float(np.dot(residual, residual))

            minimize_bounds = list(zip(lower, upper, strict=True))
            minimize_options = kwargs.pop("options", {})
            if maxiter is not None:
                minimize_options["maxiter"] = maxiter

            result = optimize.minimize(
                _objective,
                x0,
                method=method,
                bounds=minimize_bounds,
                options=minimize_options,
                callback=_after_iteration,
                **kwargs,
            )

        x_final = np.asarray(result.x, dtype=float)
        table.set_free(x_final)
        # the model as refined: the solver's last evaluation may have been
        # at other values (eg. a step for the Jacobian)
        model.after_iteration()
        model.calculate_profile()

        covariance = _covariance(result, n_points=len(y_obs))
        if covariance is not None:
            table.set_esd(x_final, covariance)

    updated = dict(zip(names, x_final.tolist(), strict=True))

    if plot_state is not None:
        # the final (refined) profile, as Model.plot shows it
        update_plot(model, plot_state)
        _show_final_plot(model, plot_state, n_parameters, block)

    return updated, model, result
