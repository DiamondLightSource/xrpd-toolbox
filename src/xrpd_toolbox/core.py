from __future__ import annotations

import ast
import functools
import json
import math
import operator
import tomllib
from collections.abc import Callable, Collection, Iterator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from types import CodeType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    ClassVar,
    Generic,
    Literal,
    Self,
    TypeAlias,
    TypeVar,
    overload,
)

import matplotlib.pyplot as plt
import numpy as np
import toml
import yaml
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    PlainSerializer,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_core import core_schema

SUPPORTED_FILE_TYPES = [".json", ".toml", ".yaml"]

XUnit: TypeAlias = Literal["tth", "tof", "q", "d"]

DataType: TypeAlias = Literal[
    "xray",
    "lab-xray",
    "tof-neutron",
    "cw-neutron",
]


def to_ndarray(v):
    if isinstance(v, np.ndarray):
        return v
    if isinstance(v, list):
        return np.asarray(v)
    return v


SerialisableNDArray = Annotated[
    np.ndarray,
    BeforeValidator(to_ndarray),
    PlainSerializer(lambda x: x.tolist(), return_type=list),
]

SAFE_GLOBALS = {
    "__builtins__": {},
    "abs": abs,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "sqrt": math.sqrt,
    "log": math.log,
    "exp": math.exp,
}


def safe_pow(a, b):
    if abs(a) > 1e6 or abs(b) > 100:
        raise ValueError("too large")
    return a**b


def safe_exp(x):
    if x > 700:  # float overflow boundary
        raise ValueError("exp too large")
    return math.exp(x)


# replace the power to use safe_pow which should protect against CPU heavy operations
SAFE_GLOBALS["pow"] = safe_pow
SAFE_GLOBALS["exp"] = safe_exp


_ALLOWED_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Call,
    ast.operator,
    ast.unaryop,
)


class _PowToSafePow(ast.NodeTransformer):
    """a ** b -> pow(a, b), so the operator is protected by safe_pow too"""

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.copy_location(
                ast.Call(
                    func=ast.Name(id="pow", ctx=ast.Load()),
                    args=[node.left, node.right],
                    keywords=[],
                ),
                node,
            )
        return node


@functools.lru_cache(maxsize=4096)
def _compile_expression(expr: str) -> CodeType:
    """Validate and compile an expression once (constraints are evaluated
    after every update in a refinement, re-parsing each time is slow).

    Only arithmetic on numbers and names, and calls to the functions in
    SAFE_GLOBALS, are allowed - no attributes, subscripts, keywords etc."""

    # prevents stupidly long expression which might take forever to parse
    if len(expr) > 200:
        raise ValueError("Expression too long")

    # prevents access to dunder attributes/names
    if "__" in expr:
        raise ValueError("Disallowed expression")

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"Invalid expression: {expr!r}") from error

    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"Disallowed expression: {expr!r} ({type(node).__name__})")
        if isinstance(node, ast.Constant) and not isinstance(node.value, int | float):
            raise ValueError(f"Disallowed constant in expression: {expr!r}")
        if isinstance(node, ast.Call) and not (
            isinstance(node.func, ast.Name)
            and node.func.id in SAFE_GLOBALS
            and not node.keywords
        ):
            raise ValueError(f"Disallowed function call in expression: {expr!r}")

    tree = ast.fix_missing_locations(_PowToSafePow().visit(tree))
    return compile(tree, "<parameter expression>", "eval")


def evaluate_expression(expr: str, ctx: dict[str, float]) -> float:
    """I realise this uses eval() which is discouraged,
    but the other option is nasty, slower and adds bad complexity.
    The expression is checked (see _compile_expression) and only sees
    SAFE_GLOBALS (no __builtins__) and ctx - the risk is basically 0"""

    return float(eval(_compile_expression(expr), SAFE_GLOBALS, ctx))


def _as_float(other: Any) -> Any:
    # a number as a float; an array as it is, so Parameter * array is an array
    if isinstance(other, np.ndarray):
        return other
    return float(other)


# Linked expressions: arithmetic on Parameters (irf.w + irf.u * 3.14) gives an
# Expression - a float (its value now) that remembers how it was calculated.
# Assigning one to a Refinable field constrains that field to it (see
# Parameter.expr), so it follows the Parameters it uses during a refinement.

_BINARY: dict[str, Callable[[Any, Any], Any]] = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "//": operator.floordiv,
    "%": operator.mod,
    "**": operator.pow,
}
_UNARY: dict[str, Callable[[Any], Any]] = {
    "-": operator.neg,
    "+": operator.pos,
    "abs": abs,
}

# while a model is being saved: the path of each of its Parameters (by
# _row_key), so a linked expression can be saved as a constraint (see
# RefinementBaseModel)
LINK_PATHS: ContextVar[dict[tuple[int, int], str] | None] = ContextVar(
    "link_paths", default=None
)


def _numeric(operand: Any) -> Any:
    """the value of an operand: a Parameter's value, an Expression's float,
    an array as it is"""
    if isinstance(operand, Parameter):
        return operand.value
    if isinstance(operand, np.ndarray):
        return operand
    return float(operand)


def _combine(op: str, left: Any, right: Any) -> Any:
    """left op right, where one is a Parameter or Expression: an Expression.
    Anything else (eg. an array) is left to the other operand's operator"""
    for operand in (left, right):
        if not (isinstance(operand, Parameter) or is_number(operand)):
            return NotImplemented
    return Expression(op, left, right)


def _row_key(parameter: Parameter) -> tuple[int, int]:
    """identifies the stored value (the same for every handle onto it)"""
    return id(parameter.storage), parameter.offset


class _Arithmetic:
    """The arithmetic operators of Parameter and Expression: with numbers,
    Parameters and Expressions they give an Expression. With an array they
    defer to numpy (which takes the value, see Parameter.__array__), so the
    result is an array"""

    __slots__ = ()

    def __add__(self, other: float | Parameter) -> Expression:
        return _combine("+", self, other)

    def __radd__(self, other: float | Parameter) -> Expression:
        return _combine("+", other, self)

    def __sub__(self, other: float | Parameter) -> Expression:
        return _combine("-", self, other)

    def __rsub__(self, other: float | Parameter) -> Expression:
        return _combine("-", other, self)

    def __mul__(self, other: float | Parameter) -> Expression:
        return _combine("*", self, other)

    def __rmul__(self, other: float | Parameter) -> Expression:
        return _combine("*", other, self)

    def __truediv__(self, other: float | Parameter) -> Expression:
        return _combine("/", self, other)

    def __rtruediv__(self, other: float | Parameter) -> Expression:
        return _combine("/", other, self)

    def __floordiv__(self, other: float | Parameter) -> Expression:
        return _combine("//", self, other)

    def __rfloordiv__(self, other: float | Parameter) -> Expression:
        return _combine("//", other, self)

    def __mod__(self, other: float | Parameter) -> Expression:
        return _combine("%", self, other)

    def __rmod__(self, other: float | Parameter) -> Expression:
        return _combine("%", other, self)

    def __pow__(self, other: float | Parameter) -> Expression:
        return _combine("**", self, other)

    def __rpow__(self, other: float | Parameter) -> Expression:
        return _combine("**", other, self)

    def __neg__(self) -> Expression:
        return Expression("-", self)

    def __pos__(self) -> Expression:
        return Expression("+", self)

    def __abs__(self) -> Expression:
        return Expression("abs", self)


class Expression(_Arithmetic, float):  # type: ignore[misc]
    """The result of arithmetic on Parameters, eg. irf.w + irf.u * 3.14: a
    float (the value when it was calculated) that remembers how it was
    calculated. Assigned to a Refinable field it links the field to it:

        irf.y = irf.w + irf.u * 3.14  # irf.y follows irf.w and irf.u

    (irf.y.expr is the Expression, and irf.y is no longer refined itself; it
    is saved as the constraint "irf.w + (irf.u * 3.14)", by the paths of the
    Parameters in the model being saved). To set a value once instead,
    assign a number: irf.y = float(irf.w + irf.u * 3.14).

    Arithmetic with an array is a calculation, not a link: it gives an array."""

    __slots__ = ("op", "operands")

    op: str
    operands: tuple[Any, ...]  # Parameters, Expressions and floats

    def __new__(cls, op: str, *operands: Any) -> Expression:
        operands = tuple(
            o if isinstance(o, Parameter | Expression) else float(o) for o in operands
        )
        values = [_numeric(o) for o in operands]
        function = _BINARY[op] if len(operands) == 2 else _UNARY[op]
        expression = super().__new__(cls, function(*values))
        expression.op = op
        expression.operands = operands
        return expression

    def __reduce__(self) -> tuple[Any, ...]:
        # copies (and deep copies, with the Parameters they use) recalculate
        return (Expression, (self.op, *self.operands))

    def parameters(self) -> list[Parameter]:
        """The Parameters it uses, each once"""
        found: dict[tuple[int, int], Parameter] = {}

        def visit(operand: Any) -> None:
            if isinstance(operand, Parameter):
                found.setdefault(_row_key(operand), operand)
            elif isinstance(operand, Expression):
                for inner in operand.operands:
                    visit(inner)

        visit(self)
        return list(found.values())

    def render(self, name: Callable[[Parameter], str]) -> str:
        """As a constraint expression, naming each Parameter by name(parameter)"""

        def text(operand: Any) -> str:
            if isinstance(operand, Parameter):
                return name(operand)
            if isinstance(operand, Expression):
                inner = operand.render(name)
                return inner if operand.op == "abs" else f"({inner})"
            if not math.isfinite(operand):
                raise ValueError(f"Can't link to a non-finite number ({operand})")
            return repr(operand)

        if self.op == "abs":
            (operand,) = self.operands
            inner = operand.render(name) if isinstance(operand, Expression) else None
            return f"abs({inner or text(operand)})"
        if len(self.operands) == 1:
            return f"{self.op}{text(self.operands[0])}"
        left, right = self.operands
        return f"{text(left)} {self.op} {text(right)}"

    def to_constraint(self) -> str:
        """The constraint string it is saved as: the Parameters named by their
        paths in the model being saved"""
        paths = LINK_PATHS.get() or {}

        def name(parameter: Parameter) -> str:
            path = paths.get(_row_key(parameter))
            if path is None:
                raise ValueError(
                    f"Can't save the link {self!r}: it uses {parameter!r}, which "
                    "isn't in the model being saved"
                )
            return path

        return self.render(name)

    def __repr__(self) -> str:
        paths = LINK_PATHS.get() or {}

        def name(parameter: Parameter) -> str:
            path = paths.get(_row_key(parameter))
            return path or f"{type(parameter).__name__}({parameter.value:g})"

        return f"Expression({self.render(name)} = {float(self):g})"


def _saved_expr(expr: str | Expression | None) -> str | None:
    return expr.to_constraint() if isinstance(expr, Expression) else expr


def _bound(value: float | None, default: float) -> float:
    # saving to json turns infinite bounds into null
    return default if value is None else float(value)


class ParameterTable:
    """Where the values of Parameters are stored: one row per value, with a
    numpy column for each property (value, initial_value, refine, bounds, esd)
    and a list of the constraint expressions.

    Every Parameter and ParameterArray is a handle onto rows of a table. On its
    own a Parameter has a table of one row; when a model is refined all of its
    parameters are moved into one table (see bind_parameters), so the
    refinement reads and writes every refined value with one numpy operation:

        x = table.free_values()
        table.set_free(x)  # writes x, then evaluates the constraints

    free (the rows being refined), names and constraints are set by
    bind_parameters for the refinement; an unbound table has none."""

    __slots__ = (
        "value",
        "initial_value",
        "refine",
        "lower_bounds",
        "upper_bounds",
        "esd",
        "expr",
        "names",
        "free",
        "constraints",
    )

    def __init__(self, n: int):
        self.value = np.full(n, np.nan)
        self.initial_value = np.full(n, np.nan)  # nan: none (a constrained row)
        self.refine = np.ones(n, dtype=bool)
        self.lower_bounds = np.full(n, -np.inf)
        self.upper_bounds = np.full(n, np.inf)
        self.esd = np.full(n, np.nan)  # nan: no esd
        self.expr: list[str | Expression | None] = [None] * n
        self.names: list[str] = []
        self.free = np.empty(0, dtype=np.intp)
        self.constraints: list[Constraint] = []

    def __len__(self) -> int:
        return len(self.value)

    _COLUMNS = (
        "value",
        "initial_value",
        "refine",
        "lower_bounds",
        "upper_bounds",
        "esd",
    )

    def copy_rows(self, source: ParameterTable, start: int, n: int, to: int) -> None:
        """Copy rows start:start+n of source to rows to:to+n of this table"""
        for column in self._COLUMNS:
            getattr(self, column)[to : to + n] = getattr(source, column)[
                start : start + n
            ]
        self.expr[to : to + n] = source.expr[start : start + n]

    # the refinement (after bind_parameters)
    @property
    def free_names(self) -> list[str]:
        return [self.names[i] for i in self.free.tolist()]

    def free_values(self) -> np.ndarray:
        return self.value[self.free]

    def free_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.lower_bounds[self.free], self.upper_bounds[self.free]

    def set_free(self, x: np.ndarray) -> None:
        """Write the refined values, then update the constrained ones"""
        self.value[self.free] = x
        self.apply_constraints()

    def apply_constraints(self) -> None:
        for constraint in self.constraints:
            constraint.evaluate()

    def set_esd(self, x: np.ndarray, covariance: np.ndarray) -> None:
        """Store the esds of the refined values (sqrt of the diagonal of the
        covariance) and of the constrained ones (propagated through their
        expressions, to first order). Leaves the values at x."""
        self.esd[self.free] = np.sqrt(np.clip(np.diag(covariance), 0, None))

        if not self.constraints:
            return

        def constrained() -> np.ndarray:
            return np.array([float(c.target) for c in self.constraints])

        self.set_free(x)
        base = constrained()
        gradient = np.zeros((len(self.constraints), len(x)))
        for i in range(len(x)):
            step = 1e-6 * max(abs(x[i]), 1e-3)
            shifted = x.copy()
            shifted[i] += step
            self.set_free(shifted)
            gradient[:, i] = (constrained() - base) / step
        self.set_free(x)

        variance = np.einsum("ij,jk,ik->i", gradient, covariance, gradient)
        for constraint, value in zip(self.constraints, variance.tolist(), strict=True):
            constraint.target.esd = float(np.sqrt(max(value, 0.0)))


@dataclass(frozen=True, slots=True)
class Constraint:
    """target = expr, compiled once, evaluated with direct references to the
    Parameters it uses (or constants)"""

    path: str
    target: Parameter
    code: CodeType
    names: tuple[str, ...]
    sources: tuple[Parameter | float, ...]

    def evaluate(self) -> None:
        ctx = {
            name: float(source)
            for name, source in zip(self.names, self.sources, strict=True)
        }
        self.target.value = float(eval(self.code, SAFE_GLOBALS, ctx))


class Storage:
    """Rows start:start+length of a table: the storage of one Parameter or
    ParameterArray. Moving a parameter to another table repoints its storage, so
    every handle onto it (eg. array[i]) follows."""

    __slots__ = ("table", "start", "length")

    def __init__(self, table: ParameterTable, start: int, length: int):
        self.table = table
        self.start = start
        self.length = length


def _json_safe(value: Any) -> Any:
    """inf/nan -> None (null), as pydantic does for float fields in json mode"""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    return value


# model_dump(context=VALUES_ONLY) dumps every Parameter as its value alone
# (a ParameterArray as its values), eg. for results sent to other programs
VALUES_ONLY = {"parameter_values": True}


def _values_only(info: Any) -> bool:
    context = getattr(info, "context", None)
    return bool(context) and bool(context.get("parameter_values"))


def _dump_values(handle: Parameter | ParameterArray, json_mode: bool) -> Any:
    if isinstance(handle, Parameter):
        return _json_safe(handle.value) if json_mode else handle.value
    values = handle.value.copy()
    return _json_safe(values.tolist()) if json_mode else values


def _serialiser() -> core_schema.SerSchema:
    def serialise(handle: Parameter | ParameterArray, info: Any) -> Any:
        if _values_only(info):
            return _dump_values(handle, info.mode == "json")
        return handle.to_dict(mode=info.mode)

    return core_schema.plain_serializer_function_ser_schema(serialise, info_arg=True)


def _same(a: dict, b: dict) -> bool:
    """dicts equal, with nan equal to nan"""
    if a.keys() != b.keys():
        return False
    for key in a:
        x, y = a[key], b[key]
        if isinstance(x, list | float) or isinstance(y, list | float):
            try:
                if not np.array_equal(
                    np.asarray(x, dtype=float),
                    np.asarray(y, dtype=float),
                    equal_nan=True,
                ):
                    return False
            except (TypeError, ValueError):
                if x != y:
                    return False
        elif x != y:
            return False
    return True


class Parameter(_Arithmetic):
    """A single value that can be refined.

    value:         the current value; refinements start from (and update) this
    initial_value: the starting value, as given (or estimated) when the
                   Parameter was made - refinement never changes it,
                   see RefinementBaseModel.reset_parameters
    refine:        whether the refinement varies it
    bounds:        [lower, upper] limits on the value during a refinement
    expr:          a constraint, eg. "phases[0].structure.lattice.a * 2". If set,
                   the value is calculated from the other parameters (named by
                   their path from the model being refined) after every update,
                   and the Parameter is never refined itself. Or an Expression
                   (arithmetic on Parameters), which names the Parameters
                   themselves: irf.y = irf.w + irf.u * 3.14 sets it
    esd:           the estimated standard deviation from the last refinement
                   that refined it (None if it hasn't been refined)

    A Parameter is a handle onto a row of a ParameterTable (see there), so
    an element of a ParameterArray (array[i]) is a Parameter too.
    Arithmetic on a Parameter gives an Expression: a float that remembers the
    Parameters it was calculated from, so that assigning it links (see
    Expression). With an array it gives an array."""

    __slots__ = ("storage", "offset")

    # subclasses can change the bounds used when none are given
    default_bounds: ClassVar[tuple[float, float]] = (-np.inf, np.inf)

    def __init__(
        self,
        value: float | str | None = math.nan,
        initial_value: float | None = None,
        refine: bool = True,
        bounds: Collection[float | None] | None = None,
        expr: str | Expression | None = None,
        esd: float | None = None,
    ):
        if isinstance(value, str):  # older saved models: a constraint as the value
            expr, value = value, math.nan
        elif isinstance(value, Expression):  # Parameter(irf.w * 2): linked
            expr = value
        if isinstance(expr, Expression):
            value = float(expr)
        value = math.nan if value is None else float(value)
        if expr is None and math.isnan(value):
            raise ValueError("A Parameter needs a value (or an expr)")

        lower, upper = self.default_bounds if bounds is None else bounds

        self.storage = Storage(ParameterTable(1), 0, 1)
        self.offset = 0
        table = self.storage.table
        table.value[0] = value
        if initial_value is not None:
            table.initial_value[0] = initial_value
        elif expr is None:
            table.initial_value[0] = value
        table.refine[0] = refine
        table.lower_bounds[0] = _bound(lower, -np.inf)
        table.upper_bounds[0] = _bound(upper, np.inf)
        table.esd[0] = np.nan if esd is None else esd
        table.expr[0] = expr

    @classmethod
    def at(cls, storage: Storage, offset: int) -> Parameter:
        """A Parameter for row offset of storage (eg. an element of an array)"""
        parameter = cls.__new__(cls)
        parameter.storage = storage
        parameter.offset = offset
        return parameter

    @property
    def row(self) -> int:
        return self.storage.start + self.offset

    # properties, stored in the table
    @property
    def value(self) -> float:
        return float(self.storage.table.value[self.storage.start + self.offset])

    @value.setter
    def value(self, value: float) -> None:
        self.storage.table.value[self.storage.start + self.offset] = value

    @property
    def initial_value(self) -> float | None:
        initial = self.storage.table.initial_value[self.row]
        return None if np.isnan(initial) else float(initial)

    @initial_value.setter
    def initial_value(self, value: float | None) -> None:
        self.storage.table.initial_value[self.row] = np.nan if value is None else value

    @property
    def refine(self) -> bool:
        return bool(self.storage.table.refine[self.row])

    @refine.setter
    def refine(self, refine: bool) -> None:
        self.storage.table.refine[self.row] = refine

    @property
    def bounds(self) -> list[float]:
        row = self.row
        table = self.storage.table
        return [float(table.lower_bounds[row]), float(table.upper_bounds[row])]

    @bounds.setter
    def bounds(self, bounds: Collection[float]) -> None:
        lower, upper = bounds
        row = self.row
        self.storage.table.lower_bounds[row] = _bound(lower, -np.inf)
        self.storage.table.upper_bounds[row] = _bound(upper, np.inf)

    @property
    def expr(self) -> str | Expression | None:
        return self.storage.table.expr[self.row]

    @expr.setter
    def expr(self, expr: str | Expression | None) -> None:
        if isinstance(expr, Expression):
            key = _row_key(self)
            if any(_row_key(p) == key for p in expr.parameters()):
                raise ValueError(
                    f"A Parameter can't be linked to itself: {expr!r}. "
                    "To change its value once, assign a number (or set .value)"
                )
            self.value = float(expr)
        self.storage.table.expr[self.row] = expr

    def link(self, expression: Expression) -> None:
        """Constrain to the expression (see Expression)"""
        self.expr = expression

    @property
    def esd(self) -> float | None:
        esd = self.storage.table.esd[self.row]
        return None if np.isnan(esd) else float(esd)

    @esd.setter
    def esd(self, esd: float | None) -> None:
        self.storage.table.esd[self.row] = np.nan if esd is None else esd

    @property
    def is_constrained(self) -> bool:
        return self.expr is not None

    def reset(self) -> None:
        """Set the value back to the initial value"""
        if self.initial_value is not None:
            self.value = self.initial_value
        self.esd = None

    def _fields(self) -> dict[str, Any]:
        """the constructor arguments, a linked expression as itself"""
        return {
            "value": self.value,
            "initial_value": self.initial_value,
            "refine": self.refine,
            "bounds": self.bounds,
            "expr": self.expr,
            "esd": self.esd,
        }

    # saving/loading: a dict of the constructor arguments (pydantic reaches
    # them through __get_pydantic_core_schema__)
    def to_dict(self, mode: str = "python") -> dict[str, Any]:
        dump = self._fields()
        dump["expr"] = _saved_expr(dump["expr"])
        return _json_safe(dump) if mode == "json" else dump

    @classmethod
    def from_dict(cls, data: Any) -> Self:
        if isinstance(data, cls):
            return data
        if isinstance(data, Parameter):  # eg. Parameter -> LatticeParameter
            return cls(**data._fields())
        if isinstance(data, dict):
            try:
                return cls(**data)
            except TypeError as error:
                raise ValueError(f"Not a {cls.__name__}: {error}") from error
        raise ValueError(f"Expected a {cls.__name__}, got {type(data).__name__}")

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return core_schema.no_info_plain_validator_function(
            cls._validate_strict, serialization=_serialiser()
        )

    @classmethod
    def _validate_strict(cls, data: Any) -> Self:
        # a Parameter (converted to this class if need be) or a saved one
        # (dict), or an Expression. Not a number: a Refinable field converts
        # numbers first
        if isinstance(data, Parameter) or isinstance(data, dict):
            return cls.from_dict(data)
        if isinstance(data, Expression):  # linked (see Expression)
            return cls(data)
        raise ValueError(f"Expected a {cls.__name__}, got {type(data).__name__}")

    def __copy__(self) -> Self:
        # an independent Parameter, not another handle onto the same row
        return type(self)(**self._fields())

    def __repr__(self) -> str:
        extra = ""
        if self.expr is not None:
            extra += f", expr={self.expr!r}"
        if self.esd is not None:
            extra += f", esd={self.esd:.3g}"
        return (
            f"{type(self).__name__}(value={self.value}, refine={self.refine}, "
            f"bounds={self.bounds}{extra})"
        )

    # conversions
    def __float__(self) -> float:
        return self.value

    def __int__(self) -> int:
        return int(self.value)

    def __array__(self, dtype=None, copy=None):
        return np.array(self.value, dtype=dtype or float)

    def __format__(self, format_spec: str) -> str:
        return format(self.value, format_spec)

    def __round__(self, ndigits: int | None = None):
        return round(self.value, ndigits)

    def __trunc__(self) -> int:
        return math.trunc(self.value)

    def __floor__(self) -> int:
        return math.floor(self.value)

    def __ceil__(self) -> int:
        return math.ceil(self.value)

    # comparisons: with a number compare the value;
    # with another Parameter compare everything (value, refine, bounds...)
    def __eq__(self, other: object) -> bool:
        if isinstance(other, Parameter):
            mine, theirs = self._fields(), other._fields()
            a, b = mine.pop("expr"), theirs.pop("expr")
            if isinstance(a, Expression) or isinstance(b, Expression):
                same_expr = a is b
            else:
                same_expr = a == b
            return same_expr and _same(mine, theirs)
        try:
            return self.value == float(other)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return NotImplemented

    __hash__ = None  # type: ignore[assignment] # mutable, so not hashable

    def __lt__(self, other: float | Parameter) -> bool:
        return self.value < _as_float(other)

    def __le__(self, other: float | Parameter) -> bool:
        return self.value <= _as_float(other)

    def __gt__(self, other: float | Parameter) -> bool:
        return self.value > _as_float(other)

    def __ge__(self, other: float | Parameter) -> bool:
        return self.value >= _as_float(other)


def _column(values: Any, n: int, fill: float) -> np.ndarray:
    """A float array of length n; None (or missing) entries become fill"""
    if values is None:
        return np.full(n, fill, dtype=float)
    if np.isscalar(values):
        return np.full(n, float(values), dtype=float)  # type: ignore[arg-type]
    column = np.array([fill if v is None else v for v in values], dtype=float)
    column = column.reshape(-1)
    if len(column) != n:
        raise ValueError(f"Expected {n} values, got {len(column)}")
    return column


class ParameterArray:
    """An array of refinable values, eg. the coefficients of a Chebyshev
    background or the B_iso of each atom: a handle onto a block of rows of a
    ParameterTable.

    value, initial_value, refine, lower_bounds, upper_bounds and esd are numpy
    views of the table, so eg. array.refine[2] = False or array.value[:] = 0
    change the parameters, and np.asarray(array) is free.
    (Keep the ParameterArray rather than a view: a refinement moves the
    parameters to the model's table.)

    array[i] is the Parameter for element i."""

    __slots__ = ("storage",)

    def __init__(
        self,
        value: Collection[float] | np.ndarray | None = None,
        initial_value: Collection[float | None] | np.ndarray | None = None,
        refine: bool | Collection[bool] | np.ndarray = True,
        lower_bounds: float | Collection[float | None] | np.ndarray | None = None,
        upper_bounds: float | Collection[float | None] | np.ndarray | None = None,
        esd: Collection[float | None] | np.ndarray | None = None,
        expr: Collection[str | Expression | None] | None = None,
        parameter_array: Collection[Parameter | dict] | None = None,
    ):
        if parameter_array is not None:  # older format: a list of Parameters
            params = [Parameter.from_dict(p) for p in parameter_array]
            value = [p.value for p in params]
            initial_value = [p.initial_value for p in params]
            refine = [p.refine for p in params]
            lower_bounds = [p.bounds[0] for p in params]
            upper_bounds = [p.bounds[1] for p in params]
            esd = [p.esd for p in params]
            expr = [p.expr for p in params]
        if value is None:
            raise ValueError("A ParameterArray needs values")

        values = np.array(value, dtype=float).reshape(-1)
        n = len(values)
        table = ParameterTable(n)
        self.storage = Storage(table, 0, n)

        table.value[:] = values
        initial = _column(initial_value, n, np.nan)
        # anything without an initial value starts from where it is now
        table.initial_value[:] = np.where(np.isnan(initial), values, initial)
        flags = np.array(refine, dtype=bool).reshape(-1)
        if flags.size not in (1, n):
            raise ValueError(f"Expected {n} refine flags, got {flags.size}")
        table.refine[:] = flags
        table.lower_bounds[:] = _column(lower_bounds, n, -np.inf)
        table.upper_bounds[:] = _column(upper_bounds, n, np.inf)
        table.esd[:] = _column(esd, n, np.nan)
        if expr is not None:
            # "" is no constraint, as saved (see to_dict)
            table.expr[:] = [e or None for e in expr]

    @classmethod
    def from_array(
        cls,
        array: np.ndarray | Collection[float],
        refine: bool = True,
        bounds: Collection[float] = (-np.inf, np.inf),
    ) -> ParameterArray:
        lower, upper = bounds
        return cls(
            value=np.asarray(array, dtype=float),
            refine=refine,
            lower_bounds=lower,
            upper_bounds=upper,
        )

    def _column(self, name: str) -> np.ndarray:
        block = self.storage
        return getattr(block.table, name)[block.start : block.start + block.length]

    @property
    def value(self) -> np.ndarray:
        return self._column("value")

    @value.setter
    def value(self, value: Any) -> None:
        self._column("value")[:] = value

    @property
    def initial_value(self) -> np.ndarray:
        return self._column("initial_value")

    @initial_value.setter
    def initial_value(self, value: Any) -> None:
        self._column("initial_value")[:] = value

    @property
    def refine(self) -> np.ndarray:
        return self._column("refine")

    @refine.setter
    def refine(self, refine: Any) -> None:
        self._column("refine")[:] = refine

    @property
    def lower_bounds(self) -> np.ndarray:
        return self._column("lower_bounds")

    @lower_bounds.setter
    def lower_bounds(self, value: Any) -> None:
        self._column("lower_bounds")[:] = value

    @property
    def upper_bounds(self) -> np.ndarray:
        return self._column("upper_bounds")

    @upper_bounds.setter
    def upper_bounds(self, value: Any) -> None:
        self._column("upper_bounds")[:] = value

    @property
    def esd(self) -> np.ndarray:
        return self._column("esd")

    @esd.setter
    def esd(self, value: Any) -> None:
        self._column("esd")[:] = value

    @property
    def expr(self) -> list[str | Expression | None]:
        block = self.storage
        return block.table.expr[block.start : block.start + block.length]

    # saving/loading: a dict of the constructor arguments (pydantic reaches
    # them through __get_pydantic_core_schema__)
    def to_dict(self, mode: str = "python") -> dict[str, list]:
        dump = self._fields()
        if "expr" in dump:
            # "" (not None, which toml can't hold in a list) where unconstrained
            dump["expr"] = [_saved_expr(e) or "" for e in dump["expr"]]
        return _json_safe(dump) if mode == "json" else dump

    def _fields(self) -> dict[str, list]:
        """the constructor arguments, linked expressions as themselves"""
        dump: dict[str, list] = {
            "value": self.value.tolist(),
            "initial_value": self.initial_value.tolist(),
            "refine": self.refine.tolist(),
            "lower_bounds": self.lower_bounds.tolist(),
            "upper_bounds": self.upper_bounds.tolist(),
            # nan (not None, which toml can't hold in a list) where there is no esd
            "esd": self.esd.tolist(),
        }
        if any(e is not None for e in self.expr):
            dump["expr"] = self.expr
        return dump

    @classmethod
    def from_dict(cls, data: Any) -> ParameterArray:
        if isinstance(data, ParameterArray):
            return data
        if isinstance(data, dict):
            try:
                return cls(**data)
            except TypeError as error:
                raise ValueError(f"Not a ParameterArray: {error}") from error
        raise ValueError(f"Expected a ParameterArray, got {type(data).__name__}")

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return core_schema.no_info_plain_validator_function(
            cls.from_dict, serialization=_serialiser()
        )

    def __copy__(self) -> ParameterArray:
        return ParameterArray(**self._fields())

    def __repr__(self) -> str:
        return f"ParameterArray(value={self.value}, refine={self.refine})"

    @overload
    def __getitem__(self, key: int) -> Parameter: ...

    @overload
    def __getitem__(self, key: slice) -> ParameterArray: ...

    def __getitem__(self, key: int | slice) -> Parameter | ParameterArray:
        if isinstance(key, slice):
            # a copy (like slicing a list, not a numpy view)
            return ParameterArray(
                **{name: values[key] for name, values in self._fields().items()}
            )
        index = int(key)
        if not -len(self) <= index < len(self):
            raise IndexError(f"index {key} out of range for length {len(self)}")
        return Parameter.at(self.storage, index % len(self))

    def __array__(self, dtype=None, copy=None):
        value = self.value
        if dtype is None or np.dtype(dtype) == value.dtype:
            return value.copy() if copy else value
        return value.astype(dtype)

    def __len__(self) -> int:
        return self.storage.length

    def __iter__(self) -> Iterator[Parameter]:
        for index in range(len(self)):
            yield Parameter.at(self.storage, index)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ParameterArray):
            return NotImplemented
        return _same(self._fields(), other._fields())

    __hash__ = None  # type: ignore[assignment]

    def append(
        self,
        value: float,
        refine: bool = True,
        bounds: Collection[float] = (-np.inf, np.inf),
    ) -> None:
        """Add an element (it gets a table of its own until the next refinement
        gathers the model's parameters)"""
        block = self.storage
        table = ParameterTable(block.length + 1)
        table.copy_rows(block.table, block.start, block.length, 0)
        lower, upper = bounds
        row = block.length
        table.value[row] = table.initial_value[row] = value
        table.refine[row] = refine
        table.lower_bounds[row] = lower
        table.upper_bounds[row] = upper
        block.table, block.start, block.length = table, 0, block.length + 1

    def reset(self) -> None:
        """Set every value back to its initial value"""
        initial = self.initial_value
        self.value[:] = np.where(np.isnan(initial), self.value, initial)
        self.esd[:] = np.nan


def is_number(value: Any) -> bool:
    return isinstance(value, int | float | np.integer | np.floating) and not (
        isinstance(value, bool | np.bool_)
    )


@dataclass(frozen=True)
class RefinableField:
    """Marks a field that always holds a Parameter (see Refinable).

    A number given for the field (in the constructor, or by assignment)
    becomes a new Parameter of parameter_class, fixed unless refine, with
    bounds (else parameter_class's default bounds). To keep the Parameter,
    set its value instead: irf.u.value = 0.5

    A field whose default is refinable(...) has its own RefinableField, with
    the default's bounds and class, which takes precedence over the type's"""

    parameter_class: type[Parameter] = Parameter
    refine: bool = False
    bounds: tuple[float, float] | None = None

    def to_parameter(self, value: Any) -> Any:
        if not is_number(value):
            return value
        return self.parameter_class(value=value, refine=self.refine, bounds=self.bounds)

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        schema = handler(source)
        # the field's default already gave it a RefinableField (see refinable)
        function = schema.get("function")
        if isinstance(function, dict) and isinstance(
            getattr(function.get("function"), "__self__", None), RefinableField
        ):
            return schema
        return core_schema.no_info_before_validator_function(self.to_parameter, schema)


@dataclass(frozen=True)
class RefinableArrayField:
    """Marks a field that always holds a ParameterArray (see RefinableArray):
    an array (or list) of numbers given for it becomes a ParameterArray, fixed
    unless refine"""

    refine: bool = False

    def to_parameter_array(self, value: Any) -> Any:
        if isinstance(value, np.ndarray) or (
            isinstance(value, list | tuple) and all(is_number(v) for v in value)
        ):
            return ParameterArray.from_array(
                np.asarray(value, dtype=float), refine=self.refine
            )
        return value

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        return core_schema.no_info_before_validator_function(
            self.to_parameter_array, handler(source)
        )


ParameterT = TypeVar("ParameterT", bound=Parameter)
Read = TypeVar("Read")
Assigned = TypeVar("Assigned")
# what a Refinable field is given: a number or a Parameter
ParameterOrNumber: TypeAlias = "float | Parameter"


class RefinableAttribute(Generic[Read, Assigned]):
    """How type checkers see a Refinable (or RefinableArray) field: given as
    an Assigned (in the constructor, or by assignment), always read as a
    Read. Not used at run time, where the field is an Annotated Parameter
    (see Refinable); its default is given with refinable(...)."""

    @overload
    def __get__(self, obj: None, owner: Any) -> Self: ...
    @overload
    def __get__(self, obj: object, owner: Any) -> Read: ...
    def __get__(self, obj: Any, owner: Any) -> Any:
        raise NotImplementedError  # pragma: no cover - for type checkers only

    def __set__(self, obj: Any, value: Assigned) -> None:
        raise NotImplementedError  # pragma: no cover - for type checkers only


def refinable(
    value: float = np.nan,
    initial_value: float | None = None,
    refine: bool = True,
    bounds: Collection[float] | None = None,
    expr: str | None = None,
    esd: float | None = None,
    parameter_class: type[ParameterT] = Parameter,
) -> RefinableAttribute[ParameterT, ParameterOrNumber]:
    """The default of a Refinable field, eg.

        u: Refinable = refinable(0.002, bounds=[0, np.inf])

    a Parameter (of parameter_class), typed so that type checkers accept it
    as the field's default (see RefinableAttribute). A number given for the
    field becomes a fixed Parameter of the same class and bounds."""
    parameter = parameter_class(
        value=value,
        initial_value=initial_value,
        refine=refine,
        bounds=bounds,
        expr=expr,
        esd=esd,
    )
    field = FieldInfo(default=parameter)
    lower, upper = parameter.bounds
    field.metadata.append(RefinableField(parameter_class, bounds=(lower, upper)))
    return field  # type: ignore[return-value]  # a FieldInfo at run time


if TYPE_CHECKING:
    Refinable = RefinableAttribute[Parameter, ParameterOrNumber]
    RefinableArray = RefinableAttribute[
        ParameterArray, ParameterArray | np.ndarray | Sequence[float]
    ]
else:
    # A refinable value: always a Parameter (so model.irf.u.refine = False
    # can't fail), given as a Parameter or a number (which becomes a fixed
    # Parameter, see RefinableField)
    Refinable = Annotated[Parameter, RefinableField()]
    # Refinable values: always a ParameterArray, given as one or as numbers
    RefinableArray = Annotated[ParameterArray, RefinableArrayField()]


class XRPDBaseModel(BaseModel):
    """The XRPDBaseModel should be used for anything that you want to be able to easily
    serialised/deserialise from file but wont be used for a refinement."""

    model_config = ConfigDict(
        from_attributes=True,
        arbitrary_types_allowed=True,
        validate_assignment=True,
        validate_default=True,
    )

    @classmethod
    def load_from_toml(cls, filepath: str | Path):
        with open(str(filepath), "rb") as file:
            settings_dict = tomllib.load(file)

        return cls.model_validate(settings_dict)

    @classmethod
    def load_from_yaml(cls, filepath: str | Path):
        with open(str(filepath), "rb") as file:
            settings_dict = yaml.safe_load(file)
        return cls.model_validate(settings_dict)

    @classmethod
    def load_from_json(cls, filepath: str | Path):
        with open(str(filepath), "rb") as file:
            settings_dict = json.load(file)
        return cls.model_validate(settings_dict)

    @classmethod
    def load(cls, filepath: str | Path):
        file_extension = Path(filepath).suffix

        if file_extension == ".json":
            return cls.load_from_json(filepath)
        elif file_extension == ".yaml":
            return cls.load_from_yaml(filepath)
        elif file_extension == ".toml":
            return cls.load_from_toml(filepath)
        else:
            raise ValueError(
                f"{cls.__name__} {filepath} filetype must be: {SUPPORTED_FILE_TYPES}"
            )

    def save_to_toml(self, filepath: str | Path) -> None:
        if not str(filepath).endswith(".toml"):
            raise ValueError("file_path name must end with .toml")

        print("Saving configuration to:", filepath)

        config_dict = self.model_dump()

        with open(str(filepath), "w") as outfile:
            toml.dump(config_dict, outfile)

    def save_to_json(self, filepath: str | Path) -> None:
        if not str(filepath).endswith(".json"):
            raise ValueError("file_path name must end with .json")

        print("Saving configuration to:", filepath)

        config_dict = self.model_dump()

        with open(str(filepath), "w") as outfile:
            json.dump(config_dict, outfile, indent=2, sort_keys=False)

    def save_to_yaml(self, filepath: str | Path) -> None:
        if not str(filepath).endswith(".yaml"):
            raise ValueError("file_path name must end with .yaml")

        print("Saving configuration to:", filepath)

        config_dict = self.model_dump(mode="json")

        with open(str(filepath), "w") as outfile:
            yaml.dump(
                config_dict,
                outfile,
                default_flow_style=None,
                sort_keys=False,
                indent=2,
                explicit_start=True,
            )

    def save(self, filepath: str | Path):
        file_extension = Path(filepath).suffix

        if file_extension == ".json":
            return self.save_to_json(filepath)
        elif file_extension == ".yaml":
            return self.save_to_yaml(filepath)
        elif file_extension == ".toml":
            return self.save_to_toml(filepath)
        else:
            raise ValueError(f"Filetype must be: {SUPPORTED_FILE_TYPES}")

    def __getitem__(self, name):
        if name in type(self).model_fields:
            value = getattr(self, name)
            return value
        else:
            raise ValueError(f"{name} not in {self}")

    def __setitem__(self, name, value):
        setattr(self, name, value)


class XYEData(XRPDBaseModel):
    title: str
    x: SerialisableNDArray = Field(repr=False)
    y: SerialisableNDArray = Field(repr=False)
    e: SerialisableNDArray | None = Field(default=None, repr=False)
    filepath: str | None = None  # for tracking where the data came from

    @model_validator(mode="after")
    def validate_data(self):
        assert len(self.x) == len(self.y)
        if self.e is not None:
            assert len(self.x) == len(self.e)

        return self

    @classmethod
    def from_csv(cls, filepath: str | Path, skip_header: int = 0):
        try:
            x, y, e = np.genfromtxt(
                str(filepath), skip_header=skip_header, unpack=True, dtype=float
            )
        except ValueError:
            x, y = np.genfromtxt(
                str(filepath), skip_header=skip_header, unpack=True, dtype=float
            )
            e = None

        return cls(title=Path(filepath).stem, x=x, y=y, e=e, filepath=str(filepath))

    def trim_data(self, x_min: float | None = None, x_max: float | None = None) -> Self:
        """Return a copy containing only the points with x_min <= x <= x_max.

        Either limit can be None to leave that end untrimmed. All other fields
        (eg. wavelength, x_unit) are deep copied, so the trimmed data does not
        share Parameters with the original.

        eg. data = ScatteringData.from_xye(...).trim_data(x_min=5)
        """
        if x_min is not None and x_max is not None and x_min > x_max:
            raise ValueError(f"x_min ({x_min}) must be <= x_max ({x_max})")

        mask = np.ones(len(self.x), dtype=bool)
        if x_min is not None:
            mask &= self.x >= x_min
        if x_max is not None:
            mask &= self.x <= x_max

        if not np.any(mask):
            raise ValueError(
                f"No data in range [{x_min}, {x_max}] "
                f"(data spans {np.min(self.x)} to {np.max(self.x)})"
            )

        return self.model_copy(
            update={
                "x": self.x[mask],
                "y": self.y[mask],
                "e": None if self.e is None else self.e[mask],
            },
            deep=True,
        )

    def save_to_xye(self, filepath):
        if self.e is None:
            error = np.sqrt(self.y)
        else:
            error = self.e

        xye_out_data = np.stack((self.x, self.y, error), axis=-1)

        np.savetxt(filepath, xye_out_data, fmt="%.6f", delimiter=" ", newline="\n")


# TODO: Decide whether better to put x_unit into XYEData, remove generic ModelDataVar
# and then get data type from Radiation class -
# but the type of radiation is inherently linked to data... so multi phase/radia stuff
class ScatteringData(XYEData):
    x_unit: XUnit = "tth"  # type: ignore[override]
    data_type: DataType = "xray"
    wavelength: Refinable  # for x-ray or CW neutron data

    @model_validator(mode="after")
    def validate_data_units(self):
        if self.data_type == "xray":
            assert self.x_unit != "tof", "x_unit cannot be 'tof' for xray data"

        return self

    def plot(self, show: bool = True):
        plt.figure(figsize=(16, 10))
        plt.errorbar(self.x, self.y, yerr=self.e, fmt="o", label="Data")
        plt.xlabel(f"{self.x_unit}")
        plt.ylabel("Intensity (a.u.)")
        plt.title(f"Scattering Data ({self.data_type})")

        if show:
            plt.legend()
            plt.show()

    # If this doesn't accept the data format:
    # I recommend using POWDLL to convert data to TOPAS style .xye format
    @classmethod
    def from_xye(
        cls,
        filepath: str | Path,
        x_unit: XUnit,
        data_type: DataType,
        wavelength: float | Parameter,
    ) -> ScatteringData:
        """Loads scattering data from a CSV file. The file should have 3 (or 2) columns:
        x, y and optionally e (error)
        Equivalent the TOPAS xye format
        """

        if isinstance(wavelength, Parameter):
            wavelength = wavelength
        else:
            wavelength = Parameter(value=wavelength, refine=False)

        try:
            x, y, e = np.genfromtxt(str(filepath), unpack=True, dtype=float)
        except ValueError:
            x, y = np.genfromtxt(str(filepath), unpack=True, dtype=float)
            e = None

        return cls(
            title=Path(filepath).stem,
            x=x,
            y=y,
            e=e,
            x_unit=x_unit,
            data_type=data_type,
            wavelength=wavelength,
            filepath=str(filepath),
        )

    @classmethod
    def from_fullprof(
        cls,
        filepath: str | Path,
        x_unit: XUnit,
        data_type: DataType,
        wavelength: float | Parameter,
    ) -> ScatteringData:
        """Loads scattering data from a .xy or .dat file.
        The file should have 3 columns x, y and error
        Equivalent the fullprof INSTRM=10 format
        """

        if isinstance(wavelength, Parameter):
            wavelength = wavelength
        else:
            wavelength = Parameter(value=wavelength, refine=False)
        x, y, e = np.genfromtxt(
            str(filepath),
            skip_header=1,
            comments="!",
            unpack=True,
            dtype=float,
        )

        return cls(
            title=Path(filepath).stem,
            x=x,
            y=y,
            e=e,
            x_unit=x_unit,
            data_type=data_type,
            wavelength=wavelength,
            filepath=str(filepath),
        )


def check_parameters(maybe_parameters: Collection[Any]):
    for maybe_parameter in maybe_parameters:
        if not isinstance(maybe_parameter, Parameter):
            raise ValueError(f"{maybe_parameter} is not a Parameter")


if __name__ == "__main__":
    import numpy as np

    a = Parameter(value=3, refine=True)

    print(a)

    x = 1.0 + Parameter(value=3)

    print(x)
