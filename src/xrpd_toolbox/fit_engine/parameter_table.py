"""Gathering a model's parameters into one ParameterTable for a refinement.

Every Parameter and ParameterArray stores its values in a ParameterTable
(see xrpd_toolbox.core). bind_parameters moves all of a model's parameters into
one new table, so a refinement step is one numpy assignment of the refined
values, then the constraints:

    table = bind_parameters(model)
    x0 = table.free_values()
    lower, upper = table.free_bounds()
    table.set_free(x)

The handles (the Parameters and ParameterArrays in the model) are repointed to
the new table, so they read and write it from then on. Only a refinement
binds: everything else (reading values, setting refine flags, constraints,
reset) works through the handles, wherever their values are stored.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Protocol

import numpy as np

from xrpd_toolbox.core import (
    SAFE_GLOBALS,
    Constraint,
    Expression,
    Parameter,
    ParameterArray,
    ParameterTable,
    _compile_expression,
)

Path = tuple[str | int, ...]
Leaf = Parameter | ParameterArray

# a parameter path in an expression, eg. phases[0].structure.lattice.a
# (not part of a longer name, a number such as 1e-3, or a function call)
_PATH_PATTERN = re.compile(
    r"(?<![\w.\]])"
    r"[A-Za-z_]\w*(?:\[\d+\])*(?:\.[A-Za-z_]\w*(?:\[\d+\])*)*"
    r"(?![\w.\[])(?!\s*\()"
)


class ParameterModel(Protocol):
    """What binding needs from a model (see RefinementBaseModel)"""

    def iter_leaves(self, prefix: Path = ()) -> Iterator[tuple[Path, Leaf]]: ...

    def resolve_path(self, path: str) -> object: ...


def path_to_string(path: Path) -> str:
    out: list[str] = []
    for token in path:
        if isinstance(token, int):
            out[-1] = f"{out[-1]}[{token}]"
        else:
            out.append(token)
    return ".".join(out)


def unique_leaves(model: ParameterModel) -> Iterator[tuple[str, Leaf]]:
    """Every Parameter/ParameterArray in the model with its path, once per
    storage (the same Parameter can be in a model more than once - that is how
    parameters are shared - and array[i] shares its array's storage).

    Scalars come first, then arrays (the order of the refined values)."""
    leaves = [(path_to_string(path), leaf) for path, leaf in model.iter_leaves()]
    # an array claims its storage, even if one of its elements is also a field
    in_arrays = {
        id(leaf.storage) for _, leaf in leaves if isinstance(leaf, ParameterArray)
    }
    seen: set[int] = set()
    for wanted in (Parameter, ParameterArray):
        for path, leaf in leaves:
            key = id(leaf.storage)
            if not isinstance(leaf, wanted) or key in seen:
                continue
            if isinstance(leaf, Parameter) and key in in_arrays:
                continue  # an element of an array in the model
            seen.add(key)
            yield path, leaf


def _row_names(path: str, leaf: Leaf) -> list[str]:
    block = leaf.storage
    if isinstance(leaf, ParameterArray):
        return [f"{path}[{i}]" for i in range(block.length)]
    if block.length == 1:
        return [path]
    # an element of an array that is not itself in the model
    return [path if i == leaf.offset else f"{path}<{i}>" for i in range(block.length)]


def bind_parameters(model: ParameterModel) -> ParameterTable:
    """Move every parameter of the model into one new ParameterTable, ready for
    a refinement: free (the refined, unconstrained rows), names and the
    compiled constraints are set."""
    leaves = list(unique_leaves(model))
    table = ParameterTable(sum(leaf.storage.length for _, leaf in leaves))

    start = 0
    names: list[str] = []
    for path, leaf in leaves:
        block = leaf.storage
        table.copy_rows(block.table, block.start, block.length, start)
        names.extend(_row_names(path, leaf))
        block.table, block.start = table, start
        start += block.length

    table.names = names
    unconstrained = np.array([e is None for e in table.expr], dtype=bool)
    table.free = np.flatnonzero(table.refine & unconstrained)
    table.constraints = build_constraints(model)
    return table


def compile_constraint(model: ParameterModel, path: str, target: Parameter):
    """Replace each parameter path in target.expr by a local name, compile it
    and resolve the paths (relative to model) to the objects they name"""
    expr = target.expr
    assert expr is not None
    if isinstance(expr, Expression):
        return _compile_link(path, target, expr)

    names: list[str] = []
    sources: list[Parameter | float] = []
    lookup: dict[str, str] = {}

    def substitute(match: re.Match[str]) -> str:
        token = match.group(0)
        if token in SAFE_GLOBALS:
            return token
        if token not in lookup:
            try:
                source = model.resolve_path(token)
            except (AttributeError, IndexError, KeyError, TypeError) as error:
                raise ValueError(
                    f"Constraint {path} = {expr!r}: {token!r} is not in the model"
                ) from error
            if isinstance(source, Parameter):
                if (source.storage, source.row) == (target.storage, target.row):
                    raise ValueError(f"Constraint {path} = {expr!r} uses itself")
            elif isinstance(source, int | float):
                source = float(source)
            else:
                raise ValueError(
                    f"Constraint {path} = {expr!r}: "
                    f"{token!r} is a {type(source).__name__}, not a number"
                )
            lookup[token] = f"p{len(names)}"
            names.append(lookup[token])
            sources.append(source)
        return lookup[token]

    code = _compile_expression(_PATH_PATTERN.sub(substitute, expr))
    return Constraint(path, target, code, tuple(names), tuple(sources))


def _compile_link(path: str, target: Parameter, expr: Expression) -> Constraint:
    """A linked expression names its Parameters itself (see Expression)"""
    sources = expr.parameters()
    names = {_key(p): f"p{i}" for i, p in enumerate(sources)}
    if _key(target) in names:
        raise ValueError(f"Constraint {path} = {expr!r} uses itself")
    code = _compile_expression(expr.render(lambda p: names[_key(p)]))
    return Constraint(path, target, code, tuple(names.values()), tuple(sources))


def _parameters(model: ParameterModel) -> Iterator[tuple[str, Parameter]]:
    """every stored value once, as a Parameter, with its path"""
    for path, leaf in unique_leaves(model):
        if isinstance(leaf, ParameterArray):
            for i, parameter in enumerate(leaf):
                yield f"{path}[{i}]", parameter
        else:
            yield path, leaf


def _key(parameter: Parameter) -> tuple[int, int]:
    """identifies the stored value (the same for every handle onto it)"""
    return id(parameter.storage), parameter.offset


def build_constraints(model: ParameterModel) -> list[Constraint]:
    """Compile every constrained Parameter, ordered so each is evaluated after
    any constrained Parameters it depends on"""
    constraints = [
        compile_constraint(model, path, parameter)
        for path, parameter in _parameters(model)
        if parameter.expr is not None
    ]

    by_target = {_key(c.target): c for c in constraints}
    ordered: list[Constraint] = []
    state: dict[tuple[int, int], str] = {}  # visiting / done

    def visit(constraint: Constraint) -> None:
        key = _key(constraint.target)
        if state.get(key) == "done":
            return
        if state.get(key) == "visiting":
            raise ValueError(f"Circular constraint involving {constraint.path}")
        state[key] = "visiting"
        for source in constraint.sources:
            if isinstance(source, Parameter) and _key(source) in by_target:
                visit(by_target[_key(source)])
        state[key] = "done"
        ordered.append(constraint)

    for constraint in constraints:
        visit(constraint)

    return ordered


def apply_constraints(model: ParameterModel) -> None:
    """Calculate the value of every constrained Parameter in the model"""
    for constraint in build_constraints(model):
        constraint.evaluate()
