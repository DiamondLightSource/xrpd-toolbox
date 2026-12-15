"""Arithmetic on Parameters links: irf.y.set_value(irf.w + irf.u * 3.14) makes irf.y
follow irf.w and irf.u (see xrpd_toolbox.core.Expression)"""

import copy

import numpy as np
import pytest

from xrpd_toolbox.core import (
    Expression,
    Parameter,
    ParameterArray,
)
from xrpd_toolbox.fit_engine.fitting_core import RefinementBaseModel
from xrpd_toolbox.fit_engine.lattice import LatticeParameter
from xrpd_toolbox.fit_engine.parameter_table import bind_parameters
from xrpd_toolbox.fit_engine.peak_shape_functions import FCJPseudoVoigt


class Inner(RefinementBaseModel):
    b: Parameter = Parameter(2.0)
    values: ParameterArray = ParameterArray([1.0, 2.0, 3.0])


class Outer(RefinementBaseModel):
    a: Parameter = Parameter(1.0)
    inner: Inner = Inner()


def test_assigning_an_expression_links():
    irf = FCJPseudoVoigt()
    irf.y.set_value(irf.w + (irf.u * 3.14))

    assert isinstance(irf.y.expr, Expression)
    assert irf.y.value == pytest.approx(irf.w.value + irf.u.value * 3.14)

    irf.w.value = 1.0
    irf.apply_constraints()
    assert irf.y.value == pytest.approx(1.0 + irf.u.value * 3.14)


def test_links_follow_a_refinement_step():
    model = Outer()
    model.inner.b.set_value(model.a * 2 + model.inner.values[1])
    table = bind_parameters(model)
    assert model.inner.b not in [table.names[i] for i in table.free]

    table.set_free(np.array([5.0, 0.0, 0.0, 0.0]))  # a, then the array
    assert model.inner.b.value == pytest.approx(10.0)


def test_links_are_saved_as_constraints():
    model = Outer()
    model.inner.b.set_value(model.a * 2 + model.inner.values[1])
    model.inner.values[0].set_value(-model.a)

    dump = model.model_dump()
    assert dump["inner"]["b"]["expr"] == "(a * 2.0) + inner.values[1]"
    assert dump["inner"]["values"]["expr"] == ["-a", "", ""]  # "": unconstrained

    reloaded = Outer.model_validate(dump)
    reloaded.a.value = 4.0
    reloaded.apply_constraints()
    assert reloaded.inner.b.value == pytest.approx(10.0)
    assert reloaded.inner.values.value[0] == pytest.approx(-4.0)


def test_a_link_outside_the_saved_model_is_an_error():
    model = Outer()
    model.a.set_value(Parameter(3.0) * 2)
    with pytest.raises(ValueError, match="isn't in the model being saved"):
        model.model_dump()


def test_a_number_needs_unlink_first():
    model = Outer()
    model.a.set_value(model.inner.b * 2)
    with pytest.raises(ValueError, match="unlink"):
        model.a.set_value(0.5)

    model.a.unlink()
    assert model.a.expr is None
    assert model.a.value == model.a.initial_value == 4.0  # where it was
    model.a.set_value(0.5)
    assert model.a.value == 0.5


def test_a_constraint_replaces_a_constraint():
    model = Outer()
    model.a.set_value(model.inner.b * 2)
    model.a.set_value("inner.b * 3")
    assert model.a.expr == "inner.b * 3"
    model.apply_constraints()
    assert model.a.value == 6.0


def test_linking_to_itself_is_an_error():
    model = Outer()
    with pytest.raises(ValueError, match="linked to itself"):
        model.a.set_value(model.a + 1)


def test_a_linked_number_in_the_constructor():
    a = Parameter(1.0)
    linked = Parameter(a * 3)
    assert linked.expr is not None
    assert linked.value == 3.0


def test_deep_copies_link_to_the_copies():
    model = Outer()
    model.inner.b.set_value(model.a * 2)
    copied = copy.deepcopy(model)
    copied.a.value = 7.0
    copied.apply_constraints()
    model.apply_constraints()
    assert copied.inner.b.value == 14.0
    assert model.inner.b.value == 2.0


def test_arithmetic_with_arrays_is_a_calculation():
    a = Parameter(2.0)
    result = a * np.array([1.0, 2.0])
    assert type(result) is np.ndarray
    np.testing.assert_allclose(result, [2.0, 4.0])


def test_arithmetic_with_other_types_is_a_type_error():
    with pytest.raises(TypeError):
        Parameter(1.0) + None  # type: ignore[operator]


def test_expressions_render_as_constraints():
    a, b = Parameter(1.0), Parameter(2.0)
    names = {id(a.storage): "a", id(b.storage): "b"}
    expression = abs(a - b) ** 2 / (b + 1)
    text = expression.render(lambda p: names[id(p.storage)])
    assert text == "(abs(a - b) ** 2.0) / (b + 1.0)"
    assert float(expression) == pytest.approx(1 / 3)


# Parameters made with an Expression: Parameter(a * 3) or Parameter(expr=a * 3)


class Chain(RefinementBaseModel):
    a: Parameter = Parameter(1.0)
    b: Parameter = Parameter(2.0)
    c: Parameter = Parameter(3.0)


def _linked(how: str, expression: Expression, **kwargs) -> Parameter:
    if how == "value":
        return Parameter(expression, **kwargs)
    return Parameter(expr=expression, **kwargs)


BOTH_WAYS = pytest.mark.parametrize("how", ["value", "expr"])


@BOTH_WAYS
def test_made_with_an_expression_is_linked(how):
    a = Parameter(2.0)
    expression = a * 3
    linked = _linked(how, expression)

    assert linked.expr is expression
    assert linked.is_constrained
    assert linked.value == 6.0  # the value of the expression when made
    assert linked.initial_value is None  # a constrained value has none


@BOTH_WAYS
def test_made_with_an_expression_keeps_its_bounds_and_flag(how):
    linked = _linked(how, Parameter(2.0) * 3, refine=True, bounds=[0, 10])
    assert linked.bounds == [0, 10]
    assert linked.refine


@BOTH_WAYS
def test_made_with_an_expression_follows_its_sources(how):
    model = Chain()
    model.b = _linked(how, model.a * 3)
    model.a.value = 4.0
    model.apply_constraints()
    assert model.b.value == 12.0


@BOTH_WAYS
def test_made_with_an_expression_is_never_refined_itself(how):
    model = Chain()
    model.b = _linked(how, model.a * 3, refine=True)
    model.refine_all()

    table = bind_parameters(model)
    assert table.free_names == ["a", "c"]

    table.set_free(np.array([5.0, 0.0]))
    assert model.b.value == 15.0


@BOTH_WAYS
def test_made_with_an_expression_cannot_be_chosen_to_refine(how):
    model = Chain()
    model.b = _linked(how, model.a * 3)
    with pytest.raises(ValueError, match="constrained"):
        model.refine_parameters(model.b)
    model.fix_parameters(model)  # the whole model: b is skipped, not an error
    assert not model.a.refine


@BOTH_WAYS
def test_made_with_an_expression_is_saved_and_reloaded(how):
    model = Chain()
    model.b = _linked(how, model.a * 3)

    dump = model.model_dump()
    assert dump["b"]["expr"] == "a * 3.0"

    reloaded = Chain.model_validate(dump)
    assert reloaded.b.expr == "a * 3.0"  # an ordinary constraint now
    reloaded.a.value = 5.0
    reloaded.apply_constraints()
    assert reloaded.b.value == 15.0


@BOTH_WAYS
def test_made_with_an_expression_resets_from_its_sources(how):
    model = Chain()
    model.b = _linked(how, model.a * 3)
    model.a.value = 4.0
    model.apply_constraints()

    model.reset_parameters()
    assert model.a.value == 1.0
    assert model.b.value == 3.0


@BOTH_WAYS
def test_copies_of_a_linked_parameter_share_the_link(how):
    a = Parameter(2.0)
    linked = _linked(how, a * 3)
    copied = copy.copy(linked)

    assert copied is not linked
    assert copied.expr is linked.expr
    assert copied == linked


def test_parameters_linked_to_different_expressions_differ():
    a = Parameter(2.0)
    assert Parameter(a * 3) != Parameter(a * 3)  # equal values, separate links
    assert Parameter(a * 3) != Parameter(6.0)


def test_a_linked_parameter_cannot_be_relinked_to_itself():
    linked = Parameter(Parameter(2.0) * 3)
    with pytest.raises(ValueError, match="linked to itself"):
        linked.set_value(linked * 2)


def test_linked_parameters_can_depend_on_each_other():
    model = Chain()
    model.c = Parameter(model.b * 2)
    model.b.set_value(model.a + 1)  # c is evaluated after b, whatever the order
    model.a.value = 4.0
    model.apply_constraints()
    assert model.b.value == 5.0
    assert model.c.value == 10.0


def test_circular_links_are_an_error():
    model = Chain()
    model.a.set_value(model.b * 2)
    model.b.set_value(model.a + 1)
    with pytest.raises(ValueError, match="Circular"):
        model.apply_constraints()


def test_converting_a_linked_parameter_keeps_the_link():
    expression = Parameter(2.0) * 3
    converted = LatticeParameter.from_dict(Parameter(expression))
    assert isinstance(converted, LatticeParameter)
    assert converted.expr is expression
