import numpy as np
import pytest

from xrpd_toolbox.core import Parameter, ParameterArray, XYEData
from xrpd_toolbox.fit_engine.fitting_core import Model, RefinementBaseModel
from xrpd_toolbox.fit_engine.parameter_table import bind_parameters


class Inner(RefinementBaseModel):
    c: Parameter = Parameter(value=1.0)
    coefficients: ParameterArray = ParameterArray.from_array([1.0, 2.0, 3.0])


class Outer(RefinementBaseModel):
    a: Parameter = Parameter(value=2.0, bounds=[0, 10])
    fixed: Parameter = Parameter(value=5.0, refine=False)
    constrained: Parameter = Parameter(expr="a * 2 + inner.coefficients[1]")
    plain: float = 0.5
    inner: Inner = Inner()
    items: list[Inner] = [Inner()]


def test_binding_puts_every_parameter_in_one_table():
    model = Outer()
    model.inner.coefficients.refine[1] = False

    table = bind_parameters(model)

    # every Parameter and ParameterArray of the model now stores its values here
    for _, parameter in model.iter_parameters():
        assert parameter.storage.table is table
    # a, fixed, constrained + (c and 3 coefficients) for inner and items[0]
    assert len(table) == 3 + 4 + 4

    # the refined, unconstrained values (scalars first)
    assert table.free_names == [
        "a",
        "inner.c",
        "items[0].c",
        "inner.coefficients[0]",
        "inner.coefficients[2]",
        "items[0].coefficients[0]",
        "items[0].coefficients[1]",
        "items[0].coefficients[2]",
    ]
    assert table.free_values().tolist() == [2.0, 1.0, 1.0, 1.0, 3.0, 1.0, 2.0, 3.0]
    lower, upper = table.free_bounds()
    assert lower[0] == 0 and upper[0] == 10

    x = np.arange(len(table.free), dtype=float) + 10
    table.set_free(x)
    assert model.a.value == 10
    assert model.inner.coefficients.value.tolist() == [13.0, 2.0, 14.0]
    assert model.items[0].coefficients.value.tolist() == [15.0, 16.0, 17.0]
    # constraints are updated by set_free
    assert model.constrained.value == 10 * 2 + 2.0


def test_handles_follow_their_values_into_the_table():
    model = Outer()
    element = model.inner.coefficients[2]
    coefficients = model.inner.coefficients

    table = bind_parameters(model)
    table.set_free(table.free_values() + 1)

    # handles taken before binding still read and write the same values
    assert element.value == 4.0
    element.refine = False
    assert not coefficients.refine[2]
    assert np.asarray(coefficients).base is table.value  # a view, not a copy

    # binding again (eg. the next refinement) keeps every value
    values = {name: p.value for name, p in model.free_parameters().items()}
    bind_parameters(model)
    assert {name: p.value for name, p in model.free_parameters().items()} == values


def test_parameters_added_after_binding_are_gathered_next_time():
    model = Outer()
    bind_parameters(model)

    model.inner.coefficients.append(7.0)
    model.items.append(Inner())
    assert model.inner.coefficients.value.tolist() == [1.0, 2.0, 3.0, 7.0]

    table = bind_parameters(model)
    assert "inner.coefficients[3]" in table.free_names
    assert "items[1].c" in table.free_names


def test_an_array_element_used_as_a_field_shares_the_arrays_value():
    class WithElement(RefinementBaseModel):
        coefficients: ParameterArray = ParameterArray.from_array([1.0, 2.0])
        alias: Parameter | None = None

    model = WithElement()
    model.alias = model.coefficients[1]

    table = bind_parameters(model)
    assert table.free_names == ["coefficients[0]", "coefficients[1]"]
    table.set_free(np.array([5.0, 6.0]))
    assert model.alias.value == 6.0


def test_copy_model_refines_a_copy_and_leaves_the_original():
    model = Line(data=make_line_data())
    _, refined, _ = model.refine_model(verbose=False, copy_model=True)

    assert model.slope.value == 1.0
    assert refined.slope.value == pytest.approx(3.0, rel=0.05)
    assert refined.slope.storage.table is not model.slope.storage.table


def test_shared_parameters_are_refined_once():
    shared = Parameter(value=1.0)

    class Shared(RefinementBaseModel):
        x: Parameter
        y: Parameter

    model = Shared(x=shared, y=shared)
    assert model.x is model.y

    table = bind_parameters(model)
    assert table.free_names == ["x"]
    table.set_free(np.array([4.0]))
    assert model.y.value == 4.0


def test_array_elements_can_be_constrained():
    class Model2(RefinementBaseModel):
        a: Parameter = Parameter(value=2.0)
        coefficients: ParameterArray = ParameterArray(
            value=[1.0, float("nan")], expr=[None, "a * 3"]
        )

    model = Model2()
    model.apply_constraints()
    assert model.coefficients.value.tolist() == [1.0, 6.0]
    assert "coefficients[1]" not in bind_parameters(model).free_names

    reloaded = Model2.model_validate(model.model_dump())
    assert reloaded.coefficients.expr == [None, "a * 3"]


def test_constraints_are_evaluated_in_dependency_order():
    class Chain(RefinementBaseModel):
        # c depends on b, which is listed after it
        c: Parameter = Parameter(expr="b + 1")
        b: Parameter = Parameter(expr="a * 2")
        a: Parameter = Parameter(value=1.5)
        constant: float = 3

    model = Chain()
    model.apply_constraints()
    assert model.b.value == 3.0
    assert model.c.value == 4.0

    class UsesConstant(Chain):
        d: Parameter = Parameter(expr="constant * sqrt(a)")

    model = UsesConstant(a=Parameter(value=4.0))
    model.apply_constraints()
    assert model.d.value == 6.0


def test_bad_constraints_are_reported():
    class Circular(RefinementBaseModel):
        a: Parameter = Parameter(expr="b + 1")
        b: Parameter = Parameter(expr="a + 1")

    with pytest.raises(ValueError, match="Circular"):
        Circular().apply_constraints()

    class Unknown(RefinementBaseModel):
        a: Parameter = Parameter(expr="missing * 2")

    with pytest.raises(ValueError, match="missing"):
        Unknown().apply_constraints()

    class SelfReference(RefinementBaseModel):
        a: Parameter = Parameter(expr="a * 2")

    with pytest.raises(ValueError, match="itself"):
        SelfReference().apply_constraints()


def test_constrained_parameters_are_not_refinement_parameters():
    model = Outer()
    assert "constrained" not in model.get_refinement_parameters()

    model.set_refinement_parameters({"a": 3.0})
    assert model.constrained.value == 3.0 * 2 + 2.0


def test_reset_parameters_restores_the_initial_values():
    model = Outer()
    model.apply_constraints()

    model.a.value = 9.0
    model.a.esd = 0.1
    model.inner.coefficients.value[:] = 0
    model.reset_parameters()

    assert model.a.value == 2.0
    assert model.a.esd is None
    assert model.inner.coefficients.value.tolist() == [1.0, 2.0, 3.0]
    assert model.constrained.value == 2.0 * 2 + 2.0


class Line(Model[XYEData]):
    slope: Parameter = Parameter(value=1.0)
    intercept: Parameter = Parameter(value=0.0)
    # eg. a quantity derived from the refined ones
    half_slope: Parameter = Parameter(expr="slope / 2")

    def calculate_profile(self):
        return float(self.slope) * self.data.x + float(self.intercept)


def make_line_data(seed: int = 0) -> XYEData:
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 10, 200)
    sigma = np.full_like(x, 0.5)
    y = 3.0 * x + 1.0 + rng.normal(0, sigma)
    return XYEData(title="line", x=x, y=y, e=sigma)


def test_model_applies_constraints_when_made():
    model = Line(data=make_line_data())
    assert model.half_slope.value == 0.5


def test_refinement_gives_least_squares_esds():
    data = make_line_data()
    assert data.e is not None
    model = Line(data=data)

    model.refine_model(verbose=False)

    # ordinary weighted linear least squares
    design = np.column_stack([data.x, np.ones_like(data.x)]) / data.e[:, None]
    target = data.y / data.e
    solution, residual, *_ = np.linalg.lstsq(design, target, rcond=None)
    reduced_chi_squared = residual[0] / (len(data.x) - 2)
    covariance = np.linalg.inv(design.T @ design) * reduced_chi_squared
    esd = np.sqrt(np.diag(covariance))

    assert model.slope.value == pytest.approx(solution[0], rel=1e-6)
    assert model.intercept.value == pytest.approx(solution[1], rel=1e-5)
    assert model.slope.esd == pytest.approx(esd[0], rel=1e-3)
    assert model.intercept.esd == pytest.approx(esd[1], rel=1e-3)

    # propagated through the constraint
    assert model.half_slope.value == pytest.approx(solution[0] / 2, rel=1e-6)
    assert model.half_slope.esd == pytest.approx(esd[0] / 2, rel=1e-3)

    # refinement doesn't change the starting values
    assert model.slope.initial_value == 1.0
    model.reset_parameters()
    assert model.slope.value == 1.0
    assert model.half_slope.value == 0.5


def test_refined_array_elements_get_esds():
    class Polynomial(Model[XYEData]):
        coefficients: ParameterArray = ParameterArray.from_array([0.0, 1.0])

        def calculate_profile(self):
            return np.polynomial.polynomial.polyval(
                self.data.x, np.asarray(self.coefficients)
            )

    model = Polynomial(data=make_line_data())
    model.coefficients.refine[0] = False

    model.refine_model(verbose=False)

    assert model.coefficients[0].esd is None  # not refined
    assert model.coefficients[1].esd is not None
    assert model.coefficients[1].esd > 0
    assert model.coefficients.initial_value.tolist() == [0.0, 1.0]
