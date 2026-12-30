from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import (
    Expression,
    Parameter,
    ParameterArray,
    XRPDBaseModel,
    XYEData,
    evaluate_expression,
    safe_exp,
    safe_pow,
    to_ndarray,
)
from xrpd_toolbox.fit_engine.fitting_core import RefinementBaseModel
from xrpd_toolbox.fit_engine.radiation import SynchrotronXray
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData


def test_to_ndarray_converts_lists_and_preserves_ndarrays():
    source = [1, 2, 3]
    result = to_ndarray(source)
    assert isinstance(result, np.ndarray)
    assert np.array_equal(result, np.array([1, 2, 3]))

    arr = np.array([4.0, 5.0])
    assert to_ndarray(arr) is arr
    assert to_ndarray(7) == 7


def test_safe_pow_and_safe_exp_valid_and_invalid():
    assert safe_pow(2, 3) == 8
    assert safe_pow(5, 0) == 1

    with pytest.raises(ValueError, match="too large"):
        safe_pow(1e7, 1)

    assert safe_exp(2) == pytest.approx(np.exp(2.0))
    with pytest.raises(ValueError, match="exp too large"):
        safe_exp(701)


def test_evaluate_expression_uses_safe_globals_and_rejects_bad_input():
    assert evaluate_expression("x * 2 + sin(y)", {"x": 3.0, "y": 0.0}) == 6.0
    assert evaluate_expression("pow(2, 3)", {}) == 8.0

    with pytest.raises(ValueError):
        evaluate_expression("__import__('os')", {})

    with pytest.raises(ValueError):
        evaluate_expression("x.__class__", {"x": 1})

    with pytest.raises(ValueError):
        evaluate_expression("a" * 201, {})

    with pytest.raises(ValueError):
        evaluate_expression("open('x')", {})

    with pytest.raises(ValueError):
        evaluate_expression("x[0]", {"x": 1})

    # decimals are fine, and ** is protected like pow
    assert evaluate_expression("x * 2.5", {"x": 2.0}) == 5.0
    assert evaluate_expression("x ** 2", {"x": 3.0}) == 9.0
    with pytest.raises(ValueError):
        evaluate_expression("10 ** 1000", {})


class ParameterModel(RefinementBaseModel):
    a: Parameter = Parameter(value=3)
    b: Parameter = Parameter(expr="a + 2")


def test_parameter_constraint_is_applied_by_the_model():
    model = ParameterModel()
    model.apply_constraints()

    assert float(model.a) == 3.0
    assert float(model.b) == 5.0

    model.a.value = 10
    model.apply_constraints()
    assert model.b.value == 12.0

    assert model.a == 3 or model.a == 10
    assert model.a < 11
    assert model.a <= 10
    assert model.a > 2


def test_parameter_old_string_value_becomes_expr():
    parameter = Parameter.from_dict({"value": "a * 2"})
    assert parameter.expr == "a * 2"
    assert parameter.is_constrained


def test_parameter_needs_a_value_or_expr():
    with pytest.raises(ValueError):
        Parameter()


def test_parameter_initial_value_and_reset():
    parameter = Parameter(value=2.0)
    assert parameter.initial_value == 2.0

    parameter.value = 5.0
    parameter.esd = 0.1
    assert parameter.initial_value == 2.0

    parameter.reset()
    assert parameter.value == 2.0
    assert parameter.esd is None

    reloaded = Parameter.from_dict(Parameter(value=5.0, initial_value=1.0).to_dict())
    assert reloaded.initial_value == 1.0
    assert reloaded.value == 5.0


def test_parameter_arithmetic_returns_expressions():
    a = Parameter(value=3)
    for result in (a + 2, 2 + a, a * 2, 2 * a, a - 1, 1 - a, a / 2, 6 / a, a**2):
        assert isinstance(result, Expression)
        assert isinstance(result, float)
    assert a + 2 == 5
    assert 2**a == 8
    assert -a == -3.0
    assert f"{a:.2f}" == "3.00"


def test_parameter_equality():
    assert Parameter(value=1.0) == 1.0
    assert Parameter(value=1.0) == Parameter(value=1.0)
    # with another Parameter, everything is compared, not just the value
    assert Parameter(value=1.0) != Parameter(value=1.0, refine=False)


def test_parameter_array_serialisation_and_indexing():
    array = ParameterArray.from_array([1, 2, 3], refine=False)
    assert isinstance(array, ParameterArray)
    assert np.array_equal(np.asarray(array), np.array([1.0, 2.0, 3.0]))
    # no copy: a view of the stored values
    assert np.shares_memory(np.asarray(array), array.value)

    first_item = array[1]
    assert isinstance(first_item, Parameter)
    assert first_item.value == 2
    assert array[-1].value == 3
    with pytest.raises(IndexError):
        array[3]

    sliced = array[1:2]
    assert isinstance(sliced, ParameterArray)
    assert sliced.value.tolist() == [2.0]

    serialised = array.to_dict()
    assert serialised["value"] == [1, 2, 3]
    assert serialised["initial_value"] == [1, 2, 3]
    assert serialised["refine"] == [False, False, False]

    loaded = ParameterArray.from_dict(
        {
            "value": [4, 5],
            "refine": [True, False],
            "lower_bounds": [-np.inf, -np.inf],
            "upper_bounds": [np.inf, np.inf],
        }
    )
    assert isinstance(loaded, ParameterArray)
    assert loaded[0].value == 4
    assert loaded[0].refine is True
    assert loaded[1].refine is False
    # no initial value saved: it starts from the value
    assert loaded.initial_value.tolist() == [4, 5]


def test_parameter_view_writes_through_to_the_array():
    array = ParameterArray.from_array([1.0, 2.0])
    view = array[0]
    view.value = 7.0
    view.refine = False
    view.bounds = [0, 10]
    view.esd = 0.5

    assert array.value.tolist() == [7.0, 2.0]
    assert array.refine.tolist() == [False, True]
    assert array.lower_bounds[0] == 0
    assert array.upper_bounds[0] == 10
    assert array[0].esd == 0.5
    assert array[1].esd is None
    assert float(view) == 7.0

    array.reset()
    assert array.value.tolist() == [1.0, 2.0]
    assert array[0].esd is None


def test_parameter_array_append():
    array = ParameterArray.from_array([1.0])
    array.append(3.0, refine=False, bounds=(0, 5))
    assert len(array) == 2
    assert array[1].value == 3.0
    assert array[1].refine is False
    assert array[1].bounds == [0, 5]


def test_parameter_array_reads_the_old_list_of_parameters_format():
    array = ParameterArray.from_dict(
        {"parameter_array": [Parameter(value=1.0), Parameter(value=2.0, bounds=[0, 5])]}
    )
    assert array.value.tolist() == [1.0, 2.0]
    assert array[1].bounds == [0, 5]


def test_parameter_array_json_round_trip_keeps_infinite_bounds():
    array = ParameterArray.from_dict(
        {"parameter_array": [Parameter(value=1.0), Parameter(value=2.0, bounds=[0, 5])]}
    )

    # json mode (used for saving to yaml) turns the infinite bounds into None
    serialised = array.to_dict(mode="json")
    assert serialised["lower_bounds"] == [None, 0]

    loaded = ParameterArray.from_dict(serialised)

    unbounded, bounded = loaded
    assert unbounded.bounds == [-np.inf, np.inf]
    assert bounded.bounds == [0, 5]
    assert loaded == array


class SimpleXRPDModel(XRPDBaseModel):
    x: int
    y: str


def test_xrpd_base_model_save_load(tmp_path: Path):
    model = SimpleXRPDModel(x=1, y="hello")

    json_path = tmp_path / "model.json"
    model.save_to_json(json_path)
    loaded_json = SimpleXRPDModel.load_from_json(json_path)
    assert loaded_json == model

    toml_path = tmp_path / "model.toml"
    model.save_to_toml(toml_path)
    loaded_toml = SimpleXRPDModel.load_from_toml(toml_path)
    assert loaded_toml == model

    yaml_path = tmp_path / "model.yaml"
    model.save_to_yaml(yaml_path)
    loaded_yaml = SimpleXRPDModel.load_from_yaml(yaml_path)
    assert loaded_yaml == model

    with pytest.raises(ValueError):
        model.save_to_json(tmp_path / "bad.txt")

    with pytest.raises(ValueError):
        SimpleXRPDModel.load(tmp_path / "bad.txt")


def test_xrpd_base_model_get_set_item():
    model = SimpleXRPDModel(x=2, y="world")
    assert model["x"] == 2
    model["x"] = 5
    assert model.x == 5
    with pytest.raises(ValueError):
        _ = model["missing"]


class NestedRefinementModel(RefinementBaseModel):
    c: Parameter = Parameter(value=3)


class RefinementModelUnderTest(RefinementBaseModel):
    a: Parameter = Parameter(1.5)
    b: Parameter = Parameter(value=2)
    nested: NestedRefinementModel = NestedRefinementModel()


def test_refinement_base_model_iteration_and_selection():
    model = RefinementModelUnderTest()

    assert isinstance(model.a, Parameter)
    assert isinstance(model.b, Parameter)
    assert isinstance(model.nested.c, Parameter)

    paths = {model.path_to_string(path) for path, _ in model.iter_parameters()}
    assert "a" in paths
    assert "b" in paths
    assert "nested.c" in paths

    model.refine_none()
    assert model.a.refine is False
    assert model.b.refine is False
    assert model.nested.c.refine is False

    model.refine_all()
    model.fix_parameters(model.b)
    assert model.a.refine is True
    assert model.b.refine is False
    assert model.nested.c.refine is True

    params = model.get_refinement_parameters()
    assert "a" in params
    assert "nested.c" in params

    model.set_refinement_parameters({"a": 4.0, "nested.c": 6.0})
    assert float(model.a) == 4.0
    assert float(model.nested.c) == 6.0

    assert model.resolve_path("a") is model.a
    assert model.resolve_path("nested.c") is model.nested.c


def test_xyedata_from_csv(tmp_path: Path):
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("1 2 0.1\n2 3 0.2\n")

    data = XYEData.from_csv(str(csv_file))
    assert data.e is not None
    assert isinstance(data, XYEData)
    assert np.array_equal(data.x, np.array([1.0, 2.0]))
    assert np.array_equal(data.y, np.array([2.0, 3.0]))
    assert np.array_equal(data.e, np.array([0.1, 0.2]))
    assert data.filepath == str(csv_file)


def test_xyedata_from_csv_skip_header(tmp_path: Path):
    csv_file = tmp_path / "data.csv"
    csv_file.write_text("header line\nx y\n1 2\n2 3\n")

    data = XYEData.from_csv(str(csv_file), skip_header=2)

    assert np.array_equal(data.x, np.array([1.0, 2.0]))
    assert np.array_equal(data.y, np.array([2.0, 3.0]))
    assert data.e is None


def test_scattering_data_from_xye_and_fullprof(tmp_path: Path):
    xye_file = tmp_path / "data.xye"
    xye_file.write_text("1 2 0.1\n2 3 0.2\n")

    scattering = ScatteringData.from_xye(
        str(xye_file), x_unit="tth", radiation=SynchrotronXray.from_wavelength(1.54)
    )
    assert isinstance(scattering, ScatteringData)
    assert scattering.x_unit == "tth"
    assert isinstance(scattering.radiation, SynchrotronXray)
    assert scattering.wavelength == pytest.approx(1.54)

    fullprof_file = tmp_path / "data.dat"
    fullprof_file.write_text("header\n1 2 0.1\n2 3 0.2\n")

    fullprof_data = ScatteringData.from_fullprof(
        str(fullprof_file), x_unit="tth", radiation=SynchrotronXray.from_wavelength(2.0)
    )
    assert isinstance(fullprof_data, ScatteringData)
    assert fullprof_data.e is not None
    assert np.array_equal(fullprof_data.x, np.array([1.0, 2.0]))
    assert np.array_equal(fullprof_data.y, np.array([2.0, 3.0]))
    assert np.array_equal(fullprof_data.e, np.array([0.1, 0.2]))


def _scattering_data() -> ScatteringData:
    x = np.linspace(0.0, 10.0, 11)
    return ScatteringData(
        title="test",
        x=x,
        y=x * 10,
        e=np.sqrt(x + 1),
        x_unit="tth",
        radiation=SynchrotronXray.from_wavelength(0.8),
    )


def test_trim_data_keeps_inclusive_range_and_other_fields():
    data = _scattering_data()

    trimmed = data.trim_data(x_min=2, x_max=5)

    assert isinstance(trimmed, ScatteringData)
    np.testing.assert_array_equal(trimmed.x, [2, 3, 4, 5])
    np.testing.assert_array_equal(trimmed.y, [20, 30, 40, 50])
    assert trimmed.e is not None and len(trimmed.e) == 4
    assert trimmed.x_unit == "tth"
    assert trimmed.wavelength == 0.8
    # original untouched, and Parameters are not shared
    assert len(data.x) == 11
    assert trimmed.radiation is not data.radiation


def test_trim_data_one_sided_and_without_errors():
    data = _scattering_data()
    assert data.trim_data(x_min=8).x.tolist() == [8, 9, 10]
    assert data.trim_data(x_max=1).x.tolist() == [0, 1]

    xye = XYEData(title="t", x=np.arange(5.0), y=np.arange(5.0))
    trimmed = xye.trim_data(x_min=1, x_max=3)
    assert trimmed.e is None
    assert trimmed.x.tolist() == [1, 2, 3]


def test_trim_data_rejects_bad_ranges():
    data = _scattering_data()
    with pytest.raises(ValueError):
        data.trim_data(x_min=5, x_max=2)
    with pytest.raises(ValueError):
        data.trim_data(x_min=20)


def test_refine_only_refines_those_parameters_and_fixes_the_rest():
    model = RefinementModelUnderTest()
    model.refine_only(model.a, model.nested.c)
    assert model.a.refine is True
    assert model.b.refine is False
    assert model.nested.c.refine is True

    model.refine_parameters(model.b)
    assert model.b.refine is True
    # a sub-model stands for all its parameters
    model.fix_parameters(model.nested)
    assert model.nested.c.refine is False


def test_selecting_a_parameter_from_another_model_is_an_error():
    model = RefinementModelUnderTest()
    other = RefinementModelUnderTest()
    with pytest.raises(ValueError, match="is not in this"):
        model.refine_only(other.a)
    with pytest.raises(TypeError, match="Expected a Parameter"):
        model.fix_parameters("a")  # type: ignore[arg-type]


def test_selecting_a_constrained_parameter_is_an_error():
    model = RefinementModelUnderTest()
    model.b = Parameter(expr="a * 2")
    with pytest.raises(ValueError, match="b is constrained"):
        model.refine_parameters(model.b)


@pytest.mark.parametrize(
    "irf_type, non_negative, unbounded",
    [
        ("TCHZ", ["w", "x", "y"], ["u", "v", "p1", "p2", "p3", "p4"]),
        ("FCJPseudoVoigt", ["w", "x", "y", "s_l", "h_l"], ["u", "v"]),
        ("Cagloti", ["w"], ["u", "v"]),
        ("ExtendedCaglioti", ["w"], ["u", "v", "x", "y"]),
        ("ModifiedPearsonVII", ["w"], ["u", "v", "m0", "m1", "m2"]),
    ],
)
def test_irf_bounds(irf_type, non_negative, unbounded):
    """w (low-angle width^2), size/strain broadening and the FCJ heights are
    >= 0; u and v can be negative, as only the total width^2 must be >= 0, and
    the sign of the Berar-Baldinozzi asymmetry sets which side the tail is on"""
    from xrpd_toolbox.fit_engine import peak_shape_functions

    irf = getattr(peak_shape_functions, irf_type)()
    for name in non_negative:
        assert getattr(irf, name).bounds == [0, np.inf], name
    for name in unbounded:
        assert getattr(irf, name).bounds == [-np.inf, np.inf], name


def test_negative_gaussian_width_squared_gives_a_finite_profile():
    from xrpd_toolbox.fit_engine.peak_shape_functions import TCHZ

    # u tan^2 + v tan + w < 0 at high angle, and no Lorentzian broadening
    irf = TCHZ(
        u=Parameter(-1e-3, refine=False),
        v=Parameter(0.0, refine=False),
        w=Parameter(1e-4, refine=False),
        x=Parameter(0.0, refine=False),
        y=Parameter(0.0, refine=False),
        p1=Parameter(-0.1, refine=False),
    )
    x = np.linspace(5, 120, 5000)
    centres = np.array([10.0, 60.0, 110.0])

    fwhm, eta = irf.calculate_peak_widths(centres)
    assert np.all(np.isfinite(fwhm)) and np.all(fwhm > 0)
    assert np.all(np.isfinite(eta))

    profile = irf.calculate_profile(x, centres, np.ones(3))
    assert np.all(np.isfinite(profile))


def test_negative_caglioti_width_squared_gives_zero_not_nan():
    from xrpd_toolbox.fit_engine.peak_shape_functions import (
        caglioti_fwhm,
        extended_caglioti_fwhm,
    )

    two_theta = np.array([10.0, 60.0, 110.0])

    fwhm = caglioti_fwhm(two_theta, u=-1e-3, v=0.0, w=1e-4)
    assert np.all(np.isfinite(fwhm))
    assert fwhm[0] > 0 and fwhm[-1] == 0  # negative width^2 at high angle

    fwhm = extended_caglioti_fwhm(two_theta, -1e-3, 0.0, 1e-4, 0.0, 0.0)
    assert np.all(np.isfinite(fwhm))
    assert fwhm[0] > 0 and fwhm[-1] == 0


def test_parameter_array_set_value():
    array = ParameterArray([1.0, 2.0, 3.0])
    array.esd[:] = 0.1
    array.set_value([4.0, 5.0, 6.0])
    np.testing.assert_array_equal(array.value, [4.0, 5.0, 6.0])
    np.testing.assert_array_equal(array.initial_value, [4.0, 5.0, 6.0])
    assert np.all(np.isnan(array.esd))

    array.set_value(0.0)
    np.testing.assert_array_equal(array.value, 0.0)

    array[1].set_value(array[0] * 2)
    with pytest.raises(ValueError, match="constrained"):
        array.set_value([1.0, 2.0, 3.0])
