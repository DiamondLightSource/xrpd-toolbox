from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import (
    Parameter,
    ParameterArray,
    ScatteringData,
    XRPDBaseModel,
    XYEData,
    evaluate_expression,
    safe_exp,
    safe_pow,
    to_ndarray,
)
from xrpd_toolbox.fit_engine.fitting_core import RefinementBaseModel, is_parameter_like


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


class ParameterModel(RefinementBaseModel):
    a: Parameter = Parameter(value=3)
    b: Parameter = Parameter(value="a + 2")


def test_parameter_string_expression_with_model_context():
    model = ParameterModel()
    model.b._ctx = lambda: {"a": float(model.a)}
    model.b._name = "b"

    assert float(model.a) == 3.0
    assert float(model.b) == 5.0

    assert model.a == 3
    assert model.a < 4
    assert model.a <= 3
    assert model.a > 2


def test_parameter_arithmetic_returns_raw_numbers_when_possible():
    a = Parameter(value=3)
    assert a + 2 == 5


def test_is_parameter_like_detects_parameter_in_union_annotations():
    assert is_parameter_like(Parameter | float)
    assert not is_parameter_like(float)


def test_parameter_array_serialisation_and_indexing():
    array = ParameterArray.from_array([1, 2, 3], refine=False)
    assert isinstance(array, ParameterArray)
    assert np.array_equal(array.__array__(), np.array([1.0, 2.0, 3.0]))
    first_item = array[1]
    assert isinstance(first_item, Parameter)
    assert first_item.value == 2
    assert isinstance(array[1:2], ParameterArray)
    serialised = array.serialize()
    assert serialised["value"] == [1, 2, 3]
    assert serialised["refine"] == [False, False, False]

    loaded = ParameterArray.model_validate(
        {
            "value": [4, 5],
            "refine": [True, False],
            "lower_bounds": [-np.inf, -np.inf],
            "upper_bounds": [np.inf, np.inf],
        }
    )
    assert isinstance(loaded, ParameterArray)
    first_item = loaded[0]
    assert isinstance(first_item, Parameter)
    assert first_item.value == 4
    second_item = loaded[1]
    assert isinstance(second_item, Parameter)
    assert second_item.refine is False


def test_parameter_array_json_round_trip_keeps_infinite_bounds():
    array = ParameterArray(
        parameter_array=[Parameter(value=1.0), Parameter(value=2.0, bounds=[0, 5])]
    )

    # json mode (used for saving to yaml) turns the infinite bounds into None
    serialised = array.model_dump(mode="json")
    assert serialised["lower_bounds"] == [None, 0]

    loaded = ParameterArray.model_validate(serialised)

    unbounded, bounded = loaded.parameter_array
    assert unbounded.bounds == [-np.inf, np.inf]
    assert bounded.bounds == [0, 5]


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
    a: Parameter | float = 1.5
    b: Parameter = Parameter(value=2)
    nested: NestedRefinementModel = NestedRefinementModel()


def test_refinement_base_model_parameterisation_and_iteration():
    model = RefinementModelUnderTest()
    model.parameterise_all(refine=True)

    assert isinstance(model.a, Parameter)
    assert model.a.refine is True
    assert isinstance(model.b, Parameter)
    assert isinstance(model.nested.c, Parameter)

    paths = {model.path_to_string(path) for path, _ in model.iter_parameters()}
    assert "a" in paths
    assert "b" in paths
    assert "nested.c" in paths

    model.parameterise_all(refine=True)
    model.refine_none()
    assert model.a.refine is False
    assert model.b.refine is False
    assert model.nested.c.refine is False

    model.refine_all(keep_fixed=["b"])
    assert model.a.refine is True
    assert model.b.refine is False
    assert model.nested.c.refine is True

    params = model.get_refinement_parameters()
    assert "a" in params
    assert "nested.c" in params

    model.set_refinement_parameters({"a": 4.0, "nested.c": 6.0})
    assert float(model.a) == 4.0
    assert float(model.nested.c) == 6.0

    assert model.get_param_by_path("a") is model.a
    assert model.get_param_by_path("nested.c") is model.nested.c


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
        str(xye_file), x_unit="tth", data_type="xray", wavelength=1.54
    )
    assert isinstance(scattering, ScatteringData)
    assert scattering.x_unit == "tth"
    assert scattering.data_type == "xray"
    assert float(scattering.wavelength) == pytest.approx(1.54)

    fullprof_file = tmp_path / "data.dat"
    fullprof_file.write_text("header\n1 2 0.1\n2 3 0.2\n")

    fullprof_data = ScatteringData.from_fullprof(
        str(fullprof_file), x_unit="tth", data_type="xray", wavelength=2.0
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
        data_type="xray",
        wavelength=Parameter(value=0.8, refine=False),
    )


def test_trim_data_keeps_inclusive_range_and_other_fields():
    data = _scattering_data()

    trimmed = data.trim_data(x_min=2, x_max=5)

    assert isinstance(trimmed, ScatteringData)
    np.testing.assert_array_equal(trimmed.x, [2, 3, 4, 5])
    np.testing.assert_array_equal(trimmed.y, [20, 30, 40, 50])
    assert trimmed.e is not None and len(trimmed.e) == 4
    assert trimmed.x_unit == "tth"
    assert float(trimmed.wavelength) == 0.8
    # original untouched, and Parameters are not shared
    assert len(data.x) == 11
    assert trimmed.wavelength is not data.wavelength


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


def test_refine_none_keep_refined_switches_those_parameters_on():
    model = RefinementModelUnderTest()
    model.parameterise_all(refine=False)
    assert isinstance(model.a, Parameter)

    model.refine_none(keep_refined=["a", "c"])
    assert model.a.refine is True
    assert model.b.refine is False
    assert model.nested.c.refine is True


def test_refine_all_keep_fixed_switches_those_parameters_off():
    model = RefinementModelUnderTest()
    model.parameterise_all(refine=True)

    model.refine_all(keep_fixed=["c"])
    assert model.nested.c.refine is False

    model.refine_all()
    assert model.nested.c.refine is True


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
        assert irf.get_param_by_path(name).bounds == [0, np.inf], name
    for name in unbounded:
        assert irf.get_param_by_path(name).bounds == [-np.inf, np.inf], name


def test_negative_gaussian_width_squared_gives_a_finite_profile():
    from xrpd_toolbox.fit_engine.peak_shape_functions import TCHZ

    # u tan^2 + v tan + w < 0 at high angle, and no Lorentzian broadening
    irf = TCHZ(u=-1e-3, v=0.0, w=1e-4, x=0.0, y=0.0, p1=-0.1)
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
