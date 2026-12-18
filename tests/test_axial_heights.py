"""PatternRefinement.refine_axial_heights: refining both FCJ heights with
h_l <= s_l (h_l = s_l * h_l_ratio, the ratio bounded to [0, 1])"""

from pathlib import Path

import numpy as np
import pytest

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.background import LinearInterpolationBackground
from xrpd_toolbox.fit_engine.pattern_refinement import (
    START_MAX_H_L_RATIO,
    PatternRefinement,
)
from xrpd_toolbox.fit_engine.peak_shape_functions import TCHZ, FCJPseudoVoigt
from xrpd_toolbox.fit_engine.phases import Phases
from xrpd_toolbox.fit_engine.radiation import SynchrotronXray
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData

CIF_DIR = Path(__file__).resolve().parents[1] / "cifs"


def make_model(**kwargs) -> PatternRefinement:
    x = np.linspace(10, 50, 8001)
    y = 100 + 0.5 * x
    data = ScatteringData(
        title="test",
        x=x,
        y=y,
        x_unit="tth",
        radiation=SynchrotronXray.from_wavelength(0.8),
    )
    return PatternRefinement(
        data=data,
        phases=Phases.from_cif(CIF_DIR / "Si.cif"),
        background=LinearInterpolationBackground.estimate(x, y, points=4),
        **kwargs,
    )


def fcj(model: PatternRefinement) -> FCJPseudoVoigt:
    assert isinstance(model.irf, FCJPseudoVoigt)
    return model.irf


def test_default_refines_s_l_only():
    irf = fcj(make_model())
    assert irf.h_l_ratio is None
    assert isinstance(irf.h_l, Parameter) and not irf.h_l.refine
    assert isinstance(irf.s_l, Parameter) and irf.s_l.refine


def test_h_l_is_constrained_to_s_l_times_the_ratio():
    model = make_model()
    irf = fcj(model)
    irf.s_l.set_value(0.02)
    irf.h_l.set_value(0.004)
    model.refine_axial_heights()

    assert isinstance(irf.h_l, Parameter) and irf.h_l.is_constrained
    assert isinstance(irf.h_l_ratio, Parameter)
    assert irf.h_l_ratio.refine and irf.h_l_ratio.bounds == [0, 1]
    assert float(irf.s_l) == pytest.approx(0.02)
    assert float(irf.h_l) == pytest.approx(0.004)
    assert float(irf.h_l_ratio) == pytest.approx(0.2)

    free = model.get_refinement_parameters()
    assert "irf.s_l" in free and "irf.h_l_ratio" in free and "irf.h_l" not in free

    # h_l follows s_l and the ratio
    irf.h_l_ratio.value = 0.5
    model.apply_constraints()
    assert float(irf.h_l) == pytest.approx(0.01)


def test_heights_are_ordered_and_start_away_from_equal():
    # the profile is the same with s_l and h_l swapped, so the larger is s_l;
    # equal heights are a stationary point, so the ratio starts at most at
    # START_MAX_H_L_RATIO, keeping s_l + h_l
    for s_l, h_l in [(0.004, 0.02), (0.005, 0.005)]:
        model = make_model()
        irf = fcj(model)
        irf.s_l.set_value(s_l)
        irf.h_l.set_value(h_l)
        model.refine_axial_heights()

        assert float(irf.h_l) <= float(irf.s_l)
        assert float(irf.h_l_ratio) <= START_MAX_H_L_RATIO  # type: ignore[arg-type]
        assert float(irf.s_l) + float(irf.h_l) == pytest.approx(s_l + h_l)


def test_needs_an_fcj_profile():
    with pytest.raises(TypeError, match="FCJPseudoVoigt"):
        make_model(irf=TCHZ()).refine_axial_heights()


def test_constraint_is_saved_and_loaded(tmp_path):
    model = make_model()
    model.refine_axial_heights()
    saved = tmp_path / "model.json"
    model.save(saved)

    loaded = PatternRefinement.load(saved)
    irf = fcj(loaded)
    assert isinstance(irf.h_l, Parameter)
    assert irf.h_l.expr == "irf.s_l * irf.h_l_ratio"
    assert float(irf.h_l) == pytest.approx(float(fcj(model).h_l))


def test_recovers_both_heights():
    truth = make_model()
    irf = fcj(truth)
    irf.s_l.set_value(0.015)
    irf.h_l.set_value(0.004)
    pattern = np.asarray(truth.calculate_profile())

    model = make_model()
    model.data.y = pattern
    model.data.e = np.sqrt(np.maximum(pattern, 1))
    fit = fcj(model)
    fit.s_l.set_value(0.01)
    fit.h_l.set_value(0.01)
    model.refine_axial_heights()
    assert fit.h_l_ratio is not None
    model.refine_only(fit.s_l, fit.h_l_ratio)
    model.refine_model(verbose=False)

    assert float(fit.s_l) == pytest.approx(0.015, rel=0.05)
    assert float(fit.h_l) == pytest.approx(0.004, rel=0.1)
