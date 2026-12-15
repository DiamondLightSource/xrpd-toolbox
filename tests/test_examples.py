"""The worked examples in xrpd_toolbox.fit_engine.examples, refined in full:
each must still reach a good fit. (Slower than the other tests, ~30-50 s each)"""

import pytest

from xrpd_toolbox.fit_engine.examples import refine_GdOHCO3, refine_silicon


def test_silicon_refines():
    """I11 silicon: GoF 3.37 (Rwp 3.09%) when written"""
    model = refine_silicon()
    assert model.goof < 3.5


def test_gdohco3_refines():
    """Laboratory GdOHCO3: GoF 1.50 (Rwp 1.83%) when written"""
    # its cif's B column holds U (see read_b_iso)
    with pytest.warns(UserWarning, match="reading them as U"):
        model = refine_GdOHCO3()
    assert model.goof < 1.6
