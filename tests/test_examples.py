"""The worked examples in xrpd_toolbox.fit_engine.examples, refined in full:
each must still reach a good fit. (Slower than the other tests, ~30-50 s each)"""

import pytest

from xrpd_toolbox.fit_engine.examples import (
    le_bail_gdohco3,
    le_bail_with_sample_holder,
    refine_gdohco3,
    refine_silicon,
)


def test_silicon_refines():
    """I11 silicon: GoF 3.37 (Rwp 3.09%) when written"""
    model = refine_silicon()
    assert model.goof < 3.5


def test_gdohco3_refines():
    """Laboratory GdOHCO3: GoF 1.50 (Rwp 1.83%) when written"""
    # its cif's B column holds U (see read_b_iso)
    with pytest.warns(UserWarning, match="reading them as U"):
        model = refine_gdohco3()
    assert model.goof < 1.6


def test_gdohco3_le_bail_fits():
    """GdOHCO3 by Le Bail: GoF 1.44 (Rwp 1.77%) when written"""
    model = le_bail_gdohco3()
    assert model.goof < 1.5


def test_le_bail_with_its_sample_holder_fits():
    """TbOHCO3 and its aluminium holder, two Le Bail phases: Rwp 5.59% when
    written (15.5% without the aluminium)"""
    model = le_bail_with_sample_holder()
    assert model.rwp < 6.0
