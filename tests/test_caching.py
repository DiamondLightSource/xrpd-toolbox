"""array_cache: functools.lru_cache for functions of numpy arrays"""

import numpy as np
import pytest
from pydantic import BaseModel

from xrpd_toolbox.utils.caching import array_cache, read_only


def counted_cache():
    calls = []

    @array_cache(maxsize=2)
    def total(values: np.ndarray, extra: float = 0.0) -> float:
        calls.append(1)
        return float(np.sum(values)) + extra

    return total, calls


def test_arrays_are_looked_up_by_value():
    total, calls = counted_cache()
    assert total(np.array([1.0, 2.0])) == 3.0
    assert total(np.array([1.0, 2.0])) == 3.0  # a different, equal array
    assert len(calls) == 1
    assert total.cache_info().hits == 1  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "other",
    [
        np.array([1.0, 2.5]),  # values
        np.array([1, 2]),  # dtype
        np.array([[1.0], [2.0]]),  # shape
    ],
)
def test_a_different_array_is_calculated(other):
    total, calls = counted_cache()
    total(np.array([1.0, 2.0]))
    total(other)
    assert len(calls) == 2


def test_changing_an_array_after_the_call_is_not_hidden():
    """The cache keeps a copy of each array, not the caller's"""
    total, calls = counted_cache()
    values = np.array([1.0, 2.0])
    total(values)
    values[0] = 5.0
    assert total(values) == 7.0
    assert len(calls) == 2


def test_other_arguments_are_part_of_the_key():
    total, calls = counted_cache()
    assert total(np.array([1.0]), 1.0) == 2.0
    assert total(np.array([1.0]), 2.0) == 3.0
    assert len(calls) == 2


def test_object_arrays_eg_elements():
    @array_cache()
    def joined(elements: np.ndarray) -> str:
        return "".join(elements)

    assert joined(np.array(["Si", "O"], dtype=object)) == "SiO"
    assert joined(np.array(["Si", "C"], dtype=object)) == "SiC"


def test_models_are_looked_up_by_their_settings():
    class Settings(BaseModel):
        width: float

    calls = []

    @array_cache()
    def width(settings: Settings) -> float:
        calls.append(1)
        return settings.width

    settings = Settings(width=1.0)
    assert width(settings) == 1.0
    settings.width = 2.0  # in place, as a refinement does
    assert width(settings) == 2.0
    assert width(Settings(width=2.0)) == 2.0
    assert len(calls) == 2


def test_the_least_recently_used_are_dropped():
    total, calls = counted_cache()
    for value in (1.0, 2.0, 3.0, 1.0):  # maxsize=2: 1.0 was dropped
        total(np.array([value]))
    assert len(calls) == 4


def test_read_only():
    array = read_only(np.zeros(2))
    with pytest.raises(ValueError, match="read-only"):
        array[0] = 1.0
