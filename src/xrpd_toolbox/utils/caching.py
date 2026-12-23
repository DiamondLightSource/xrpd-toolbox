"""functools.lru_cache for functions of numpy arrays"""

from collections.abc import Callable
from functools import lru_cache, wraps
from typing import Any, TypeVar

import numpy as np
from pydantic import BaseModel

Function = TypeVar("Function", bound=Callable[..., Any])


def read_only(array: np.ndarray) -> np.ndarray:
    """array, made read-only: eg. a cached result, shared between calls (see
    array_cache)"""
    array.setflags(write=False)
    return array


class _ArrayKey:
    """A numpy array as a cache key (arrays aren't hashable): equal to
    another with the same shape, dtype and values. Keeps a read-only copy, so
    changing the original in place can't change the key"""

    __slots__ = ("array", "_hash")

    def __init__(self, array: np.ndarray) -> None:
        self.array = np.array(array)  # a copy
        self.array.setflags(write=False)
        values = (
            tuple(self.array.ravel().tolist())
            if self.array.dtype == object
            else self.array.tobytes()
        )
        self._hash = hash((self.array.shape, self.array.dtype.str, values))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _ArrayKey)
            and self._hash == other._hash
            and self.array.shape == other.array.shape
            and self.array.dtype == other.array.dtype
            and np.array_equal(self.array, other.array)
        )


class _ModelKey:
    """A pydantic model (eg. an IRF) as a cache key: equal to another of the
    same type with the same settings, as they were when the key was made: its
    cache_key() if it has one (eg. a RefinementBaseModel's, much cheaper),
    else its model_dump_json"""

    __slots__ = ("model", "_settings")

    def __init__(self, model: BaseModel) -> None:
        self.model = model
        cache_key = getattr(model, "cache_key", None)
        self._settings = (
            cache_key()
            if callable(cache_key)
            else (type(model), model.model_dump_json())
        )

    def __hash__(self) -> int:
        return hash(self._settings)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ModelKey) and self._settings == other._settings


def _key(argument: Any) -> Any:
    if isinstance(argument, np.ndarray):
        return _ArrayKey(argument)
    if isinstance(argument, BaseModel):
        return _ModelKey(argument)
    return argument


def _argument(key: Any) -> Any:
    if isinstance(key, _ArrayKey):
        return key.array
    if isinstance(key, _ModelKey):
        return key.model
    return key


def array_cache(maxsize: int = 16) -> Callable[[Function], Function]:
    """functools.lru_cache for a function whose arguments include numpy
    arrays, which aren't hashable: each array is looked up by its shape,
    dtype and values (an array with a nan never matches, so is
    recalculated), and each pydantic model (eg. an IRF) by its settings.
    Keyword arguments aren't supported.

    The function must depend only on its arguments, and its result is shared
    between calls: make its arrays read-only (see read_only).
    During a refinement most evaluations repeat most of the calculation (a
    finite-difference Jacobian moves one parameter at a time), so eg. the
    reflections only change with the lattice and wavelength."""

    def decorate(function: Function) -> Function:
        @lru_cache(maxsize=maxsize)
        def cached(*keys: Any) -> Any:
            return function(*(_argument(key) for key in keys))

        @wraps(function)
        def wrapper(*args: Any) -> Any:
            return cached(*(_key(argument) for argument in args))

        wrapper.cache_info = cached.cache_info  # type: ignore[attr-defined]
        wrapper.cache_clear = cached.cache_clear  # type: ignore[attr-defined]
        return wrapper  # type: ignore[return-value]

    return decorate
