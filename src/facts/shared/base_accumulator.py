"""Base accumulator for streaming micro-aggregates from sales workers.

Subclasses only need to implement ``finalize()`` to merge the collected
micro-aggregate dicts into their final DataFrame.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.defaults import NS_PER_DAY


class BaseAccumulator:
    """Collects micro-aggregate dicts posted by sales workers.

    Each micro-aggregate is a ``Dict[str, np.ndarray]`` keyed by column
    name.  The *validator_key* is checked in ``add()`` to skip empty or
    missing payloads.

    Subclasses must override ``finalize()`` to produce a DataFrame from
    the collected parts.
    """

    def __init__(self, validator_key: str) -> None:
        self._validator_key = validator_key
        self._parts: List[Dict[str, np.ndarray]] = []

    def add(self, micro: Optional[Dict[str, np.ndarray]]) -> None:
        if micro is not None and len(micro.get(self._validator_key, [])) > 0:
            self._parts.append(micro)

    @property
    def has_data(self) -> bool:
        return len(self._parts) > 0

    def finalize(self) -> pd.DataFrame:
        raise NotImplementedError

    def release(self) -> None:
        """Drop the held parts once finalize() has been used.

        The accumulators live until every post-sales step is done, so a step
        that keeps its parts holds them through the steps that run after it.
        """
        self._parts = []


_INT32 = np.iinfo(np.int32)


def rows_to_keep(keys: np.ndarray, mask: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Return a row filter from a boolean mask indexed by key, or None for all.

    Keys outside the mask are kept, so an unexpected key never loses data.
    """
    if mask is None:
        return None
    keys = np.asarray(keys, dtype=np.int64)
    inside = (keys >= 0) & (keys < len(mask))
    keep = ~inside
    keep[inside] = mask[keys[inside]]
    return keep


def smallest_int(values: np.ndarray) -> np.ndarray:
    """Store integers in the smallest signed type that holds them all."""
    values = np.asarray(values)
    if values.dtype.kind not in "iu":
        return values
    if values.size == 0:
        return values.astype(np.int8)
    lo, hi = int(values.min()), int(values.max())
    for dtype in (np.int8, np.int16, np.int32):
        info = np.iinfo(dtype)
        if info.min <= lo and hi <= info.max:
            return values.astype(dtype)
    return values


def ns_to_days(values: np.ndarray) -> np.ndarray:
    """Store whole-day nanosecond timestamps as int32 day numbers.

    Values that are not whole days (or a NaT) are left as int64 nanoseconds,
    so ``days_to_ns`` always gives back exactly what was stored.
    """
    values = np.asarray(values, dtype=np.int64)
    if values.size == 0:
        return values.astype(np.int32)
    days, rest = np.divmod(values, NS_PER_DAY)
    if rest.any() or days.min() < _INT32.min or days.max() > _INT32.max:
        return values
    return days.astype(np.int32)


def days_to_ns(values: np.ndarray) -> np.ndarray:
    """Undo ``ns_to_days``: int32 day numbers back to int64 nanoseconds."""
    values = np.asarray(values)
    if values.dtype == np.int32:
        return values.astype(np.int64) * NS_PER_DAY
    return values.astype(np.int64, copy=False)


def narrow_int(values: np.ndarray) -> np.ndarray:
    """Store integer keys as int32 when they fit, halving what is held."""
    values = np.asarray(values)
    if values.dtype == np.int32 or values.dtype.kind not in "iu":
        return values
    if values.size == 0 or (values.min() >= _INT32.min and values.max() <= _INT32.max):
        return values.astype(np.int32)
    return values
