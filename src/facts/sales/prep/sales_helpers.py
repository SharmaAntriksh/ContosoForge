"""Leaf helpers shared across the sales-fact modules.

Low-level, dependency-free (stdlib + numpy + pandas + a couple of stable ``src``
utilities) helpers used by the dimension loaders, correlation lookups, output
assembler, and the ``generate_sales_fact`` orchestrator. Kept in a leaf module so
every sales sub-module can import them without importing ``sales.py`` (which would
create an import cycle).
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.exceptions import SalesError
from src.defaults import (
    ONLINE_SALES_REP_ROLE,
    SALES_BLACK_FRIDAY_LIFTS,
    SALES_CHRISTMAS_PEAK_LIFT,
    SALES_FIXED_DAY_LIFTS,
)
from src.utils.config_helpers import int_or as _int_or


def _as_np(x, dtype=None) -> np.ndarray:
    """Works for pandas Series/Index AND for already-materialized numpy arrays."""
    return np.asarray(x, dtype=dtype)


def ensure_dir(path: Union[str, Path]) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def load_parquet_column(path: Union[str, Path], col: str) -> np.ndarray:
    """
    Load a single parquet column as a numpy array.
    """
    s = pd.read_parquet(str(path), columns=[col])[col]
    return _as_np(s)


def load_parquet_df(path: Union[str, Path], cols: Optional[Sequence[str]] = None) -> pd.DataFrame:
    return pd.read_parquet(str(path), columns=list(cols) if cols is not None else None)


def _cfg_get(cfg: Any, path: Sequence[str], default: Any = None) -> Any:
    cur = cfg
    for k in path:
        if not isinstance(cur, Mapping):
            return default
        # Prefer attribute access (Pydantic models) over dict access
        if hasattr(cur, k):
            cur = getattr(cur, k)
        elif isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


def resolve_salesperson_roles(cfg: Any) -> list:
    """Single source of truth for which ``RoleAtStore`` values count as salespeople.

    Prefers an explicit ``sales.salesperson_roles`` list; otherwise falls back to
    the employees dimension's ``primary_sales_role`` plus the online rep role. Both
    the coverage preflight and the sales dimension loader call this so they can
    never disagree on the eligible set (which would desync coverage checks from the
    bridge filter).
    """
    roles = _cfg_get(cfg, ["sales", "salesperson_roles"], None)
    if isinstance(roles, list) and roles:
        return list(roles)
    primary = _cfg_get(cfg, ["employees", "store_assignments", "primary_sales_role"], None)
    return [str(primary or "Sales Associate"), ONLINE_SALES_REP_ROLE]


def _apply_cfg_default(current: Any, default: Any, cfg_value: Any) -> Any:
    """
    Treat cfg as source-of-truth defaults when call-site leaves args at their defaults.
    """
    if cfg_value is None:
        return current
    return cfg_value if current == default else current


def _normalize_seasonal_spikes(spikes: Any) -> dict:
    """Collapse a seasonal-spikes config into a ``{month: boost}`` map.

    The config can carry two shapes: a list of plain dicts (the fallback defaults
    or unresolved raw config) or a list of ``SeasonalSpikeConfig`` models (after
    trend-preset resolution). Both are ``Mapping`` — ``_Base`` is registered as one
    — so a single ``.get()`` reads either shape without an ``isinstance(dict)``
    fork. Entries missing month/boost, or with a month outside 1..12, are dropped,
    matching the historical inline loop exactly (the ``getattr`` branch is a
    preserved no-op guard for any non-``Mapping`` entry, which real inputs never are).
    """
    out: dict = {}
    for entry in spikes or ():
        mo = entry.get("month") if isinstance(entry, Mapping) else getattr(entry, "month", None)
        bo = entry.get("boost") if isinstance(entry, Mapping) else getattr(entry, "boost", None)
        if mo is not None and bo is not None and 1 <= int(mo) <= 12:
            out[int(mo)] = float(bo)
    return out


def _normalize_dt_any(x) -> Union[pd.Series, pd.DatetimeIndex]:
    """
    Normalize date-like inputs to midnight.
    Handles Series (has .dt) and DatetimeIndex (has .normalize()).
    """
    dt = pd.to_datetime(x, errors="coerce")
    return dt.dt.normalize() if hasattr(dt, "dt") else dt.normalize()


def calendar_day_lifts(dates: pd.DatetimeIndex) -> np.ndarray:
    """How busy each day is compared with a normal day: above 1 around Black
    Friday and before Christmas, below 1 on Christmas Day and New Year's Day."""
    lift = np.ones(len(dates), dtype=np.float64)
    month, day = _as_np(dates.month), _as_np(dates.day)
    for (m, d), factor in SALES_FIXED_DAY_LIFTS.items():
        lift[(month == m) & (day == d)] = factor
    advent = (month == 12) & (day <= 23)
    lift[advent] = 1.0 + (SALES_CHRISTMAS_PEAK_LIFT - 1.0) * (day[advent] - 1) / 22.0

    days = dates.to_numpy("datetime64[D]")
    for year in np.unique(dates.year):
        # The day after the fourth Thursday of November.
        black_friday = np.busday_offset(f"{year}-11", 3, roll="forward", weekmask="Thu") + 1
        for offset, factor in SALES_BLACK_FRIDAY_LIFTS.items():
            lift[days == black_friday + offset] *= factor
    return lift


def build_weighted_date_pool(start: str, end: str, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a weighted daily date pool with realistic seasonality.
    Returns:
      date_pool: datetime64[D] array
      date_prob: normalized probabilities
    """
    rng = np.random.default_rng(_int_or(seed, 42))

    dates = pd.date_range(start, end, freq="D")
    n = len(dates)
    if n <= 0:
        raise SalesError("Date range produced an empty pool")

    weekdays = _as_np(dates.weekday)

    # Weekday effect (0=Mon..6=Sun) — within-month date distribution only.
    # Retail-typical pattern: midweek soft, Friday strong, weekend peaks.
    # Growth and the season of whole months come from macro_demand in models.yaml.
    weekday_w = np.array([0.85, 0.85, 0.90, 0.95, 1.10, 1.20, 1.15], dtype=np.float64)
    wdw = weekday_w[weekdays]

    noise = rng.uniform(0.98, 1.02, size=n).astype(np.float64)

    weights = wdw * noise * calendar_day_lifts(dates)
    weights /= weights.sum()
    # Clamp last element to prevent FP rounding from leaving sum != 1.0,
    # which causes searchsorted out-of-bounds (CLAUDE.md gotcha #16).
    # max(0, ...) guards against FP overshoot making it negative.
    weights[-1] = max(0.0, 1.0 - weights[:-1].sum())

    return dates.to_numpy("datetime64[D]"), weights


def _normalize_nullable_int_month(arr: Any, n: int) -> np.ndarray:
    """
    Normalize CustomerEndMonth into int64 with -1 meaning "no end".
    """
    if arr is None:
        return np.full(n, -1, dtype=np.int64)

    s = pd.Series(arr)
    v = pd.to_numeric(s, errors="coerce").fillna(-1).astype("int64").to_numpy(copy=True)
    v[v < 0] = -1
    if v.shape[0] != n:
        v = np.resize(v, n)
    return v


_CSV_COPY_BUF = 1 << 22  # 4 MiB block size for byte-level CSV concatenation
