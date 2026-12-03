"""Planned promotion calendar (``promotions.model: planned_calendar``).

A retailer plans promotions a year ahead, so this calendar keeps each holiday's
depth, channel and (for long events) category scope from year to year, places
campaigns at steady annual rates and runs volume and new-customer offers as
year-round programmes. Design and evidence: ``docs/PROMOTION_MODEL_DESIGN.md``;
reference implementation: ``scripts/realism/promotion_calendar_prototype.py``.

Every draw comes from a generator keyed on (seed, type, year, sequence), so on
the annual basis a year's promotions do not depend on how many other years the
run covers.

Outputs the same Promotions columns as the legacy calendar plus a bridge
``PromotionCategoryScope (PromotionKey, CategoryKey)`` with one row per scoped
promotion and category. A promotion with no bridge rows covers all categories.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.defaults import (
    PROMOTION_CATEGORIES as CHANNEL_SCOPES,
    PROMOTION_HOLIDAYS as HOLIDAYS,
    PROMOTION_PLANNED_TYPE_GROUPS,
    PROMOTION_PROMO_TYPES as PROMO_TYPES,
    PROMOTION_SEASON_WINDOWS as SEASON_WINDOWS,
)
from src.dimensions.promotions import (
    _clamp_to_year_window,
    _mmdd,
    _random_start_date,
    _seasonal_start_date,
)
from src.exceptions import DimensionError

# Non-holiday type groups in a fixed order (the order of keyed type ids).
TYPES: Tuple[str, ...] = (
    "Seasonal", "Clearance", "Limited", "Flash",
    "Volume", "Loyalty", "Bundle", "NewCustomer",
)
TYPE_ID: Dict[str, int] = {t: i + 1 for i, t in enumerate(("Holiday",) + TYPES)}
CONFIG_KEY: Dict[str, str] = {v: k for k, v in PROMOTION_PLANNED_TYPE_GROUPS.items()}

# Legacy placement shapes: (duration days lo, hi exclusive or None, depth lo, hi,
# channel choices). Matches generate_promotions_catalog.
_SHAPE: Dict[str, Tuple[Optional[int], Optional[int], float, float, str]] = {
    "Seasonal": (10, 60, 0.05, 0.30, "any"),
    "Clearance": (3, 25, 0.30, 0.70, "any"),
    "Limited": (1, 15, 0.05, 0.35, "any"),
    "Flash": (1, 3, 0.25, 0.60, "store_online"),
    "Volume": (89, None, 0.05, 0.15, "any"),
    "Loyalty": (20, 45, 0.10, 0.25, "store_online"),
    "Bundle": (14, 42, 0.10, 0.20, "any"),
    "NewCustomer": (None, None, 0.10, 0.20, "store_online"),
}
_NAMES = {
    "Clearance": "Clearance",
    "Limited": "Limited Time",
    "Flash": "Flash Sale",
    "Loyalty": "Loyalty Exclusive",
    "Bundle": "Bundle Deal",
}

# Fixed time axis for annual-rate allocation.
EPOCH = pd.Timestamp("2000-01-01")
DAYS_PER_YEAR = 365.2425
# Sub-key for allocation draws (phase, largest-remainder ties).
_ALLOC_KEY = 97

Windows = Dict[int, Tuple[pd.Timestamp, pd.Timestamp]]


def keyed_rng(seed: int, *keys: int) -> np.random.Generator:
    """Generator keyed on (seed, keys): a draw depends only on its own keys."""
    return np.random.default_rng([int(seed) & 0xFFFF_FFFF, *[int(k) for k in keys]])


def _get(cfg: Any, key: str, default: Any = None) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


# ---------------------------------------------------------------------------
# Counts per year
# ---------------------------------------------------------------------------

def stratify(quotas: np.ndarray, seed: int, type_id: int) -> np.ndarray:
    """Largest-remainder rounding of per-year quotas; ties broken by keyed draws."""
    quotas = np.asarray(quotas, dtype=np.float64)
    base = np.floor(quotas + 1e-9).astype(np.int64)
    extra = int(round(float(quotas.sum()))) - int(base.sum())
    if extra > 0:
        frac = quotas - base
        tie = np.array([keyed_rng(seed, _ALLOC_KEY, type_id, i).random() for i in range(len(quotas))])
        order = np.lexsort((tie, -frac))
        base[order[:extra]] += 1
    return base


def annual_counts(rate: float, years: Sequence[int], windows: Windows, seed: int, type_id: int) -> Dict[int, int]:
    """Per-year counts for an annual rate that do not depend on the horizon.

    Systematic allocation on a fixed time axis: the expected cumulative count
    grows at ``rate`` per year from ``EPOCH``, shifted by a phase drawn once per
    (seed, type). A window gets the number of whole units crossed inside it, so
    a full year gets floor or ceil of the rate and the long-run mean is exact.
    """
    phase = keyed_rng(seed, _ALLOC_KEY, type_id).random()

    def cumulative(ts: pd.Timestamp) -> float:
        return float(rate) * (pd.Timestamp(ts) - EPOCH).days / DAYS_PER_YEAR + phase

    return {
        y: int(np.floor(cumulative(windows[y][1] + timedelta(days=1))) - np.floor(cumulative(windows[y][0])))
        for y in years
    }


def total_counts(total: int, years: Sequence[int], windows: Windows, seed: int, type_id: int) -> Dict[int, int]:
    """Spread a horizon total over years in proportion to each year's days."""
    frac = np.array([
        ((windows[y][1] - windows[y][0]).days + 1) / (366 if y % 4 == 0 else 365) for y in years
    ], dtype=np.float64)
    if frac.sum() <= 0:
        return {y: 0 for y in years}
    quotas = float(total) * frac / frac.sum()
    return dict(zip(years, (int(v) for v in stratify(quotas, seed, type_id))))


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------

def _place(t: str, y: int, rng: np.random.Generator, windows: Windows) -> Tuple[str, pd.Timestamp, pd.Timestamp, float, str]:
    dlo, dhi, plo, phi, chans = _SHAPE[t]
    if t == "Seasonal":
        season = str(rng.choice(list(SEASON_WINDOWS)))
        sm, em = SEASON_WINDOWS[season]
        start = _seasonal_start_date(rng, y, sm, em)
        end = start + timedelta(days=int(rng.integers(dlo, dhi)))
        name = season
    elif t == "Volume":
        start = pd.Timestamp(year=y, month=int(rng.choice([1, 4, 7, 10])), day=1)
        end = start + timedelta(days=89)
        name = "Volume Discount"
    elif t == "NewCustomer":
        start, end = windows[y]
        name = "New Customer"
    else:
        start = _random_start_date(rng, y)
        end = start + timedelta(days=int(rng.integers(dlo, dhi)))
        name = _NAMES[t]
    depth = float(np.round(rng.uniform(plo, phi), 2))
    if chans == "store_online":
        channel = str(rng.choice(["Store", "Online"]))
    else:
        channel = str(rng.choice(CHANNEL_SCOPES))
    return name, start, end, depth, channel


def _pick_scope(rng: np.random.Generator, categories: pd.DataFrame, k: int, weighted: bool) -> Optional[Tuple[int, ...]]:
    """Draw ``k`` categories; ``None`` (all categories) when k covers them all."""
    n = len(categories)
    if k <= 0 or n == 0 or k >= n:
        return None
    keys = categories["CategoryKey"].to_numpy(dtype=np.int64)
    if weighted:
        w = categories["weight_slow"].to_numpy(dtype=np.float64)
        w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
        p = w / w.sum() if w.sum() > 0 else None
    else:
        p = np.ones(n, dtype=np.float64) / n
    return tuple(sorted(int(v) for v in rng.choice(keys, size=k, replace=False, p=p)))


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------

def generate_planned_calendar(
    *,
    years: List[int],
    year_windows: Windows,
    seed: int,
    planned_cfg: Any,
    total_counts_by_type: Dict[str, int],
    categories: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build the planned Promotions table and its category-scope bridge.

    ``categories`` has columns ``CategoryKey`` and ``weight_slow`` (1 / mean
    PopularityScore, used to aim clearance at slow sellers). Returns
    ``(promotions, scope)`` where ``scope`` has ``PromotionKey, CategoryKey``.
    """
    if not years or not year_windows:
        raise DimensionError("Promotions: No years provided.")

    basis = str(_get(planned_cfg, "count_basis") or "").strip().lower()
    if basis not in ("annual", "total"):
        raise DimensionError(
            "Promotions: planned_calendar.count_basis must be 'annual' or 'total'"
        )
    rates_cfg = _get(planned_cfg, "annual_rates")
    programmes = {PROMOTION_PLANNED_TYPE_GROUPS[str(p)] for p in (_get(planned_cfg, "programmes") or [])}
    hol_cfg = _get(planned_cfg, "holidays")
    depth_jitter = float(_get(hol_cfg, "depth_jitter", 0.03))
    channel_change = float(_get(hol_cfg, "channel_change", 0.05))
    boundary_jitter = int(_get(hol_cfg, "boundary_jitter_days", 3))
    category_events = dict(_get(hol_cfg, "category_events", {}) or {})
    scope_cfg = _get(planned_cfg, "scope")
    seasonal_k = int(_get(scope_cfg, "seasonal_categories", 4))
    clearance_k = int(_get(scope_cfg, "clearance_categories", 2))

    categories = categories.sort_values("CategoryKey", kind="mergesort").reset_index(drop=True)
    cat_keys = categories["CategoryKey"].to_numpy(dtype=np.int64)

    rows: List[Tuple[str, str, int, float, str, pd.Timestamp, pd.Timestamp, Optional[Tuple[int, ...]]]] = []

    # Holidays: base depth, channel and category scope drawn once per run;
    # small yearly depth jitter, rare channel change and boundary jitter.
    for h, (name, s_mmdd, e_mmdd, lo, hi) in enumerate(HOLIDAYS):
        base = keyed_rng(seed, TYPE_ID["Holiday"], h)
        base_depth = lo + (hi - lo) * base.random()
        base_channel = CHANNEL_SCOPES[int(base.integers(0, len(CHANNEL_SCOPES)))]
        k = int(category_events.get(name, 0))
        h_scope = None
        if k and 0 < k < len(cat_keys):
            h_scope = tuple(sorted(int(v) for v in base.choice(cat_keys, size=k, replace=False)))
        for y in years:
            r = keyed_rng(seed, TYPE_ID["Holiday"], h, y)
            u_depth, u_change, u_alt, u_s, u_e = r.random(5)
            depth = float(np.round(np.clip(base_depth + depth_jitter * (2 * u_depth - 1), lo, hi), 2))
            channel = base_channel
            if u_change < channel_change:
                others = [c for c in CHANNEL_SCOPES if c != base_channel]
                channel = others[int(u_alt * len(others))]
            s = _mmdd(s_mmdd, y)
            e = _mmdd(e_mmdd, y + 1 if int(e_mmdd[:2]) < s.month else y)
            # Boundary jitter is at most a quarter of the event.
            j = min(boundary_jitter, (e - s).days // 4)
            if j:
                s += timedelta(days=int(round(j * (2 * u_s - 1))))
                e += timedelta(days=int(round(j * (2 * u_e - 1))))
            s, e = _clamp_to_year_window(s, year_windows), _clamp_to_year_window(e, year_windows)
            if s is not None and e is not None and s < e:
                rows.append(("Holiday", name, y, depth, channel, s, e, h_scope))

    # Campaigns and programmes.
    for t in TYPES:
        tid = TYPE_ID[t]
        if t in programmes:
            per_year = {y: 1 for y in years}
        elif basis == "annual":
            per_year = annual_counts(float(_get(rates_cfg, CONFIG_KEY[t], 0.0)), years, year_windows, seed, tid)
        else:
            per_year = total_counts(int(total_counts_by_type.get(t, 0)), years, year_windows, seed, tid)

        if t in programmes:
            # A programme keeps one channel scope and base depth per run.
            _, _, _, prog_depth, prog_channel = _place(t, years[0], keyed_rng(seed, tid, 0, 0), year_windows)
        for y, n in per_year.items():
            for i in range(int(n)):
                r = keyed_rng(seed, tid, y, i + 1)
                name, s, e, depth, channel = _place(t, y, r, year_windows)
                if t in programmes:
                    s, e = year_windows[y]
                    lo, hi = _SHAPE[t][2:4]
                    depth = float(np.round(np.clip(prog_depth + depth_jitter * (2 * r.random() - 1), lo, hi), 2))
                    channel = prog_channel
                s, e = _clamp_to_year_window(s, year_windows), _clamp_to_year_window(e, year_windows)
                if s is None or e is None or not s < e:
                    continue
                scope = None
                if t == "Seasonal":
                    scope = _pick_scope(r, categories, seasonal_k, weighted=False)
                elif t == "Clearance":
                    scope = _pick_scope(r, categories, clearance_k, weighted=True)
                rows.append((t, name, y, depth, channel, s, e, scope))

    df = pd.DataFrame(rows, columns=[
        "TypeGroup", "PromotionName", "PromotionYear", "DiscountPct",
        "PromotionCategory", "StartDate", "EndDate", "Scope",
    ])
    df = df.sort_values(["StartDate", "TypeGroup", "PromotionName"], kind="mergesort").reset_index(drop=True)
    df["PromotionKey"] = np.arange(2, len(df) + 2, dtype=np.int32)
    df["PromotionType"] = df["TypeGroup"].map(PROMO_TYPES)
    df["PromotionYear"] = df["PromotionYear"].astype(np.int32)
    seq = df.sort_values(["PromotionYear", "TypeGroup", "PromotionName", "StartDate"], kind="mergesort")
    df["PromotionSequence"] = (
        seq.groupby(["PromotionYear", "TypeGroup", "PromotionName"], sort=False).cumcount() + 1
    ).reindex(df.index).astype(np.int32)
    df["PromotionDescription"] = (
        df["PromotionName"].astype(str) + " " + df["PromotionYear"].astype(str)
        + " #" + df["PromotionSequence"].astype(str)
    )

    scope_rows = [(int(k), int(c)) for k, sc in zip(df["PromotionKey"], df["Scope"]) if sc for c in sc]
    scope = pd.DataFrame(scope_rows, columns=["PromotionKey", "CategoryKey"]).astype(
        {"PromotionKey": np.int32, "CategoryKey": np.int32},
    )

    min_year, max_year = min(years), max(years)
    sentinel = pd.DataFrame([{
        "PromotionKey": np.int32(1),
        "PromotionName": "No Discount",
        "PromotionDescription": "No Discount",
        "DiscountPct": 0.0,
        "PromotionType": PROMO_TYPES["NoDiscount"],
        "PromotionCategory": "No Discount",
        "PromotionYear": np.int32(min_year),
        "PromotionSequence": np.int32(1),
        "StartDate": pd.Timestamp(year_windows[min_year][0]),
        "EndDate": pd.Timestamp(year_windows[max_year][1]),
    }])
    final = pd.concat([sentinel, df.drop(columns=["TypeGroup", "Scope"])], ignore_index=True)
    final["PromotionKey"] = final["PromotionKey"].astype(np.int32)
    final["PromotionYear"] = final["PromotionYear"].astype(np.int32)
    final["PromotionSequence"] = final["PromotionSequence"].astype(np.int32)
    final["DiscountPct"] = final["DiscountPct"].astype(np.float64)
    final["PromotionLabel"] = [f"PROMO-{k:03d}" for k in final["PromotionKey"]]
    final = final[[
        "PromotionKey", "PromotionLabel", "PromotionName", "PromotionDescription",
        "DiscountPct", "PromotionType", "PromotionCategory", "PromotionYear",
        "PromotionSequence", "StartDate", "EndDate",
    ]]
    return final, scope.sort_values(["PromotionKey", "CategoryKey"], kind="mergesort").reset_index(drop=True)


def load_category_weights(parquet_folder) -> pd.DataFrame:
    """Product categories with ``weight_slow`` = 1 / mean PopularityScore.

    Reads the products dimension (generated before promotions under the
    planned model). Categories without a popularity score get the mean weight.
    """
    from pathlib import Path

    folder = Path(parquet_folder)
    prod_path = folder / "products.parquet"
    sub_path = folder / "product_subcategory.parquet"
    if not prod_path.exists() or not sub_path.exists():
        raise DimensionError(
            "Promotions: the planned_calendar model needs the products dimension "
            "(products.parquet, product_subcategory.parquet) for category scope"
        )
    prod = pd.read_parquet(prod_path, columns=["ProductKey", "SubcategoryKey"])
    sub = pd.read_parquet(sub_path, columns=["SubcategoryKey", "CategoryKey"]).drop_duplicates("SubcategoryKey")
    pk_cat = prod.merge(sub, on="SubcategoryKey", how="inner")[["ProductKey", "CategoryKey"]]
    cats = np.sort(pk_cat["CategoryKey"].dropna().astype(np.int64).unique())
    weight = pd.Series(1.0, index=cats)
    prof_path = folder / "product_profile.parquet"
    if prof_path.exists():
        prof = pd.read_parquet(prof_path, columns=["ProductKey", "PopularityScore"])
        pop = prof.merge(pk_cat, on="ProductKey", how="inner").groupby("CategoryKey")["PopularityScore"].mean()
        pop = pop[pop > 0]
        if not pop.empty:
            w = (1.0 / pop).reindex(cats)
            weight = w.fillna(float(w.mean()))
    return pd.DataFrame({"CategoryKey": cats, "weight_slow": weight.to_numpy(dtype=np.float64)})
