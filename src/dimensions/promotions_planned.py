"""Promotion calendar (the Promotions dimension and its category-scope bridge).

A retailer plans promotions a year ahead, so this calendar keeps each holiday's
depth, channel and (for long events) category scope from year to year, places
campaigns at steady annual rates and runs volume and new-customer offers as
year-round programmes. Design and evidence: ``docs/PROMOTION_MODEL_DESIGN.md``.

Every draw comes from a generator keyed on (seed, type, year, sequence), and
counts come from annual rates, so a year's promotions do not depend on how many
other years the run covers. The calendar is planned for whole years, from before
the first date of the data, and then cut to the dates of the data.

Outputs the Promotions table plus a bridge
``PromotionCategoryScope (PromotionKey, CategoryKey)`` with one row per scoped
promotion and category. A promotion with no bridge rows covers all categories.
"""
from __future__ import annotations

import math
from datetime import timedelta
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.defaults import (
    PROMOTION_ALL_COUNTRIES as ALL_COUNTRIES,
    PROMOTION_CATEGORIES as CHANNEL_SCOPES,
    PROMOTION_HOLIDAYS as HOLIDAYS,
    PROMOTION_MAX_DEPTH,
    PROMOTION_PLANNED_TYPE_GROUPS,
    PROMOTION_PROMO_TYPES as PROMO_TYPES,
    PROMOTION_SEASON_MAX_DAYS as SEASON_MAX_DAYS,
    PROMOTION_SEASON_WINDOWS as SEASON_WINDOWS,
)
from src.exceptions import DimensionError, ValidationError

# Non-holiday type groups in a fixed order (the order of keyed type ids).
TYPES: Tuple[str, ...] = (
    "Seasonal", "Clearance", "Limited", "Flash",
    "Volume", "Loyalty", "Bundle", "NewCustomer",
)
TYPE_ID: Dict[str, int] = {t: i + 1 for i, t in enumerate(("Holiday",) + TYPES)}
CONFIG_KEY: Dict[str, str] = {v: k for k, v in PROMOTION_PLANNED_TYPE_GROUPS.items()}

# Placement shapes: (duration days lo, hi exclusive or None, depth lo, hi,
# channel choices). No depth goes above PROMOTION_MAX_DEPTH.
_SHAPE: Dict[str, Tuple[Optional[int], Optional[int], float, float, str]] = {
    "Seasonal": (10, SEASON_MAX_DAYS + 1, 0.05, 0.30, "any"),
    "Clearance": (3, 25, 0.25, 0.40, "any"),
    "Limited": (1, 15, 0.05, 0.35, "any"),
    "Flash": (1, 3, 0.25, 0.40, "store_online"),
    "Volume": (89, None, 0.05, 0.12, "all"),
    "Loyalty": (20, 45, 0.10, 0.25, "store_online"),
    "Bundle": (14, 42, 0.10, 0.20, "any"),
    "NewCustomer": (None, None, 0.10, 0.20, "store_online"),
}
for _type, (_, _, _lo, _hi, _) in _SHAPE.items():
    if not 0 < _lo <= _hi <= PROMOTION_MAX_DEPTH:
        raise ValidationError(f"Promotion type {_type}: depths {_lo}-{_hi} must rise within (0, {PROMOTION_MAX_DEPTH}]")
_CHANNEL_CHOICES = {"any": CHANNEL_SCOPES, "store_online": ["Store", "Online"], "all": ["Region"]}
_NAMES = {
    "Seasonal": "Seasonal Event",  # as a year-round programme; campaigns are named after the season
    "Volume": "Volume Discount",
    "NewCustomer": "New Customer",
    "Clearance": "Clearance",
    "Limited": "Limited Time",
    "Flash": "Flash Sale",
    "Loyalty": "Loyalty Exclusive",
    "Bundle": "Bundle Deal",
}

# Fixed time axis for annual-rate allocation.
EPOCH = pd.Timestamp("2000-01-01")
DAYS_PER_YEAR = 365.2425
# Sub-key for the allocation phase draw.
_ALLOC_KEY = 97
# Tries to place a campaign clear of others with the same name that year.
_PLACE_TRIES = 25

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
# Holiday dates
# ---------------------------------------------------------------------------

def black_friday(year: int) -> pd.Timestamp:
    """The day after the fourth Thursday of November."""
    nov1 = pd.Timestamp(year=year, month=11, day=1)
    return nov1 + timedelta(days=(3 - nov1.weekday()) % 7 + 22)


def easter_sunday(year: int) -> pd.Timestamp:
    """Western Easter (the anonymous Gregorian algorithm)."""
    a, (b, c) = year % 19, divmod(year, 100)
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    n = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * n) // 451
    month, day = divmod(h + n - 7 * m + 114, 31)
    return pd.Timestamp(year=year, month=month, day=day + 1)


def diwali(year: int) -> pd.Timestamp:
    """Diwali: the evening before the last new moon by mid-November.

    The new moon comes from the main terms of Meeus, "Astronomical Algorithms",
    chapter 49. The result is within a day of the published dates.
    """
    latest = pd.Timestamp(year=year, month=11, day=15)
    k = math.floor((latest - pd.Timestamp("2000-01-06")).days / 29.530588861) + 1
    while True:
        sun = math.radians(2.5534 + 29.1053567 * k)
        moon = math.radians(201.5643 + 385.81693528 * k)
        node = math.radians(160.7108 + 390.67050284 * k)
        # Days since 2000-01-01 00:00 UT.
        new_moon = (
            5.59766 + 29.530588861 * k - 0.4072 * math.sin(moon) + 0.17241 * math.sin(sun)
            + 0.01608 * math.sin(2 * moon) + 0.01039 * math.sin(2 * node)
        )
        # Sunset in India is at about 12:30 UT.
        day = pd.Timestamp("2000-01-01") + timedelta(days=math.floor(new_moon - 12.5 / 24))
        if day <= latest:
            return day
        k -= 1


_MOVING_HOLIDAYS = {"black-friday": black_friday, "easter": easter_sunday, "diwali": diwali}


def holiday_date(anchor: str, year: int) -> pd.Timestamp:
    """The day of a holiday in ``year`` (see ``PromotionHoliday.anchor``)."""
    if anchor in _MOVING_HOLIDAYS:
        return _MOVING_HOLIDAYS[anchor](year)
    month, day = map(int, anchor.split("-"))
    return pd.Timestamp(year=year, month=month, day=day)


# ---------------------------------------------------------------------------
# Counts per year
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Placement
# ---------------------------------------------------------------------------

def _whole_year(y: int) -> Tuple[pd.Timestamp, pd.Timestamp]:
    return pd.Timestamp(year=y, month=1, day=1), pd.Timestamp(year=y, month=12, day=31)


def _inside(rng: np.random.Generator, first: pd.Timestamp, last: pd.Timestamp, days: int) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """A random span of ``days`` after its first day, fully inside first..last."""
    start = first + timedelta(days=int(rng.integers(0, (last - first).days - days + 1)))
    return start, start + timedelta(days=days)


def _place(
    t: str, y: int, rng: np.random.Generator, season: Optional[str] = None,
) -> Tuple[str, pd.Timestamp, pd.Timestamp]:
    """Name and dates of one campaign planned in year ``y``."""
    dlo, dhi = _SHAPE[t][:2]
    if t == "Seasonal":
        windows = SEASON_WINDOWS[season]
        (sm, sd), (em, ed) = windows[int(rng.integers(0, len(windows)))]
        first = pd.Timestamp(year=y, month=sm, day=sd)
        last = pd.Timestamp(year=y + 1 if em < sm else y, month=em, day=ed)
        return season, *_inside(rng, first, last, int(rng.integers(dlo, dhi)))
    if t == "Volume":
        start = pd.Timestamp(year=y, month=int(rng.choice([1, 4, 7, 10])), day=1)
        return _NAMES[t], start, start + timedelta(days=89)
    if t == "NewCustomer":
        return _NAMES[t], *_whole_year(y)
    return _NAMES[t], *_inside(rng, *_whole_year(y), int(rng.integers(dlo, dhi)))


def _offer(t: str, rng: np.random.Generator) -> Tuple[float, str]:
    """Depth and channel scope of one campaign."""
    plo, phi, chans = _SHAPE[t][2:]
    depth = float(np.round(rng.uniform(plo, phi), 2))
    return depth, str(rng.choice(_CHANNEL_CHOICES[chans]))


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
    categories: pd.DataFrame,
    countries: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build the planned Promotions table and its category-scope bridge.

    ``categories`` has columns ``CategoryKey`` and ``weight_slow`` (1 / mean
    PopularityScore, used to aim clearance at slow sellers). ``countries`` are
    those of the dataset: a holiday of another country is left out (default: keep
    every holiday). Returns
    ``(promotions, scope)`` where ``scope`` has ``PromotionKey, CategoryKey``.
    """
    if not years or not year_windows:
        raise DimensionError("Promotions: No years provided.")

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

    first_day = min(w[0] for w in year_windows.values())
    last_day = max(w[1] for w in year_windows.values())
    # Plan from two years back: an event of the year before can run into the
    # first one, and its sequence number counts that year's earlier events.
    planned = list(range(min(years) - 2, max(years) + 1))

    rows: List[Tuple[str, str, int, float, str, str, pd.Timestamp, pd.Timestamp, Optional[Tuple[int, ...]]]] = []

    # Holidays: base depth, channel and category scope drawn once per run;
    # small yearly depth jitter, rare channel change and boundary jitter.
    for h, hol in enumerate(HOLIDAYS):
        if countries is not None and hol.country != ALL_COUNTRIES and hol.country not in countries:
            continue
        lo, hi = hol.discount_min, hol.discount_max
        base = keyed_rng(seed, TYPE_ID["Holiday"], h)
        base_depth = lo + (hi - lo) * base.random()
        base_channel = hol.channels[int(base.integers(0, len(hol.channels)))]
        others = [c for c in hol.channels if c != base_channel]
        k = int(category_events.get(hol.name, 0))
        h_scope = None
        if k and 0 < k < len(cat_keys):
            h_scope = tuple(sorted(int(v) for v in base.choice(cat_keys, size=k, replace=False)))
        # A sale before 1 January belongs to the New Year after the last year.
        for y in planned + [max(years) + 1]:
            r = keyed_rng(seed, TYPE_ID["Holiday"], h, y)
            u_depth, u_change, u_alt, u_s, u_e = r.random(5)
            depth = float(np.round(np.clip(base_depth + depth_jitter * (2 * u_depth - 1), lo, hi), 2))
            channel = base_channel
            if others and u_change < channel_change:
                channel = others[int(u_alt * len(others))]
            day = holiday_date(hol.anchor, y)
            s, e = day + timedelta(days=hol.first), day + timedelta(days=hol.last)
            # A sale may start later or end earlier, by at most a quarter of its
            # length. It never misses the holiday or runs into the next sale.
            j = min(boundary_jitter, (e - s).days // 4)
            s_late, e_early = s + timedelta(days=int(round(j * u_s))), e - timedelta(days=int(round(j * u_e)))
            if s <= day <= e:
                s_late, e_early = min(s_late, day), max(e_early, day)
            rows.append(("Holiday", hol.name, y, depth, channel, hol.country, s_late, e_early, h_scope))

    # Campaigns and programmes.
    for t in TYPES:
        tid = TYPE_ID[t]
        if t in programmes:
            # One promotion a year. It keeps one channel scope and base depth per run.
            prog_depth, prog_channel = _offer(t, keyed_rng(seed, tid, 0, 0))
            lo, hi = _SHAPE[t][2:4]
            name = _NAMES[t]
        else:
            per_year = annual_counts(
                float(_get(rates_cfg, CONFIG_KEY[t], 0.0)), planned, {y: _whole_year(y) for y in planned}, seed, tid,
            )
        for y in planned:
            taken: Dict[str, List[Tuple[pd.Timestamp, pd.Timestamp]]] = {}
            seasons = [str(v) for v in keyed_rng(seed, tid, y, 0).permutation(list(SEASON_WINDOWS))]
            for i in range(1 if t in programmes else per_year[y]):
                r = keyed_rng(seed, tid, y, i + 1)
                if t in programmes:
                    s, e = _whole_year(y)
                    depth = float(np.round(np.clip(prog_depth + depth_jitter * (2 * r.random() - 1), lo, hi), 2))
                    channel = prog_channel
                else:
                    depth, channel = _offer(t, r)
                    for _ in range(_PLACE_TRIES):
                        name, s, e = _place(t, y, r, seasons[i % len(seasons)])
                        if all(e < a or b < s for a, b in taken.get(name, ())):
                            break
                    taken.setdefault(name, []).append((s, e))
                scope = None
                if t == "Seasonal":
                    scope = _pick_scope(r, categories, seasonal_k, weighted=False)
                elif t == "Clearance":
                    scope = _pick_scope(r, categories, clearance_k, weighted=True)
                rows.append((t, name, s.year, depth, channel, ALL_COUNTRIES, s, e, scope))

    df = pd.DataFrame(rows, columns=[
        "TypeGroup", "PromotionName", "PromotionYear", "DiscountPct",
        "PromotionCategory", "PromotionCountry", "StartDate", "EndDate", "Scope",
    ])
    df = df.sort_values(["StartDate", "TypeGroup", "PromotionName"], kind="mergesort").reset_index(drop=True)
    df["PromotionType"] = df["TypeGroup"].map(PROMO_TYPES)
    df["PromotionYear"] = df["PromotionYear"].astype(np.int32)
    seq = df.sort_values(["PromotionYear", "TypeGroup", "PromotionName", "StartDate"], kind="mergesort")
    df["PromotionSequence"] = (
        seq.groupby(["PromotionYear", "TypeGroup", "PromotionName"], sort=False).cumcount() + 1
    ).reindex(df.index).astype(np.int32)
    # Keep what runs during the data, cut to its dates.
    df = df[(df["StartDate"] <= last_day) & (df["EndDate"] >= first_day)].reset_index(drop=True)
    df["StartDate"] = df["StartDate"].clip(lower=first_day)
    df["EndDate"] = df["EndDate"].clip(upper=last_day)
    df["PromotionKey"] = np.arange(2, len(df) + 2, dtype=np.int32)
    df["PromotionDescription"] = (
        df["PromotionName"].astype(str) + " " + df["PromotionYear"].astype(str)
        + " #" + df["PromotionSequence"].astype(str)
    )

    scope_rows = [(int(k), int(c)) for k, sc in zip(df["PromotionKey"], df["Scope"]) if sc for c in sc]
    scope = pd.DataFrame(scope_rows, columns=["PromotionKey", "CategoryKey"]).astype(
        {"PromotionKey": np.int32, "CategoryKey": np.int32},
    )

    min_year = min(years)
    sentinel = pd.DataFrame([{
        "PromotionKey": np.int32(1),
        "PromotionName": "No Discount",
        "PromotionDescription": "No Discount",
        "DiscountPct": 0.0,
        "PromotionType": PROMO_TYPES["NoDiscount"],
        "PromotionCategory": "No Discount",
        "PromotionYear": np.int32(min_year),
        "PromotionSequence": np.int32(1),
        "StartDate": first_day,
        "EndDate": last_day,
        "PromotionCountry": ALL_COUNTRIES,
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
        "PromotionSequence", "StartDate", "EndDate", "PromotionCountry",
    ]]
    return final, scope.sort_values(["PromotionKey", "CategoryKey"], kind="mergesort").reset_index(drop=True)


def load_countries(parquet_folder) -> List[str]:
    """Countries of the dataset, from the geography dimension."""
    from pathlib import Path

    path = Path(parquet_folder) / "geography.parquet"
    if not path.exists():
        raise DimensionError("Promotions need the geography dimension (geography.parquet) for country holidays")
    return sorted(pd.read_parquet(path, columns=["Country"])["Country"].dropna().astype(str).unique())


def load_category_weights(parquet_folder) -> pd.DataFrame:
    """Product categories with ``weight_slow`` = 1 / mean PopularityScore.

    Reads the products dimension (generated before promotions). Categories without a popularity score get the mean weight.
    """
    from pathlib import Path

    folder = Path(parquet_folder)
    prod_path = folder / "products.parquet"
    sub_path = folder / "product_subcategory.parquet"
    if not prod_path.exists() or not sub_path.exists():
        raise DimensionError(
            "Promotions need the products dimension "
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
