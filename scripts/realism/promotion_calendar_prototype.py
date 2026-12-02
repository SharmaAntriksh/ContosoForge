"""Prototype promotion calendars and assignment rules on a run's sales lines (roadmap Phase 4a).

Usage (from the repo root):
    python scripts/realism/promotion_calendar_prototype.py --build --set defaults.seed=42 --label reference --out-dir docs/realism/results
    python scripts/realism/promotion_calendar_prototype.py --run-dir <isolated run> --label <label> --out-dir <dir>
    python scripts/realism/promotion_calendar_prototype.py ... --only LEG K4 --seeds 42 1 2
    python scripts/realism/promotion_calendar_prototype.py --build ... --downstream-check

Evidence for the promotion design document, not generator code. The run's
sales lines (order, date, channel, customer, product, quantity, list price and
cost) are kept; only promotions are replaced. For every variant and promotion
seed the tool builds a promotions calendar, assigns at most one promotion per
order and recomputes the discount:

* ``LEG`` regenerates the legacy calendar with the unmodified
  ``generate_promotions_catalog`` (the configured counts, the given seed) and
  assigns with the legacy rule: salience-weighted pick among active promotions
  that pass the channel and audience filters.
* ``K*`` variants use a planned calendar: each holiday draws a base depth and
  channel scope once per run, with optional yearly depth jitter, channel change
  and duration jitter; non-holiday promotions are placed per year by
  largest-remainder allocation of a total over the horizon (``total`` basis)
  or by systematic allocation of annual rates on a fixed time axis (``annual``
  basis). Every draw is keyed on (seed, type, year, sequence), so on the
  annual basis a year's promotions do not depend on how many other years there
  are.
* ``R*`` variants change the assignment rule on the planned calendar:
  precedence tiers, deepest offer wins, redemption probabilities and order
  conditions for coupon-like types, and category scope for seasonal and
  clearance promotions.
* ``P*`` variants run Volume and New Customer as always-on programmes (one
  full-year promotion per year with a channel scope and base depth drawn once
  per run), tune the holiday channel-change rate, and treat the long holidays
  (Back-to-School, Diwali) as category events. ``P8`` is the recommended model.

PromotionKey stays an order-level column (it is on OrderHeader in the
``sales_order`` output): each order gets at most one promotion, picked with
``hash_u01`` keyed on ``OrderNumber``. A category-scoped promotion is eligible
when at least one line is in scope; lines outside the scope keep the order's
key and get no discount. The realized discount
per unit is ``min(DiscountPct, max_pct_of_price) * UnitPrice``, capped to keep
one cent of margin and floored to the appearance step, as in ``build_prices``.

Validation rows: ``PUB`` is the published run; ``PUBF`` applies the discount
formula to the published PromotionKey (checks the formula); ``LEG`` on the
run's own promotions seed checks the assignment replay. Across promotion seeds,
``LEG`` is compared with the stored sensitivity-matrix P group.

``--downstream-check`` rewrites the run's promotions file twice (holiday depth
held at its first year: the draw count is unchanged; holiday channel held as
well: the draw count changes), reruns only sales each time and reports which
published columns of every fact changed.

Writes <out-dir>/promotion_calendar_prototype_<label>.csv (one row per variant,
summarized over seeds), ``_seeds.csv`` (variant x seed) and ``_years.csv``
(variant x seed x year), plus ``_downstream.csv`` with ``--downstream-check``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.realism.common import (  # noqa: E402
    check_work_dir, default_work_root, packaged_run, parse_sets, remove_run_dir, run_isolated,
)
from src.defaults import (  # noqa: E402
    PROMOTION_CATEGORIES, PROMOTION_HOLIDAYS, PROMOTION_PROMO_TYPES, PROMOTION_SEASON_WINDOWS,
)
from src.dimensions.promotions import (  # noqa: E402
    _build_year_windows, _clamp_to_year_window, _mmdd, _random_start_date, _seasonal_start_date,
    generate_promotions_catalog,
)
from src.utils.hashing import hash_u01  # noqa: E402

NO_DISCOUNT_KEY = 1
MAX_PCT_OF_PRICE = 0.40          # models.pricing.markdown.max_pct_of_price
DISCOUNT_BAND_MAX = np.array([10.0, 50.0, 200.0, 1000.0, 1e18])   # models.pricing.appearance.discount
DISCOUNT_STEPS = np.array([1.0, 5.0, 10.0, 25.0, 50.0])
SALIENCE_BETA = 3.0              # models.promotions.beta
SALIENCE_MAX_RATIO = 12.0        # models.promotions.max_weight_ratio
PICK_SALT = 0x5EED_0F_A1
REDEEM_SALT = 0x5EED_0F_B2
DEFAULT_SEEDS = (42, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
REFERENCE_YEARS = 5              # horizon the legacy reference counts were tuned for
EPOCH = pd.Timestamp("2000-01-01")   # fixed time axis for annual-rate allocation
DAYS_PER_YEAR = 365.2425

TYPE_OF = {v: k for k, v in PROMOTION_PROMO_TYPES.items()}
TYPES = ("Seasonal", "Clearance", "Limited", "Flash", "Volume", "Loyalty", "Bundle", "NewCustomer")
TYPE_ID = {t: i + 1 for i, t in enumerate(("Holiday",) + TYPES)}
CONFIG_KEY = {"Seasonal": "seasonal", "Clearance": "clearance", "Limited": "limited", "Flash": "flash",
              "Volume": "volume", "Loyalty": "loyalty", "Bundle": "bundle", "NewCustomer": "new_customer"}
# Legacy placement: (duration days lo, hi exclusive or None for fixed, depth lo, hi, channel choices)
LEGACY_SHAPE = {
    "Seasonal": (10, 60, 0.05, 0.30, "any"),
    "Clearance": (3, 25, 0.30, 0.70, "any"),
    "Limited": (1, 15, 0.05, 0.35, "any"),
    "Flash": (1, 3, 0.25, 0.60, "store_online"),
    "Volume": (89, None, 0.05, 0.15, "any"),
    "Loyalty": (20, 45, 0.10, 0.25, "store_online"),
    "Bundle": (14, 42, 0.10, 0.20, "any"),
    "NewCustomer": (None, None, 0.10, 0.20, "store_online"),
}
CHANNEL_GROUP = {"Region": 0, "Store": 1, "Online": 2}
ROW_CHANNEL = {"Physical": 1, "Digital": 2, "Business": 3, "Assisted": 4}
EVENT_TIERS = {"Holiday": 3, "Flash": 3, "Clearance": 2, "Seasonal": 2, "Limited": 2,
               "Volume": 1, "Bundle": 1, "Loyalty": 1, "NewCustomer": 1}


def keyed_rng(seed: int, *keys: int) -> np.random.Generator:
    """Generator keyed on (seed, keys): a draw depends only on its own keys."""
    return np.random.default_rng([int(seed) & 0xFFFF_FFFF, *[int(k) for k in keys]])


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Calendar:
    kind: str = "planned"                  # legacy | planned
    depth_jitter: float = 0.0              # +/- fraction points around the run's base depth
    channel_change: float = 0.0            # yearly probability a holiday changes channel scope
    duration_jitter: int = 0               # +/- days on each holiday boundary
    basis: str = "annual"                  # legacy (random year) | total | annual
    annual_rates: tuple = ()               # ((type, rate), ...); default: reference counts / 5
    always_on: tuple = ()                  # types run as one full-year programme per year
    persistent_programmes: bool = True     # programme channel scope drawn once per run
    holiday_scope: tuple = ()              # ((holiday name, categories), ...) for category events
    seasonal_scope: int = 0                # categories per seasonal promotion (0 = all)
    clearance_scope: int = 0               # categories per clearance promotion, slow categories first


@dataclass(frozen=True)
class Rule:
    precedence: str = "salience"           # salience | tiers | deepest
    redemption: tuple = ()                 # ((type, probability), ...)
    min_units: tuple = ()                  # ((type, order units), ...)
    min_lines: tuple = ()                  # ((type, order lines), ...)


@dataclass(frozen=True)
class Variant:
    code: str
    label: str
    calendar: Calendar
    rule: Rule = field(default_factory=Rule)


PLANNED = Calendar(depth_jitter=0.03, channel_change=0.15, duration_jitter=3)
COUPONS = Rule(precedence="tiers", redemption=(("Loyalty", 0.5), ("NewCustomer", 0.7)),
               min_units=(("Volume", 6),), min_lines=(("Bundle", 2),))
PROGRAMMES = replace(PLANNED, always_on=("Volume", "NewCustomer"))
RECOMMENDED_CAL = replace(PROGRAMMES, channel_change=0.05, seasonal_scope=4, clearance_scope=2,
                          holiday_scope=(("Back-to-School", 4), ("Diwali", 4)))
RECOMMENDED_RULE = replace(COUPONS, min_units=(("Volume", 10),))

VARIANTS = [
    Variant("LEG", "legacy calendar, salience pick", Calendar(kind="legacy")),
    Variant("K1", "persistent holidays, no yearly variation; legacy non-holiday placement",
            Calendar(basis="legacy")),
    Variant("K2", "K1 + depth +/-3 pts, channel change 15%, duration +/-3 d",
            replace(PLANNED, basis="legacy")),
    Variant("K3", "K2 + non-holiday totals stratified across years", replace(PLANNED, basis="total")),
    Variant("K4", "K2 + annual rates (reference counts / 5), systematic allocation", PLANNED),
    Variant("K4a", "K4 with depth +/-2 pts, channel change 10%",
            replace(PLANNED, depth_jitter=0.02, channel_change=0.10)),
    Variant("K4b", "K4 with depth +/-5 pts, channel change 25%",
            replace(PLANNED, depth_jitter=0.05, channel_change=0.25)),
    Variant("K4c", "K4 without yearly variation", replace(PLANNED, depth_jitter=0.0, channel_change=0.0,
                                                          duration_jitter=0)),
    Variant("K5", "K4 + new-customer offer always on", replace(PLANNED, always_on=("NewCustomer",))),
    Variant("R1", "K4 + precedence tiers (events > campaigns > targeted)", PLANNED, Rule(precedence="tiers")),
    Variant("R2", "K4 + deepest eligible offer wins", PLANNED, Rule(precedence="deepest")),
    Variant("R3", "R1 + redemption (loyalty 0.5, new customer 0.7), volume >= 6 units, bundle >= 2 lines",
            PLANNED, COUPONS),
    Variant("R4", "R3 + seasonal scope 4 categories, clearance 2 slow categories",
            replace(PLANNED, seasonal_scope=4, clearance_scope=2), COUPONS),
    Variant("R5", "R4 + new-customer offer always on",
            replace(PLANNED, seasonal_scope=4, clearance_scope=2, always_on=("NewCustomer",)), COUPONS),
    Variant("P1", "R3 + volume and new-customer offers as always-on programmes (volume >= 10 units)",
            PROGRAMMES, replace(COUPONS, min_units=(("Volume", 10),))),
    Variant("P2", "P1 + seasonal scope 4 categories, clearance 2 slow categories",
            replace(PROGRAMMES, seasonal_scope=4, clearance_scope=2), replace(COUPONS, min_units=(("Volume", 10),))),
    Variant("P3", "P2 with volume >= 15 units",
            replace(PROGRAMMES, seasonal_scope=4, clearance_scope=2), replace(COUPONS, min_units=(("Volume", 15),))),
    Variant("P4", "P2 with salience pick instead of precedence tiers",
            replace(PROGRAMMES, seasonal_scope=4, clearance_scope=2),
            replace(COUPONS, precedence="salience", min_units=(("Volume", 10),))),
    Variant("P5", "P2 with holiday channel change 5%",
            replace(PROGRAMMES, seasonal_scope=4, clearance_scope=2, channel_change=0.05),
            replace(COUPONS, min_units=(("Volume", 10),))),
    Variant("P6", "P2 without holiday channel change",
            replace(PROGRAMMES, seasonal_scope=4, clearance_scope=2, channel_change=0.0),
            replace(COUPONS, min_units=(("Volume", 10),))),
    Variant("P7", "P5 with programme channel redrawn each year",
            replace(PROGRAMMES, seasonal_scope=4, clearance_scope=2, channel_change=0.05,
                    persistent_programmes=False),
            replace(COUPONS, min_units=(("Volume", 10),))),
    Variant("P8", "P5 + Back-to-School and Diwali as 4-category events",
            RECOMMENDED_CAL, RECOMMENDED_RULE),
    Variant("P9", "P8 without holiday channel change", replace(RECOMMENDED_CAL, channel_change=0.0),
            RECOMMENDED_RULE),
    Variant("P10", "P8 with salience pick instead of precedence tiers", RECOMMENDED_CAL,
            replace(RECOMMENDED_RULE, precedence="salience")),
    Variant("P11", "P8 on total basis (legacy counts stratified across the horizon)",
            replace(RECOMMENDED_CAL, basis="total"), RECOMMENDED_RULE),
]


# ---------------------------------------------------------------------------
# Calendars
# ---------------------------------------------------------------------------

def legacy_calendar(years, windows, counts: dict, seed: int) -> pd.DataFrame:
    df = generate_promotions_catalog(years=years, year_windows=windows, seed=seed,
                                     **{f"num_{CONFIG_KEY[t]}": int(counts[t]) for t in TYPES})
    df["TypeGroup"] = df.PromotionType.map(TYPE_OF)
    df["Scope"] = None
    return df


def stratify(quotas: np.ndarray, seed: int, type_id: int) -> np.ndarray:
    """Largest-remainder rounding of per-year quotas; ties broken by keyed draws."""
    base = np.floor(quotas + 1e-9).astype(int)
    extra = int(round(quotas.sum())) - int(base.sum())
    if extra > 0:
        frac = quotas - base
        tie = np.array([keyed_rng(seed, 97, type_id, i).random() for i in range(len(quotas))])
        order = np.lexsort((tie, -frac))
        base[order[:extra]] += 1
    return base


def annual_counts(rate: float, years, windows, seed: int, type_id: int) -> dict:
    """Per-year counts for an annual rate that do not depend on the horizon.

    Systematic allocation on a fixed time axis: the expected cumulative count is
    ``rate`` per year since ``EPOCH``, shifted by a phase drawn once per (seed,
    type). A window's count is the number of whole units the shifted cumulative
    count crosses inside it, so a full year gets floor(rate) or ceil(rate), the
    long-run mean is exactly ``rate``, and a year's count depends only on its
    own window.
    """
    phase = keyed_rng(seed, 97, type_id).random()

    def cumulative(ts) -> float:
        return rate * (pd.Timestamp(ts) - EPOCH).days / DAYS_PER_YEAR + phase

    return {y: int(np.floor(cumulative(windows[y][1] + timedelta(days=1))) - np.floor(cumulative(windows[y][0])))
            for y in years}


def year_counts(cal: Calendar, t: str, years, windows, counts: dict, rates: dict, seed: int) -> dict:
    if cal.basis == "annual":
        return annual_counts(rates[t], years, windows, seed, TYPE_ID[t])
    frac = np.array([((windows[y][1] - windows[y][0]).days + 1) / (366 if y % 4 == 0 else 365) for y in years])
    return dict(zip(years, stratify(counts[t] * frac / frac.sum(), seed, TYPE_ID[t])))


def place(t: str, y: int, rng: np.random.Generator, windows) -> tuple:
    dlo, dhi, plo, phi, chans = LEGACY_SHAPE[t]
    if t == "Seasonal":
        season = str(rng.choice(list(PROMOTION_SEASON_WINDOWS)))
        sm, em = PROMOTION_SEASON_WINDOWS[season]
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
        name = {"Clearance": "Clearance", "Limited": "Limited Time", "Flash": "Flash Sale",
                "Loyalty": "Loyalty Exclusive", "Bundle": "Bundle Deal"}[t]
    depth = float(np.round(rng.uniform(plo, phi), 2))
    cat = str(rng.choice(["Store", "Online"])) if chans == "store_online" else str(rng.choice(PROMOTION_CATEGORIES))
    return name, start, end, depth, cat


def planned_calendar(cal: Calendar, years, windows, counts: dict, seed: int,
                     categories: pd.DataFrame) -> pd.DataFrame:
    rates = dict(cal.annual_rates) or {t: counts[t] / REFERENCE_YEARS for t in TYPES}
    rows = []
    for h, (name, s_mmdd, e_mmdd, lo, hi) in enumerate(PROMOTION_HOLIDAYS):
        base = keyed_rng(seed, TYPE_ID["Holiday"], h)
        base_depth = lo + (hi - lo) * base.random()
        base_cat = PROMOTION_CATEGORIES[int(base.integers(0, len(PROMOTION_CATEGORIES)))]
        k = dict(cal.holiday_scope).get(name, 0)
        h_scope = (tuple(sorted(base.choice(categories.CategoryKey.to_numpy(), size=k, replace=False).tolist()))
                   if k else None)
        for y in years:
            r = keyed_rng(seed, TYPE_ID["Holiday"], h, y)
            u_depth, u_change, u_alt, u_s, u_e = r.random(5)
            depth = float(np.round(np.clip(base_depth + cal.depth_jitter * (2 * u_depth - 1), lo, hi), 2))
            cat = base_cat
            if u_change < cal.channel_change:
                others = [c for c in PROMOTION_CATEGORIES if c != base_cat]
                cat = others[int(u_alt * len(others))]
            s = _mmdd(s_mmdd, y)
            e = _mmdd(e_mmdd, y + 1 if int(e_mmdd[:2]) < s.month else y)
            # Boundary jitter is at most a quarter of the event, so short events keep their shape.
            j = min(cal.duration_jitter, (e - s).days // 4)
            if j:
                s += timedelta(days=int(round(j * (2 * u_s - 1))))
                e += timedelta(days=int(round(j * (2 * u_e - 1))))
            s, e = _clamp_to_year_window(s, windows), _clamp_to_year_window(e, windows)
            if s < e:
                rows.append(("Holiday", name, y, depth, cat, s, e, h_scope))
    for t in TYPES:
        if t in cal.always_on:
            per_year = {y: 1 for y in years}
        elif cal.basis == "legacy":
            per_year = {y: 0 for y in years}
            for i in range(int(counts[t])):
                y = years[int(keyed_rng(seed, TYPE_ID[t], 0, i).integers(0, len(years)))]
                per_year[y] += 1
        else:
            per_year = year_counts(cal, t, years, windows, counts, rates, seed)
        for y, n in per_year.items():
            for i in range(int(n)):
                r = keyed_rng(seed, TYPE_ID[t], y, i + 1)
                name, s, e, depth, cat = place(t, y, r, windows)
                if t in cal.always_on:
                    # A programme keeps one channel scope and base depth per run.
                    _, _, _, base_depth, base_cat = place(t, years[0], keyed_rng(seed, TYPE_ID[t], 0, 0), windows)
                    s, e = windows[y]
                    lo, hi = LEGACY_SHAPE[t][2:4]
                    depth = float(np.round(np.clip(base_depth + cal.depth_jitter * (2 * r.random() - 1), lo, hi), 2))
                    cat = base_cat if cal.persistent_programmes else cat
                s, e = _clamp_to_year_window(s, windows), _clamp_to_year_window(e, windows)
                if not s < e:
                    continue
                scope = None
                k = cal.seasonal_scope if t == "Seasonal" else cal.clearance_scope if t == "Clearance" else 0
                if k:
                    w = categories.weight_slow.to_numpy() if t == "Clearance" else np.ones(len(categories))
                    scope = tuple(sorted(r.choice(categories.CategoryKey.to_numpy(), size=k, replace=False,
                                                  p=w / w.sum()).tolist()))
                rows.append((t, name, y, depth, cat, s, e, scope))
    df = pd.DataFrame(rows, columns=["TypeGroup", "PromotionName", "PromotionYear", "DiscountPct",
                                     "PromotionCategory", "StartDate", "EndDate", "Scope"])
    df = df.sort_values(["StartDate", "TypeGroup", "PromotionName"], kind="mergesort").reset_index(drop=True)
    df["PromotionKey"] = np.arange(2, len(df) + 2, dtype=np.int32)
    df["PromotionType"] = df.TypeGroup.map(PROMOTION_PROMO_TYPES)
    sentinel = pd.DataFrame([{"PromotionKey": NO_DISCOUNT_KEY, "TypeGroup": "NoDiscount",
                              "PromotionName": "No Discount", "PromotionType": PROMOTION_PROMO_TYPES["NoDiscount"],
                              "PromotionYear": years[0], "DiscountPct": 0.0, "PromotionCategory": "No Discount",
                              "StartDate": windows[years[0]][0], "EndDate": windows[years[-1]][1],
                              "Scope": None}])
    return pd.concat([sentinel, df], ignore_index=True)


def build_calendar(v: Variant, years, windows, counts, seed, categories) -> pd.DataFrame:
    if v.calendar.kind == "legacy":
        return legacy_calendar(years, windows, counts, seed)
    return planned_calendar(v.calendar, years, windows, counts, seed, categories)


# ---------------------------------------------------------------------------
# Sales lines
# ---------------------------------------------------------------------------

@dataclass
class Lines:
    order: np.ndarray          # OrderNumber per line
    day: np.ndarray            # order date, epoch days
    year: np.ndarray
    chan: np.ndarray           # 0 unknown, 1 physical, 2 digital, 3 business, 4 assisted
    loyal: np.ndarray
    new: np.ndarray
    cat: np.ndarray            # CategoryKey
    order_units: np.ndarray
    order_lines: np.ndarray
    qty: np.ndarray
    up: np.ndarray
    uc: np.ndarray
    pub_key: np.ndarray
    pub_disc: np.ndarray


def load_lines(final: Path):
    D, F = final / "dimensions", final / "facts"
    s = pd.read_parquet(F / "sales.parquet", columns=[
        "OrderNumber", "CustomerKey", "ProductKey", "ChannelKey", "OrderDate", "Quantity",
        "UnitPrice", "UnitCost", "DiscountAmount", "PromotionKey"])
    s = s.sort_values("OrderNumber", kind="mergesort").reset_index(drop=True)   # orders contiguous
    cust = pd.read_parquet(D / "customers.parquet", columns=[
        "CustomerKey", "CustomerID", "IsCurrent", "LoyaltyTierKey", "EffectiveStartDate"])
    first_start = pd.to_datetime(cust.groupby("CustomerID").EffectiveStartDate.min())
    tier_now = cust[cust.IsCurrent.astype(bool)].set_index("CustomerID").LoyaltyTierKey
    by_key = cust.set_index("CustomerKey").CustomerID
    cid = s.CustomerKey.map(by_key)
    start = cid.map(first_start)
    deadline = start + pd.DateOffset(months=3)
    od = pd.to_datetime(s.OrderDate)
    chans = pd.read_parquet(D / "channels.parquet", columns=["ChannelKey", "ChannelGroup"])
    chan_type = chans.set_index("ChannelKey").ChannelGroup.astype(str).map(ROW_CHANNEL).fillna(0)
    prod = pd.read_parquet(D / "products.parquet", columns=["ProductKey", "SubcategoryKey"])
    sub = pd.read_parquet(D / "product_subcategory.parquet", columns=["SubcategoryKey", "CategoryKey"])
    pk_cat = prod.merge(sub, on="SubcategoryKey").set_index("ProductKey").CategoryKey
    g = s.groupby("OrderNumber")
    lines = Lines(
        order=s.OrderNumber.to_numpy(np.int64),
        day=od.to_numpy("datetime64[D]").astype(np.int64),
        year=od.dt.year.to_numpy(),
        chan=s.ChannelKey.map(chan_type).fillna(0).to_numpy(np.int8),
        loyal=(cid.map(tier_now).fillna(0) > 0).to_numpy(),
        new=((od >= start) & (od <= deadline)).to_numpy(),
        cat=s.ProductKey.map(pk_cat).to_numpy(np.int64),
        order_units=g.Quantity.transform("sum").to_numpy(),
        order_lines=g.Quantity.transform("size").to_numpy(),
        qty=s.Quantity.to_numpy(np.float64),
        up=s.UnitPrice.to_numpy(np.float64),
        uc=s.UnitCost.to_numpy(np.float64),
        pub_key=s.PromotionKey.to_numpy(np.int64),
        pub_disc=s.DiscountAmount.to_numpy(np.float64),
    )
    prof = pd.read_parquet(D / "product_profile.parquet", columns=["ProductKey", "PopularityScore"])
    pop = prof.assign(CategoryKey=prof.ProductKey.map(pk_cat)).groupby("CategoryKey").PopularityScore.mean()
    categories = pd.DataFrame({"CategoryKey": pop.index.astype(np.int64), "weight_slow": 1.0 / pop.to_numpy()})
    margin = {
        "products": pd.read_parquet(D / "products.parquet", columns=["ProductKey", "SubcategoryKey"]),
        "subcategory": sub,
        "category": pd.read_parquet(D / "product_category.parquet", columns=["CategoryKey", "TargetGrossMarginPct"]),
        "product_key": s.ProductKey.to_numpy(),
    }
    return lines, categories, margin


# ---------------------------------------------------------------------------
# Assignment and discount
# ---------------------------------------------------------------------------

def promo_arrays(cal: pd.DataFrame, rule: Rule) -> dict:
    p = cal[cal.PromotionKey != NO_DISCOUNT_KEY].reset_index(drop=True)
    tg = p.TypeGroup.to_numpy()
    pct = p.DiscountPct.to_numpy(np.float64)
    sal = np.exp(SALIENCE_BETA * np.clip(pct, 0, 1))
    sal = np.maximum(sal, max(sal.max(), 1.0) / SALIENCE_MAX_RATIO)
    red, mu, ml = dict(rule.redemption), dict(rule.min_units), dict(rule.min_lines)
    return {
        "key": p.PromotionKey.to_numpy(np.int64),
        "start": pd.to_datetime(p.StartDate).to_numpy("datetime64[D]").astype(np.int64),
        "end": pd.to_datetime(p.EndDate).to_numpy("datetime64[D]").astype(np.int64),
        "chan": p.PromotionCategory.map(CHANNEL_GROUP).fillna(0).to_numpy(np.int8),
        "aud": np.select([tg == "Loyalty", tg == "NewCustomer"], [1, 2], 0),
        "pct": pct, "sal": sal, "type": tg,
        "tier": np.array([EVENT_TIERS[t] for t in tg]),
        "redeem": np.array([red.get(t, 1.0) for t in tg]),
        "min_units": np.array([mu.get(t, 0) for t in tg]),
        "min_lines": np.array([ml.get(t, 0) for t in tg]),
        "scope": list(p.Scope) if "Scope" in p else [None] * len(p),
    }


def assign(lines: Lines, cal: pd.DataFrame, rule: Rule, chunk_orders: int = 50_000):
    """One promotion per order (PromotionKey is an order-header column).

    An order is eligible for a promotion when it is active on the order date,
    the channel and audience filters pass, the order conditions hold, the
    customer redeems it (coupon-like types) and at least one line is in its
    product scope. Returns the per-line key, a per-line in-scope mask (lines
    outside the chosen promotion's scope keep the key but get no discount) and
    the share of orders with more than one eligible promotion.
    """
    P = promo_arrays(cal, rule)
    n = len(lines.order)
    keys = np.full(n, NO_DISCOUNT_KEY, dtype=np.int64)
    in_scope = np.ones(n, dtype=bool)
    if len(P["key"]) == 0:
        return keys, in_scope, 0.0
    scope_ok = np.ones((int(lines.cat.max()) + 1, len(P["key"])), dtype=bool)
    for j, sc in enumerate(P["scope"]):
        if sc:
            scope_ok[:, j] = False
            scope_ok[list(sc), j] = True
    coupon = np.flatnonzero(P["redeem"] < 1.0)
    starts = np.flatnonzero(np.r_[True, lines.order[1:] != lines.order[:-1]])
    bounds = np.r_[starts, n]
    multi = 0
    for oa in range(0, len(starts), chunk_orders):
        ob = min(oa + chunk_orders, len(starts))
        la, lb = bounds[oa], bounds[ob]
        first = starts[oa:ob]                       # first line of each order (absolute)
        d = lines.day[first, None]
        ch = lines.chan[first, None]
        E = (d >= P["start"]) & (d <= P["end"])
        E &= (P["chan"] == 0) | ((P["chan"] == 1) & (ch == 1)) | ((P["chan"] == 2) & (ch == 2))
        E &= (P["aud"] == 0) | ((P["aud"] == 1) & lines.loyal[first, None]) | ((P["aud"] == 2) & lines.new[first, None])
        E &= lines.order_units[first, None] >= P["min_units"]
        E &= lines.order_lines[first, None] >= P["min_lines"]
        line_scope = scope_ok[lines.cat[la:lb]]
        E &= np.logical_or.reduceat(line_scope, first - la, axis=0)
        if coupon.size:
            u = hash_u01(REDEEM_SALT, lines.order[first, None], P["key"][None, coupon])
            E[:, coupon] &= u < P["redeem"][coupon]
        multi += int((E.sum(axis=1) > 1).sum())
        if rule.precedence == "tiers":
            best = np.where(E, P["tier"], 0).max(axis=1, keepdims=True)
            E &= P["tier"] == best
        elif rule.precedence == "deepest":
            best = np.where(E, P["pct"], -1.0).max(axis=1, keepdims=True)
            E &= P["pct"] == best
        W = np.cumsum(np.where(E, P["sal"], 0.0), axis=1)
        total = W[:, -1]
        u = hash_u01(PICK_SALT, lines.order[first]) * total
        idx = np.minimum((W <= u[:, None]).sum(axis=1), W.shape[1] - 1)
        counts = np.diff(bounds[oa:ob + 1])
        line_idx = np.repeat(idx, counts)
        has = np.repeat(total > 0, counts)
        keys[la:lb] = np.where(has, P["key"][line_idx], NO_DISCOUNT_KEY)
        in_scope[la:lb] = ~has | line_scope[np.arange(lb - la), line_idx]
    return keys, in_scope, multi / len(starts)


def realized_discount(lines: Lines, keys: np.ndarray, cal: pd.DataFrame, in_scope=None) -> np.ndarray:
    pct = cal.set_index("PromotionKey").DiscountPct.reindex(keys).fillna(0).to_numpy()
    if in_scope is not None:
        pct = np.where(in_scope, pct, 0.0)
    disc = np.minimum(pct, MAX_PCT_OF_PRICE) * lines.up
    disc = np.minimum(disc, np.maximum(lines.up - lines.uc - 0.01, 0.0))
    # Appearance snap: floor to a step chosen from the discount's own magnitude.
    step = DISCOUNT_STEPS[np.minimum(np.searchsorted(DISCOUNT_BAND_MAX, disc, side="left"), len(DISCOUNT_STEPS) - 1)]
    disc = np.minimum(np.floor(disc / step) * step, lines.up)
    return np.round(disc, 2)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def metrics(lines: Lines, keys: np.ndarray, disc: np.ndarray, cal: pd.DataFrame, margin: dict):
    q = lines.qty
    gross, d, cost = lines.up * q, disc * q, lines.uc * q
    promo = keys != NO_DISCOUNT_KEY
    discounted = disc > 0
    yr = pd.Series(lines.year)
    g_y, d_y = pd.Series(gross).groupby(yr).sum(), pd.Series(d).groupby(yr).sum()
    rate_y = d_y / g_y
    share_y = pd.Series(discounted).groupby(yr).mean()
    full = rate_y.index[pd.Series(lines.day).groupby(yr).nunique().reindex(rate_y.index) >= 360]
    net = gross - d
    cat = pd.Series(margin["product_key"]).map(
        margin["products"].merge(margin["subcategory"], on="SubcategoryKey").set_index("ProductKey").CategoryKey)
    gm_c = 1 - pd.Series(cost).groupby(cat).sum() / pd.Series(net).groupby(cat).sum()
    target = margin["category"].set_index("CategoryKey").TargetGrossMarginPct
    tg = pd.Series(keys).map(cal.set_index("PromotionKey").TypeGroup)
    by_type = pd.Series(d).groupby(tg).sum()
    m = {
        "discount_rate": float(d.sum() / gross.sum()),
        "year_min": float(rate_y.loc[full].min()),
        "year_max": float(rate_y.loc[full].max()),
        "year_range_pts": float((rate_y.loc[full].max() - rate_y.loc[full].min()) * 100),
        "promoted_line_share": float(promo.mean()),
        "discounted_line_share": float(discounted.mean()),
        "max_yoy_discounted_share_change_pts": float(share_y.loc[full].diff().abs().max() * 100),
        "depth_on_discounted": float(d[discounted].sum() / gross[discounted].sum()) if discounted.any() else 0.0,
        "gm": float(1 - cost.sum() / net.sum()),
        "categories_meeting_gm": int((gm_c >= target.reindex(gm_c.index)).sum()),
        "n_promotions": int((cal.PromotionKey != NO_DISCOUNT_KEY).sum()),
    }
    for t in ("Holiday",) + TYPES:
        m[f"disc_share_{t}"] = float(by_type.get(t, 0.0) / max(d.sum(), 1e-9))
    years = pd.DataFrame({"year": rate_y.index, "discount_rate": rate_y.to_numpy(),
                          "discounted_line_share": share_y.reindex(rate_y.index).to_numpy()})
    return m, years


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_config(run_dir: Path) -> dict:
    import yaml
    return yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))


def legacy_counts(cfg: dict) -> dict:
    scale = (cfg.get("scale") or {}).get("promotions") or {}
    return {t: int(scale.get(CONFIG_KEY[t], 0)) for t in TYPES}


def summarize(seed_rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (label, code), g in seed_rows.groupby(["label", "variant"], sort=False):
        r = {"label": label, "variant": code, "description": g.description.iloc[0], "seeds": len(g)}
        ref = g[g.seed == g.seed.iloc[0]].iloc[0]
        for c in ("discount_rate", "year_range_pts", "promoted_line_share", "discounted_line_share",
                  "max_yoy_discounted_share_change_pts", "multi_eligible_order_share", "depth_on_discounted",
                  "categories_meeting_gm", "n_promotions"):
            r[f"{c}_seed{int(ref.seed)}"] = ref[c]
        r["discount_rate_median"] = g.discount_rate.median()
        r["discount_rate_min"] = g.discount_rate.min()
        r["discount_rate_max"] = g.discount_rate.max()
        r["discount_rate_spread_pts"] = (g.discount_rate.max() - g.discount_rate.min()) * 100
        r["year_range_median_pts"] = g.year_range_pts.median()
        r["year_range_max_pts"] = g.year_range_pts.max()
        r["year_rate_min"] = g.year_min.min()
        r["year_rate_max"] = g.year_max.max()
        r["max_yoy_discounted_share_change_max_pts"] = g.max_yoy_discounted_share_change_pts.max()
        r["categories_meeting_gm_median"] = g.categories_meeting_gm.median()
        for t in ("Holiday",) + TYPES:
            r[f"disc_share_{t}"] = g[f"disc_share_{t}"].median()
        out.append(r)
    return pd.DataFrame(out)


def run_prototype(run_dir: Path, label: str, out_dir: Path, only, seeds) -> pd.DataFrame:
    final = packaged_run(run_dir)
    cfg = run_config(run_dir)
    lines, categories, margin = load_lines(final)
    dates = (cfg.get("defaults") or {}).get("dates") or {}
    years, windows = _build_year_windows(pd.Timestamp(dates["start"]), pd.Timestamp(dates["end"]))
    counts = legacy_counts(cfg)
    run_seed = int((cfg.get("promotions") or {}).get("seed") or (cfg.get("defaults") or {}).get("seed") or 42)
    published = pd.read_parquet(final / "dimensions" / "promotions.parquet")
    published["TypeGroup"] = published.PromotionType.map(TYPE_OF)
    seed_rows, year_frames = [], []

    def record(code, desc, seed, keys, disc, cal, multi, secs):
        m, yrs = metrics(lines, keys, disc, cal, margin)
        seed_rows.append({"label": label, "variant": code, "description": desc, "seed": seed,
                          "multi_eligible_order_share": multi, **m, "secs": round(secs, 1)})
        year_frames.append(yrs.assign(label=label, variant=code, seed=seed))

    if not only or "PUB" in only:
        record("PUB", "published run", run_seed, lines.pub_key, lines.pub_disc, published, np.nan, 0)
        record("PUBF", "published PromotionKey, replay discount formula", run_seed, lines.pub_key,
               realized_discount(lines, lines.pub_key, published), published, np.nan, 0)
        regenerated = legacy_calendar(years, windows, counts, run_seed)
        cols = published.columns.drop("TypeGroup")
        same = all(regenerated[c].astype(str).reset_index(drop=True).equals(
            (pd.to_datetime(published[c]) if c.endswith("Date") else published[c]).astype(str).reset_index(drop=True))
            for c in cols)
        print(f"legacy calendar regenerated identically: {same}", flush=True)
    for v in VARIANTS:
        if only and v.code not in only:
            continue
        for seed in seeds:
            t0 = time.time()
            cal = build_calendar(v, years, windows, counts, seed, categories)
            keys, in_scope, multi = assign(lines, cal, v.rule)
            record(v.code, v.label, seed, keys, realized_discount(lines, keys, cal, in_scope), cal, multi,
                   time.time() - t0)
        print(f"{v.code}: done", flush=True)
    seeds_df = pd.DataFrame(seed_rows)
    summary = summarize(seeds_df)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / f"promotion_calendar_prototype_{label}.csv", index=False)
    seeds_df.to_csv(out_dir / f"promotion_calendar_prototype_{label}_seeds.csv", index=False)
    pd.concat(year_frames).to_csv(out_dir / f"promotion_calendar_prototype_{label}_years.csv", index=False)
    return summary


# ---------------------------------------------------------------------------
# Downstream check
# ---------------------------------------------------------------------------

FACTS = ("sales", "returns", "complaints", "inventory_snapshot", "budget_monthly", "budget_yearly",
         "customer_wishlists")


def hold_holidays(promotions: pd.DataFrame, channel: bool) -> pd.DataFrame:
    p = promotions.copy()
    hol = p.PromotionType.eq(PROMOTION_PROMO_TYPES["Holiday"])
    first = p[hol].sort_values("PromotionYear").groupby("PromotionName").first()
    p.loc[hol, "DiscountPct"] = p.loc[hol, "PromotionName"].map(first.DiscountPct)
    if channel:
        p.loc[hol, "PromotionCategory"] = p.loc[hol, "PromotionName"].map(first.PromotionCategory)
    return p


def changed_columns(a: pd.DataFrame, b: pd.DataFrame) -> tuple[int, list[str]]:
    if len(a) != len(b):
        return abs(len(a) - len(b)), ["<row count>"]
    cols = [c for c in a.columns if not a[c].reset_index(drop=True).equals(b[c].reset_index(drop=True))]
    return 0, cols


def downstream_check(run_dir: Path, label: str, out_dir: Path) -> pd.DataFrame:
    def snapshot() -> dict:
        F = packaged_run(run_dir) / "facts"
        return {f: pd.read_parquet(F / f"{f}.parquet") for f in FACTS if (F / f"{f}.parquet").exists()}

    base = snapshot()
    promo_path = run_dir / "dims" / "promotions.parquet"
    original = pd.read_parquet(promo_path)
    rows = []
    for code, channel, desc in (("depth", False, "holiday depth held at first year (same draw count)"),
                                ("depth_channel", True, "holiday depth and channel held (draw count changes)")):
        hold_holidays(original, channel).to_parquet(promo_path, index=False)
        if run_isolated(run_dir, {}, only="sales") != 0:
            raise SystemExit(f"sales rerun failed for {code}")
        after = snapshot()
        for f, df in base.items():
            diff_rows, cols = changed_columns(df, after[f])
            rows.append({"label": label, "change": code, "description": desc, "fact": f,
                         "row_count_diff": diff_rows, "changed_columns": " ".join(cols)})
    original.to_parquet(promo_path, index=False)
    out = pd.DataFrame(rows)
    out.to_csv(out_dir / f"promotion_calendar_prototype_{label}_downstream.csv", index=False)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", type=Path)
    src.add_argument("--build", action="store_true", help="build an isolated run first")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None, help="variant codes, e.g. PUB LEG K4")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    ap.add_argument("--downstream-check", action="store_true")
    ap.add_argument("--keep-run", action="store_true")
    ap.add_argument("--work-root", type=Path, default=default_work_root())
    args = ap.parse_args(argv)
    if args.build:
        run_dir = check_work_dir(args.work_root) / f"promotion_calendar_{args.label}"
        if run_isolated(run_dir, parse_sets(args.set) or {"defaults.seed": 42}) != 0:
            raise SystemExit("isolated run failed")
    else:
        run_dir = check_work_dir(args.run_dir)
    summary = run_prototype(run_dir, args.label, args.out_dir, args.only, args.seeds)
    cols = [c for c in summary.columns if c.startswith(("variant", "discount_rate", "year_range"))]
    print(summary[cols].round(4).to_string(index=False))
    if args.downstream_check:
        print(downstream_check(run_dir, args.label, args.out_dir).to_string(index=False))
    if args.build and not args.keep_run:
        remove_run_dir(run_dir)
    print(json.dumps({"run_dir": str(run_dir), "kept": bool(args.keep_run or not args.build)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
