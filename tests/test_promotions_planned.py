"""Guardrails for the promotion calendar and per-order promotion assignment.

Design and acceptance criteria: ``docs/PROMOTION_MODEL_DESIGN.md``.

* Tier 1: promotion eligibility rules hold on the generated sales fact, the
  category-scope bridge resolves, and invalid configurations are rejected.
* Tier 2: worker-count invariance, chunk-shape invariance of row totals, and
  annual counts and a calendar year that do not depend on how many other years
  the run covers.
* Tier 3: provisional yearly discount-rate bands (3-12% of gross, steady across
  years).

Output fingerprints are pinned by ``test_sales_snapshot.py``.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src.defaults import PROMOTION_HOLIDAYS
from src.dimensions.promotions import _build_year_windows
from src.dimensions.promotions_planned import (
    annual_counts,
    black_friday,
    diwali,
    easter_sunday,
    generate_planned_calendar,
    holiday_date,
)
from src.engine.config.config_schema import PromotionsConfig
from src.facts.sales.sales_logic.core.promotions import assign_planned_promotions
from tests import sales_gen

MULTI_CHUNK_SIZE = 1_000
SINGLE_CHUNK_SIZE = sales_gen.DEFAULT_TOTAL_ROWS
NO_DISCOUNT_KEY = 1
MAX_DISCOUNT_SHARE = 0.40   # pricing cap: DiscountAmount <= 40% of UnitPrice


# ---------------------------------------------------------------------------
# Calendar unit tests (no pipeline)
# ---------------------------------------------------------------------------

def _calendar(start: str, end: str, seed: int = 1234):
    years, windows = _build_year_windows(pd.Timestamp(start), pd.Timestamp(end))
    categories = pd.DataFrame({
        "CategoryKey": np.arange(1, 9, dtype=np.int64),
        "weight_slow": np.linspace(0.5, 2.0, 8),
    })
    return generate_planned_calendar(
        years=years, year_windows=windows, seed=seed,
        planned_cfg=PromotionsConfig(), categories=categories,
    )


def _year_view(promos: pd.DataFrame, scope: pd.DataFrame, year: int) -> pd.DataFrame:
    """One year's promotions without surrogate keys, with scope as a tuple.

    The "No Discount" row spans the whole run, so it is left out.
    """
    cats = scope.groupby("PromotionKey")["CategoryKey"].apply(lambda s: tuple(sorted(s)))
    view = promos[(promos["PromotionYear"] == year)
                  & (promos["PromotionKey"] != NO_DISCOUNT_KEY)].copy()
    view["Scope"] = view["PromotionKey"].map(cats)
    cols = ["PromotionName", "PromotionType", "PromotionCategory", "DiscountPct",
            "StartDate", "EndDate", "Scope"]
    return view[cols].sort_values(cols[:5], kind="mergesort").reset_index(drop=True)


@pytest.mark.tier2_determinism
def test_annual_counts_do_not_depend_on_the_horizon():
    def windows(start, end):
        return _build_year_windows(pd.Timestamp(start), pd.Timestamp(end))

    y5, w5 = windows("2021-01-01", "2025-12-31")
    y2, w2 = windows("2024-01-01", "2025-12-31")
    for rate in (0.6, 0.8, 1.2, 2.2):
        five = annual_counts(rate, y5, w5, seed=42, type_id=2)
        two = annual_counts(rate, y2, w2, seed=42, type_id=2)
        assert {y: five[y] for y in y2} == two
        assert set(five.values()) <= {int(np.floor(rate)), int(np.ceil(rate))}
        assert abs(sum(five.values()) - 5 * rate) < 1


@pytest.mark.tier2_determinism
def test_calendar_year_independent_of_horizon():
    """2023 is the same whether the run covers 2 or 5 years."""
    short = _year_view(*_calendar("2023-01-01", "2024-12-31"), 2023)
    long = _year_view(*_calendar("2021-01-01", "2025-12-31"), 2023)
    assert len(short) > 0
    # The short run cuts sales that began in December 2022 to its first day.
    long["StartDate"] = long["StartDate"].clip(lower=pd.Timestamp("2023-01-01"))
    order = ["PromotionName", "StartDate", "EndDate"]
    short, long = (v.sort_values(order).reset_index(drop=True) for v in (short, long))
    pd.testing.assert_frame_equal(short, long)


@pytest.mark.tier1_integrity
def test_calendar_keys_and_bridge():
    promos, scope = _calendar("2021-01-01", "2025-12-31")
    keys = promos["PromotionKey"].to_numpy()
    assert keys[0] == NO_DISCOUNT_KEY
    assert (np.diff(keys) == 1).all(), "PromotionKey must be a dense 1..N sequence"
    assert set(scope["PromotionKey"]) <= set(keys)
    assert set(scope["CategoryKey"]) <= set(range(1, 9))
    assert not scope.duplicated().any()
    # Every holiday recurs every year with the same depth up to the jitter.
    hol = promos[promos["PromotionType"] == "Holiday Discount"]
    spread = hol.groupby("PromotionName")["DiscountPct"].agg(lambda s: s.max() - s.min())
    assert (spread <= 2 * 0.03 + 1e-9).all(), spread[spread > 0.06]


@pytest.mark.tier1_integrity
def test_moving_holiday_dates():
    for name, fn, days in (
        ("easter", easter_sunday, ["2022-04-17", "2023-04-09", "2024-03-31", "2025-04-20"]),
        ("black friday", black_friday, ["2021-11-26", "2022-11-25", "2023-11-24", "2024-11-29"]),
    ):
        assert [str(fn(int(d[:4])).date()) for d in days] == days, name
    for d in ("2001-11-14", "2009-10-17", "2020-11-14", "2023-11-12", "2024-11-01", "2025-10-20", "2028-10-17"):
        assert abs((diwali(int(d[:4])) - pd.Timestamp(d)).days) <= 1, d


@pytest.mark.tier3_realism
@pytest.mark.parametrize("seed", range(10))
def test_calendar_is_believable(seed):
    promos, _ = _calendar("2021-01-01", "2025-12-31", seed)
    p = promos[promos["PromotionKey"] != NO_DISCOUNT_KEY]
    assert p["DiscountPct"].max() <= MAX_DISCOUNT_SHARE
    for hol in PROMOTION_HOLIDAYS:
        sales = p[p["PromotionName"] == hol.name].set_index("PromotionYear")
        assert set(sales["PromotionCategory"]) <= set(hol.channels)
        assert set(sales["PromotionCountry"]) == {hol.country}
        if hol.first <= 0 <= hol.last:
            for y in range(2021, 2026):
                assert sales.at[y, "StartDate"] <= holiday_date(hol.anchor, y) <= sales.at[y, "EndDate"], (hol.name, y)
    months = {"Spring Event": {3, 4, 5}, "Summer Event": {6, 7, 8}, "Autumn Event": {9, 10, 11}, "Winter Event": {12, 1, 2}}
    for name, allowed in months.items():
        g = p[p["PromotionName"] == name]
        assert set(g["StartDate"].dt.month) | set(g["EndDate"].dt.month) <= allowed, name
    for name, g in p.sort_values("StartDate").groupby("PromotionName"):
        assert (g["StartDate"].to_numpy()[1:] > g["EndDate"].to_numpy()[:-1]).all(), f"{name} overlaps itself"


@pytest.mark.tier1_integrity
@pytest.mark.parametrize("window", [((4, 1), (5, 14)), ((2, 30), (5, 31))])
def test_short_or_invalid_season_windows_are_refused(monkeypatch, window):
    from src import defaults
    from src.exceptions import ValidationError

    monkeypatch.setitem(defaults.PROMOTION_SEASON_WINDOWS, "Mid-Season Event", [window])
    with pytest.raises(ValidationError, match="Mid-Season Event"):
        defaults._validate_probability_arrays()


def test_country_holiday_needs_its_country():
    years, windows = _build_year_windows(pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31"))
    cats = pd.DataFrame({"CategoryKey": [1, 2], "weight_slow": [1.0, 1.0]})
    for countries, expected in ((["France"], 0), (["France", "India"], 1)):
        promos, _ = generate_planned_calendar(
            years=years, year_windows=windows, seed=1, planned_cfg=PromotionsConfig(),
            categories=cats, countries=countries,
        )
        assert (promos["PromotionName"] == "Diwali").sum() == expected


@pytest.mark.tier1_integrity
def test_country_promotion_applies_only_to_its_stores():
    day = np.array(["2024-05-01"] * 2, dtype="datetime64[D]")
    keys, _ = assign_planned_promotions(
        order_starts=np.array([True, True]), order_numbers=np.array([1, 2]), order_dates=day,
        channel_keys=None, customer_keys=None, line_category=None, qty=np.array([1, 1]),
        promo_keys_all=np.array([1, 2]), promo_start_all=day, promo_end_all=day,
        promo_discount_pct_all=np.array([0.0, 0.1]), promo_tier=np.array([0, 3]),
        promo_redeem_prob=np.ones(2), promo_min_units=np.zeros(2), promo_min_lines=np.zeros(2),
        promo_country_id=np.array([-1, 4]), store_country=np.array([4, 5]),
    )
    assert keys.tolist() == [2, 1]


# ---------------------------------------------------------------------------
# Config validation and publishing gates
# ---------------------------------------------------------------------------

def _write_cfg(tmp_path: Path, cfg: dict) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _base_cfg() -> dict:
    return yaml.safe_load((sales_gen.REPO_ROOT / "config.yaml").read_text(encoding="utf-8"))


@pytest.mark.tier1_integrity
def test_scope_bridge_is_published():
    from src.utils.output_utils import _excluded_dim_files

    assert "promotion_category_scope.parquet" not in _excluded_dim_files(SimpleNamespace())


# ---------------------------------------------------------------------------
# End-to-end sales runs
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def planned_run(tmp_path_factory):
    """Planned dimensions once; ``run(name, workers, chunk_size)`` -> (sales, final dir)."""
    base = tmp_path_factory.mktemp("promo_planned")
    dims_dir = base / "dims"
    dims_dir.mkdir()
    dims_cfg = sales_gen.small_config(
        dims_dir=dims_dir, scratch_dir=base / "_dims_scratch",
        final_dir=base / "_dims_final", workers=1, chunk_size=MULTI_CHUNK_SIZE,
    )
    sales_gen.run_pipeline_stage(base, dims_cfg, only="dimensions")
    cache: dict = {}

    def _run(name: str, *, workers: int, chunk_size: int, tweak=None):
        """``tweak(cfg)`` edits the config; it gets its own copy of the dimensions."""
        if name in cache:
            return cache[name]
        run_dir = base / name
        scratch, final = run_dir / "scratch", run_dir / "final"
        scratch.mkdir(parents=True, exist_ok=True)
        final.mkdir(parents=True, exist_ok=True)
        run_dims = dims_dir
        if tweak is not None:
            run_dims = run_dir / "dims"
            shutil.copytree(dims_dir, run_dims)
        cfg = sales_gen.small_config(
            dims_dir=run_dims, scratch_dir=scratch, final_dir=final,
            workers=workers, chunk_size=chunk_size,
        )
        if tweak is not None:
            tweak(cfg)
            sales_gen.run_pipeline_stage(run_dir, cfg, only="dimensions")
        sales_gen.run_pipeline_stage(run_dir, cfg, only="sales")
        cache[name] = (sales_gen.load_sales(final, scratch), final)
        return cache[name]

    _run.dims_dir = dims_dir
    return _run


@pytest.fixture(scope="module")
def planned_lines(planned_run):
    """The single-worker multi-chunk sales fact joined to promotion attributes."""
    sales, final = planned_run("w1", workers=1, chunk_size=MULTI_CHUNK_SIZE)
    dims = planned_run.dims_dir
    promos = pd.read_parquet(dims / "promotions.parquet")
    scope = pd.read_parquet(dims / "promotion_category_scope.parquet")
    prod = pd.read_parquet(dims / "products.parquet", columns=["ProductKey", "SubcategoryKey"])
    sub = pd.read_parquet(dims / "product_subcategory.parquet",
                          columns=["SubcategoryKey", "CategoryKey"]).drop_duplicates("SubcategoryKey")
    pcat = prod.merge(sub, on="SubcategoryKey")[["ProductKey", "CategoryKey"]].drop_duplicates("ProductKey")

    df = sales.merge(pcat, on="ProductKey", how="left", validate="many_to_one")
    df = df.merge(promos[["PromotionKey", "PromotionType", "StartDate", "EndDate"]],
                  on="PromotionKey", how="left", validate="many_to_one")
    scoped = set(scope["PromotionKey"])
    in_scope = set(zip(scope["PromotionKey"], scope["CategoryKey"]))
    df["Scoped"] = df["PromotionKey"].isin(scoped)
    df["InScope"] = ~df["Scoped"] | pd.Series(
        [(p, c) in in_scope for p, c in zip(df["PromotionKey"], df["CategoryKey"])], index=df.index,
    )
    return SimpleNamespace(df=df, promos=promos, scope=scope, final=final, sales=sales, dims=dims)


@pytest.mark.tier1_integrity
def test_planned_eligibility_rules(planned_lines):
    df = planned_lines.df
    assert df["PromotionKey"].notna().all()
    assert df["PromotionType"].notna().all(), "every PromotionKey must resolve"
    promoted = df[df["PromotionKey"] != NO_DISCOUNT_KEY]
    assert len(promoted) > 0

    order_day = pd.to_datetime(promoted["OrderDate"]).dt.normalize()
    assert (order_day >= pd.to_datetime(promoted["StartDate"])).all()
    assert (order_day <= pd.to_datetime(promoted["EndDate"])).all()

    # One promotion per order.
    assert (df.groupby("OrderNumber")["PromotionKey"].nunique() == 1).all()

    # No promotion -> no discount; out-of-scope lines keep the key with zero discount.
    assert (df.loc[df["PromotionKey"] == NO_DISCOUNT_KEY, "DiscountAmount"] == 0).all()
    assert (df.loc[~df["InScope"], "DiscountAmount"] == 0).all()
    scoped_orders = df[df["Scoped"]].groupby("OrderNumber")["InScope"].any()
    assert scoped_orders.all(), "a scoped promotion needs at least one in-scope line"

    # Pricing cap and positive margin.
    assert (df["DiscountAmount"] <= MAX_DISCOUNT_SHARE * df["UnitPrice"] + 0.01).all()
    assert (df["NetPrice"] > df["UnitCost"]).mean() > 0.99


@pytest.mark.tier1_integrity
def test_planned_order_conditions(planned_lines):
    df = planned_lines.df
    by_order = df.groupby("OrderNumber").agg(
        ptype=("PromotionType", "first"), units=("Quantity", "sum"), lines=("OrderLineNumber", "size"),
    )
    volume = by_order[by_order["ptype"] == "Volume Discount"]
    bundle = by_order[by_order["ptype"] == "Bundle Deal"]
    assert (volume["units"] >= 10).all()
    assert (bundle["lines"] >= 2).all()


@pytest.mark.tier1_integrity
def test_planned_bridge_published_and_resolves(planned_lines):
    found = list(planned_lines.final.rglob("promotion_category_scope.parquet"))
    assert len(found) == 1, "the planned package must ship the scope bridge"
    scope = pd.read_parquet(found[0])
    cats = pd.read_parquet(planned_lines.dims / "product_category.parquet")
    assert set(scope["PromotionKey"]) <= set(planned_lines.promos["PromotionKey"])
    assert set(scope["CategoryKey"]) <= set(cats["CategoryKey"])
    assert not scope.duplicated(["PromotionKey", "CategoryKey"]).any()


@pytest.mark.tier2_determinism
def test_planned_worker_invariance(planned_run):
    w1, _ = planned_run("w1", workers=1, chunk_size=MULTI_CHUNK_SIZE)
    w4, _ = planned_run("w4", workers=4, chunk_size=MULTI_CHUNK_SIZE)
    assert sales_gen.sales_digest(w1) == sales_gen.sales_digest(w4)


@pytest.mark.tier2_determinism
def test_promotion_only_change_moves_only_promotion_columns(planned_run):
    """A promotion setting change moves only PromotionKey and the discount amounts.

    Promotion assignment never draws from the chunk random stream, so every other
    Sales column is identical (design section 8).
    """
    def more_flash_sales(cfg: dict) -> None:
        cfg["promotions"]["annual_rates"] = {"flash": 3.0}

    base, _ = planned_run("w1", workers=1, chunk_size=MULTI_CHUNK_SIZE)
    tweaked, _ = planned_run("flash", workers=1, chunk_size=MULTI_CHUNK_SIZE,
                             tweak=more_flash_sales)
    key = ["OrderNumber", "OrderLineNumber"]
    a = base.sort_values(key).reset_index(drop=True)
    b = tweaked.sort_values(key).reset_index(drop=True)
    moved = {c for c in a.columns if not a[c].equals(b[c])}
    assert moved, "the tweak should change some promotions"
    assert moved <= {"PromotionKey", "DiscountAmount", "NetPrice"}, moved


@pytest.mark.tier2_determinism
def test_planned_chunk_shape_row_totals(planned_run):
    multi, _ = planned_run("w1", workers=1, chunk_size=MULTI_CHUNK_SIZE)
    single, _ = planned_run("single", workers=1, chunk_size=SINGLE_CHUNK_SIZE)
    month = lambda d: pd.to_datetime(d["OrderDate"]).dt.to_period("M")  # noqa: E731
    assert len(multi) == len(single)
    pd.testing.assert_series_equal(
        multi.groupby(month(multi)).size(), single.groupby(month(single)).size(),
    )


@pytest.mark.tier3_realism
def test_planned_yearly_discount_rate_band(planned_lines):
    df = planned_lines.df
    year = pd.to_datetime(df["OrderDate"]).dt.year
    gross = (df["UnitPrice"] * df["Quantity"]).groupby(year).sum()
    disc = (df["DiscountAmount"] * df["Quantity"]).groupby(year).sum()
    rate = disc / gross
    assert ((rate >= 0.03) & (rate <= 0.12)).all(), rate
    assert rate.max() - rate.min() < 0.05, rate
    # Share of lines carrying a discount changes by under 15 points a year.
    share = (df["DiscountAmount"] > 0).groupby(year).mean()
    assert (share.diff().abs().dropna() < 0.15).all(), share


@pytest.mark.tier1_integrity
def test_products_rebuild_cascades_to_promotions(tmp_path, monkeypatch):
    """Category scope reads products, so promotions rebuild with them."""
    from dataclasses import replace

    from src.engine.config.config_schema import AppConfig
    from src.engine.runners import dimensions_runner

    invalidated: list = []
    specs = [replace(spec, run_fn=lambda cfg, path: None) for spec in dimensions_runner.DIM_SPECS]
    monkeypatch.setattr(dimensions_runner, "DIM_SPECS", specs)
    monkeypatch.setattr(dimensions_runner, "delete_version", lambda name, folder: invalidated.append(name))

    dimensions_runner.generate_dimensions(AppConfig(), tmp_path, force_regenerate={"products"})
    assert "promotions" in invalidated
