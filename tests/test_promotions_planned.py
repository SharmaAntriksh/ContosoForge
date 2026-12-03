"""Phase 4b guardrails: the opt-in ``promotions.model: planned_calendar``.

Design and acceptance criteria: ``docs/PROMOTION_MODEL_DESIGN.md``.

* Tier 1: promotion eligibility rules hold on the generated sales fact, the
  category-scope bridge resolves, and invalid configurations are rejected.
* Tier 2: worker-count invariance, chunk-shape invariance of row totals, and a
  calendar year that does not depend on how many other years the run covers.
* Tier 3: provisional yearly discount-rate bands (3-12% of gross, steady across
  years).

The legacy model is pinned separately by ``test_promotions_snapshot.py`` and
``test_sales_snapshot.py``; neither may move because of this model.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from src.dimensions.promotions import _build_year_windows
from src.dimensions.promotions_planned import generate_planned_calendar
from src.engine.config.config_schema import PlannedCalendarConfig
from src.exceptions import ConfigError
from tests import sales_gen

MULTI_CHUNK_SIZE = 1_000
SINGLE_CHUNK_SIZE = sales_gen.DEFAULT_TOTAL_ROWS
NO_DISCOUNT_KEY = 1
MAX_DISCOUNT_SHARE = 0.40   # pricing cap: DiscountAmount <= 40% of UnitPrice


def _planned(cfg: dict, basis: str = "annual") -> dict:
    cfg["promotions"]["model"] = "planned_calendar"
    cfg["promotions"]["planned_calendar"] = {"count_basis": basis}
    return cfg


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
        planned_cfg=PlannedCalendarConfig(count_basis="annual"),
        total_counts_by_type={}, categories=categories,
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
def test_calendar_year_independent_of_horizon():
    """On the annual basis, 2023 is the same whether the run covers 2 or 5 years."""
    short = _year_view(*_calendar("2023-01-01", "2024-12-31"), 2023)
    long = _year_view(*_calendar("2021-01-01", "2025-12-31"), 2023)
    assert len(short) > 0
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
def test_count_basis_is_required(tmp_path):
    from src.engine.config.config import load_config

    cfg = _base_cfg()
    cfg["promotions"]["model"] = "planned_calendar"
    cfg["promotions"].pop("planned_calendar", None)
    with pytest.raises(ConfigError, match="count_basis"):
        load_config(_write_cfg(tmp_path, cfg))


@pytest.mark.tier1_integrity
def test_planned_requires_order_columns(tmp_path):
    from src.engine.config.config import load_config

    cfg = _planned(_base_cfg())
    cfg["sales"]["sales_output"] = "sales"
    cfg["sales"]["skip_order_cols"] = True
    with pytest.raises(ConfigError, match="order columns"):
        load_config(_write_cfg(tmp_path, cfg))


@pytest.mark.tier1_integrity
@pytest.mark.parametrize("model, published", [("legacy", False), ("planned_calendar", True)])
def test_scope_bridge_published_only_for_planned(model, published):
    from src.utils.output_utils import _excluded_dim_files

    cfg = SimpleNamespace(promotions=SimpleNamespace(model=model))
    excluded = _excluded_dim_files(cfg)
    assert ("promotion_category_scope.parquet" not in excluded) is published


# ---------------------------------------------------------------------------
# End-to-end sales runs
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def planned_run(tmp_path_factory):
    """Planned dimensions once; ``run(name, workers, chunk_size)`` -> (sales, final dir)."""
    base = tmp_path_factory.mktemp("promo_planned")
    dims_dir = base / "dims"
    dims_dir.mkdir()
    dims_cfg = _planned(sales_gen.small_config(
        dims_dir=dims_dir, scratch_dir=base / "_dims_scratch",
        final_dir=base / "_dims_final", workers=1, chunk_size=MULTI_CHUNK_SIZE,
    ))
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
        cfg = _planned(sales_gen.small_config(
            dims_dir=run_dims, scratch_dir=scratch, final_dir=final,
            workers=workers, chunk_size=chunk_size,
        ))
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

    The planned model never draws from the chunk random stream, so every other
    Sales column is identical (design section 8).
    """
    def more_flash_sales(cfg: dict) -> None:
        cfg["promotions"]["planned_calendar"]["annual_rates"] = {"flash": 3.0}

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
@pytest.mark.parametrize("model, cascades", [("legacy", False), ("planned_calendar", True)])
def test_products_rebuild_cascades_to_promotions_only_when_planned(tmp_path, monkeypatch, model, cascades):
    """Category scope reads products, so only the planned model rebuilds with them."""
    from dataclasses import replace

    from src.engine.config.config_schema import AppConfig
    from src.engine.runners import dimensions_runner

    invalidated: list = []
    specs = [replace(spec, run_fn=lambda cfg, path: None) for spec in dimensions_runner.DIM_SPECS]
    monkeypatch.setattr(dimensions_runner, "DIM_SPECS", specs)
    monkeypatch.setattr(dimensions_runner, "delete_version", invalidated.append)
    promotions = {"model": model}
    if model == "planned_calendar":
        promotions["planned_calendar"] = {"count_basis": "annual"}

    dimensions_runner.generate_dimensions(
        AppConfig(promotions=promotions), tmp_path, force_regenerate={"products"},
    )
    assert ("promotions" in invalidated) is cascades
