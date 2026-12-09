"""Demand-driven inventory model (docs/INVENTORY_MODEL_DESIGN.md).

Pipeline cells run the real sales stage (which drives inventory) on the small
``tests/sales_gen.py`` fixture, each against its own copy of one dimension set:
inventory writes the volume-based ``ABCClassification`` back into
``product_profile.parquet``, so a shared copy would leak state between cells.
Unit tests drive ``build_inputs`` / ``simulate`` directly on synthetic demand
for causality and stock-point transitions.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.defaults import SEASONS_BY_HEMISPHERE
from src.facts.inventory.demand_driven import (
    BASE_COLUMNS,
    POLICY_COLUMNS,
    _SEASON_CODES,
    _expected_units,
    _range_factor,
    _season_table,
    DemandDrivenParams,
    aggregate_quarterly,
    build_inputs,
    nb_ppf,
    simulate,
    subset_inputs,
)
from src.facts.sales.sales_models.quantity_model import mean_units
import pyarrow.parquet as pq

from tests import sales_gen

_STORES = 12  # enough physical stores for several warehouses
_MARKER = {"SnapshotDate", "WarehouseKey", "QuantityOnHand", "ReorderFlag"}


@contextlib.contextmanager
def _isolated_version_dir(path: Path):
    import src.versioning.version_store as vs
    saved = vs.VERSION_DIR
    path.mkdir(parents=True, exist_ok=True)
    vs.VERSION_DIR = path
    try:
        yield
    finally:
        vs.VERSION_DIR = saved


@contextlib.contextmanager
def _parallel_threshold(value: int | None):
    """Temporarily lower the pair threshold for the parallel path."""
    import src.facts.inventory.runner as runner
    saved = runner._PARALLEL_THRESHOLD
    if value is not None:
        runner._PARALLEL_THRESHOLD = value
    try:
        yield
    finally:
        runner._PARALLEL_THRESHOLD = saved


def _load_parquet(root: Path, marker: set[str]) -> pd.DataFrame:
    files = []
    for p in Path(root).rglob("*.parquet"):
        try:
            if marker <= set(pq.read_schema(p).names):
                files.append(p)
        except (OSError, ValueError):
            continue
    assert files, f"no parquet with {sorted(marker)} under {root}"
    return pd.concat([pd.read_parquet(f) for f in sorted(files)], ignore_index=True)


def _fingerprint(df: pd.DataFrame, keys: list[str]) -> str:
    d = df.sort_values(keys, kind="stable").reset_index(drop=True)
    payload = {
        "schema": [(str(c), str(d[c].dtype)) for c in d.columns],
        "rows": int(len(d)),
        "csv": d.to_csv(index=False, lineterminator="\n"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _inventory_frame(final: Path) -> pd.DataFrame:
    inv = _load_parquet(final, _MARKER)
    # Partitioned writers may add Year/Month helper columns; the published
    # contract is the snapshot columns.
    return inv.drop(columns=[c for c in ("Year", "Month") if c in inv.columns])

_KEYS = ["ProductKey", "WarehouseKey", "SnapshotDate"]
_SNAPSHOT_FILE = Path(__file__).parent / "_snapshots" / "inventory_demand_driven_fingerprints.json"
_REGEN_ENV = "REGEN_INVENTORY_DEMAND_DRIVEN_SNAPSHOT"
# Cells pinned by stored fingerprints; the other cells must equal these (tier 2).
_FINGERPRINT_CELLS = ("monthly/single_w1", "quarterly/single_w1", "monthly/no_policy_columns")
_FLOWS = ("QuantityReceived", "ShrinkageQuantity", "QuantitySold", "ShortageQuantity")

# (cell, grain, workers, force_parallel, extra inventory config)
_CELLS = [
    ("monthly/single_w1", "monthly", 1, False, {}),
    ("monthly/single_w4", "monthly", 4, False, {}),
    ("monthly/parallel_w1", "monthly", 1, True, {}),
    ("monthly/parallel_w4", "monthly", 4, True, {}),
    ("quarterly/single_w1", "quarterly", 1, False, {}),
    ("monthly/no_policy_columns", "monthly", 1, False, {"publish_policy_columns": False}),
]


def _cfg(*, dims, scratch, final, workers, grain, extra=None):
    cfg = sales_gen.small_config(dims_dir=dims, scratch_dir=scratch, final_dir=final,
                                 workers=workers, chunk_size=sales_gen.DEFAULT_TOTAL_ROWS)
    cfg["scale"]["stores"] = _STORES
    inv = cfg.setdefault("inventory", {})
    inv.update({"enabled": True, "grain": grain})
    inv.update(extra or {})
    return cfg


@pytest.fixture(scope="module")
def cells(tmp_path_factory):
    base = tmp_path_factory.mktemp("inventory_demand_driven")
    with _isolated_version_dir(base / "versioning"):
        dims = base / "dims"
        dims.mkdir()
        dimrun = base / "_dimrun"
        dimrun.mkdir()
        sales_gen.run_pipeline_stage(
            dimrun, _cfg(dims=dims, scratch=base / "_ds", final=base / "_df", workers=1, grain="monthly"),
            only="dimensions")
        out = {"_dims": dims}
        for cell, grain, workers, force_parallel, extra in _CELLS:
            run = base / cell.replace("/", "__")
            cell_dims = run / "dims"
            shutil.copytree(dims, cell_dims)
            scratch, final = run / "s", run / "f"
            scratch.mkdir(parents=True)
            final.mkdir(parents=True)
            cfg = _cfg(dims=cell_dims, scratch=scratch, final=final, workers=workers, grain=grain, extra=extra)
            with _parallel_threshold(1 if force_parallel else None):
                sales_gen.run_pipeline_stage(run, cfg, only="sales")
            out[cell] = _inventory_frame(final).sort_values(_KEYS, kind="stable").reset_index(drop=True)
    return out


def _with_previous_balance(inv: pd.DataFrame, months_per_period: int) -> pd.Series:
    """Previous period's QuantityOnHand for the same stock point, 0 after a gap."""
    d = inv.sort_values(_KEYS, kind="stable")
    date = pd.to_datetime(d.SnapshotDate)
    period = date.dt.year * 12 + date.dt.month
    grp = d.groupby(["ProductKey", "WarehouseKey"], sort=False)
    prev_q = grp.QuantityOnHand.shift(1)
    prev_period = period.groupby([d.ProductKey, d.WarehouseKey], sort=False).shift(1)
    contiguous = (period - prev_period) == months_per_period
    return prev_q.where(contiguous, 0).fillna(0).reindex(inv.index)


def test_fixture_exercises_the_model(cells):
    inv = cells["monthly/single_w1"]
    assert len(inv) > 0
    assert inv.WarehouseKey.nunique() >= 2
    assert inv.QuantityOrdered.gt(0).any() and inv.ReorderFlag.any()


@pytest.mark.tier1_integrity
@pytest.mark.parametrize("cell", ["monthly/single_w1", "quarterly/single_w1"])
def test_schema_and_balance_identity(cells, cell):
    inv = cells[cell]
    assert list(inv.columns) == list(BASE_COLUMNS + POLICY_COLUMNS)
    assert not inv.duplicated(_KEYS).any()
    for col in ("QuantityOnHand", "QuantityOnOrder") + _FLOWS + ("QuantityOrdered", "DaysOutOfStock",
                                                                  "ReorderPointQuantity", "OrderUpToQuantity"):
        assert (inv[col] >= 0).all(), col
    prev = _with_previous_balance(inv, 3 if cell.startswith("quarterly") else 1)
    lhs = prev + inv.QuantityReceived - inv.ShrinkageQuantity - inv.QuantitySold + inv.ShortageQuantity
    bad = inv[lhs != inv.QuantityOnHand]
    assert bad.empty, f"{len(bad)} rows break the balance identity:\n{bad.head()}"


@pytest.mark.tier1_integrity
@pytest.mark.parametrize("cell", ["monthly/single_w1", "quarterly/single_w1"])
def test_flag_semantics(cells, cell):
    inv = cells[cell]
    stockout = inv.StockoutFlag.astype(bool)
    assert (stockout == (inv.ShortageQuantity > 0)).all(), "StockoutFlag iff ShortageQuantity > 0"
    assert (stockout == (inv.DaysOutOfStock > 0)).all(), "StockoutFlag iff DaysOutOfStock > 0"
    assert inv.ReorderFlag.astype(bool)[inv.QuantityOrdered > 0].all(), "QuantityOrdered > 0 implies ReorderFlag"
    assert inv.DaysOutOfStock.max() <= (90 if cell.startswith("quarterly") else 30)
    assert (inv.ReorderPointQuantity <= inv.OrderUpToQuantity).all()


@pytest.mark.tier1_integrity
def test_quarterly_is_the_monthly_aggregate(cells):
    expected = aggregate_quarterly(cells["monthly/single_w1"]).sort_values(_KEYS).reset_index(drop=True)
    actual = cells["quarterly/single_w1"]
    expected["SnapshotDate"] = pd.to_datetime(expected.SnapshotDate)
    actual = actual.assign(SnapshotDate=pd.to_datetime(actual.SnapshotDate))
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False)


def test_policy_columns_can_be_withheld(cells):
    narrow = cells["monthly/no_policy_columns"]
    assert list(narrow.columns) == list(BASE_COLUMNS)
    full = cells["monthly/single_w1"]
    pd.testing.assert_frame_equal(narrow, full[list(BASE_COLUMNS)])


@pytest.mark.tier2_determinism
@pytest.mark.parametrize("a,b", [
    ("monthly/single_w1", "monthly/single_w4"),
    ("monthly/single_w1", "monthly/parallel_w1"),
    ("monthly/parallel_w1", "monthly/parallel_w4"),
])
def test_identical_across_paths_and_workers(cells, a, b):
    pd.testing.assert_frame_equal(cells[a], cells[b])


@pytest.mark.tier2_determinism
def test_golden_fingerprint(cells):
    """Modern-model baseline (roadmap Phase 5b). Regenerate an intended change
    with REGEN_INVENTORY_DEMAND_DRIVEN_SNAPSHOT=1 and explain the diff."""
    current = {cell: _fingerprint(cells[cell], _KEYS) for cell in _FINGERPRINT_CELLS}
    if os.environ.get(_REGEN_ENV) == "1" or not _SNAPSHOT_FILE.exists():
        _SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
        _SNAPSHOT_FILE.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        pytest.skip(f"Demand-driven fingerprint baseline written to {_SNAPSHOT_FILE.name}")
    baseline = json.loads(_SNAPSHOT_FILE.read_text(encoding="utf-8"))
    mismatched = sorted(k for k in current if baseline.get(k) != current[k])
    missing = sorted(k for k in baseline if k not in current)
    assert not mismatched and not missing, (
        f"Demand-driven InventorySnapshot changed. Mismatched: {mismatched}; missing: {missing}. If the "
        f"change is intended, explain it and regenerate with {_REGEN_ENV}=1."
    )


# ----------------------------------------------------------------------
# Unit tests on synthetic demand
# ----------------------------------------------------------------------

def _synthetic_demand(dims: Path, *, years=(2021, 2022, 2023), seed=7) -> pd.DataFrame:
    prof = pd.read_parquet(dims / "product_profile.parquet", columns=["ProductKey"])
    wh = pd.read_parquet(dims / "warehouses.parquet", columns=["WarehouseKey"])
    rng = np.random.default_rng(seed)
    products = prof.ProductKey.to_numpy()[:40]
    rows = []
    for p in products:
        rate = rng.choice([0.1, 0.4, 2.0, 6.0])
        for w in wh.WarehouseKey.to_numpy():
            scale = rate * rng.uniform(0.3, 1.5)
            for y in years:
                # Products cross the pooling threshold between years.
                year_scale = scale * (4.0 if (p + y) % 4 == 0 else 1.0) / (4.0 if (p + y) % 5 == 0 else 1.0)
                for m in range(1, 13):
                    q = rng.poisson(year_scale) * rng.integers(1, 4)
                    if q:
                        rows.append((p, w, y, m, q))
    return pd.DataFrame(rows, columns=["ProductKey", "WarehouseKey", "Year", "Month", "QuantitySold"])


def _params(**kw) -> DemandDrivenParams:
    # The fixture has one physical warehouse per continent, so pool across all of
    # them to exercise rerouting and transfers.
    return DemandDrivenParams(**{"abc_filter": None, "pool_scope": "product", **kw})


_CFG = SimpleNamespace(sales=SimpleNamespace(total_rows=4_000))  # prior well under 1 unit/month


@pytest.mark.tier2_determinism
def test_no_look_ahead(cells):
    dims = cells["_dims"]
    demand = _synthetic_demand(dims)
    params = _params()
    cut_year, cut_month = 2022, 6
    after = (demand.Year * 12 + demand.Month) > (cut_year * 12 + cut_month)
    changed = demand.copy()
    changed.loc[after, "QuantitySold"] = changed.loc[after, "QuantitySold"] * 3 + 1
    # A product that first sells after the cut, at every warehouse of an existing product.
    prof = pd.read_parquet(dims / "product_profile.parquet", columns=["ProductKey"])
    newcomer = int(np.setdiff1d(prof.ProductKey.to_numpy(), demand.ProductKey.unique())[0])
    extra = demand[(demand.ProductKey == demand.ProductKey.iloc[0]) & ~after].assign(
        ProductKey=newcomer, Year=2023)
    extra = extra.drop_duplicates(["WarehouseKey", "Month"])
    changed = pd.concat([changed, extra], ignore_index=True)
    # Demand at existing pairs only after the cut.
    late = demand[demand.ProductKey == demand.ProductKey.iloc[1]].drop_duplicates("WarehouseKey")
    changed = pd.concat([changed, late.assign(Year=2023, Month=12, QuantitySold=9)], ignore_index=True)
    base_rows, _ = simulate(build_inputs(demand, dims, _CFG, params), params)
    new_rows, _ = simulate(build_inputs(changed, dims, _CFG, params), params)

    def upto(df):
        d = pd.to_datetime(df.SnapshotDate)
        keep = (d.dt.year * 12 + d.dt.month) <= cut_year * 12 + cut_month
        return df[keep].sort_values(_KEYS).reset_index(drop=True)

    pd.testing.assert_frame_equal(upto(base_rows), upto(new_rows))
    assert not base_rows.equals(new_rows), "the perturbation should change later rows"


@pytest.mark.tier2_determinism
def test_product_partitions_reproduce_single_process(cells):
    dims = cells["_dims"]
    demand = _synthetic_demand(dims)
    params = _params()
    inputs = build_inputs(demand, dims, _CFG, params)
    whole, whole_diag = simulate(inputs, params)
    products = np.unique(inputs["pk"])
    parts, diags = zip(*(simulate(subset_inputs(inputs, products[i::3]), params) for i in range(3)))
    merged = pd.concat(parts).sort_values(_KEYS).reset_index(drop=True)
    pd.testing.assert_frame_equal(merged, whole.sort_values(_KEYS).reset_index(drop=True))
    assert sum(d["transferred"] for d in diags) == whole_diag["transferred"]


@pytest.mark.tier1_integrity
def test_transitions_reconcile(cells):
    """Units held by a stock point that rerouting retires reappear as a receipt elsewhere."""
    dims = cells["_dims"]
    demand = _synthetic_demand(dims)
    params = _params(abc_filter=("A", "B"))
    inv, diag = simulate(build_inputs(demand, dims, _CFG, params), params)
    assert diag["transferred"] > 0, "fixture should move stock between stock points"
    prev = _with_previous_balance(inv, 1)
    lhs = prev + inv.QuantityReceived - inv.ShrinkageQuantity - inv.QuantitySold + inv.ShortageQuantity
    assert (lhs == inv.QuantityOnHand).all()
    # Every run of rows that ends before the horizon end hands its closing stock on.
    d = inv.assign(P=pd.to_datetime(inv.SnapshotDate).dt.year * 12 + pd.to_datetime(inv.SnapshotDate).dt.month)
    d = d.sort_values(["ProductKey", "WarehouseKey", "P"])
    nxt = d.groupby(["ProductKey", "WarehouseKey"]).P.shift(-1)
    run_end = (nxt.isna() | (nxt - d.P > 1)) & (d.P < d.P.max())
    assert int(d.QuantityOnHand[run_end].sum()) == diag["transferred"] + diag["exited"]


@pytest.mark.tier1_integrity
def test_pooling_moves_slow_pairs_to_hubs(cells):
    dims = cells["_dims"]
    # Steady slow sellers. With demand that jumps between years, as in
    # _synthetic_demand, pooling does not reliably lower the stock.
    demand = pd.MultiIndex.from_product([
        pd.read_parquet(dims / "product_profile.parquet").ProductKey[:40],
        pd.read_parquet(dims / "warehouses.parquet").WarehouseKey,
        (2021, 2022, 2023), range(1, 13),
    ], names=["ProductKey", "WarehouseKey", "Year", "Month"]).to_frame(index=False)
    demand["QuantitySold"] = np.random.default_rng(7).poisson(0.4, len(demand))
    demand = demand[demand.QuantitySold > 0].reset_index(drop=True)
    pooled_params = _params()
    unpooled_params = _params(pool_below=0.0)
    pooled, _ = simulate(build_inputs(demand, dims, _CFG, pooled_params), pooled_params)
    unpooled, _ = simulate(build_inputs(demand, dims, _CFG, unpooled_params), unpooled_params)
    assert pooled.groupby(["ProductKey", "WarehouseKey"]).ngroups < unpooled.groupby(
        ["ProductKey", "WarehouseKey"]).ngroups
    assert pooled.QuantityOnHand.sum() < 0.8 * unpooled.QuantityOnHand.sum()


def test_warehouse_shrinkage_target_sets_the_shrink_rate(cells, tmp_path):
    dims = tmp_path / "dims"
    shutil.copytree(cells["_dims"], dims)
    wh = pd.read_parquet(dims / "warehouses.parquet")
    wh["TargetShrinkageRatePct"] = np.arange(len(wh), dtype=np.float64) + 0.5
    wh.to_parquet(dims / "warehouses.parquet", index=False)
    params = _params()
    inputs = build_inputs(_synthetic_demand(dims), dims, _CFG, params)
    expected = {int(k): (i + 0.5) / 100.0 for i, k in enumerate(wh.WarehouseKey)}
    assert {k: v for k, v in inputs["shrink_rate_wk"].items() if k in expected} == pytest.approx(
        {k: expected[k] for k in inputs["shrink_rate_wk"] if k in expected})


def test_seed_changes_order_outcomes(cells):
    dims = cells["_dims"]
    demand = _synthetic_demand(dims)
    a, b = _params(seed=1), _params(seed=2)
    ra, _ = simulate(build_inputs(demand, dims, _CFG, a), a)
    rb, _ = simulate(build_inputs(demand, dims, _CFG, b), b)
    assert not ra.equals(rb)
    pd.testing.assert_series_equal(ra.QuantitySold, rb.QuantitySold)


def _reference_ppf(q: float, mean: float, disp: float) -> int:
    """Quantile from the closed-form pmf (Poisson when disp is 1), via log-gamma."""
    from math import exp, lgamma, log

    cdf, k = 0.0, 0
    while True:
        if disp <= 1.0:
            logp = -mean + k * log(mean) - lgamma(k + 1)
        else:
            r = mean / (disp - 1.0)
            logp = lgamma(k + r) - lgamma(r) - lgamma(k + 1) + r * log(1 / disp) + k * log(1 - 1 / disp)
        cdf += exp(logp)
        if cdf >= q:
            return k
        k += 1


@pytest.mark.parametrize("q", [0.90, 0.95, 0.97])
def test_nb_ppf_matches_reference_quantiles(q):
    mean = np.array([0.5, 2.0, 8.0, 25.0, 30.0])
    disp = np.array([1.0, 2.5, 4.0, 6.0, 1.5])
    got = nb_ppf(np.full(len(mean), q), mean, disp)
    expected = [_reference_ppf(q, m, d) for m, d in zip(mean, disp)]
    np.testing.assert_array_equal(got, expected)


def _expected_world(path, products, *, stores=None, customers=None, organizations=None):
    subcats = pd.DataFrame({"SubcategoryKey": [1, 2], "Subcategory": ["Beverages", "Home Décor"]})
    tables = {
        "products": products, "product_subcategory": subcats, "stores": stores,
        "customers": customers, "organization_profile": organizations,
    }
    for name, frame in tables.items():
        if frame is not None:
            frame.to_parquet(path / f"{name}.parquet")


@pytest.fixture
def _quantity_settings():
    """Run with given models settings, and put the old ones back."""
    from src.engine.config.config_schema import ModelsConfig
    from src.facts.sales.sales_logic.globals import State

    saved = getattr(State, "models_cfg", None)

    def use(**sections):
        State.models_cfg = ModelsConfig.from_raw_dict({"models": sections}).models
    yield use
    State.models_cfg = saved


def _expect(path, products, family, rows=1000):
    prof = pd.DataFrame({"PopularityScore": 50.0}, index=products["ProductKey"])
    cfg = SimpleNamespace(sales=SimpleNamespace(total_rows=rows, store_demand_weight=None), stores=None)
    return _expected_units(cfg, path, prof, pd.Series(family, index=prof.index), 1)


def test_expected_demand_counts_each_product_once(tmp_path, _quantity_settings):
    """Product 2 has three versions; it sells as much as product 1, not three times as much."""
    _quantity_settings()
    products = pd.DataFrame({
        "ProductKey": [1, 2, 3, 4], "SubcategoryKey": 1, "ListPrice": 10.0, "IsCurrent": [1, 0, 0, 1],
    })
    _expected_world(tmp_path, products)
    got = _expect(tmp_path, products, [1, 2, 2, 2])
    assert got.index.tolist() == [1, 2]
    assert got[1] == pytest.approx(got[2])


def test_expected_demand_follows_min_qty_and_companies(tmp_path, _quantity_settings):
    products = pd.DataFrame({"ProductKey": [1, 2], "SubcategoryKey": 1, "ListPrice": 10.0})
    _expected_world(tmp_path, products)
    _quantity_settings(quantity={"min_qty": 1, "max_qty": 8})
    usual = _expect(tmp_path, products, [1, 2]).sum()
    _quantity_settings(quantity={"min_qty": 5, "max_qty": 8})
    assert _expect(tmp_path, products, [1, 2]).sum() >= 5 * 1000 > usual

    _quantity_settings(quantity={"min_qty": 1, "max_qty": 8})
    _expected_world(
        tmp_path, products,
        customers=pd.DataFrame({
            "CustomerID": [1, 2], "CustomerKey": [1, 2], "CustomerType": ["Individual", "Organization"]}),
        organizations=pd.DataFrame({
            "CustomerKey": [2], "NumberOfEmployees": [5000], "NumberOfLocations": [20],
            "ProcurementCycle": ["Annual"], "IsStrategicAccount": [1]}),
    )
    assert _expect(tmp_path, products, [1, 2]).sum() > 1.3 * usual


def test_store_ranges_move_expected_demand_to_what_stores_carry(tmp_path, monkeypatch):
    import src.facts.sales.prep.shopping as shopping_module

    stores = pd.DataFrame({
        "StoreKey": [1, 2], "StoreType": ["Hypermarket", "Convenience"], "RevenueClass": ["B", "B"]})
    _expected_world(tmp_path, pd.DataFrame({"ProductKey": [1]}), stores=stores)
    carries = np.array([[False] * 3, [True] * 3, [True, False, False]])
    monkeypatch.setattr(shopping_module, "build_store_ranges", lambda *args: carries)
    shopping = SimpleNamespace(
        subcat_keys=np.array([1, 2, 3]), product_subcat_pos=np.array([0, 1, 2]),
        product_base_weight=np.ones(3), subcat_cycle_months=np.array([0, 0, 60]))

    def factor(hypermarket):
        weights = {"by_type": {"Hypermarket": hypermarket, "Convenience": 1.0}}
        return _range_factor(SimpleNamespace(
            stores=SimpleNamespace(assortment=SimpleNamespace(enabled=True, coverage={}, seed=1)),
            sales=SimpleNamespace(store_demand_weight=weights)), tmp_path, shopping)

    np.testing.assert_allclose(factor(1.0), [1.5, 0.5, 1.0])     # the replacement item keeps its share
    np.testing.assert_allclose(factor(3.0), [1.25, 0.75, 1.0])   # the small store counts less


def test_mean_units():
    """One unit plus Poisson extra ones, redrawn until the line is at most max_qty."""
    from math import factorial

    lam = np.array([0.0, 0.3, 1.6])
    k = np.arange(8)
    pmf = np.array([[np.exp(-x) * x ** i / factorial(i) for i in k] for x in lam])
    expected = (pmf * (k + 1)).sum(axis=1) / pmf.sum(axis=1)
    np.testing.assert_allclose(mean_units(lam, 1, 8), expected, rtol=1e-9)
    assert mean_units(lam, 1, 8)[0] == 1.0
    np.testing.assert_allclose(mean_units(lam, 8, 8), 8.0)


def test_seasons_are_reversed_for_southern_warehouses():
    table = _season_table(True)
    half = table.shape[0] // 2
    np.testing.assert_allclose(table[:, 1:].mean(axis=1), 1.0)
    for name, code in _SEASON_CODES.items():
        north, south = table[code, 1:], table[half + code, 1:]
        shift = 6 if name in SEASONS_BY_HEMISPHERE else 0
        np.testing.assert_allclose(south, np.roll(north, shift))
    np.testing.assert_array_equal(_season_table(False), 1.0)


@pytest.mark.parametrize("bad", [{"order_outcomes": {"on_time": 0.9, "late": 0.2}},
                                 {"service_level": {"A": 1.0}},
                                 {"stocking": {"pool_scope": "planet"}}])
def test_config_validation(bad):
    from src.engine.config.config_schema import InventoryConfig

    with pytest.raises(ValueError):
        InventoryConfig.model_validate(bad)


# ----------------------------------------------------------------------
# Published schema: DDL and Power BI follow publish_policy_columns
# ----------------------------------------------------------------------

@pytest.mark.parametrize("inventory,expected", [
    ({"enabled": True}, True),
    ({"enabled": True, "publish_policy_columns": False}, False),
])
def test_ddl_follows_policy_column_setting(tmp_path, inventory, expected):
    from src.engine.config.config_schema import AppConfig
    from src.tools.sql.generate_create_table_scripts import generate_all_create_tables
    from src.utils.static_schemas import get_inventory_snapshot_schema, inventory_policy_columns

    cfg = AppConfig.model_validate({"sales": {"sales_output": "sales"}, "dates": {}, "inventory": inventory})
    assert inventory_policy_columns(cfg) is expected
    assert inventory_policy_columns(cfg.model_dump()) is expected
    _, fact_out = generate_all_create_tables(output_folder=tmp_path / "sql", cfg=cfg)
    sql = fact_out.read_text(encoding="utf-8")
    block = sql[sql.index("[InventorySnapshot]"):]
    block = block[:block.index(");")]
    for col in POLICY_COLUMNS:
        assert (f"[{col}]" in block) is expected, col
    names = [c for c, _ in get_inventory_snapshot_schema(expected)]
    assert names == list(BASE_COLUMNS + (POLICY_COLUMNS if expected else ()))


def _write_inventory_data(final: Path, file_format: str, columns) -> None:
    facts = final / "facts" / "inventory_snapshot"
    facts.mkdir(parents=True)
    frame = pd.DataFrame({c: [True if file_format == "parquet" and c.endswith("Flag") else 1] for c in columns})
    frame["SnapshotDate"] = pd.Timestamp("2024-01-01").date()
    if file_format == "csv":
        frame.to_csv(facts / "inventory_snapshot_chunk0001.csv", index=False)
    else:
        frame.to_parquet(facts.parent / "inventory_snapshot.parquet", index=False)


@pytest.mark.parametrize("file_format", ["csv", "parquet"])
@pytest.mark.parametrize("sales_output", ["sales", "sales_order", "both"])
def test_power_bi_declares_policy_columns_only_when_published(tmp_path, file_format, sales_output):
    from src.engine.powerbi_packaging import attach_pbip_project, resolve_pbip_template_root

    template = resolve_pbip_template_root(file_format=file_format, sales_output=sales_output)
    source = next(template.glob("*.SemanticModel")) / "definition" / "tables" / "Inventory.tmdl"
    for publish in (False, True):
        final = tmp_path / f"{file_format}-{sales_output}-{publish}"
        _write_inventory_data(final, file_format, BASE_COLUMNS + (POLICY_COLUMNS if publish else ()))
        attach_pbip_project(final, template, pbip_dst_name="Project")
        tmdl = next((final / "Project").glob("*.SemanticModel")) / "definition" / "tables" / "Inventory.tmdl"
        if not publish:
            assert tmdl.read_bytes() == source.read_bytes()
            continue
        raw = tmdl.read_bytes()
        # The checkout decides the template's newlines (CRLF on Windows with
        # autocrlf, LF on Linux); the injected blocks must follow the template.
        crlf = b"\r\n" in source.read_bytes()
        nl = "\r\n" if crlf else "\n"
        assert raw.count(b"\r\n") == (raw.count(b"\n") if crlf else 0), "template line endings preserved"
        text = raw.decode("utf-8")
        for col in POLICY_COLUMNS:
            assert f"\tcolumn {col}{nl}" in text and f"sourceColumn: {col}{nl}" in text
            if file_format == "csv":
                assert f'{{"{col}", Int64.Type}}' in text
        assert text.index("\tcolumn OrderUpToQuantity") < text.index("\tpartition Inventory = m")


# ----------------------------------------------------------------------
# Product versions, opening stock, shrinkage and warehouse shares
# ----------------------------------------------------------------------

def _versioned_dims(cells, tmp_path):
    """A copy of the fixture dims in which product b is a new version of product a,
    valid from 15 March 2022."""
    dims = tmp_path / "dims"
    shutil.copytree(cells["_dims"], dims)
    demand = _synthetic_demand(dims)
    a, b = (int(k) for k in demand.ProductKey.unique()[:2])
    products = pd.read_parquet(dims / "products.parquet")
    family = int(products.loc[products.ProductKey == a, "ProductID"].iloc[0])
    products.loc[products.ProductKey == b, "ProductID"] = family
    products.loc[products.ProductKey == a, ["EffectiveStartDate", "IsCurrent"]] = [pd.Timestamp("2020-01-01").date(), False]
    products.loc[products.ProductKey == b, ["EffectiveStartDate", "IsCurrent"]] = [pd.Timestamp("2022-03-15").date(), True]
    products.to_parquet(dims / "products.parquet", index=False)
    prof = pd.read_parquet(dims / "product_profile.parquet")
    prof.loc[prof.ProductKey == b, "ProductID"] = family
    prof.to_parquet(dims / "product_profile.parquet", index=False)
    return dims, demand, a, b


def test_stock_carries_over_to_the_next_product_version(cells, tmp_path):
    dims, demand, a, b = _versioned_dims(cells, tmp_path)
    params = _params()
    inv, _ = simulate(build_inputs(demand, dims, _CFG, params), params)
    family = inv[inv.ProductKey.isin([a, b])]
    assert set(family.ProductKey) == {a, b}
    # One stock point per warehouse, published under the version valid that month.
    assert not family.duplicated(["WarehouseKey", "SnapshotDate"]).any()
    date = pd.to_datetime(family.SnapshotDate)
    assert (family.ProductKey[date < "2022-04-01"] == a).all()
    assert (family.ProductKey[date >= "2022-04-01"] == b).all()
    # The balance runs on across the change of version.
    prev = _with_previous_balance(family.assign(ProductKey=b), 1)
    lhs = prev + family.QuantityReceived - family.ShrinkageQuantity - family.QuantitySold + family.ShortageQuantity
    assert (lhs == family.QuantityOnHand).all()


def test_stock_opens_in_the_first_month_when_sales_are_expected(cells):
    dims = cells["_dims"]
    demand = _synthetic_demand(dims)
    params = _params(pool_below=0.0)
    busy = SimpleNamespace(sales=SimpleNamespace(total_rows=40_000_000))
    early, _ = simulate(build_inputs(demand, dims, busy, params), params)
    unknown = SimpleNamespace(sales=SimpleNamespace(total_rows=0))
    late, _ = simulate(build_inputs(demand, dims, unknown, params), params)
    assert pd.to_datetime(early.SnapshotDate).min() == pd.Timestamp("2021-01-01")
    # Without expected sales a stock point waits for months with sales.
    assert pd.to_datetime(late.SnapshotDate).min() >= pd.Timestamp("2021-03-01")
    # A product that first sells later gets no stock before its first sale.
    newcomer = demand.ProductKey.unique()[0]
    moved = demand.copy()
    moved.loc[moved.ProductKey == newcomer, "Year"] += 1
    moved = moved[moved.Year <= 2023]
    later, _ = simulate(build_inputs(moved, dims, busy, params), params)
    first = pd.to_datetime(later.loc[later.ProductKey == newcomer, "SnapshotDate"]).min()
    assert first >= pd.Timestamp("2022-01-01")


def test_shrinkage_loses_the_expected_units(cells, tmp_path):
    """Small stock points lose fractions of a unit a month; the total still matches the rate."""
    dims = tmp_path / "dims"
    shutil.copytree(cells["_dims"], dims)
    wh = pd.read_parquet(dims / "warehouses.parquet")
    wh["TargetShrinkageRatePct"] = 3.0
    wh.to_parquet(dims / "warehouses.parquet", index=False)
    prof = pd.read_parquet(dims / "product_profile.parquet")
    prof["IsFragile"] = 0
    prof.to_parquet(dims / "product_profile.parquet", index=False)
    params = _params()
    inv, _ = simulate(build_inputs(_synthetic_demand(dims), dims, _CFG, params), params)
    before = _with_previous_balance(inv, 1) + inv.QuantityReceived
    expected = before.sum() * 0.03 / 12.0
    assert inv.ShrinkageQuantity.sum() == pytest.approx(expected, rel=0.1)
    # Most stock points hold too little to lose a whole unit every month.
    assert (before * 0.03 / 12.0 < 1.0).mean() > 0.5


def test_online_warehouse_expects_its_customers(tmp_path):
    """Expected sales follow where people shop, not the number of stores."""
    from src.defaults import ONLINE_WAREHOUSE_KEY
    from src.facts.inventory.demand_driven import _warehouse_share

    pd.DataFrame({
        "StoreKey": [1, 2, 3, 4], "StoreType": ["Supermarket", "Supermarket", "Supermarket", "Online"],
        "RevenueClass": "B", "GeographyKey": [1, 1, 2, 1], "WarehouseKey": [1, 1, 2, ONLINE_WAREHOUSE_KEY],
    }).to_parquet(tmp_path / "stores.parquet")
    pd.DataFrame({
        "GeographyKey": [1, 2, 3], "Country": ["France", "France", "Peru"],
        "Latitude": [48.9, 43.3, -12.0], "Longitude": [2.3, 5.4, -77.0],
    }).to_parquet(tmp_path / "geography.parquet")
    # Most customers live in city 2, some in a country without stores.
    pd.DataFrame({"GeographyKey": [1] * 10 + [2] * 30 + [3] * 10}).to_parquet(tmp_path / "customers.parquet")
    shopping = SimpleNamespace(
        subcat_keys=np.array([1]), product_subcat_pos=np.array([0]),
        product_base_weight=np.ones(1), subcat_cycle_months=np.array([0]))
    cfg = SimpleNamespace(sales=SimpleNamespace(store_demand_weight=None), stores=None)
    share = _warehouse_share(cfg, tmp_path, shopping)[0]
    assert share.sum() == pytest.approx(1.0)
    assert share[2] > share[1]                                # more customers, fewer stores
    assert share[ONLINE_WAREHOUSE_KEY] > 0.2                   # Peru can only shop online
