"""Inventory ablation: replay a run's demand through the unmodified inventory engine.

Usage (from the repo root):
    # build an isolated reference run first, then replay it
    python scripts/realism/inventory_ablation.py --build --set defaults.seed=42 --label full --out-dir <dir>
    python scripts/realism/inventory_ablation.py --build --set defaults.seed=42 --set scale.products.catalog=contoso --label contoso --out-dir <dir>
    # or replay an existing isolated run directory (has dims/ and final/)
    python scripts/realism/inventory_ablation.py --run-dir <work_dir> --label full --out-dir <dir>

The published InventorySnapshot is turned back into (product, warehouse, month)
demand and passed to ``compute_inventory_snapshots`` in one process with the
run's own dimension files. Each variant changes one in-memory input (product
attribute arrays, the demand frame or the engine config); nothing on disk is
modified. Variants are compared with the unmodified replay (V0), not with the
published file.

The replay reproduces the published snapshot exactly when the original run used
the single-process inventory path. Runs with at least
INVENTORY_PARALLEL_THRESHOLD qualifying pairs are simulated per warehouse chunk
with seed + chunk index, and the original pair order is not recoverable from
the snapshot, so their replay matches statistically rather than bit for bit
(seed-42 full catalog: 197.677 vs 197.700 days).

Writes <out-dir>/inventory_ablation_<label>_{variants,bands,years,profile}.csv
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.realism.common import (  # noqa: E402
    check_work_dir, default_work_root, packaged_run, parse_sets, remove_run_dir, run_isolated,
)
from src.facts.inventory.engine import (  # noqa: E402
    InventoryConfig, _load_product_attrs, compute_inventory_snapshots,
)

DAYS_PER_MONTH = 365.25 / 12
BANDS = [0, 1, 3, 10, 30, np.inf]
BAND_LABELS = ["<1", "1-3", "3-10", "10-30", "30+"]


def replay_config(run_config: dict) -> InventoryConfig:
    """The run's own inventory settings; pair filters off (pairs are already filtered)."""
    raw = dict(run_config.get("inventory") or {})
    shrink = raw.get("shrinkage") or {}
    if str(raw.get("grain", "monthly")).lower() != "monthly":
        raise SystemExit("inventory ablation supports monthly-grain runs only")
    return InventoryConfig(
        enabled=True,
        seed=int(raw.get("seed", 42)),
        grain="monthly",
        initial_stock_multiplier=float(raw.get("initial_stock_multiplier", 3.0)),
        reorder_compliance=float(raw.get("reorder_compliance", 0.85)),
        lead_time_variance=float(raw.get("lead_time_variance", 0.20)),
        overstock_bias=float(raw.get("overstock_bias", 1.15)),
        shrinkage_enabled=bool(shrink.get("enabled", True)),
        shrinkage_rate=float(shrink.get("rate", 0.02)),
        min_demand_months=0,
        abc_filter=None,
        abc_stock_multiplier=dict(raw.get("abc_stock_multiplier") or {"A": 1.3, "B": 1.0, "C": 0.7}),
    )


def demand_from_snapshot(inv: pd.DataFrame) -> pd.DataFrame:
    d = pd.to_datetime(inv.SnapshotDate)
    return pd.DataFrame({
        "ProductKey": inv.ProductKey, "WarehouseKey": inv.WarehouseKey,
        "Year": d.dt.year, "Month": d.dt.month, "QuantitySold": inv.QuantitySold,
    })


def snapshot_metrics(snap: pd.DataFrame, warehouses: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    s = snap.assign(SnapshotDate=pd.to_datetime(snap.SnapshotDate))
    pair = s.groupby(["ProductKey", "WarehouseKey"]).agg(q=("QuantityOnHand", "mean"), d=("QuantitySold", "mean"))
    pair["cov"] = pair.q / (pair.d / DAYS_PER_MONTH)
    w = s.groupby("WarehouseKey").agg(q=("QuantityOnHand", "mean"), d=("QuantitySold", "mean"))
    w["unit_turn"] = w.d * 12 / w.q
    w = w.join(warehouses.set_index("WarehouseKey"))
    return {
        "rows": int(len(s)),
        "agg_cov_days": float(s.QuantityOnHand.sum() / (s.QuantitySold.sum() / DAYS_PER_MONTH)),
        "median_pair_cov_days": float(pair["cov"].median()),
        "p90_pair_cov_days": float(pair["cov"].quantile(0.9)),
        "share_pairs_cov_gt_180": float((pair["cov"] > 180).mean()),
        "stockout_rate": float(s.StockoutFlag.astype(bool).mean()),
        "unit_turnover_median_warehouse": float(w.unit_turn.median()),
        "target_turnover_median_warehouse": float(w.TargetInventoryTurnover.median()),
        "reorder_flag_rate": float(s.ReorderFlag.astype(bool).mean()),
        "receipt_rate": float((s.QuantityReceived > 0).mean()),
    }, pair


def demand_bands(pair: pd.DataFrame) -> pd.DataFrame:
    p = pair.reset_index()
    p["band"] = pd.cut(p.d, BANDS, labels=BAND_LABELS, right=False)
    out = p.groupby("band", observed=True).agg(pairs=("cov", "size"), median_cov_days=("cov", "median"),
                                               units=("d", "sum"))
    out["units_share"] = out.units / out.units.sum()
    return out.drop(columns="units").reset_index()


def variants(base_arrays: dict, demand: pd.DataFrame, icfg: InventoryConfig) -> list[tuple]:
    n = len(base_arrays["ProductKey"])
    ones = np.ones(n, dtype=np.int32)
    zeros = np.zeros(n, dtype=np.int32)

    def patched(**cols):
        a = dict(base_arrays)
        a.update(cols)
        return a

    def scaled(k):
        return demand.assign(QuantitySold=(demand.QuantitySold * k).round().astype(np.int32))

    return [
        ("V0 baseline replay", base_arrays, demand, icfg),
        ("V1 CasePackQty = 1", patched(CasePackQty=ones), demand, icfg),
        ("V2 profile ReorderPointUnits = 0", patched(ReorderPointUnits=zeros), demand, icfg),
        ("V3 CasePackQty = 1 + ReorderPointUnits = 0", patched(CasePackQty=ones, ReorderPointUnits=zeros), demand, icfg),
        ("V4 demand x3.3", base_arrays, scaled(3.3), icfg),
        ("V5 demand x3.3 + CasePackQty = 1", patched(CasePackQty=ones), scaled(3.3), icfg),
        ("V6 demand x0.3", base_arrays, scaled(0.3), icfg),
        ("V7 reorder_compliance = 1.0", base_arrays, demand, dataclasses.replace(icfg, reorder_compliance=1.0)),
        ("V8 ReorderPointUnits x10", patched(ReorderPointUnits=base_arrays["ReorderPointUnits"] * 10), demand, icfg),
    ]


def run_ablation(run_dir: Path, label: str, out_dir: Path) -> pd.DataFrame:
    import yaml

    final = packaged_run(run_dir)
    dims = run_dir / "dims"
    run_cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    icfg = replay_config(run_cfg)
    inv = pd.read_parquet(final / "facts" / "inventory_snapshot.parquet")
    demand = demand_from_snapshot(inv)
    attrs = _load_product_attrs(dims)
    base_arrays = {c: attrs[c].to_numpy(copy=True) for c in attrs.columns}
    warehouses = pd.read_parquet(dims / "warehouses.parquet", columns=["WarehouseKey", "TargetInventoryTurnover"])

    rows, band_frames = [], []
    published, _ = snapshot_metrics(inv, warehouses)
    rows.append({"label": label, "variant": "published snapshot", **published})
    for name, arrays, dem, cfg in variants(base_arrays, demand, icfg):
        snap = compute_inventory_snapshots(dem, dims, cfg, product_attrs_arrays=arrays)
        m, pair = snapshot_metrics(snap, warehouses)
        rows.append({"label": label, "variant": name, **m})
        band_frames.append(demand_bands(pair).assign(label=label, variant=name))
        print(f"{label}: {name} done", flush=True)
    result = pd.DataFrame(rows)

    years = inv.assign(Year=pd.to_datetime(inv.SnapshotDate).dt.year).groupby("Year").agg(
        on_hand=("QuantityOnHand", "sum"), sold=("QuantitySold", "sum")).reset_index()
    years["cov_days"] = years.on_hand / (years.sold / DAYS_PER_MONTH)

    profile = pd.read_parquet(dims / "product_profile.parquet",
                              columns=["ProductKey", "ReorderPointUnits", "CasePackQty", "LeadTimeDays", "PopularityScore"])
    months = pd.to_datetime(inv.SnapshotDate).nunique()
    per_product = inv.groupby("ProductKey").agg(units=("QuantitySold", "sum"), warehouses=("WarehouseKey", "nunique"))
    x = profile.set_index("ProductKey").join(per_product, how="inner")
    x["units_per_month_per_warehouse"] = x.units / months / x.warehouses
    x["rop_months_of_demand"] = x.ReorderPointUnits / x.units_per_month_per_warehouse
    summary = x[["ReorderPointUnits", "units_per_month_per_warehouse", "rop_months_of_demand", "CasePackQty",
                 "warehouses", "LeadTimeDays"]].describe(percentiles=[0.1, 0.5, 0.9]).T.reset_index(names="column")
    summary["popularity_units_rank_corr"] = x.PopularityScore.rank().corr(x.units.rank())
    summary.insert(0, "label", label)

    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / f"inventory_ablation_{label}_variants.csv", index=False)
    pd.concat(band_frames).to_csv(out_dir / f"inventory_ablation_{label}_bands.csv", index=False)
    years.assign(label=label).to_csv(out_dir / f"inventory_ablation_{label}_years.csv", index=False)
    summary.to_csv(out_dir / f"inventory_ablation_{label}_profile.csv", index=False)
    replay = result.set_index("variant")
    published_cov = replay.loc["published snapshot", "agg_cov_days"]
    replay_cov = replay.loc["V0 baseline replay", "agg_cov_days"]
    print(f"{label}: published coverage {published_cov:.3f} days, unmodified replay {replay_cov:.3f} days "
          f"({(replay_cov / published_cov - 1):+.4%})", flush=True)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run-dir", type=Path, help="existing isolated run directory")
    src.add_argument("--build", nargs="?", const="{}",
                     help="build an isolated run first (optional JSON overrides; prefer --set)")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="config override for --build, e.g. --set defaults.seed=42 (repeatable)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--work-root", type=Path, default=default_work_root())
    args = ap.parse_args(argv)

    if args.build is not None:
        run_dir = check_work_dir(args.work_root) / f"inventory_ablation_{args.label}"
        overrides = {**json.loads(args.build), **parse_sets(args.set)}
        if run_isolated(run_dir, overrides) != 0:
            raise SystemExit("isolated run failed")
    else:
        run_dir = check_work_dir(args.run_dir)
    result = run_ablation(run_dir, args.label, args.out_dir)
    print(result[["variant", "agg_cov_days", "stockout_rate", "reorder_flag_rate"]].round(3).to_string(index=False))
    if args.build is not None:
        remove_run_dir(run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
