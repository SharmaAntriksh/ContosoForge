"""Taxonomy target attainment of the generated data (roadmap Phase 6).

Usage (from the repo root):
    python scripts/realism/taxonomy_attainment.py --build --out-dir docs/realism/results
    python scripts/realism/taxonomy_attainment.py --evaluate --out-dir docs/realism/results

``--build`` runs the checked-in configuration at seeds 1-12 and 42 (``T``
names as in the sensitivity matrix) in isolated work directories and records,
per run:

* ``taxonomy_attainment.jsonl``: run-level attainment of every target
* ``taxonomy_attainment_categories.jsonl``: per category, gross margin and the
  share of lines over the discount cap, with the targets
* ``taxonomy_attainment_subcategories.jsonl``: per subcategory, December
  subcategory coverage, the sale-cohort return rate, trailing-12-month selling
  products and the clearance-flagged share, with the targets and the inputs of
  the coverage-target derivation (merchandise class, median lead time)

Runs already in ``taxonomy_attainment.jsonl`` are skipped, so an interrupted
build resumes. No generator reads the taxonomy targets, so ``--evaluate``
scores candidate coverage-target tables against the stored subcategory
coverage without generating anything and writes
``taxonomy_coverage_candidates.csv``.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.realism.common import (  # noqa: E402
    append_jsonl, check_work_dir, default_work_root, packaged_run, read_jsonl, remove_run_dir,
    run_isolated,
)
from scripts.realism.metrics import product_population_metrics  # noqa: E402
from scripts.realism.semantics_reference import (  # noqa: E402
    subcategory_coverage, taxonomy_attainment_metrics,
)
from scripts.realism.sensitivity_matrix import END_DATE  # noqa: E402

SUMMARY = "taxonomy_attainment.jsonl"
CATEGORIES = "taxonomy_attainment_categories.jsonl"
SUBCATEGORIES = "taxonomy_attainment_subcategories.jsonl"
CANDIDATES = "taxonomy_coverage_candidates.csv"
SEEDS = (*range(1, 13), 42)
# Run label -> (spec prefix, overrides). One configuration since the legacy
# inventory and promotion models were removed.
MODELS = {"current": ("T", {})}

# Candidate coverage-target tables: name -> (class base days, lead-time multiplier).
# CUR is the published table (src/defaults.py, adopted from K5 in Phase 6); PRE is
# the table published before Phase 6; the others are the reviewed alternatives.
CLASSES = ("Consumables", "Softlines", "Accessories", "Media & Games", "Electronics",
           "Leisure & Hardlines", "Home Durables")
#           Consumables Softlines Accessories Media Electronics Leisure HomeDurables
COVERAGE_CANDIDATES: dict[str, tuple[dict[str, int], float]] = {
    "CUR": (dict(zip(CLASSES, (105, 125, 125, 125, 130, 130, 145))), 1),
    "PRE": (dict(zip(CLASSES, (100, 130, 130, 130, 140, 140, 200))), 4),
    # Pre-Phase 6 class ordering, bases scaled to the demand-driven level, lead time x1.
    "K1": (dict(zip(CLASSES, (95, 115, 115, 115, 120, 120, 135))), 1),
    # Same with lead time x2 (long-lead Home Durables keep a larger premium).
    "K2": (dict(zip(CLASSES, (90, 110, 110, 110, 115, 115, 115))), 2),
    # Wider class spread: tight consumables, generous leisure and durables.
    "K3": (dict(zip(CLASSES, (85, 120, 110, 100, 110, 125, 130))), 1),
    # Everything one level, lead time x1: isolates the lead-time effect.
    "K4": (dict(zip(CLASSES, (115, 115, 115, 115, 115, 115, 115))), 1),
}


def specs() -> list[tuple[str, str, int, dict]]:
    out = []
    for model, (prefix, extra) in MODELS.items():
        for s in SEEDS:
            out.append((f"{prefix}{s:02d}", model, s, {"defaults.seed": s, **extra}))
    return out


def run_detail(final: Path, end_date: str = END_DATE) -> tuple[dict, list[dict], list[dict]]:
    """Run-level attainment plus per-category and per-subcategory rows."""
    from src.dimensions.products.taxonomy_policy import catalog_inputs

    D, F = Path(final) / "dimensions", Path(final) / "facts"
    end = pd.Timestamp(end_date)
    s = pd.read_parquet(F / "sales.parquet", columns=[
        "OrderNumber", "OrderLineNumber", "OrderDate", "ProductKey", "Quantity",
        "UnitPrice", "UnitCost", "NetPrice", "DiscountAmount"])
    r = pd.read_parquet(F / "returns.parquet", columns=["OrderNumber", "OrderLineNumber", "ReturnQuantity"])
    inv = pd.read_parquet(F / "inventory_snapshot.parquet",
                          columns=["ProductKey", "SnapshotDate", "QuantityOnHand", "QuantitySold"])
    products = pd.read_parquet(D / "products.parquet",
                               columns=["ProductKey", "ProductID", "SubcategoryKey", "IsCurrent"])
    profile = pd.read_parquet(D / "product_profile.parquet", columns=["ProductKey", "LeadTimeDays"])
    subcategory = pd.read_parquet(D / "product_subcategory.parquet")
    category = pd.read_parquet(D / "product_category.parquet")

    prod = products.drop_duplicates("ProductKey").set_index("ProductKey")
    sub = s.ProductKey.map(prod.SubcategoryKey)
    cat = sub.map(subcategory.set_index("SubcategoryKey").CategoryKey)
    q = s.Quantity.astype("float64")

    # Categories: margin and lines over the cap.
    net, cost = s.NetPrice * q, s.UnitCost * q
    gm = 1 - cost.groupby(cat).sum() / net.groupby(cat).sum()
    cap = cat.map(category.set_index("CategoryKey").MaxDiscountPct).astype("float64")
    over_cap = ((s.DiscountAmount / s.UnitPrice) > cap).groupby(cat).mean()
    cats = category.set_index("CategoryKey")
    cat_rows = [{
        "CategoryKey": int(k), "Category": str(cats.Category[k]),
        "gm": float(gm.get(k, np.nan)), "TargetGrossMarginPct": float(cats.TargetGrossMarginPct[k]),
        "over_cap_share": float(over_cap.get(k, np.nan)), "MaxDiscountPct": float(cats.MaxDiscountPct[k]),
    } for k in cats.index]

    # Subcategories: coverage at every December snapshot, returns, assortment, clearance.
    snaps = pd.to_datetime(inv.SnapshotDate)
    decembers = sorted(d for d in snaps.unique() if pd.Timestamp(d).month == 12)
    pk_sub = prod.SubcategoryKey
    coverage = {pd.Timestamp(d).year: subcategory_coverage(inv, pk_sub, pd.Timestamp(d)) for d in decembers}
    returned = s[["OrderNumber", "OrderLineNumber"]].merge(
        r.groupby(["OrderNumber", "OrderLineNumber"], as_index=False).ReturnQuantity.sum(),
        on=["OrderNumber", "OrderLineNumber"], how="left").ReturnQuantity.fillna(0).to_numpy()
    return_rate = pd.Series(returned, index=s.index).groupby(sub).sum() / q.groupby(sub).sum()
    recent = pd.to_datetime(s.OrderDate) > end - pd.DateOffset(years=1)
    selling = s.ProductKey[recent].map(prod.ProductID).groupby(sub[recent]).nunique()
    pop, flagged = product_population_metrics(s, products, subcategory, end)
    id_sub = products.drop_duplicates("ProductID").set_index("ProductID").SubcategoryKey
    sold_ids = s.ProductKey.map(prod.ProductID).unique()
    flagged_sold = flagged[flagged.index.isin(sold_ids)]
    flagged_share = flagged_sold.groupby(id_sub.reindex(flagged_sold.index)).mean()
    lead = catalog_inputs(products, profile).set_index("SubcategoryKey").MedianLeadTimeDays

    sub_rows = []
    for row in subcategory.itertuples(index=False):
        k = int(row.SubcategoryKey)
        out = {
            "SubcategoryKey": k, "MerchandiseClass": row.MerchandiseClass,
            "MedianLeadTimeDays": float(lead.get(k, np.nan)),
            "TargetStockCoverageDays": int(row.TargetStockCoverageDays),
            "return_rate": float(return_rate.get(k, np.nan)),
            "ReturnRateThresholdPct": float(row.ReturnRateThresholdPct),
            "selling_12m": int(selling.get(k, 0)), "TargetAssortmentSize": int(row.TargetAssortmentSize),
            "clearance_flagged_share": float(flagged_share.get(k, np.nan)),
        }
        for year, cov in coverage.items():
            out[f"cov_dec_{year}"] = float(cov.get(k, np.nan))
        sub_rows.append(out)

    summary = {
        "categories_meeting_gm": int(sum(r_["gm"] >= r_["TargetGrossMarginPct"] for r_ in cat_rows)),
        "categories_with_sales": int(gm.notna().sum()),
        "clearance_flagged_share": pop["clearance_flagged_share"],
        **taxonomy_attainment_metrics(s, r, products, subcategory, category, end),
    }
    target = subcategory.set_index("SubcategoryKey").TargetStockCoverageDays
    for year, cov in coverage.items():
        summary[f"coverage_over_target_dec_{year}"] = int((cov > target.reindex(cov.index)).sum())
        summary[f"coverage_stocked_dec_{year}"] = int(cov.size)
    return summary, cat_rows, sub_rows


def candidate_targets(sub: pd.DataFrame, base: dict[str, int], multiplier: float) -> pd.Series:
    """The published derivation (taxonomy_policy.enrich_subcategory) with other parameters."""
    from src.dimensions.products.taxonomy_policy import _round_to_step
    from src.defaults import TAXONOMY_COVERAGE_ROUND_DAYS

    lead_term = np.where(sub.MedianLeadTimeDays.isna(), 0.0, multiplier * sub.MedianLeadTimeDays)
    raw = sub.MerchandiseClass.map(base).astype("float64").to_numpy() + lead_term
    return pd.Series(_round_to_step(raw, TAXONOMY_COVERAGE_ROUND_DAYS), index=sub.index)


def evaluate_candidates(sub: pd.DataFrame,
                        candidates: dict[str, tuple[dict[str, int], float]] = COVERAGE_CANDIDATES
                        ) -> pd.DataFrame:
    """Share of stocked subcategories over the coverage target, per run and December,
    summarized per candidate and model across seeds 1-12 (seed 42 reported apart)."""
    years = sorted(int(c[8:]) for c in sub.columns if c.startswith("cov_dec_"))
    rows = []
    for name, (base, mult) in candidates.items():
        target = candidate_targets(sub, base, mult)
        for (run, model, seed), g in sub.groupby(["name", "model", "seed"]):
            t = target.loc[g.index]
            shares = {}
            for y in years:
                cov = g[f"cov_dec_{y}"]
                stocked = cov.notna()
                shares[y] = float((cov[stocked] > t[stocked]).mean()) if stocked.any() else np.nan
            by_class = (g[f"cov_dec_{years[-1]}"] > t).groupby(g.MerchandiseClass).mean()
            rows.append({"candidate": name, "model": model, "seed": seed,
                         **{f"over_dec_{y}": v for y, v in shares.items()},
                         "over_all_decembers": float(np.nanmean(list(shares.values()))),
                         "over_year_range": float(np.nanmax(list(shares.values())) - np.nanmin(list(shares.values()))),
                         "classes_over_last": int((by_class > 0).sum()),
                         "classes_under_last": int((by_class < 1).sum()),
                         "target_min": int(t.min()), "target_median": float(t.median()),
                         "target_max": int(t.max())})
    per_run = pd.DataFrame(rows)
    sweep = per_run[per_run.seed != 42]
    agg = sweep.groupby(["candidate", "model"]).agg(
        over_median=("over_all_decembers", "median"), over_min=("over_all_decembers", "min"),
        over_max=("over_all_decembers", "max"), year_range_median=("over_year_range", "median"),
        **{f"over_dec_{y}_median": (f"over_dec_{y}", "median") for y in years},
        target_median=("target_median", "median"))
    ref = per_run[per_run.seed == 42].set_index(["candidate", "model"]).over_all_decembers.rename("over_seed42")
    return agg.join(ref).reset_index()


def _load_detail(out_dir: Path, name: str) -> pd.DataFrame:
    return pd.DataFrame(read_jsonl(out_dir / name))


def build(out_dir: Path, work_root: Path, only: list[str] | None, keep: bool) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    done = {row["name"] for row in read_jsonl(out_dir / SUMMARY)}
    # Drop detail rows of a run that was interrupted before its summary row.
    for name in (CATEGORIES, SUBCATEGORIES):
        rows = read_jsonl(out_dir / name)
        if any(r["name"] not in done for r in rows):
            (out_dir / name).unlink()
            for r in rows:
                if r["name"] in done:
                    append_jsonl(out_dir / name, r)
    work_root = check_work_dir(work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    status = 0
    for name, model, seed, overrides in specs():
        if (only and name not in only) or name in done:
            continue
        base = work_root / f"taxonomy_{name}"
        log = work_root / f"taxonomy_{name}.log"
        t0 = time.time()
        rc = run_isolated(base, overrides, log=log)
        if rc != 0:
            print(f"{name}: pipeline failed (rc={rc}); see {log}", flush=True)
            status = 1
            continue
        summary, cat_rows, sub_rows = run_detail(packaged_run(base))
        head = {"name": name, "model": model, "seed": seed}
        for r in cat_rows:
            append_jsonl(out_dir / CATEGORIES, {**head, **r})
        for r in sub_rows:
            append_jsonl(out_dir / SUBCATEGORIES, {**head, **r})
        append_jsonl(out_dir / SUMMARY, {**head, "overrides": overrides, **summary,
                                         "secs": round(time.time() - t0, 1)})
        log.unlink(missing_ok=True)
        if not keep:
            remove_run_dir(base)
        print(f"{name}: {round(time.time() - t0, 1)}s", flush=True)
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--build", action="store_true", help="generate and record the runs")
    ap.add_argument("--evaluate", action="store_true", help="score the coverage-target candidates")
    ap.add_argument("--only", nargs="*", help="run names to build (default: all)")
    ap.add_argument("--work-root", type=Path, default=default_work_root() / "taxonomy")
    ap.add_argument("--keep-runs", action="store_true")
    args = ap.parse_args(argv)
    if not (args.build or args.evaluate):
        ap.error("give --build and/or --evaluate")
    status = 0
    if args.build:
        status = build(args.out_dir, args.work_root, args.only, args.keep_runs)
    if args.evaluate:
        result = evaluate_candidates(_load_detail(args.out_dir, SUBCATEGORIES))
        result.to_csv(args.out_dir / CANDIDATES, index=False, lineterminator="\n", float_format="%.4f")
        with pd.option_context("display.width", 200, "display.max_columns", 30):
            print(result)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
