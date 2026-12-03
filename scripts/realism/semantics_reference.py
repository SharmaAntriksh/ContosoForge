"""Analytical-semantics figures for one reference run (roadmap Phase 2).

Usage (from the repo root):
    python scripts/realism/semantics_reference.py --results docs/realism/results/semantics_reference.jsonl
    python scripts/realism/semantics_reference.py --results <out.jsonl> --set defaults.seed=7 --name "seed 7"
    python scripts/realism/semantics_reference.py --results <out.jsonl> --from-run <packaged run folder>

Runs the pipeline in an isolated work directory (default:
<system temp>/contosoforge-realism/semantics), scores the packaged output and
appends one row to the results file. ``--from-run`` scores an existing packaged
folder instead of generating one. The figures back the definitions in
docs/ANALYTICAL_SEMANTICS.md:

* currency: nominal totals and ratios summed across currencies vs the same
  amounts converted to USD at the order month's ``AvgRate``
* returns: return lag, events after the end date, and sale-month cohort rates
  as of the end date vs eventual
* coverage: the three coverage metrics, the TargetStockCoverageDays range and
  December over-target counts
* clearance: inventory state of clearance-flagged products at the last snapshot
* inventory policy: ``ReorderFlag`` rate, the share of rows whose position is
  at or below the profile reorder point, and unit vs cost-based turnover
* taxonomy attainment: lines over the category discount cap, subcategories
  over the return threshold, subcategories meeting the assortment target
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.realism.common import (  # noqa: E402
    append_jsonl, check_work_dir, default_work_root, packaged_run, parse_sets, read_jsonl,
    remove_run_dir, run_isolated,
)
from scripts.realism.metrics import days_per_period, product_population_metrics  # noqa: E402

END_DATE = "2025-12-31"
BASE_CURRENCY = "USD"


# ---------------------------------------------------------------------------
# Currency
# ---------------------------------------------------------------------------

def usd_rates(s: pd.DataFrame, fx_monthly: pd.DataFrame, currency: pd.DataFrame) -> pd.Series:
    """Per sales line, units of the line's currency per USD for its order month.

    ``ExchangeRatesMonthly`` holds USD -> X rates, so a local amount converts to
    USD by dividing by the rate. USD itself has no row and uses 1.
    """
    month = pd.to_datetime(s.OrderDate).dt.to_period("M").dt.to_timestamp()
    usd_key = int(currency.loc[currency.CurrencyCode == BASE_CURRENCY, "CurrencyKey"].iloc[0])
    fx = fx_monthly[fx_monthly.FromCurrency == BASE_CURRENCY].assign(Date=pd.to_datetime(fx_monthly.Date))
    lookup = fx.set_index(["Date", "ToCurrencyKey"]).AvgRate.astype("float64")
    idx = pd.MultiIndex.from_arrays([month, s.CurrencyKey])
    rate = pd.Series(lookup.reindex(idx).to_numpy(), index=s.index)
    rate[s.CurrencyKey.eq(usd_key)] = 1.0
    if rate.isna().any():
        missing = sorted(set(s.CurrencyKey[rate.isna()]))
        raise ValueError(f"No monthly AvgRate for currency keys {missing}")
    return rate


def currency_conversion_metrics(s: pd.DataFrame, fx_monthly: pd.DataFrame,
                                currency: pd.DataFrame) -> dict:
    q = s.Quantity.astype("float64")
    gross, net, cost, disc = s.UnitPrice * q, s.NetPrice * q, s.UnitCost * q, s.DiscountAmount * q
    rate = usd_rates(s, fx_monthly, currency)
    code = s.CurrencyKey.map(currency.set_index("CurrencyKey").CurrencyCode)
    m = {
        "net_sales_nominal": float(net.sum()),
        "net_sales_usd": float((net / rate).sum()),
        "gm_nominal": float(1 - cost.sum() / net.sum()),
        "gm_usd": float(1 - (cost / rate).sum() / (net / rate).sum()),
        "discount_rate_nominal": float(disc.sum() / gross.sum()),
        "discount_rate_usd": float((disc / rate).sum() / (gross / rate).sum()),
    }
    nominal_share = net.groupby(code).sum() / net.sum()
    usd_share = (net / rate).groupby(code).sum() / (net / rate).sum()
    gm_by_currency = 1 - cost.groupby(code).sum() / net.groupby(code).sum()
    for c in sorted(nominal_share.index):
        m[f"net_share_nominal_{c}"] = float(nominal_share[c])
        m[f"net_share_usd_{c}"] = float(usd_share[c])
    m["gm_min_currency"] = float(gm_by_currency.min())
    m["gm_max_currency"] = float(gm_by_currency.max())
    return m


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------

def return_maturity_metrics(s: pd.DataFrame, r: pd.DataFrame, end: pd.Timestamp,
                            cohorts: int = 3) -> dict:
    """Lag and cohort completeness of returns, by sale month.

    A cohort's rate is returned units of lines sold in that month divided by
    the units sold in it; "as of end" counts only return events dated on or
    before *end*, "eventual" counts every generated event.
    """
    lines = s[["OrderNumber", "OrderLineNumber", "OrderDate", "Quantity"]].assign(
        OrderDate=pd.to_datetime(s.OrderDate))
    ev = r[["OrderNumber", "OrderLineNumber", "ReturnDate", "ReturnQuantity"]].merge(
        lines[["OrderNumber", "OrderLineNumber", "OrderDate"]],
        on=["OrderNumber", "OrderLineNumber"], how="left", validate="many_to_one")
    if ev.OrderDate.isna().any():
        raise ValueError("Return events without a sold line")
    ev["ReturnDate"] = pd.to_datetime(ev.ReturnDate)
    lag = (ev.ReturnDate - ev.OrderDate).dt.days
    m = {
        "return_events": int(len(ev)),
        "return_lag_days_median": float(lag.median()),
        "return_lag_days_max": int(lag.max()),
        "return_events_after_end_share": float((ev.ReturnDate > end).mean()),
        "return_unit_rate": float(ev.ReturnQuantity.sum() / lines.Quantity.sum()),
    }
    sold = lines.Quantity.groupby(lines.OrderDate.dt.to_period("M")).sum().astype("float64")
    cohort = ev.OrderDate.dt.to_period("M")
    eventual = ev.ReturnQuantity.groupby(cohort).sum()
    observed = ev.ReturnQuantity[ev.ReturnDate <= end].groupby(cohort[ev.ReturnDate <= end]).sum()
    for period in sold.index[-cohorts:]:
        tag = str(period).replace("-", "_")
        m[f"cohort_{tag}_rate_as_of_end"] = float(observed.get(period, 0) / sold[period])
        m[f"cohort_{tag}_rate_eventual"] = float(eventual.get(period, 0) / sold[period])
    return m


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------

def subcategory_coverage(inv: pd.DataFrame, product_subcategory: pd.Series,
                         as_of: pd.Timestamp, window: int = 3) -> pd.Series:
    """Subcategory on hand at *as_of* / mean daily units over the *window*
    snapshot months ending there (monthly grain). Subcategories with no units
    sold in the window are omitted."""
    inv = inv.assign(SnapshotDate=pd.to_datetime(inv.SnapshotDate),
                     SubcategoryKey=inv.ProductKey.map(product_subcategory))
    months = sorted(d for d in inv.SnapshotDate.unique() if d <= as_of)[-window:]
    if not months or months[-1] != as_of:
        raise ValueError(f"No snapshot at {as_of.date()}")
    days = float(sum(pd.Timestamp(d).days_in_month for d in months))
    on_hand = inv[inv.SnapshotDate == as_of].groupby("SubcategoryKey").QuantityOnHand.sum()
    sold = inv[inv.SnapshotDate.isin(months)].groupby("SubcategoryKey").QuantitySold.sum()
    sold = sold[sold > 0]
    return (on_hand.reindex(sold.index).fillna(0) / (sold / days)).astype("float64")


def coverage_metrics(inv: pd.DataFrame, products: pd.DataFrame, subcategory: pd.DataFrame) -> dict:
    inv = inv.assign(SnapshotDate=pd.to_datetime(inv.SnapshotDate))
    per = days_per_period(inv.SnapshotDate)
    pair = inv.groupby(["ProductKey", "WarehouseKey"]).agg(q=("QuantityOnHand", "mean"),
                                                           d=("QuantitySold", "mean"))
    target = subcategory.set_index("SubcategoryKey").TargetStockCoverageDays.astype("float64")
    pk_sub = products.drop_duplicates("ProductKey").set_index("ProductKey").SubcategoryKey
    last = inv.SnapshotDate.max()
    cov_last = subcategory_coverage(inv, pk_sub, last)
    m = {
        "coverage_aggregate_days": float(inv.QuantityOnHand.sum() / (inv.QuantitySold.sum() / per)),
        "coverage_pair_median_days": float((pair.q / (pair.d / per)).median()),
        "coverage_subcategory_median_days_last": float(cov_last.median()),
        "coverage_subcategories_stocked_last": int(cov_last.size),
        "coverage_target_median_stocked_last": float(target.reindex(cov_last.index).median()),
        "coverage_target_min": float(target.min()),
        "coverage_target_max": float(target.max()),
        "coverage_target_median": float(target.median()),
        "coverage_target_distinct": int(target.nunique()),
    }
    for d in sorted(d for d in inv.SnapshotDate.unique() if pd.Timestamp(d).month == 12):
        cov = subcategory_coverage(inv, pk_sub, pd.Timestamp(d))
        year = pd.Timestamp(d).year
        m[f"coverage_over_target_dec_{year}"] = int((cov > target.reindex(cov.index)).sum())
        m[f"coverage_stocked_dec_{year}"] = int(cov.size)
    return m


# ---------------------------------------------------------------------------
# Clearance and inventory policy
# ---------------------------------------------------------------------------

def clearance_inventory_states(flagged: pd.Series, inv: pd.DataFrame, products: pd.DataFrame) -> dict:
    """Inventory state at the last snapshot of each clearance-flagged ProductID:
    stock on hand > 0, an Inventory record with zero on hand, or no record."""
    inv = inv.assign(SnapshotDate=pd.to_datetime(inv.SnapshotDate))
    last = inv[inv.SnapshotDate == inv.SnapshotDate.max()]
    pid = products.drop_duplicates("ProductKey").set_index("ProductKey").ProductID
    on_hand = last.QuantityOnHand.groupby(last.ProductKey.map(pid)).sum()
    ids = flagged[flagged].index
    n = len(ids)
    with_stock = int((on_hand.reindex(ids) > 0).sum())
    with_record = int(on_hand.reindex(ids).notna().sum())
    return {
        "clearance_flagged_ids": int(n),
        "clearance_flagged_with_stock_share": with_stock / n if n else float("nan"),
        "clearance_flagged_zero_on_hand_share": (with_record - with_stock) / n if n else float("nan"),
        "clearance_flagged_no_record_share": (n - with_record) / n if n else float("nan"),
    }


def inventory_policy_metrics(inv: pd.DataFrame, profile: pd.DataFrame, products: pd.DataFrame,
                             warehouses: pd.DataFrame) -> dict:
    """``ReorderFlag`` against the profile reorder point, and two turnover measures.

    Unit turnover per warehouse = annualized units sold / mean units on hand.
    Cost turnover per warehouse = annualized units sold at cost / mean stock at
    cost, using the product dimension's ``UnitCost`` (Inventory carries none).
    """
    inv = inv.assign(SnapshotDate=pd.to_datetime(inv.SnapshotDate))
    rp = inv.ProductKey.map(profile.drop_duplicates("ProductKey").set_index("ProductKey").ReorderPointUnits)
    position = inv.QuantityOnHand + inv.QuantityOnOrder
    periods_per_year = 12 if days_per_period(inv.SnapshotDate) < 40 else 4
    cost = inv.ProductKey.map(products.drop_duplicates("ProductKey").set_index("ProductKey").UnitCost).astype("float64")
    by_period = inv.assign(oh_cost=inv.QuantityOnHand * cost, sold_cost=inv.QuantitySold * cost).groupby(
        ["WarehouseKey", "SnapshotDate"])[["QuantityOnHand", "QuantitySold", "oh_cost", "sold_cost"]].sum()
    wh = by_period.groupby(level="WarehouseKey").mean()
    unit_turn = wh.QuantitySold * periods_per_year / wh.QuantityOnHand
    cost_turn = wh.sold_cost * periods_per_year / wh.oh_cost
    target = warehouses.set_index("WarehouseKey").TargetInventoryTurnover.reindex(wh.index)
    return {
        "reorder_flag_rate": float(inv.ReorderFlag.astype(bool).mean()),
        "position_at_or_below_profile_rp_share": float((position <= rp).mean()),
        "unit_turnover_median_warehouse": float(unit_turn.median()),
        "cost_turnover_median_warehouse": float(cost_turn.median()),
        "target_turnover_median_warehouse": float(target.median()),
    }


def taxonomy_attainment_metrics(s: pd.DataFrame, r: pd.DataFrame, products: pd.DataFrame,
                                subcategory: pd.DataFrame, category: pd.DataFrame,
                                end: pd.Timestamp) -> dict:
    """Policy attainment behind the ANALYTICAL_SEMANTICS calibration paragraph.

    * discount cap: share of a category's lines with DiscountAmount / UnitPrice
      above ``MaxDiscountPct`` (lowest and highest category)
    * return threshold: subcategories whose sale-cohort return rate (returned
      units of lines sold / units sold) exceeds ``ReturnRateThresholdPct``, over
      the full period and per sale year
    * assortment: subcategories whose distinct ``ProductID`` with sales in the
      trailing 12 months reaches ``TargetAssortmentSize``
    """
    prod = products.drop_duplicates("ProductKey").set_index("ProductKey")
    sub = s.ProductKey.map(prod.SubcategoryKey)
    cat = sub.map(subcategory.set_index("SubcategoryKey").CategoryKey)
    cap = cat.map(category.set_index("CategoryKey").MaxDiscountPct).astype("float64")
    over = (s.DiscountAmount / s.UnitPrice) > cap
    over_share = over.groupby(cat).mean()
    names = category.set_index("CategoryKey").Category

    q = s.Quantity.astype("float64")
    returned = s[["OrderNumber", "OrderLineNumber"]].merge(
        r.groupby(["OrderNumber", "OrderLineNumber"], as_index=False).ReturnQuantity.sum(),
        on=["OrderNumber", "OrderLineNumber"], how="left").ReturnQuantity.fillna(0).to_numpy()
    threshold = subcategory.set_index("SubcategoryKey").ReturnRateThresholdPct
    year = pd.to_datetime(s.OrderDate).dt.year

    def over_threshold(mask: pd.Series) -> int:
        rate = (pd.Series(returned, index=s.index)[mask].groupby(sub[mask]).sum()
                / q[mask].groupby(sub[mask]).sum())
        return int((rate > threshold.reindex(rate.index)).sum())

    per_year = [over_threshold(year == y) for y in sorted(year.unique())]
    recent = pd.to_datetime(s.OrderDate) > end - pd.DateOffset(years=1)
    selling = s.ProductKey[recent].map(prod.ProductID).groupby(sub[recent]).nunique()
    target = subcategory.set_index("SubcategoryKey").TargetAssortmentSize
    return {
        "over_cap_share_min": float(over_share.min()),
        "over_cap_share_min_category": str(names[over_share.idxmin()]),
        "over_cap_share_max": float(over_share.max()),
        "over_cap_share_max_category": str(names[over_share.idxmax()]),
        "subcategories": int(len(subcategory)),
        "return_threshold_exceeded": over_threshold(pd.Series(True, index=s.index)),
        "return_threshold_exceeded_year_min": int(min(per_year)),
        "return_threshold_exceeded_year_max": int(max(per_year)),
        "assortment_target_met": int((selling.reindex(target.index).fillna(0) >= target).sum()),
    }


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def semantics_metrics(final: Path, end_date: str = END_DATE) -> dict:
    D, F = Path(final) / "dimensions", Path(final) / "facts"
    end = pd.Timestamp(end_date)
    s = pd.read_parquet(F / "sales.parquet", columns=[
        "OrderNumber", "OrderLineNumber", "OrderDate", "ProductKey", "CurrencyKey",
        "Quantity", "UnitPrice", "UnitCost", "NetPrice", "DiscountAmount"])
    r = pd.read_parquet(F / "returns.parquet", columns=[
        "OrderNumber", "OrderLineNumber", "ReturnDate", "ReturnQuantity"])
    inv = pd.read_parquet(F / "inventory_snapshot.parquet")
    products = pd.read_parquet(D / "products.parquet",
                               columns=["ProductKey", "ProductID", "SubcategoryKey", "IsCurrent", "UnitCost"])
    subcategory = pd.read_parquet(D / "product_subcategory.parquet")
    profile = pd.read_parquet(D / "product_profile.parquet", columns=["ProductKey", "ReorderPointUnits"])
    warehouses = pd.read_parquet(D / "warehouses.parquet", columns=["WarehouseKey", "TargetInventoryTurnover"])
    fx = pd.read_parquet(D / "exchange_rates_monthly.parquet")
    currency = pd.read_parquet(D / "currency.parquet", columns=["CurrencyKey", "CurrencyCode"])

    m = currency_conversion_metrics(s, fx, currency)
    m |= return_maturity_metrics(s, r, end)
    m |= coverage_metrics(inv, products, subcategory)
    pop, flagged = product_population_metrics(s, products, subcategory, end)
    m |= pop
    m |= clearance_inventory_states(flagged, inv, products)
    m |= inventory_policy_metrics(inv, profile, products, warehouses)
    category = pd.read_parquet(D / "product_category.parquet", columns=["CategoryKey", "Category", "MaxDiscountPct"])
    m |= taxonomy_attainment_metrics(s, r, products, subcategory, category, end)
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="JSONL file to append the row to")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="dotted config override (repeatable); default defaults.seed=42")
    ap.add_argument("--name", default=None, help="row name (default: T42 seed 42 or the overrides)")
    ap.add_argument("--from-run", type=Path, default=None, help="score this packaged run folder instead")
    ap.add_argument("--work-dir", type=Path, default=default_work_root() / "semantics")
    ap.add_argument("--keep-run", action="store_true")
    args = ap.parse_args(argv)

    overrides = parse_sets(args.set) or {"defaults.seed": 42}
    name = args.name or ("T42 seed 42" if overrides == {"defaults.seed": 42} else
                         ", ".join(f"{k}={v}" for k, v in overrides.items()))
    if any(r.get("name") == name for r in read_jsonl(args.results)):
        print(f"{name!r} is already in {args.results}; delete the row or the file to rescore it")
        return 0
    if args.from_run is not None:
        final = args.from_run
    else:
        base = check_work_dir(args.work_dir)
        rc = run_isolated(base, overrides, log=Path(f"{base}.log"))
        if rc != 0:
            print(f"pipeline failed (rc={rc}); see {base}.log", file=sys.stderr)
            return rc
        final = packaged_run(base)
    row = {"name": name, "overrides": overrides, **semantics_metrics(final)}
    append_jsonl(args.results, row)
    if args.from_run is None and not args.keep_run:
        remove_run_dir(base)
    for k, v in row.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
