"""Realism metric set for one packaged run.

Definitions (also used by the realism assessment and the roadmap):

* discount_rate      = sum(DiscountAmount * Quantity) / sum(UnitPrice * Quantity)
* gm                 = 1 - sum(UnitCost * Quantity) / sum(NetPrice * Quantity)
* list_margin        = 1 - sum(UnitCost * Quantity) / sum(UnitPrice * Quantity)
  All monetary ratios here are computed on *nominal* amounts summed across
  currencies. That is a descriptive convention for comparing runs of the same
  configuration, not a currency-correct financial measure.
* promoted_line_share = share of sales lines with PromotionKey != 1
* promo_day_coverage  = share of calendar days in the sales range inside at
  least one promotion window (any channel)
* categories_meeting_gm = categories whose gm >= TargetGrossMarginPct
* clearance_flagged_share = among current ProductIDs sold by the end date,
  the share whose last sale is older than the subcategory NoSaleClearanceDays
* inv_agg_cov_days   = sum(QuantityOnHand) / (sum(QuantitySold) / days per
  snapshot period); aggregate over every product-warehouse-period row
* inv_median_pair_cov_days = median over (ProductKey, WarehouseKey) of
  mean(QuantityOnHand) / (mean(QuantitySold) / days per period)
* inv_*_rate         = share of snapshot rows with the flag set
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NO_DISCOUNT_KEY = 1


def days_per_period(snapshot_dates: pd.Series) -> float:
    months = pd.to_datetime(snapshot_dates).dt.month.nunique()
    return 365.25 / 12 if months > 4 else 365.25 / 4


def sales_metrics(s: pd.DataFrame, promotions: pd.DataFrame) -> dict:
    s = s.assign(OrderDate=pd.to_datetime(s.OrderDate))
    q = s.Quantity.astype("float64")
    gross, net, cost, disc = s.UnitPrice * q, s.NetPrice * q, s.UnitCost * q, s.DiscountAmount * q
    promo = s.PromotionKey.ne(NO_DISCOUNT_KEY)
    m = {
        "lines": int(len(s)),
        "promoted_line_share": float(promo.mean()),
        "promoted_gross_share": float(gross[promo].sum() / gross.sum()),
        "discount_rate": float(disc.sum() / gross.sum()),
        "depth_on_promoted": float(disc[promo].sum() / gross[promo].sum()),
        "list_margin": float(1 - cost.sum() / gross.sum()),
        "gm": float(1 - cost.sum() / net.sum()),
    }
    yr = s.OrderDate.dt.year
    by_year = disc.groupby(yr).sum() / gross.groupby(yr).sum()
    m["discount_rate_min_year"] = float(by_year.min())
    m["discount_rate_max_year"] = float(by_year.max())

    pr = promotions.assign(StartDate=pd.to_datetime(promotions.StartDate),
                           EndDate=pd.to_datetime(promotions.EndDate))
    real = pr[pr.PromotionKey != NO_DISCOUNT_KEY]
    days = pd.date_range(s.OrderDate.min(), s.OrderDate.max(), freq="D")
    covered = np.zeros(len(days), dtype=bool)
    for start, end in zip(real.StartDate, real.EndDate):
        covered |= (days >= start) & (days <= end)
    m["promo_day_coverage"] = float(covered.mean())
    m["n_promotions"] = int(len(real))
    by_type = disc.groupby(s.PromotionKey.map(pr.set_index("PromotionKey").PromotionType)).sum()
    by_type = by_type / by_type.sum()
    for name, share in by_type.items():
        m[f"disc_share_{name}"] = float(share)
    return m


def category_margin_metrics(s: pd.DataFrame, products: pd.DataFrame, subcategory: pd.DataFrame,
                            category: pd.DataFrame) -> dict:
    q = s.Quantity.astype("float64")
    net, cost = s.NetPrice * q, s.UnitCost * q
    pk_cat = products.merge(subcategory, on="SubcategoryKey").set_index("ProductKey").CategoryKey
    c = s.ProductKey.map(pk_cat)
    gm_c = 1 - cost.groupby(c).sum() / net.groupby(c).sum()
    target = category.set_index("CategoryKey").TargetGrossMarginPct
    return {
        "categories_meeting_gm": int((gm_c >= target.reindex(gm_c.index)).sum()),
        "categories_with_sales": int(gm_c.notna().sum()),
    }


def currency_metrics(s: pd.DataFrame) -> dict:
    q = s.Quantity.astype("float64")
    net, cost = s.NetPrice * q, s.UnitCost * q
    share = net.groupby(s.CurrencyKey).sum() / net.sum()
    gm_cur = 1 - cost.groupby(s.CurrencyKey).sum() / net.groupby(s.CurrencyKey).sum()
    return {
        "currencies": int(share.size),
        "top_currency_net_share": float(share.max()),
        "gm_spread_across_currencies": float(gm_cur.max() - gm_cur.min()),
    }


def product_population_metrics(s: pd.DataFrame, products: pd.DataFrame, subcategory: pd.DataFrame,
                               end: pd.Timestamp) -> tuple[dict, pd.Series]:
    order_date = pd.to_datetime(s.OrderDate)
    pid = s.ProductKey.map(products.set_index("ProductKey").ProductID)
    last = order_date.groupby(pid).max()
    ids = products[products.IsCurrent.astype(bool)].drop_duplicates("ProductID").set_index("ProductID")
    ids = ids.join(subcategory.set_index("SubcategoryKey").NoSaleClearanceDays, on="SubcategoryKey")
    age = (end - last.reindex(ids.index)).dt.days
    sold = age.notna()
    flagged = sold & (age > ids.NoSaleClearanceDays)
    m = {
        "catalog_product_ids": int(products.ProductID.nunique()),
        "selling_ids_ever": int(pid.nunique()),
        "selling_ids_last_12m": int(pid[order_date > end - pd.DateOffset(years=1)].nunique()),
        "clearance_flagged_share": float(flagged[sold].mean()),
        "never_sold_ids": int((~sold).sum()),
    }
    return m, flagged


def returns_metrics(r: pd.DataFrame, sold_units: float, end: pd.Timestamp) -> dict:
    return {
        "return_unit_rate": float(r.ReturnQuantity.sum() / sold_units),
        "returns_after_end_share": float((pd.to_datetime(r.ReturnDate) > end).mean()),
    }


def inventory_metrics(inv: pd.DataFrame) -> dict:
    inv = inv.assign(SnapshotDate=pd.to_datetime(inv.SnapshotDate))
    per = days_per_period(inv.SnapshotDate)
    pair = inv.groupby(["ProductKey", "WarehouseKey"]).agg(q=("QuantityOnHand", "mean"), d=("QuantitySold", "mean"))
    return {
        "inv_rows": int(len(inv)),
        "inv_pairs": int(len(pair)),
        "inv_products": int(inv.ProductKey.nunique()),
        "inv_agg_cov_days": float(inv.QuantityOnHand.sum() / (inv.QuantitySold.sum() / per)),
        "inv_median_pair_cov_days": float((pair.q / (pair.d / per)).median()),
        "inv_median_units_per_pair_period": float(pair.d.median()),
        "inv_stockout_rate": float(inv.StockoutFlag.astype(bool).mean()),
        "inv_reorder_flag_rate": float(inv.ReorderFlag.astype(bool).mean()),
        "inv_snapshot_day_values": ",".join(map(str, sorted(inv.SnapshotDate.dt.day.unique()))),
        # Demand-driven model only (its policy columns).
        **({"inv_unit_fill_rate": float(1 - inv.ShortageQuantity.sum() / inv.QuantitySold.sum())}
           if "ShortageQuantity" in inv.columns else {}),
        **({"inv_order_rate": float((inv.QuantityOrdered > 0).mean())}
           if "QuantityOrdered" in inv.columns else {}),
    }


def clearance_stock_share(flagged: pd.Series, inv: pd.DataFrame, products: pd.DataFrame) -> float:
    """Share of clearance-flagged ProductIDs with QuantityOnHand > 0 at the last snapshot.

    Products absent from Inventory (never stocked) count as "no stock record",
    not as zero stock; both fall outside this numerator.
    """
    inv = inv.assign(SnapshotDate=pd.to_datetime(inv.SnapshotDate))
    last = inv[inv.SnapshotDate == inv.SnapshotDate.max()]
    pid = products.set_index("ProductKey").ProductID
    with_stock = set(pid.reindex(last[last.QuantityOnHand > 0].ProductKey).dropna().astype(int))
    flagged_ids = set(flagged[flagged].index.astype(int))
    return float(len(flagged_ids & with_stock) / len(flagged_ids)) if flagged_ids else float("nan")


def run_metrics(final: Path, end_date: str) -> dict:
    """All metrics for one packaged run folder (``<final_output>/<timestamp ...>``)."""
    D, F = Path(final) / "dimensions", Path(final) / "facts"
    end = pd.Timestamp(end_date)
    s = pd.read_parquet(F / "sales.parquet", columns=[
        "OrderDate", "ProductKey", "PromotionKey", "CurrencyKey",
        "Quantity", "UnitPrice", "UnitCost", "NetPrice", "DiscountAmount"])
    promotions = pd.read_parquet(D / "promotions.parquet")
    products = pd.read_parquet(D / "products.parquet", columns=["ProductKey", "ProductID", "SubcategoryKey", "IsCurrent"])
    subcategory = pd.read_parquet(D / "product_subcategory.parquet",
                                  columns=["SubcategoryKey", "CategoryKey", "NoSaleClearanceDays"])
    category = pd.read_parquet(D / "product_category.parquet", columns=["CategoryKey", "TargetGrossMarginPct"])
    returns = pd.read_parquet(F / "returns.parquet", columns=["ReturnDate", "ReturnQuantity"])
    inv = pd.read_parquet(F / "inventory_snapshot.parquet")

    m = sales_metrics(s, promotions)
    m |= category_margin_metrics(s, products, subcategory, category)
    m |= currency_metrics(s)
    pop, flagged = product_population_metrics(s, products, subcategory, end)
    m |= pop
    m |= returns_metrics(returns, float(s.Quantity.sum()), end)
    m |= inventory_metrics(inv)
    m["clearance_flagged_with_stock_share"] = clearance_stock_share(flagged, inv, products)
    return m
