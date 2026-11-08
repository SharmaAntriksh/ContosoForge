"""Observed customer activity, independent of synthetic dimension estimates.

One row per durable CustomerID and transaction CurrencyKey. Amounts are net of
discounts, before returns, in the transaction currency: currencies are never
silently summed or converted. Inputs can be streamed as batches; exact distinct
orders require memory proportional to the distinct entity/currency/order tuples.
"""
from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from src.exceptions import ValidationError


def summarize_customer_activity(
    customers: pd.DataFrame,
    sales_batches: Iterable[pd.DataFrame],
    *,
    window_start,
    as_of,
) -> pd.DataFrame:
    """Aggregate emitted sales; missing order identifiers produce null order metrics.

    Zero-purchase entities receive a row with null currency, zero revenue, and
    null purchase dates/recency/frequency/AOV. Distinct counts are only available
    when all input batches include non-null OrderNumber. No sales inputs mutate.
    """
    lo, hi = pd.Timestamp(window_start).normalize(), pd.Timestamp(as_of).normalize()
    if lo > hi:
        raise ValidationError("window_start must be <= as_of")
    if customers["CustomerKey"].duplicated().any():
        raise ValidationError("CustomerKey must be unique across versions")
    identity = customers.set_index("CustomerKey")["CustomerID"]
    totals = {}
    orders_available = True
    for batch in sales_batches:
        required = {"CustomerKey", "CurrencyKey", "OrderDate", "NetPrice", "Quantity"}
        if not required.issubset(batch):
            raise ValidationError(f"Sales batch missing {sorted(required - set(batch))}")
        orders_available &= "OrderNumber" in batch and batch["OrderNumber"].notna().all()
        dates = pd.to_datetime(batch["OrderDate"], errors="raise").dt.normalize()
        selected = batch.loc[dates.between(lo, hi)].copy()
        if selected.empty:
            continue
        selected["CustomerID"] = selected["CustomerKey"].map(identity)
        if selected["CustomerID"].isna().any() or selected["CurrencyKey"].isna().any():
            raise ValidationError("Sales contain an unknown customer or missing currency")
        selected["OrderDate"] = dates.loc[selected.index]
        revenue = pd.to_numeric(selected["NetPrice"]) * pd.to_numeric(selected["Quantity"])
        if not np.isfinite(revenue.to_numpy(dtype="float64")).all():
            raise ValidationError("Sales revenue must be finite")
        selected["_Revenue"] = revenue
        for (entity, currency), group in selected.groupby(["CustomerID", "CurrencyKey"], sort=True):
            state = totals.setdefault((int(entity), int(currency)), [0.0, None, None, set()])
            state[0] += float(group["_Revenue"].sum())
            first, last = group["OrderDate"].min(), group["OrderDate"].max()
            state[1] = first if state[1] is None else min(state[1], first)
            state[2] = last if state[2] is None else max(state[2], last)
            if "OrderNumber" in group:
                state[3].update(group["OrderNumber"].dropna().tolist())
    rows = []
    purchased = set()
    for (entity, currency), (revenue, first, last, orders) in sorted(totals.items()):
        purchased.add(entity)
        count = len(orders) if orders_available else None
        rows.append({
            "CustomerID": entity, "CurrencyKey": currency,
            "ObservedRevenue": revenue, "ObservedOrderCount": count,
            "FirstPurchaseDate": first, "LastPurchaseDate": last,
            "RecencyDays": (hi - last).days,
            "PurchaseFrequencyDays": (last - first).days / (count - 1) if count is not None and count > 1 else None,
            "RealizedAverageOrderValue": revenue / count if count else None,
        })
    for entity in sorted(set(customers["CustomerID"]) - purchased):
        rows.append({"CustomerID": entity, "CurrencyKey": None, "ObservedRevenue": 0.0,
                     "ObservedOrderCount": 0 if orders_available else None,
                     "FirstPurchaseDate": None, "LastPurchaseDate": None,
                     "RecencyDays": None, "PurchaseFrequencyDays": None,
                     "RealizedAverageOrderValue": None})
    result = pd.DataFrame(rows)
    for col in ("CustomerID", "CurrencyKey", "ObservedOrderCount", "RecencyDays"):
        result[col] = pd.array(result[col], dtype="Int64")
    for col in ("FirstPurchaseDate", "LastPurchaseDate"):
        result[col] = pd.to_datetime(result[col])
    result["ObservationStartDate"] = lo
    result["AsOfDate"] = hi
    result["OrderMetricsAvailable"] = bool(orders_available)
    return result.sort_values(["CustomerID", "CurrencyKey"], kind="stable", ignore_index=True)


def aggregate_nps(profiles: pd.DataFrame) -> float | None:
    """Aggregate individual recommendation responses once per durable entity."""
    entity = profiles.drop_duplicates("CustomerID")
    scores = pd.to_numeric(entity["RecommendationScore"], errors="coerce").dropna()
    if not scores.between(0, 10).all():
        raise ValidationError("RecommendationScore must be in [0, 10]")
    return float(100 * ((scores >= 9).mean() - (scores <= 6).mean())) if len(scores) else None
