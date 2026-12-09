"""Complaints pipeline runner — generates complaints.parquet using
accumulated (CustomerKey, OrderNumber, OrderLineNumber) triples
from the sales pipeline.

Runs AFTER sales generation.  A configurable fraction of customers file
complaints, with most complaints linked to specific order lines and the
remainder being general service complaints.
"""
from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import cpu_count
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.defaults import (
    COMPLAINT_CHANNEL_PROBS_GENERAL,
    COMPLAINT_CHANNEL_PROBS_PHYSICAL,
    COMPLAINT_CHANNEL_PROBS_REMOTE,
    COMPLAINT_CHANNELS,
    COMPLAINT_RESOLUTION_BY_TYPE,
    COMPLAINT_RESOLUTION_TYPES,
    COMPLAINT_RESPONSE_SCALE_BY_SEVERITY,
    COMPLAINT_SEVERITY_BY_TYPE,
    COMPLAINT_SEVERITY_LEVELS,
    COMPLAINT_SLOW_RESOLUTION_FACTOR,
    FACT_MAX_PARALLEL_CHUNKS,
    NS_PER_DAY as _NS_PER_DAY,
)
from src.exceptions import ValidationError
from src.facts.complaints.accumulator import ComplaintsAccumulator
from src.facts.shared.customer_versions import load_customer_versions
from src.facts.shared.writers import write_fact_table
from src.utils.hashing import hash_u01
from src.utils.logging_utils import info, skip, warn
from src.utils.config_helpers import parse_global_dates as _parse_global_dates_shared


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_COMPLAINT_TYPES_ORDER = [
    "Product Defect",
    "Wrong Item",
    "Late Delivery",
    "Damaged In Transit",
    "Billing Error",
    "Missing Parts",
]

_COMPLAINT_TYPES_GENERAL = [
    "Service",
    "Billing Error",
]

_DELIVERY_ANCHORED_TYPES = frozenset({
    "Product Defect",
    "Wrong Item",
    "Late Delivery",
    "Damaged In Transit",
    "Missing Parts",
})

# Complaints about the transport, so only possible when there was one.
_TRANSPORT_TYPES = ("Late Delivery", "Damaged In Transit")

_COMPLAINT_DETAILS: Dict[str, list] = {
    "Product Defect": [
        "Item stopped working after a few uses",
        "Missing components in the package",
        "Product does not match the description",
        "Visible damage on arrival, packaging intact",
        "Color/size differs from what was ordered",
        "Battery drains significantly faster than advertised",
        "Strong chemical smell from the product",
    ],
    "Wrong Item": [
        "Received a completely different product",
        "Correct product but wrong variant/color",
        "Order contained someone else's items",
        "Received duplicate items instead of separate products",
    ],
    "Late Delivery": [
        "Package arrived well past the estimated date",
        "Tracking showed delivered but not received for days",
        "Delivery was rescheduled without notification",
        "Only partial order delivered, rest still pending",
    ],
    "Damaged In Transit": [
        "Box was crushed, item broken inside",
        "Water damage to product and packaging",
        "Item arrived with scratches and dents",
        "Screen cracked during shipping",
    ],
    "Billing Error": [
        "Charged twice for the same order",
        "Discount code was not applied at checkout",
        "Final charge higher than the displayed price",
        "Refund from previous return still not received",
        "Charged for items that were cancelled",
    ],
    "Service": [
        "Staff was unhelpful and dismissive",
        "Long wait time with no resolution",
        "Received conflicting information from support",
        "Store would not honor the posted return policy",
        "No follow-up after filing a complaint",
    ],
    "Missing Parts": [
        "Assembly hardware not included",
        "Accessories listed on the box were missing",
        "Manual/documentation not in the package",
    ],
}

def _cdf(rows) -> np.ndarray:
    out = np.cumsum(np.asarray(rows, dtype=np.float64), axis=-1)
    out[..., -1] = 1.0
    return out


# Every complaint type needs its own severity and resolution mix: a lookup by
# name would silently give a missing type the mix of another one.
_ALL_TYPES = set(_COMPLAINT_TYPES_ORDER) | set(_COMPLAINT_TYPES_GENERAL)
for _name, _table in (
    ("COMPLAINT_SEVERITY_BY_TYPE", COMPLAINT_SEVERITY_BY_TYPE),
    ("COMPLAINT_RESOLUTION_BY_TYPE", COMPLAINT_RESOLUTION_BY_TYPE),
):
    if set(_table) != _ALL_TYPES or set(_COMPLAINT_DETAILS) != _ALL_TYPES:
        raise ValidationError(
            f"defaults.{_name} and the complaint details must cover the same types: "
            f"{sorted(_ALL_TYPES ^ set(_table))}"
        )

_SEVERITY_VALUES = np.array(COMPLAINT_SEVERITY_LEVELS, dtype=object)
_TYPE_NAMES = np.array(sorted(COMPLAINT_SEVERITY_BY_TYPE), dtype=str)
_SEVERITY_CDF_BY_TYPE = _cdf([COMPLAINT_SEVERITY_BY_TYPE[t] for t in _TYPE_NAMES])
_RESPONSE_SCALE = np.asarray(COMPLAINT_RESPONSE_SCALE_BY_SEVERITY, dtype=np.float64)

_CHANNEL_VALUES = np.array(COMPLAINT_CHANNELS, dtype=object)
_CHANNEL_CDF_PHYSICAL = _cdf(COMPLAINT_CHANNEL_PROBS_PHYSICAL)
_CHANNEL_CDF_REMOTE = _cdf(COMPLAINT_CHANNEL_PROBS_REMOTE)
_CHANNEL_CDF_GENERAL = _cdf(COMPLAINT_CHANNEL_PROBS_GENERAL)

_STATUS_VALUES = np.array(["Resolved", "Closed", "Open", "Escalated"], dtype=object)

_RESOLUTION_TYPES = np.array(COMPLAINT_RESOLUTION_TYPES, dtype=object)
_RESOLUTION_CDF_BY_TYPE = _cdf([COMPLAINT_RESOLUTION_BY_TYPE[t] for t in _TYPE_NAMES])
_SLOW_FACTOR = int(COMPLAINT_SLOW_RESOLUTION_FACTOR)

# Fraction of complaints that are order-linked vs general
_ORDER_LINKED_RATE = 0.75

# Below this complainer count, use the serial path (spawning overhead not worth it)
_PARALLEL_THRESHOLD = 50_000

# Who complains is a fixed hash of the person's key: the complainers are the
# customers with the lowest draws. The choice is then the same whatever order
# the sales chunks arrive in, and is known before sales run, so the sales
# accumulator keeps only the order lines of customers who could be chosen:
# those whose draw is below a threshold with a wide margin over the rate.
_COMPLAINER_SALT = 0x434F4D50          # "COMP"
_CANDIDATE_MARGIN = 3.0                 # threshold = margin * rate + floor / persons
_CANDIDATE_FLOOR = 200

# Pre-flattened (type, detail) pairs — computed once at import time so neither
# the serial path nor the worker rebuild them on every call.

def _build_flat_pools():
    _ot, _od = [], []
    for ct in _COMPLAINT_TYPES_ORDER:
        for detail in _COMPLAINT_DETAILS[ct]:
            _ot.append(ct)
            _od.append(detail)
    _gt, _gd = [], []
    for ct in _COMPLAINT_TYPES_GENERAL:
        for detail in _COMPLAINT_DETAILS[ct]:
            _gt.append(ct)
            _gd.append(detail)
    return (
        np.array(_ot, dtype=object), np.array(_od, dtype=object),
        np.array(_gt, dtype=object), np.array(_gd, dtype=object),
    )

_ORDER_TYPES_FLAT, _ORDER_DETAILS_FLAT, _GENERAL_TYPES_FLAT, _GENERAL_DETAILS_FLAT = _build_flat_pools()
# The order-linked pairs left for a product that was handed over in the store.
_HANDED_OVER_PAIRS = np.flatnonzero(~np.isin(_ORDER_TYPES_FLAT, _TRANSPORT_TYPES))
# The pairs left for a shipped line that arrived on time.
_ON_TIME_SHIPPED_PAIRS = np.flatnonzero(_ORDER_TYPES_FLAT != "Late Delivery")


# ---------------------------------------------------------------------------
# Shared generation — batch RNG, used by both serial and parallel paths
# ---------------------------------------------------------------------------

def _generate_rows_batch(
    rng: np.random.Generator,
    *,
    complainer_keys: np.ndarray,
    complaints_per: np.ndarray,
    cust_orders: Dict[int, Tuple[np.ndarray, ...]],
    g_start_ns: int,
    g_end_ns: int,
    cfg: "_ComplaintsCfg",
    customer_bounds: Optional[Dict[int, Tuple[int, int]]] = None,
    event_end_ns: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Fully vectorized complaint generation — no Python row loop.

    Args:
        cust_orders: Mapping of CustomerKey to arrays for order number, line
            number, order date, delivery date, due date (nanoseconds) and
            whether the order was placed in a store or kiosk.
    """
    n_complainers = len(complainer_keys)
    total_rows = int(complaints_per.sum())
    customer_bounds = customer_bounds or {}
    event_end_ns = int(event_end_ns if event_end_ns is not None else g_end_ns)

    if total_rows == 0:
        return {k: np.empty(0, dtype=d) for k, d in [
            ("ckey", np.int64), ("so", np.int64), ("ln", np.int64),
            ("date_ns", np.int64), ("res_date_ns", np.int64),
            ("type", object), ("detail", object), ("severity", object),
            ("channel", object), ("status", object), ("res_type", object),
            ("resp_days", np.int32),
        ]}

    # ------------------------------------------------------------------
    # Flatten per-customer orders into contiguous arrays with boundaries
    # (O(n_complainers) Python loop — negligible vs O(total_rows) vectorized work)
    # ------------------------------------------------------------------
    parts: List[Tuple[np.ndarray, ...]] = []
    order_starts = np.zeros(n_complainers + 1, dtype=np.int64)
    for i in range(n_complainers):
        orders = cust_orders.get(int(complainer_keys[i]))
        if orders is not None:
            n = len(orders[0])
            order_ns = orders[2] if len(orders) > 2 else np.full(n, g_start_ns, dtype=np.int64)
            delivery_ns = orders[3] if len(orders) > 3 else order_ns
            due_ns = orders[4] if len(orders) > 4 else delivery_ns
            physical = orders[5] if len(orders) > 5 else np.zeros(n, dtype=bool)
            parts.append((orders[0], orders[1], order_ns, delivery_ns, due_ns, physical))
            order_starts[i + 1] = order_starts[i] + n
        else:
            order_starts[i + 1] = order_starts[i]

    has_any_orders = int(order_starts[-1]) > 0
    if has_any_orders:
        so_flat, ln_flat, order_flat, delivery_flat, due_flat = (
            np.concatenate([p[j] for p in parts]).astype(np.int64) for j in range(5)
        )
        physical_flat = np.concatenate([p[5] for p in parts]).astype(bool)
    else:
        # One dummy line keeps the indexing below valid; no row links to it.
        so_flat = ln_flat = order_flat = delivery_flat = due_flat = np.zeros(1, dtype=np.int64)
        physical_flat = np.zeros(1, dtype=bool)

    n_orders_per_cust = np.diff(order_starts)  # shape (n_complainers,)

    # Each customer's late lines, for complaints about a late delivery.
    late_flat = delivery_flat > due_flat
    if has_any_orders:
        late_pos = np.flatnonzero(late_flat)
        late_owner = np.repeat(
            np.arange(n_complainers, dtype=np.int64), n_orders_per_cust,
        )[late_pos]
    else:
        late_pos = np.empty(0, dtype=np.int64)
        late_owner = np.empty(0, dtype=np.int64)
    late_count = np.bincount(late_owner, minlength=n_complainers).astype(np.int64)
    late_start = np.concatenate(([0], np.cumsum(late_count)[:-1])).astype(np.int64)

    # Per-row customer index: which complainer each row belongs to
    cust_idx = np.repeat(np.arange(n_complainers, dtype=np.int64), complaints_per)

    # ------------------------------------------------------------------
    # BATCH RNG — all random numbers generated upfront
    # ------------------------------------------------------------------
    order_linked_rolls = rng.random(total_rows)
    order_select_rolls = rng.random(total_rows)
    type_detail_rolls = rng.random(total_rows)

    date_rolls = rng.random(total_rows)
    linked_lag_days = rng.integers(
        cfg.min_days_after_anchor,
        max(cfg.min_days_after_anchor, cfg.max_days_after_anchor) + 1,
        size=total_rows,
        dtype=np.int64,
    )

    severity_rolls = rng.random(total_rows)
    channel_rolls = rng.random(total_rows)
    resolution_rolls = rng.random(total_rows)
    status_rolls = rng.random(total_rows)
    res_type_rolls = rng.random(total_rows)
    resp_exp = rng.exponential(1.0, size=total_rows)
    slow_rolls = rng.random(total_rows)
    escalation_rolls = rng.random(total_rows)

    # ------------------------------------------------------------------
    # VECTORIZED OUTPUT — no Python row loop
    # ------------------------------------------------------------------

    # Customer keys: repeat each complainer's key by their complaint count
    out_ckey = np.repeat(complainer_keys, complaints_per)

    customer_lo = np.array([
        customer_bounds.get(int(key), (g_start_ns, event_end_ns))[0]
        for key in out_ckey
    ], dtype=np.int64)
    customer_hi = np.array([
        customer_bounds.get(int(key), (g_start_ns, event_end_ns))[1]
        for key in out_ckey
    ], dtype=np.int64)
    general_hi = np.maximum(
        customer_lo,
        np.minimum(customer_hi, np.int64(g_end_ns)),
    )
    general_span_days = np.maximum(
        ((general_hi - customer_lo) // _NS_PER_DAY) + 1,
        1,
    )
    out_date_ns = customer_lo + (
        date_rolls * general_span_days
    ).astype(np.int64) * _NS_PER_DAY
    out_date_ns = np.minimum(out_date_ns, general_hi)

    # --- Order-linked vs general complaint ---
    n_orders_per_row = n_orders_per_cust[cust_idx]
    is_order_linked = (
        (order_linked_rolls < _ORDER_LINKED_RATE) & (n_orders_per_row > 0) & has_any_orders
    )

    # Choose the type before the date because the causal anchor depends on what
    # the customer could have observed. Delivery/product complaints cannot
    # occur before delivery; checkout billing complaints may use OrderDate.
    aot, aod = _ORDER_TYPES_FLAT, _ORDER_DETAILS_FLAT
    agt, agd = _GENERAL_TYPES_FLAT, _GENERAL_DETAILS_FLAT
    order_td_idx = _pick(type_detail_rolls, np.arange(len(aot)))
    general_td_idx = _pick(type_detail_rolls, np.arange(len(agt)))

    # Order selection for order-linked rows
    order_offset = np.minimum(
        (order_select_rolls * n_orders_per_row).astype(np.int64),
        np.maximum(n_orders_per_row - 1, 0),
    )
    flat_idx = np.where(is_order_linked, order_starts[:-1][cust_idx] + order_offset, 0)

    # A complaint about a late delivery is about one of the customer's late
    # lines; a customer without one complains about something else.
    to_late = (
        is_order_linked
        & (aot[order_td_idx] == "Late Delivery")
        & ~late_flat[flat_idx]
        & (late_count[cust_idx] > 0)
    )
    if to_late.any():
        k = cust_idx[to_late]
        pick = np.minimum(
            (order_select_rolls[to_late] * late_count[k]).astype(np.int64), late_count[k] - 1,
        )
        flat_idx[to_late] = late_pos[late_start[k] + pick]

    out_so = np.where(is_order_linked, so_flat[flat_idx], -1).astype(np.int64)
    out_ln = np.where(is_order_linked, ln_flat[flat_idx], -1).astype(np.int64)
    out_order_ns = np.where(is_order_linked, order_flat[flat_idx], -1).astype(np.int64)
    out_delivery_ns = np.where(is_order_linked, delivery_flat[flat_idx], -1).astype(np.int64)
    row_late = is_order_linked & late_flat[flat_idx]
    row_physical = is_order_linked & physical_flat[flat_idx]

    # A product received on the order date was not late or damaged in transit,
    # and a shipped line that arrived on time was not late: the roll picks
    # from the remaining complaints instead.
    at_once = is_order_linked & (out_delivery_ns == out_order_ns)
    drawn = aot[order_td_idx]
    order_td_idx = np.where(
        at_once & np.isin(drawn, _TRANSPORT_TYPES),
        _pick(type_detail_rolls, _HANDED_OVER_PAIRS),
        order_td_idx,
    )
    order_td_idx = np.where(
        is_order_linked & ~at_once & ~row_late & (drawn == "Late Delivery"),
        _pick(type_detail_rolls, _ON_TIME_SHIPPED_PAIRS),
        order_td_idx,
    )
    out_type = np.where(is_order_linked, aot[order_td_idx], agt[general_td_idx])
    out_detail = np.where(is_order_linked, aod[order_td_idx], agd[general_td_idx])

    delivery_anchored = np.isin(out_type, tuple(_DELIVERY_ANCHORED_TYPES))
    linked_anchor_ns = np.where(
        delivery_anchored, out_delivery_ns, out_order_ns,
    )
    linked_upper_ns = np.minimum(customer_hi, np.int64(event_end_ns))
    has_observable_anchor = (
        is_order_linked
        & (linked_anchor_ns != np.iinfo(np.int64).min)
        & (linked_anchor_ns <= linked_upper_ns)
    )
    unobservable_link = is_order_linked & ~has_observable_anchor
    if unobservable_link.any():
        # The chosen event cannot be observed within the customer's lifecycle.
        # Preserve the complaint count, but do not fabricate an impossible link
        # or move the complaint before its causal event.
        out_type[unobservable_link] = agt[general_td_idx[unobservable_link]]
        out_detail[unobservable_link] = agd[general_td_idx[unobservable_link]]
        out_so[unobservable_link] = -1
        out_ln[unobservable_link] = -1
        is_order_linked = has_observable_anchor
        row_physical = row_physical & has_observable_anchor

    safe_anchor_ns = np.where(
        has_observable_anchor, linked_anchor_ns, customer_lo,
    )
    linked_date_ns = safe_anchor_ns + linked_lag_days * _NS_PER_DAY
    linked_date_ns = np.maximum(linked_date_ns, customer_lo)
    linked_date_ns = np.minimum(linked_date_ns, linked_upper_ns)
    out_date_ns = np.where(is_order_linked, linked_date_ns, out_date_ns)

    # --- Severity and resolution follow the type; channel follows the order ---
    type_id = np.searchsorted(_TYPE_NAMES, out_type.astype(str))
    sev_idx = _draw_rows(_SEVERITY_CDF_BY_TYPE[type_id], severity_rolls)
    out_severity = _SEVERITY_VALUES[sev_idx]
    chan_cdf = np.where(
        is_order_linked[:, None],
        np.where(row_physical[:, None], _CHANNEL_CDF_PHYSICAL, _CHANNEL_CDF_REMOTE),
        _CHANNEL_CDF_GENERAL,
    )
    out_channel = _CHANNEL_VALUES[_draw_rows(chan_cdf, channel_rolls)]
    res_type_idx = _draw_rows(_RESOLUTION_CDF_BY_TYPE[type_id], res_type_rolls)

    # --- Resolution: most complaints are answered within max_response_days;
    # the rest take longer and are sometimes escalated. Status is the state at
    # the end of the event horizon, so only recent complaints are still open.
    quick = resolution_rolls < cfg.resolution_rate
    quick_days = np.minimum(
        np.floor(resp_exp * cfg.avg_response_days * _RESPONSE_SCALE[sev_idx]),
        cfg.max_response_days,
    ).astype(np.int64)
    slow_lo = int(cfg.max_response_days) + 1
    slow_hi = max(slow_lo, int(cfg.max_response_days) * _SLOW_FACTOR)
    slow_days = slow_lo + np.minimum(
        (slow_rolls * (slow_hi - slow_lo + 1)).astype(np.int64), slow_hi - slow_lo,
    )
    resp_days = np.where(quick, quick_days, slow_days)
    escalated = ~quick & (escalation_rolls < cfg.escalation_rate)

    res_date_raw = out_date_ns + resp_days * _NS_PER_DAY
    # A customer who leaves has the complaint settled by their last day, so
    # only complaints of customers who are still there can be open.
    left = customer_hi < np.int64(event_end_ns)
    is_resolved = (res_date_raw <= np.int64(event_end_ns)) | left
    resolution_hi = np.maximum(np.minimum(customer_hi, np.int64(event_end_ns)), out_date_ns)
    out_res_date_ns = np.where(
        is_resolved, np.minimum(res_date_raw, resolution_hi), np.int64(-1),
    )
    out_resp_days = np.where(
        is_resolved, (out_res_date_ns - out_date_ns) // _NS_PER_DAY, -1,
    ).astype(np.int32)

    out_status = np.where(
        is_resolved,
        np.where(status_rolls < 0.5, _STATUS_VALUES[0], _STATUS_VALUES[1]),
        np.where(escalated, _STATUS_VALUES[3], _STATUS_VALUES[2]),
    )
    out_res_type = np.where(is_resolved, _RESOLUTION_TYPES[res_type_idx], None)

    return {
        "ckey": out_ckey,
        "so": out_so,
        "ln": out_ln,
        "date_ns": out_date_ns,
        "res_date_ns": out_res_date_ns,
        "type": out_type,
        "detail": out_detail,
        "severity": out_severity,
        "channel": out_channel,
        "status": out_status,
        "res_type": out_res_type,
        "resp_days": out_resp_days,
    }


def _pick(rolls: np.ndarray, pool: np.ndarray) -> np.ndarray:
    """Map uniform rolls onto the entries of a pool."""
    return pool[np.minimum((rolls * pool.size).astype(np.int64), pool.size - 1)]


def _draw_rows(cdf: np.ndarray, rolls: np.ndarray) -> np.ndarray:
    """Draw one index per row from that row's cumulative probabilities."""
    return np.minimum((cdf < rolls[:, None]).sum(axis=1), cdf.shape[1] - 1)


# ---------------------------------------------------------------------------
# Order lookup helper
# ---------------------------------------------------------------------------

def _build_order_lookup(
    order_arrays: Dict[str, np.ndarray],
) -> Dict[int, Tuple[np.ndarray, ...]]:
    """Build customer order-line arrays with order, delivery and due dates,
    and whether the order was placed in a store or kiosk."""
    ck_arr = order_arrays["CustomerKey"]
    so_arr = order_arrays["OrderNumber"]
    ln_arr = order_arrays["OrderLineNumber"]
    order_date_arr = order_arrays.get(
        "OrderDateNs",
        np.zeros(len(ck_arr), dtype=np.int64),
    )
    delivery_date_arr = order_arrays.get("DeliveryDateNs", order_date_arr)
    due_date_arr = order_arrays.get("DueDateNs", delivery_date_arr)
    physical_arr = order_arrays.get("Physical", np.zeros(len(ck_arr), dtype=bool))

    cust_orders: Dict[int, Tuple[np.ndarray, ...]] = {}
    if len(ck_arr) > 0:
        sort_idx = np.argsort(ck_arr, kind="stable")
        sorted_ck = ck_arr[sort_idx]
        sorted_so = so_arr[sort_idx]
        sorted_ln = ln_arr[sort_idx]
        sorted_order_date = order_date_arr[sort_idx]
        sorted_delivery_date = delivery_date_arr[sort_idx]
        sorted_due_date = due_date_arr[sort_idx]
        sorted_physical = physical_arr[sort_idx]
        boundaries = np.where(np.diff(sorted_ck))[0] + 1
        ck_groups = np.split(sorted_ck, boundaries)
        so_groups = np.split(sorted_so, boundaries)
        ln_groups = np.split(sorted_ln, boundaries)
        order_date_groups = np.split(sorted_order_date, boundaries)
        delivery_date_groups = np.split(sorted_delivery_date, boundaries)
        due_date_groups = np.split(sorted_due_date, boundaries)
        physical_groups = np.split(sorted_physical, boundaries)
        for g_ck, g_so, g_ln, g_order_date, g_delivery_date, g_due, g_phys in zip(
            ck_groups, so_groups, ln_groups,
            order_date_groups, delivery_date_groups, due_date_groups, physical_groups,
        ):
            cust_orders[int(g_ck[0])] = (
                g_so, g_ln, g_order_date, g_delivery_date, g_due, g_phys,
            )
    return cust_orders


# ---------------------------------------------------------------------------
# Worker function — must be top-level for Windows spawn pickling
# ---------------------------------------------------------------------------

def _complaints_worker_task(args: Tuple) -> Dict[str, np.ndarray]:
    """Generate complaint rows for a chunk of customers.

    Args (tuple):
        chunk_idx:             int — chunk sequence number (for seeding)
        seed:                  int — base seed from _ComplaintsCfg
        n_chunks:              int — total number of chunks (for SeedSequence.spawn)
        complainer_keys_chunk: np.ndarray[int64] — CustomerKeys for this chunk
        complaints_per_chunk:  np.ndarray[int32] — complaint counts per customer
        order_arrays_chunk:    dict of numpy arrays — order data for this chunk's customers
            Keys: "CustomerKey", "OrderNumber", "OrderLineNumber",
            "OrderDateNs", "DeliveryDateNs"
        complaints_cfg:        _ComplaintsCfg — complaint config (frozen dataclass, picklable)
        date_range:            tuple[int, int] — (g_start_ns, g_end_ns)

    Returns:
        dict of numpy arrays for the chunk's complaint rows
    """
    (
        chunk_idx,
        seed,
        n_chunks,
        complainer_keys_chunk,
        complaints_per_chunk,
        order_arrays_chunk,
        customer_bounds_chunk,
        complaints_cfg,
        date_range,
    ) = args

    child_rng = np.random.default_rng(
        np.random.SeedSequence(seed).spawn(n_chunks)[chunk_idx]
    )

    g_start_ns, g_end_ns, event_end_ns = date_range
    cust_orders = _build_order_lookup(order_arrays_chunk)

    result = _generate_rows_batch(
        child_rng,
        complainer_keys=complainer_keys_chunk,
        complaints_per=complaints_per_chunk,
        cust_orders=cust_orders,
        customer_bounds=customer_bounds_chunk,
        g_start_ns=g_start_ns,
        g_end_ns=g_end_ns,
        event_end_ns=event_end_ns,
        cfg=complaints_cfg,
    )
    # Tag with chunk_idx so the main process can reassemble in deterministic
    # chunk order (iter_imap_unordered yields in arrival order). Without this,
    # ComplaintKey assignment and row order would vary run-to-run.
    result["chunk_idx"] = chunk_idx
    return result


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _ComplaintsCfg:
    enabled: bool = False
    complaint_rate: float = 0.03
    repeat_complaint_rate: float = 0.15
    max_complaints: int = 5
    resolution_rate: float = 0.85
    escalation_rate: float = 0.10
    min_days_after_anchor: int = 0
    max_days_after_anchor: int = 30
    avg_response_days: int = 5
    max_response_days: int = 30
    seed: int = 600
    write_chunk_rows: int = 250_000


def _read_cfg(cfg: Any) -> _ComplaintsCfg:
    cc = getattr(cfg, "complaints", None)
    if cc is None:
        return _ComplaintsCfg()
    return _ComplaintsCfg(
        enabled=bool(getattr(cc, "enabled", False)),
        complaint_rate=float(getattr(cc, "complaint_rate", 0.03)),
        repeat_complaint_rate=float(getattr(cc, "repeat_complaint_rate", 0.15)),
        max_complaints=int(getattr(cc, "max_complaints", 5)),
        resolution_rate=float(getattr(cc, "resolution_rate", 0.85)),
        escalation_rate=float(getattr(cc, "escalation_rate", 0.10)),
        min_days_after_anchor=int(getattr(cc, "min_days_after_anchor", 0)),
        max_days_after_anchor=int(getattr(cc, "max_days_after_anchor", 30)),
        avg_response_days=int(getattr(cc, "avg_response_days", 5)),
        max_response_days=int(getattr(cc, "max_response_days", 30)),
        seed=int(getattr(cc, "seed", None) or 600),
        write_chunk_rows=int(getattr(cc, "write_chunk_rows", 250_000)),
    )


def _parse_global_dates(cfg: Any) -> Tuple[pd.Timestamp, pd.Timestamp]:
    return _parse_global_dates_shared(cfg, {}, dimension_name="complaints")


def _event_horizon_end(cfg: Any, g_end: pd.Timestamp) -> pd.Timestamp:
    dates_cfg = getattr(cfg, "dates", None)
    tail_days = int(getattr(dates_cfg, "post_sale_tail_days", 120) or 0)
    return g_end + pd.Timedelta(days=max(tail_days, 0))


def _physical_channel_mask(parquet_dims: Path, channel_keys: pd.Series) -> np.ndarray:
    """Whether each order line was placed in a store or kiosk (ChannelGroup Physical)."""
    keys = channel_keys.to_numpy(dtype=np.int64)
    path = Path(parquet_dims) / "channels.parquet"
    if not path.exists():
        return np.zeros(keys.size, dtype=bool)
    channels = pd.read_parquet(path)
    if "ChannelGroup" not in channels.columns:
        return np.zeros(keys.size, dtype=bool)
    physical = channels.loc[channels["ChannelGroup"].eq("Physical"), "ChannelKey"]
    return np.isin(keys, physical.to_numpy(dtype=np.int64))


def _build_customer_bounds(
    parquet_dims: Path,
    g_start: pd.Timestamp,
    event_end: pd.Timestamp,
) -> Dict[int, Tuple[int, int]]:
    """Load exact customer lifecycle bounds for complaint generation."""
    path = Path(parquet_dims) / "customers.parquet"
    if not path.exists():
        path = Path(parquet_dims) / "Customers.parquet"
    if not path.exists():
        return {}

    names = set(pq.read_schema(path).names)
    columns = ["CustomerKey"]
    columns.extend(
        name for name in ("CustomerStartDate", "CustomerEndDate", "IsCurrent")
        if name in names
    )
    customers = pd.read_parquet(path, columns=columns)
    if "IsCurrent" in customers.columns:
        customers = customers[customers["IsCurrent"].astype(bool)]

    starts = pd.to_datetime(
        customers.get("CustomerStartDate", pd.Series(pd.NaT, index=customers.index)),
        errors="coerce",
    ).fillna(g_start).clip(lower=g_start, upper=event_end)
    ends = pd.to_datetime(
        customers.get("CustomerEndDate", pd.Series(pd.NaT, index=customers.index)),
        errors="coerce",
    ).fillna(event_end).clip(lower=g_start, upper=event_end)
    ends = ends.where(ends >= starts, starts)

    return {
        int(key): (int(start.value), int(end.value))
        for key, start, end in zip(customers["CustomerKey"], starts, ends)
    }


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

def _complaints_schema() -> pa.Schema:
    return pa.schema([
        pa.field("ComplaintKey", pa.int64()),
        pa.field("CustomerKey", pa.int64()),
        pa.field("OrderNumber", pa.int64(), nullable=True),
        pa.field("LineNumber", pa.int64(), nullable=True),
        pa.field("ComplaintDate", pa.date32()),
        pa.field("ResolutionDate", pa.date32(), nullable=True),
        pa.field("ComplaintType", pa.string()),
        pa.field("ComplaintDetail", pa.string()),
        pa.field("Severity", pa.string()),
        pa.field("Channel", pa.string()),
        pa.field("Status", pa.string()),
        pa.field("ResolutionType", pa.string(), nullable=True),
        pa.field("ResponseDays", pa.int32(), nullable=True),
    ])


# ---------------------------------------------------------------------------
# Helpers: assemble a PyArrow table from raw column arrays
# ---------------------------------------------------------------------------

def _arrays_to_table(
    out_ckey: np.ndarray,
    out_so: np.ndarray,
    out_ln: np.ndarray,
    out_date_ns: np.ndarray,
    out_res_date_ns: np.ndarray,
    out_type: np.ndarray,
    out_detail: np.ndarray,
    out_severity: np.ndarray,
    out_channel: np.ndarray,
    out_status: np.ndarray,
    out_res_type: np.ndarray,
    out_resp_days: np.ndarray,
    key_offset: int,
) -> pa.Table:
    """Convert pre-allocated numpy arrays into a PyArrow table segment."""
    schema = _complaints_schema()
    n_rows = len(out_ckey)

    complaint_keys = np.arange(key_offset + 1, key_offset + n_rows + 1, dtype=np.int64)

    complaint_dates = out_date_ns.view("datetime64[ns]").astype("datetime64[ms]")

    so_mask = out_so == -1
    ln_mask = out_ln == -1

    res_date_mask = out_res_date_ns == -1
    res_dates_copy = out_res_date_ns.copy()
    res_dates_copy[res_date_mask] = 0
    res_dates_dt = res_dates_copy.view("datetime64[ns]").astype("datetime64[ms]")

    resp_days_mask = out_resp_days == -1

    so_pa = pa.array(out_so, type=pa.int64(), mask=so_mask)
    ln_pa = pa.array(out_ln, type=pa.int64(), mask=ln_mask)
    res_date_pa = pa.array(res_dates_dt, type=pa.date32(), mask=res_date_mask)
    resp_days_pa = pa.array(out_resp_days, type=pa.int32(), mask=resp_days_mask)

    return pa.table(
        [
            pa.array(complaint_keys, type=pa.int64()),
            pa.array(out_ckey, type=pa.int64()),
            so_pa,
            ln_pa,
            pa.array(complaint_dates, type=pa.date32()),
            res_date_pa,
            pa.array(out_type, type=pa.string()),
            pa.array(out_detail, type=pa.string()),
            pa.array(out_severity, type=pa.string()),
            pa.array(out_channel, type=pa.string()),
            pa.array(out_status, type=pa.string()),
            pa.array(out_res_type, type=pa.string()),
            resp_days_pa,
        ],
        schema=schema,
    )


def _order_arrays(frame: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Order lines as plain arrays, the input of _build_order_lookup."""
    def _ns(column: str, fallback: str) -> np.ndarray:
        source = frame[column] if column in frame.columns else frame[fallback]
        return pd.to_datetime(source).to_numpy(dtype="datetime64[ns]").view(np.int64).copy()

    out = {
        "CustomerKey": frame["CustomerKey"].to_numpy(dtype=np.int64, copy=True),
        "OrderNumber": frame["OrderNumber"].to_numpy(dtype=np.int64, copy=True),
        "OrderLineNumber": frame["OrderLineNumber"].to_numpy(dtype=np.int64, copy=True),
        "OrderDateNs": _ns("OrderDate", "OrderDate"),
        "DeliveryDateNs": _ns("DeliveryDate", "OrderDate"),
    }
    out["DueDateNs"] = _ns("DueDate", "DeliveryDate")
    out["Physical"] = (
        frame["Physical"].to_numpy(dtype=bool, copy=True)
        if "Physical" in frame.columns else np.zeros(len(frame), dtype=bool)
    )
    return out


def _complainer_draw(person_keys: np.ndarray, seed: int) -> np.ndarray:
    """Each person's fixed uniform draw; the lowest draws complain."""
    return hash_u01(
        _COMPLAINER_SALT + int(seed), np.asarray(person_keys, dtype=np.int64),
    )


def _candidate_threshold(rate: float, n_persons: int) -> float:
    """Draw below which a person's order lines are kept during sales."""
    if n_persons <= 0:
        return 1.0
    return float(min(1.0, _CANDIDATE_MARGIN * float(rate) + _CANDIDATE_FLOOR / n_persons))


def _choose_complainers(customer_keys: np.ndarray, c: _ComplaintsCfg) -> np.ndarray:
    """Choose round(persons * rate) complainers, at least one, by lowest draw.

    Returns their keys in ascending order, so later draws do not depend on the
    order the customers were seen in.
    """
    persons = np.unique(np.asarray(customer_keys, dtype=np.int64))
    if len(persons) == 0:
        return persons
    n_complainers = max(1, int(round(len(persons) * c.complaint_rate)))
    draws = _complainer_draw(persons, c.seed)
    order = np.lexsort((persons, draws))
    return np.sort(persons[order[:n_complainers]])


def complainer_keep(
    parquet_dims: Path, cfg: Any,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Return which CustomerKeys' order lines complaints may need, before sales.

    Two arrays indexed by CustomerKey, for ``ComplaintsAccumulator``: a mask
    that covers every version of each person whose draw is below the
    candidate threshold, and each key's draw (inf where there is no
    customer), so the lowest-draw buyers are kept too. None when complaints
    are off, the customers are missing, or every line has to be kept anyway.
    """
    c = _read_cfg(cfg)
    if not c.enabled:
        return None
    path = Path(parquet_dims) / "customers.parquet"
    if not path.exists():
        path = Path(parquet_dims) / "Customers.parquet"
    if not path.exists():
        return None
    version_keys = pd.read_parquet(path, columns=["CustomerKey"])["CustomerKey"].to_numpy(
        dtype=np.int64,
    )
    if version_keys.size == 0:
        return None
    versions = load_customer_versions(parquet_dims)
    persons = versions.to_person(version_keys) if versions is not None else version_keys
    threshold = _candidate_threshold(c.complaint_rate, len(np.unique(persons)))
    if threshold >= 1.0:
        return None
    draws = np.full(int(version_keys.max()) + 1, np.inf, dtype=np.float64)
    draws[version_keys] = _complainer_draw(persons, c.seed)
    return draws < threshold, draws


def complainer_keep_mask(parquet_dims: Path, cfg: Any) -> Optional[np.ndarray]:
    """The candidate mask of ``complainer_keep`` alone."""
    keep = complainer_keep(parquet_dims, cfg)
    return None if keep is None else keep[0]


# ---------------------------------------------------------------------------
# Complaint generation — serial path (small datasets / fallback)
# ---------------------------------------------------------------------------

def _generate_complaints_serial(
    order_data: pd.DataFrame,
    c: _ComplaintsCfg,
    g_start: pd.Timestamp,
    g_end: pd.Timestamp,
    event_end: pd.Timestamp,
    customer_bounds: Dict[int, Tuple[int, int]],
    complainer_keys: Optional[np.ndarray] = None,
) -> pa.Table:
    rng = np.random.default_rng(c.seed)

    g_start_ns = np.int64(g_start.value)
    g_end_ns = np.int64(g_end.value)

    if complainer_keys is None:
        complainer_keys = _choose_complainers(order_data["CustomerKey"].to_numpy(), c)

    schema = _complaints_schema()
    n_complainers = len(complainer_keys)
    if n_complainers == 0:
        return pa.table({f.name: pa.array([], type=f.type) for f in schema}, schema=schema)

    # Determine number of complaints per customer
    complaints_per = np.ones(n_complainers, dtype=np.int32)
    repeat_mask = rng.random(n_complainers) < c.repeat_complaint_rate
    n_repeaters = repeat_mask.sum()
    if n_repeaters > 0:
        complaints_per[repeat_mask] = rng.integers(
            2, c.max_complaints + 1, size=n_repeaters
        ).astype(np.int32)

    # Build per-customer order lookup as numpy tuples (same format as worker)
    _complainer_set = set(int(k) for k in complainer_keys)
    _complainer_mask = order_data["CustomerKey"].isin(_complainer_set)
    filtered = order_data[_complainer_mask]
    cust_orders = _build_order_lookup(_order_arrays(filtered))

    result = _generate_rows_batch(
        rng,
        complainer_keys=complainer_keys,
        complaints_per=complaints_per,
        cust_orders=cust_orders,
        customer_bounds=customer_bounds,
        g_start_ns=int(g_start_ns),
        g_end_ns=int(g_end_ns),
        event_end_ns=int(event_end.value),
        cfg=c,
    )

    return _arrays_to_table(
        result["ckey"], result["so"], result["ln"],
        result["date_ns"], result["res_date_ns"],
        result["type"], result["detail"], result["severity"],
        result["channel"], result["status"], result["res_type"],
        result["resp_days"],
        key_offset=0,
    )


# ---------------------------------------------------------------------------
# Complaint generation — parallel path (large datasets)
# ---------------------------------------------------------------------------

def _generate_complaints_parallel(
    order_data: pd.DataFrame,
    c: _ComplaintsCfg,
    g_start: pd.Timestamp,
    g_end: pd.Timestamp,
    event_end: pd.Timestamp,
    customer_bounds: Dict[int, Tuple[int, int]],
    n_workers: int,
    complainer_keys: Optional[np.ndarray] = None,
) -> pa.Table:
    """Partition complainers across workers and merge results."""
    from src.utils.pool import PoolRunSpec, iter_imap_unordered

    g_start_ns = np.int64(g_start.value)
    g_end_ns = np.int64(g_end.value)

    if complainer_keys is None:
        complainer_keys = _choose_complainers(order_data["CustomerKey"].to_numpy(), c)

    schema = _complaints_schema()
    n_complainers = len(complainer_keys)
    if n_complainers == 0:
        return pa.table({f.name: pa.array([], type=f.type) for f in schema}, schema=schema)

    # --- Setup phase (main process) ---
    # Use a seeded RNG for the complaint counts so results are deterministic
    # regardless of worker count.
    setup_rng = np.random.default_rng(c.seed)

    complaints_per = np.ones(n_complainers, dtype=np.int32)
    repeat_mask = setup_rng.random(n_complainers) < c.repeat_complaint_rate
    n_repeaters = int(repeat_mask.sum())
    if n_repeaters > 0:
        complaints_per[repeat_mask] = setup_rng.integers(
            2, c.max_complaints + 1, size=n_repeaters
        ).astype(np.int32)

    # Build per-customer order lookup filtered to complainers only
    _complainer_set = set(int(k) for k in complainer_keys)
    _complainer_mask = order_data["CustomerKey"].isin(_complainer_set)
    filtered = order_data[_complainer_mask]

    # Convert to numpy arrays for pickle-efficient IPC
    all_order_arrays = _order_arrays(filtered)
    orders_ck = all_order_arrays["CustomerKey"]

    # --- Partition complainers into chunks ---
    # Chunk COUNT depends only on the data (not the worker count), so per-chunk
    # SeedSequence streams — and thus the generated rows — are identical across
    # machines. The pool SIZE still adapts to the available workers.
    n_chunks = max(2, min(n_complainers, FACT_MAX_PARALLEL_CHUNKS))
    # Actual workers bounded by chunks
    actual_workers = min(n_chunks, n_workers)

    chunk_indices = np.array_split(np.arange(n_complainers), n_chunks)

    date_range = (int(g_start_ns), int(g_end_ns), int(event_end.value))

    tasks = []
    for chunk_idx, indices in enumerate(chunk_indices):
        if len(indices) == 0:
            continue
        chunk_keys = complainer_keys[indices].astype(np.int64)
        chunk_counts = complaints_per[indices]

        # Filter order arrays to only this chunk's customers (minimize pickle size)
        chunk_key_set = set(int(k) for k in chunk_keys)
        mask = np.isin(orders_ck, list(chunk_key_set))
        order_arrays_chunk = {name: arr[mask] for name, arr in all_order_arrays.items()}
        customer_bounds_chunk = {
            int(key): customer_bounds.get(
                int(key),
                (int(g_start_ns), int(event_end.value)),
            )
            for key in chunk_keys
        }

        tasks.append((
            chunk_idx,
            c.seed,
            n_chunks,
            chunk_keys,
            chunk_counts,
            order_arrays_chunk,
            customer_bounds_chunk,
            c,
            date_range,
        ))

    info(
        f"Complaints parallel: {len(tasks)} chunks across {actual_workers} workers "
        f"({n_complainers:,} complainers)"
    )

    pool_spec = PoolRunSpec(
        processes=actual_workers,
        label="complaints",
    )

    # Collect results keyed by chunk_idx. iter_imap_unordered yields in worker
    # arrival order, so we reassemble in deterministic chunk order before
    # assigning ComplaintKeys — otherwise keys and row order would vary per run.
    _array_cols = [
        "ckey", "so", "ln", "date_ns", "res_date_ns",
        "type", "detail", "severity", "channel", "status",
        "res_type", "resp_days",
    ]
    results_by_chunk: Dict[int, Dict[str, np.ndarray]] = {}

    for result in iter_imap_unordered(
        tasks=tasks,
        task_fn=_complaints_worker_task,
        spec=pool_spec,
    ):
        results_by_chunk[int(result["chunk_idx"])] = result

    # --- Merge phase ---
    # ComplaintKeys are assigned globally after concatenation in chunk order.

    ordered = [results_by_chunk[i] for i in sorted(results_by_chunk)]
    if not ordered or all(len(r["ckey"]) == 0 for r in ordered):
        return pa.table({f.name: pa.array([], type=f.type) for f in schema}, schema=schema)

    merged: Dict[str, np.ndarray] = {
        col: np.concatenate([r[col] for r in ordered]) for col in _array_cols
    }

    return _arrays_to_table(
        merged["ckey"],
        merged["so"],
        merged["ln"],
        merged["date_ns"],
        merged["res_date_ns"],
        merged["type"],
        merged["detail"],
        merged["severity"],
        merged["channel"],
        merged["status"],
        merged["res_type"],
        merged["resp_days"],
        key_offset=0,
    )


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

def _generate_complaints(
    order_data: pd.DataFrame,
    c: _ComplaintsCfg,
    g_start: pd.Timestamp,
    g_end: pd.Timestamp,
    event_end: pd.Timestamp,
    customer_bounds: Dict[int, Tuple[int, int]],
    workers: Optional[int] = None,
    customer_keys: Optional[np.ndarray] = None,
) -> pa.Table:
    """Generate the complaints table; dispatches to parallel or serial path.

    *customer_keys* are the persons who bought anything; by default the
    customers in *order_data*, which may hold only the candidates' lines.
    """
    if customer_keys is None:
        customer_keys = order_data["CustomerKey"].to_numpy()
    complainer_keys = _choose_complainers(customer_keys, c)
    n_complainers = len(complainer_keys)
    missing = np.setdiff1d(complainer_keys, order_data["CustomerKey"].to_numpy())
    if len(missing):
        warn(
            f"Complaints: {len(missing):,} of {n_complainers:,} complainers have "
            "no kept order lines, so their complaints link to no order."
        )

    n_cpus = max(1, cpu_count() - 1)
    if workers is not None and workers >= 1:
        n_cpus = min(n_cpus, workers)

    # Path selection depends only on the data, not the worker count, so the same
    # dataset always takes the same path (and produces the same output) on any
    # machine. The pool may run with a single worker on a 1-core host.
    use_parallel = n_complainers >= _PARALLEL_THRESHOLD

    if use_parallel:
        return _generate_complaints_parallel(
            order_data=order_data,
            c=c,
            g_start=g_start,
            g_end=g_end,
            event_end=event_end,
            customer_bounds=customer_bounds,
            n_workers=n_cpus,
            complainer_keys=complainer_keys,
        )
    else:
        return _generate_complaints_serial(
            order_data=order_data,
            c=c,
            g_start=g_start,
            g_end=g_end,
            event_end=event_end,
            customer_bounds=customer_bounds,
            complainer_keys=complainer_keys,
        )


# ---------------------------------------------------------------------------
# Format-aware writer
# ---------------------------------------------------------------------------

_COMPLAINTS_CSV_COLUMNS = [
    "ComplaintKey", "CustomerKey", "OrderNumber", "LineNumber",
    "ComplaintDate", "ResolutionDate", "ComplaintType", "ComplaintDetail",
    "Severity", "Channel", "Status", "ResolutionType", "ResponseDays",
]

_COMPLAINTS_CSV_INT_COLS = ("ComplaintKey", "CustomerKey", "OrderNumber", "LineNumber", "ResponseDays")


def _prepare_complaints_csv(df: pd.DataFrame) -> pd.DataFrame:
    """Select columns and cast integers for clean CSV output."""
    out = df.copy()
    for col in _COMPLAINTS_CSV_COLUMNS:
        if col not in out.columns:
            out[col] = None
    out = out[_COMPLAINTS_CSV_COLUMNS]

    for col in _COMPLAINTS_CSV_INT_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")

    return out


def _write_complaints(table: pa.Table, complaints_dir: Path, file_format: str,
                      csv_chunk_size: Optional[int] = None) -> None:
    """Write complaints table in the requested format (parquet, csv, or delta)."""
    write_fact_table(
        table,
        complaints_dir,
        "complaints",
        file_format,
        csv_columns=_COMPLAINTS_CSV_COLUMNS,
        csv_int_columns=_COMPLAINTS_CSV_INT_COLS,
        csv_chunk_size=csv_chunk_size,
    )


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def run_complaints_pipeline(
    *,
    accumulator: ComplaintsAccumulator,
    parquet_dims: Path,
    fact_out: Path,
    cfg: Any,
    file_format: str = "parquet",
) -> Optional[Dict[str, Any]]:
    """Generate complaints output using accumulated sales data."""
    c = _read_cfg(cfg)
    if not c.enabled:
        return None

    if not accumulator.has_data:
        skip("Complaints: no sales data accumulated; skipping.")
        return None

    g_start, g_end = _parse_global_dates(cfg)
    event_end = _event_horizon_end(cfg, g_end)
    customer_bounds = _build_customer_bounds(parquet_dims, g_start, event_end)
    # Complaints are filed by people: with customer history on, the order lines
    # of all versions of a customer belong to the current version, and each
    # complaint is written with the version valid on its date.
    versions = load_customer_versions(parquet_dims)
    seen_keys = accumulator.customer_keys()
    customer_keys = seen_keys if versions is None else versions.to_person(seen_keys)

    # Only the chosen complainers' lines are used, so join only theirs.
    complainers = _choose_complainers(customer_keys, c)
    order_data = accumulator.finalize(
        customers=seen_keys[np.isin(customer_keys, complainers)],
    )
    accumulator.release()
    if versions is not None:
        order_data["CustomerKey"] = versions.to_person(
            order_data["CustomerKey"].to_numpy(dtype=np.int64),
        )
    order_data["Physical"] = _physical_channel_mask(
        parquet_dims,
        order_data["ChannelKey"] if "ChannelKey" in order_data.columns
        else pd.Series(np.zeros(len(order_data), dtype=np.int64)),
    )

    complaints_dir = Path(fact_out) / "complaints"
    complaints_dir.mkdir(parents=True, exist_ok=True)

    # Resolve worker count from config if available
    sales_cfg = getattr(cfg, "sales", None)
    workers: Optional[int] = int(getattr(sales_cfg, "workers", 0) or 0) or None

    table = _generate_complaints(
        order_data=order_data,
        c=c,
        g_start=g_start,
        g_end=g_end,
        event_end=event_end,
        customer_bounds=customer_bounds,
        workers=workers,
        customer_keys=customer_keys,
    )

    if versions is not None and versions.has_history and table.num_rows:
        complaint_ns = (
            table.column("ComplaintDate").to_numpy(zero_copy_only=False)
            .astype("datetime64[ns]").view(np.int64)
        )
        version_keys = versions.version_on(
            table.column("CustomerKey").to_numpy(zero_copy_only=False).astype(np.int64),
            complaint_ns,
        )
        table = table.set_column(
            table.schema.get_field_index("CustomerKey"),
            table.schema.field("CustomerKey"),
            pa.array(version_keys, type=pa.int64()),
        )

    n_rows = table.num_rows
    if n_rows == 0:
        skip("Complaints: generated 0 rows; skipping write.")
        return None

    _csv_chunk = int(getattr(sales_cfg, "chunk_size", 0) or 0) if sales_cfg else 0
    _write_complaints(table, complaints_dir, file_format, csv_chunk_size=_csv_chunk)

    # For deltaparquet the delta table is written directly at complaints_dir;
    # the directory structure is the delta table itself — no cleanup needed.

    return {
        "complaints": str(complaints_dir),
        "complaints_rows": n_rows,
    }
