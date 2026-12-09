"""Order generation: order dates, basket sizes and order/line-level expansion."""

from __future__ import annotations

import numpy as np

from src.defaults import SALES_HOLIDAY_BASKET_MONTHS
from src.exceptions import SalesError
from ..globals import State
from ..plan_math import basket_size_probs


def _safe_normalized_prob(p):
    """
    Normalize p to sum to 1, handling None, zeros, and NaNs.
    Returns None for uniform sampling.
    """
    if p is None:
        return None
    p = np.asarray(p, dtype=np.float64)
    if p.size == 0:
        return None
    p = np.where(np.isfinite(p) & (p > 0.0), p, 0.0)
    s = float(p.sum())
    if s <= 0.0:
        return None
    return p / s


def build_orders(
    rng,
    n: int,
    date_pool,
    date_prob,
    customers,
    _len_date_pool: int,
    _len_customers: int,
    *,
    order_id_start: int | None = None,
):

    """
    Generate order-level structure and expand to line-level rows.

    Assumptions:
    - `date_pool` is typically month-sliced upstream.
    - `customers` is typically a per-row sampled CustomerKey array produced upstream.
      Lifecycle logic is handled upstream.

    Returns dict:
      - customer_keys (len n)
      - order_dates (len n, datetime64[D])
      - order_ids_int, line_num, _order_count, _repeats
      - _source: position in ``customers`` of each order
    """

    n = int(n)
    if n <= 0:
        return {
            "customer_keys": np.empty(0, dtype=np.int32),
            "order_dates": np.empty(0, dtype="datetime64[D]"),
        }

    date_pool = np.asarray(date_pool)
    if date_pool.size == 0:
        raise SalesError("date_pool is empty")

    customers = np.asarray(customers, dtype=np.int32)
    if customers.size == 0:
        raise SalesError("customers array is empty")

    # ------------------------------------------------------------
    # Order count: derived from the pre-sampled customers array.
    # chunk_builder samples customers at order granularity so the
    # array length IS the order count — no re-sampling needed.
    # ------------------------------------------------------------
    order_count = int(customers.size)

    max_lines = int(getattr(State, "max_lines_per_order", 6) or 6)
    if max_lines < 1:
        raise SalesError(f"State.max_lines_per_order must be >= 1, got {max_lines}")

    # ------------------------------------------------------------
    # Order-level date sampling
    # ------------------------------------------------------------
    demand = _safe_normalized_prob(date_prob)
    if demand is None:
        od_idx = rng.integers(0, _len_date_pool, size=order_count, dtype=np.int64)
    else:
        od_idx = rng.choice(_len_date_pool, size=order_count, p=demand)

    order_dates = date_pool[od_idx].astype("datetime64[D]", copy=False)

    # Sort by date so that sequential IDs correlate with dates
    date_sort = np.argsort(order_dates, kind="mergesort")
    order_dates = order_dates[date_sort]
    customers = customers[date_sort]

    # ------------------------------------------------------------
    # Order IDs: simple sequential int32
    #
    # Each chunk owns a disjoint range via order_id_start (assigned
    # by chunk_builder from chunk_idx * chunk_capacity).  Values are
    # 1-based so that order ID 0 is never emitted.
    # ------------------------------------------------------------
    if order_id_start is None:
        raise SalesError(
            "order_id_start is required to guarantee unique OrderNumber "
            "(caller must assign a disjoint range per chunk)."
        )

    start = np.int64(order_id_start)
    # IDs are 1-based: range is [start+1 .. start+order_count], so max is start+count
    max_id = start + np.int64(order_count)
    if max_id >= np.iinfo(np.int32).max:
        raise OverflowError(
            f"Order IDs would overflow int32: start={order_id_start}, count={order_count}, "
            f"max_id={max_id} >= {np.iinfo(np.int32).max}"
        )
    order_ids_int = (start + np.arange(order_count, dtype=np.int64) + np.int64(1)).astype(np.int32)

    # ------------------------------------------------------------
    # Customers are pre-sampled at order level by chunk_builder
    # (discovery + participation targets already applied).
    # ------------------------------------------------------------
    order_customers = customers

    # ------------------------------------------------------------
    # Lines per order (vectorized)
    # ------------------------------------------------------------

    # Fuller baskets in the holiday months (calendar months 1-12).
    months = order_dates.astype("datetime64[M]").astype(np.int64) % 12 + 1
    holiday = np.isin(months, SALES_HOLIDAY_BASKET_MONTHS)

    k = np.arange(1, max_lines + 1, dtype=np.int16)
    base_p = basket_size_probs(max_lines, False)
    holiday_p = basket_size_probs(max_lines, True)

    # Vectorized categorical sampling via inverse CDF:
    cdf_base = np.cumsum(base_p)
    cdf_hol = np.cumsum(holiday_p)

    # Clamp the last CDF bucket to exactly 1.0 so that searchsorted never
    # returns an index == len(k), which would be out of bounds.
    cdf_base[-1] = 1.0
    cdf_hol[-1] = 1.0

    u = rng.random(order_count)  # one uniform per order
    lines_per_order = np.empty(order_count, dtype=np.int16)

    base_mask = ~holiday
    if base_mask.any():
        idx = np.searchsorted(cdf_base, u[base_mask], side="right")
        lines_per_order[base_mask] = k[np.clip(idx, 0, len(k) - 1)]
    if holiday.any():
        idx = np.searchsorted(cdf_hol, u[holiday], side="right")
        lines_per_order[holiday] = k[np.clip(idx, 0, len(k) - 1)]

    repeats = lines_per_order.astype(np.int64, copy=False)
    expanded_len = int(repeats.sum())

    # ------------------------------------------------------------
    # Ensure we create exactly `n` line rows without creating a single
    # giant order. Single-pass vectorized adjustment where possible,
    # with a bounded loop fallback for residual corrections.
    # ------------------------------------------------------------

    delta = int(n) - int(expanded_len)

    if delta > 0:
        # Need more lines: increment orders that are below max_lines
        candidates = np.flatnonzero(repeats < max_lines)
        if candidates.size == 0:
            raise SalesError(
                f"Need {delta} more lines but all orders are at max_lines_per_order={max_lines}. "
                "Increase max_lines_per_order or increase order_count."
            )

        headroom = max_lines - repeats[candidates]
        total_headroom = int(headroom.sum())

        if total_headroom < delta:
            raise SalesError(
                f"Need {delta} more lines but only {total_headroom} headroom available. "
                "Increase max_lines_per_order or increase order_count."
            )

        if delta <= candidates.size:
            # Simple case: just pick 'delta' candidates and add 1 each
            chosen = rng.choice(candidates, size=delta, replace=False)
            repeats[chosen] += 1
        else:
            # Distribute proportionally: floor-fill then fix remainder
            share = np.minimum(
                np.floor(headroom * (delta / max(total_headroom, 1))).astype(np.int64),
                headroom,
            )
            repeats[candidates] += share
            remaining = delta - int(share.sum())

            # Distribute the small remainder. Loop to completion (each candidate
            # gains at most 1 line per pass) rather than capping at a fixed number
            # of passes — total headroom is sufficient, so an 8-pass cap could
            # spuriously fail when a few candidates carry large headroom (CORE-2).
            # Raise only when candidates are genuinely exhausted at max_lines.
            while remaining > 0:
                still_open = candidates[repeats[candidates] < max_lines]
                if still_open.size == 0:
                    raise SalesError(
                        f"Could not allocate {remaining} remaining order lines; all "
                        f"candidates at max_lines={max_lines} limit"
                    )
                take = min(remaining, int(still_open.size))
                chosen = rng.choice(still_open, size=take, replace=False)
                repeats[chosen] += 1
                remaining -= take

    elif delta < 0:
        # Need fewer lines: decrement orders that have > 1 line
        excess = -delta
        candidates = np.flatnonzero(repeats > 1)
        if candidates.size == 0:
            raise SalesError(
                "Unable to reduce repeats to match n without violating min 1 line/order."
            )

        shrink_room = repeats[candidates] - 1
        total_shrink = int(shrink_room.sum())

        if excess <= candidates.size:
            # Simple case: pick 'excess' candidates and subtract 1 each
            chosen = rng.choice(candidates, size=excess, replace=False)
            repeats[chosen] -= 1
        elif total_shrink >= excess:
            # Distribute proportionally
            share = np.minimum(
                np.floor(shrink_room * (excess / max(total_shrink, 1))).astype(np.int64),
                shrink_room,
            )
            repeats[candidates] -= share
            remaining = excess - int(share.sum())

            for _ in range(8):
                if remaining <= 0:
                    break
                still_open = candidates[repeats[candidates] > 1]
                if still_open.size == 0:
                    break
                take = min(remaining, int(still_open.size))
                chosen = rng.choice(still_open, size=take, replace=False)
                repeats[chosen] -= 1
                remaining -= take
        else:
            raise SalesError(
                "Unable to reduce repeats to match n without violating min 1 line/order."
            )

    expanded_len = int(repeats.sum())
    if expanded_len != n:
        raise SalesError("Internal error: repeats sum != n after adjustment")

    # expand to line level
    customer_keys = np.repeat(order_customers, repeats)
    order_dates_expanded = np.repeat(order_dates, repeats)
    sales_order_num_int = np.repeat(order_ids_int, repeats)

    # line number per order (1-based, resets at each order boundary)
    # Uses cumsum trick: start with all 1s, subtract repeats[j] at each
    # boundary so cumsum resets to 1.  Avoids a 4th np.repeat call.
    line_num = np.ones(expanded_len, dtype=np.int32)
    if order_count > 1:
        boundaries = np.cumsum(repeats[:-1], dtype=np.int64)
        line_num[boundaries] -= repeats[:-1].astype(np.int32)
    np.cumsum(line_num, out=line_num)

    # ------------------------------------------------------------
    # Output
    # ------------------------------------------------------------
    result = {
        "customer_keys": customer_keys.astype(np.int32, copy=False),
        "order_dates": order_dates_expanded.astype("datetime64[D]", copy=False),
    }

    result["order_ids_int"] = sales_order_num_int
    result["line_num"] = line_num
    result["_order_count"] = int(order_count)
    result["_repeats"] = repeats.astype(np.int64, copy=False)
    result["_source"] = date_sort

    return result
