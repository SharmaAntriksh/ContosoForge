"""Shared month / order / line plan arithmetic.

The coordinator (``sales.py``) and the worker chunk builder
(``chunk_builder.py``) must agree on three things, or the parallel sales fact
stops being chunk-invariant (CLAUDE.md gotcha #28): how a date pool maps to
month offsets, how many orders a month's rows imply (average lines per order),
and how a chunk carves the global order-id space. Those rules live here, once,
so "must match exactly" becomes "is the same code".
"""

from __future__ import annotations

import numpy as np

from src.defaults import (
    SALES_BASKET_PROBS,
    SALES_BASKET_TAIL,
    SALES_HOLIDAY_BASKET_MONTHS,
    SALES_HOLIDAY_BASKET_PROBS,
    SALES_HOLIDAY_BASKET_TAIL,
)


def month_offsets_int(date_pool) -> np.ndarray:
    """Month index per element of ``date_pool`` (``datetime64[M]`` as int64).

    Month offset 0 corresponds to the minimum month present; ``max - min + 1``
    is the month count ``T``. Both the coordinator's global plan and the
    worker's month slicing derive their axis from this call, so the two cannot
    disagree on where month 0 sits.
    """
    return np.asarray(date_pool).astype("datetime64[M]").astype("int64")


def month_day_share(date_pool) -> np.ndarray | None:
    """Share of each month's calendar days present in ``date_pool``.

    Indexed like ``month_offsets_int`` (offset 0 = first month). Returns
    ``None`` when every month is complete, so month-aligned ranges keep the
    unweighted plan exactly.
    """
    days = np.unique(np.asarray(date_pool).astype("datetime64[D]"))
    if days.size == 0:
        return None
    months = days.astype("datetime64[M]")
    offsets = (months - months.min()).astype("int64")
    present = np.bincount(offsets, minlength=int(offsets.max()) + 1).astype("float64")
    first = months.min() + np.arange(present.size)
    in_month = ((first + 1).astype("datetime64[D]") - first.astype("datetime64[D]")).astype("float64")
    share = present / in_month
    if np.all(share >= 1.0):
        return None
    return np.minimum(share, 1.0)


def basket_size_probs(max_lines_per_order: int, holiday: bool) -> np.ndarray:
    """Share of orders with 1, 2, ... ``max_lines_per_order`` lines."""
    probs, tail = (
        (SALES_HOLIDAY_BASKET_PROBS, SALES_HOLIDAY_BASKET_TAIL) if holiday
        else (SALES_BASKET_PROBS, SALES_BASKET_TAIL)
    )
    max_lines = int(max_lines_per_order)
    if max_lines <= probs.size:
        return probs[:max_lines] / probs[:max_lines].sum()
    decay = np.exp(-0.7 * np.arange(max_lines - probs.size, dtype=np.float64))
    return np.concatenate([probs * (1.0 - tail), decay / decay.sum() * tail])


def plan_avg_lines(max_lines_per_order: int, calendar_month) -> np.ndarray:
    """Average lines per order for calendar months (1-12).

    Turns the planned rows of a month into its number of orders. It comes from
    the basket sizes that ``build_orders`` draws, so the drawn lines need only a
    small correction to match the plan.
    """
    sizes = np.arange(1, int(max_lines_per_order) + 1)
    normal, holiday = (
        float(sizes @ basket_size_probs(max_lines_per_order, h)) for h in (False, True))
    return np.where(np.isin(calendar_month, SALES_HOLIDAY_BASKET_MONTHS), holiday, normal)


def peak_orders_per_day(date_pool, date_prob, orders_per_month) -> float:
    """Expected orders on the busiest day of the plan."""
    offsets = month_offsets_int(date_pool)
    offsets = offsets - offsets.min()
    prob = np.asarray(date_prob, dtype=np.float64)
    month_prob = np.bincount(offsets, weights=prob)[offsets]
    share = np.divide(prob, month_prob, out=np.zeros_like(prob), where=month_prob > 0)
    return float((np.asarray(orders_per_month)[offsets] * share).max())


def chunk_month_band(R_m: int, O_m: int, chunk_idx: int, total_chunks: int) -> tuple:
    """This chunk's slice of month ``m`` in the global order/line index space.

    Returns ``(order_start, n_orders, n_lines)`` (index-space sharding):

    - Orders are floor-sliced from the global ``O_m`` so the chunks tile
      ``[0, O_m)`` contiguously with no gaps (``sum n_orders == O_m``). This
      guarantees every order index in ``[0, distinct_pool_size)`` is materialized
      by exactly one chunk, so the per-month distinct-customer set is exactly the
      pool regardless of ``chunk_size``.
    - Lines start at one-per-order and distribute the ``E = R_m - O_m`` extra
      lines by order-prefix, so ``n_lines >= n_orders`` (build_orders needs >= 1
      line/order) and ``sum n_lines == R_m`` exactly (preserves total_rows).

    Both allocations are pure functions of ``(chunk_idx, total_chunks)`` — no gaps,
    no clamps, sums exact in both dimensions.
    """
    C = int(total_chunks)
    c = int(chunk_idx)
    O = int(O_m)
    R = int(R_m)
    if C <= 0 or O <= 0 or R <= 0:
        return 0, 0, 0
    lo = (c * O) // C
    hi = ((c + 1) * O) // C
    n_orders = hi - lo
    if n_orders <= 0:
        return lo, 0, 0
    E = R - O                    # extra lines beyond one-per-order (>= 0 since O <= R)
    extra = (E * hi) // O - (E * lo) // O
    return lo, n_orders, n_orders + extra
