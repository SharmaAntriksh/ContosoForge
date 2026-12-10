"""Sales chunk builder (Arrow table).

This is the ONLY place that materializes the Sales row-level table.

Adding columns:
- Add schema field(s) in src/utils/static_schemas.get_sales_schema(...)
- Implement the values in sales_logic/columns.py (single extension point)
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np
import pyarrow as pa

from src.exceptions import SalesError
from src.utils.hashing import hash_u01
from src.utils.logging_utils import warn
from .globals import PA_AVAILABLE, State
from .core import (
    _normalize_cdf,
    _normalize_end_month,
    assign_orders_to_customers,
    build_month_customer_pool,
    effective_customer_weights_for_month,
    assign_planned_promotions,
    build_orders,
    compute_dates,
    compute_prices,
)
from .core.product_choice import (
    Buyers,
    ProductTables,
    choose_needs,
    choose_products,
    season_factors,
)
from .core.delivery import handed_over_at_once
from .core.store_choice import choose_channels, choose_stores, geography_on_date
from .columns import build_extra_columns, _CHANNEL_SALT
from .eligibility import EligibilityWindow
from .plan_math import chunk_month_band, month_offsets_int


def _drop_orphan_employee_key_rows(cols: dict, n_rows: int, m_offset: int) -> int:
    """Drop whole-order ``EmployeeKey == -1`` lines; return the new row count.

    A -1 means the sampled (store, month) had no salesperson — only possible on a
    dimension coverage gap that the coordinator's coverage pre-flight has already
    adjudicated: it aborts before generation on avoidable (fully-open) gaps under
    ``sales.coverage_policy: abort``, repairs what it can under ``repair``, and
    otherwise proceeds, documenting that residual boundary-month / unrepairable
    gaps are dropped here. So a -1 that reaches row assembly is always an accepted
    residual, not a precondition violation — drop the whole orders (salesperson is
    per-order, broadcast to lines) to keep FK / order-line integrity, and warn
    loudly that the month is now short of its plan target (``sum n_lines == R[m]``).
    Normal, fully-covered configs never hit a -1 and this is a no-op.
    """
    ek = cols.get("EmployeeKey")
    if ek is None or np.isscalar(ek):
        return n_rows
    ek_arr = np.asarray(ek)
    if not ek_arr.size or not (ek_arr == -1).any():
        return n_rows

    keep = ek_arr != -1
    new_n = int(keep.sum())
    dropped = int(ek_arr.size - new_n)

    warn(
        f"chunk_builder dropped {dropped} EmployeeKey=-1 line(s) at month offset "
        f"{m_offset} (of {n_rows} rows): the store-month had no salesperson, so this "
        "month is now short of its plan target. The coverage pre-flight gates "
        "avoidable gaps before generation (sales.coverage_policy)."
    )
    for cname, cval in list(cols.items()):
        if isinstance(cval, np.ndarray) and cval.shape[:1] == (n_rows,):
            cols[cname] = cval[keep]
    return new_n

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

_EPOCH_D = np.datetime64("1970-01-01", "D")

def _as_datetime64_D(x):
    """Normalize array to datetime64[D]. Handles datetime64, integer, and fallback."""
    x = np.asarray(x)

    # Already a datetime64 -> normalize to day resolution
    if np.issubdtype(x.dtype, np.datetime64):
        return x.astype("datetime64[D]", copy=False)

    # Integer -> interpret as epoch-based; handle both day-scale and ns-scale
    if np.issubdtype(x.dtype, np.integer):
        if x.size == 0:
            return x.astype("datetime64[D]")
        mx = int(np.max(np.abs(x)))
        # days for 2020s are ~ 18k–22k; ns timestamps are ~ 1e18
        if mx > 10_000_000:  # too large to be "days"
            return x.astype("datetime64[ns]").astype("datetime64[D]")
        return (_EPOCH_D + x.astype("timedelta64[D]")).astype("datetime64[D]")

    # Fallback
    return np.asarray(x, dtype="datetime64[D]")

def _clamp_order_dates_to_customer_start(
    order_dates: np.ndarray,
    customer_keys: np.ndarray,
) -> np.ndarray:
    """Push OrderDate forward to the customer's first EffectiveStartDate.

    Eligibility is month-granular (CustomerStartMonth) but EffectiveStartDate
    is day-granular (random 0-27 day offset within the start month), so a
    customer who joined Dec 28 can otherwise be sampled for a Dec 20 order.
    The lookup table fills unknown-key slots with INT64_MIN so np.maximum is
    a no-op for those rows.
    """
    lut = getattr(State, "customer_first_eff_start_by_key", None)
    if lut is None or order_dates is None or customer_keys.size == 0:
        return order_dates
    od_days = np.asarray(order_dates, dtype="datetime64[D]").astype(np.int64)
    np.maximum(od_days, lut[customer_keys], out=od_days)
    return od_days.view("datetime64[D]")


def _clamp_order_dates_to_customer_lifecycle(
    order_dates: np.ndarray,
    customer_keys: np.ndarray,
) -> np.ndarray:
    """Clamp OrderDate to the customer's exact inclusive lifecycle bounds."""
    if order_dates is None or customer_keys.size == 0:
        return order_dates

    start_lut = getattr(State, "customer_first_eff_start_by_key", None)
    end_lut = getattr(State, "customer_last_eff_end_by_key", None)
    if start_lut is None and end_lut is None:
        return order_dates

    od_days = np.asarray(order_dates, dtype="datetime64[D]").astype(np.int64)
    if start_lut is not None:
        np.maximum(od_days, start_lut[customer_keys], out=od_days)
    if end_lut is not None:
        np.minimum(od_days, end_lut[customer_keys], out=od_days)
    return od_days.view("datetime64[D]")


def _within_day_cursor(d_off: np.ndarray) -> np.ndarray:
    """0-based rank of each order within its OrderDate (day-offset) group.

    Robust to unsorted input. ``build_orders`` returns orders sorted by date,
    but ``_clamp_order_dates_to_customer_lifecycle`` can push individual orders onto
    a later day *after* that sort, breaking the contiguity a naive
    ``arange - first_index`` cursor relies on. That naive cursor would then
    over-count within a day and spill the resulting OrderNumber past the
    per-chunk allocation band into the next chunk's band → duplicate order
    numbers across chunks (CHUNK-1). Computing the rank from a stable sort by
    day yields the true 0-based within-day position regardless of ordering.
    """
    n = d_off.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64)
    order = np.argsort(d_off, kind="stable")
    sorted_days = d_off[order]
    unique_days, first_idx = np.unique(sorted_days, return_index=True)
    group_start = first_idx[np.searchsorted(unique_days, sorted_days)]
    cursor_sorted = np.arange(n, dtype=np.int64) - group_start
    cursor = np.empty(n, dtype=np.int64)
    cursor[order] = cursor_sorted
    return cursor


class _WorkerCaches:
    """Worker-lifetime scratch for the chunk builder, grouped under one lifecycle.

    Every entry is a deterministic function of worker-bound constants (the
    lifecycle arrays, product weights, run seed),
    so a worker builds each at most once and reuses it across all the chunks it
    processes. ``reset()`` clears every field and runs once per worker init — now
    including ``delta_pcols``, which previously had no reset
    path and could serve stale state to a reused (in-process / web-server) worker.

    Fields:
    - ``products``: the product-choice tables. They hold the product weights and
      contexts of one month (January differs between years) and are rebuilt when
      the month changes.
    - ``eligible``: per-month eligible customer row indices, keyed by month count
      ``T``. The eligibility predicate depends only on the (worker-invariant)
      lifecycle arrays; the discovery schedule does NOT enter it, so caching by
      ``T`` alone is safe.
    - ``month_pool``: per-month distinct-customer ``(pool, cdf)``, keyed by month
      offset alone (per CLAUDE.md gotcha #27, ``m`` fully determines the value
      given the worker-constant inputs).
    - ``delta_pcols``: the Delta partition-column set read once from State.
    - ``salesperson``: ``(eff, _SalespersonTable)`` for State's constant
      salesperson bridge, built on the first chunk.
    """

    __slots__ = (
        "products", "eligible", "month_pool", "delta_pcols", "salesperson",
    )

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.products: ProductTables | None = None
        self.eligible: dict = {}
        self.month_pool: dict = {}
        self.delta_pcols = None
        self.salesperson: tuple | None = None


_CACHES = _WorkerCaches()


def reset_worker_caches() -> None:
    """Clear every worker-lifetime chunk-builder cache (called once per worker init)."""
    _CACHES.reset()


# Backwards-compatible alias for the previous (narrower) name.
reset_worker_cdf_cache = reset_worker_caches


def _delta_partition_cols() -> set[str]:
    if _CACHES.delta_pcols is None:
        raw = getattr(State, "partition_cols", None)
        _CACHES.delta_pcols = set(raw) if isinstance(raw, (list, tuple)) and raw else {"Year", "Month"}
    return _CACHES.delta_pcols


def _eligible_idx_by_month(T, is_active, start_month, end_month_norm) -> list:
    """Per-month eligible customer row indices, cached for the worker's lifetime.

    Returns the flatnonzero indices directly and memoizes them.  The lifecycle
    arrays are bound once per worker (and this cache is cleared at worker init),
    so the result is invariant across the chunks a worker processes — keyed on
    the month count T alone.
    """
    T = int(T)
    cached = _CACHES.eligible.get(T)
    if cached is not None:
        return cached

    idx_by_month = EligibilityWindow.from_lifecycle(
        is_active, start_month, end_month_norm
    ).indices_by_month(T)
    _CACHES.eligible[T] = idx_by_month
    return idx_by_month


def _get_month_pool(
    m_offset, distinct_target, eligible_idx, customer_keys,
    discovery_month, base_weight, end_month_norm, plan_seed, month_start_day,
):
    """Return the cached ``(pool, cdf)`` for month ``m`` (build once per worker).

    The pool is deterministic in ``(m, plan_seed, static customer arrays)`` so it
    is identical for every chunk and worker — caching by month offset alone is
    correct (CLAUDE.md gotcha #27) and makes per-chunk customer assignment cheap.
    """
    m = int(m_offset)
    cached = _CACHES.month_pool.get(m)
    if cached is not None:
        return cached
    effective_weight = effective_customer_weights_for_month(
        m_offset=m,
        month_start_day=int(month_start_day),
        eligible_idx=eligible_idx,
        base_weight=base_weight,
        country_id_by_pool=State.customer_country_id_by_pool,
        gender_id_by_pool=State.customer_gender_id_by_pool,
        country_factors=State.customer_country_factors,
        gender_factors=State.customer_gender_factors,
        customer_scd2_starts=(
            State.customer_scd2_starts if State.customer_scd2_active else None
        ),
        customer_scd2_geography=(
            State.customer_scd2_geography if State.customer_scd2_active else None
        ),
        geo_to_country_id=(
            State.geo_to_customer_country_id if State.customer_scd2_active else None
        ),
    )
    pool, cdf = build_month_customer_pool(
        m_offset=m,
        distinct_target=int(distinct_target),
        eligible_idx=eligible_idx,
        customer_keys=customer_keys,
        discovery_month=discovery_month,
        base_weight=effective_weight,
        end_month_norm=end_month_norm,
        seed=int(plan_seed),
        key_to_pool_idx=State.cust_key_to_pool_idx,
    )
    _CACHES.month_pool[m] = (pool, cdf)
    return pool, cdf


_SEGMENT_CHANNEL_ROUTE_SALT = np.uint64(0x5E6D3E1700000001)
_SEGMENT_CHANNEL_SPLIT_SALT = np.uint64(0x5E6D3E1700000002)


def _dense_lookup(lut, keys, default=0.0):
    """Safely index a dense CustomerKey lookup without allowing wraparound."""
    if lut is None:
        return np.full(len(keys), default)
    _lut = np.asarray(lut)
    _keys = np.asarray(keys, dtype=np.int64)
    _out = np.full(len(_keys), default, dtype=_lut.dtype)
    _valid = (_keys >= 0) & (_keys < len(_lut))
    _out[_valid] = _lut[_keys[_valid]]
    return _out


def _apply_organization_channel_routing(
    rng,
    channel_keys,
    customer_keys,
    *,
    order_numbers,
    order_starts,
    order_idx,
    business_channel_share,
    b2b_channel_share,
):
    """Route a configured share of organization orders to channels 4/9.

    The choice is order-grain and counter-based when OrderNumber exists. Store
    correlation lookups declare these account-level channels valid everywhere
    with zero consumer weight, so this explicit opt-in is their only path outside
    Warehouse stores.
    """
    _is_org_lut = getattr(State, "customer_is_organization_by_key", None)
    if _is_org_lut is None or business_channel_share <= 0.0:
        return channel_keys

    _channel = np.asarray(channel_keys, dtype=np.int16).copy()
    if order_starts is not None and order_idx is not None:
        _cust = np.asarray(customer_keys)[order_starts]
        _keys = np.asarray(order_numbers)[order_starts] if order_numbers is not None else None
        _is_org = _dense_lookup(_is_org_lut, _cust, 0).astype(bool)
        _scale = _dense_lookup(
            getattr(State, "customer_org_scale_score_by_key", None), _cust, 0.5,
        ).astype(np.float64)
        _proc = _dense_lookup(
            getattr(State, "customer_org_procurement_score_by_key", None), _cust, 0.5,
        ).astype(np.float64)
        _propensity = np.clip(1.0 + 0.30 * (_scale - 0.5) + 0.20 * (_proc - 0.5), 0.75, 1.25)
        _route_p = np.clip(float(business_channel_share) * _propensity, 0.0, 1.0)
        _route_u = (
            hash_u01(_SEGMENT_CHANNEL_ROUTE_SALT, _keys)
            if _keys is not None else rng.random(len(_cust))
        )
        _split_u = (
            hash_u01(_SEGMENT_CHANNEL_SPLIT_SALT, _keys)
            if _keys is not None else rng.random(len(_cust))
        )
        _route = _is_org & (_route_u < _route_p)
        _order_channel = _channel[order_starts].copy()
        _order_channel[_route] = np.where(
            _split_u[_route] < float(b2b_channel_share), 4, 9,
        ).astype(np.int16)
        return _order_channel[order_idx]

    _cust = np.asarray(customer_keys)
    _is_org = _dense_lookup(_is_org_lut, _cust, 0).astype(bool)
    _route = _is_org & (rng.random(len(_cust)) < float(business_channel_share))
    _channel[_route] = np.where(
        rng.random(int(_route.sum())) < float(b2b_channel_share), 4, 9,
    ).astype(np.int16)
    return _channel


def _organization_quantity_multiplier(customer_keys, organization_cfg):
    """How many times the units of a person each line holds: 1 for people, more for
    companies, growing with their size."""
    from ..sales_models.quantity_model import organization_times

    _out = np.ones(len(customer_keys), dtype=np.float64)
    if not organization_cfg or not organization_cfg.get("enabled", False):
        return _out
    _cust = np.asarray(customer_keys, dtype=np.int32)
    _is_org = _dense_lookup(
        getattr(State, "customer_is_organization_by_key", None), _cust, 0,
    ).astype(bool)
    if not _is_org.any():
        return _out
    _scale = _dense_lookup(
        getattr(State, "customer_org_scale_score_by_key", None), _cust, 0.5,
    ).astype(np.float64)
    _proc = _dense_lookup(
        getattr(State, "customer_org_procurement_score_by_key", None), _cust, 0.5,
    ).astype(np.float64)
    _out[_is_org] = organization_times(_scale[_is_org], _proc[_is_org], organization_cfg)
    return _out


def _build_product_weight_for_month(
    m_offset: int, cal_month: int, south: bool = False,
) -> np.ndarray:
    """Sales weight per product: normal demand, season and temporal mix.

    Category is the top-level temporal layer; category-qualified brand and color
    are residual layers centered within category by the coordinator. The combined
    temporal factor is centered again over this month's catalog weight.
    """
    category_ids = np.asarray(State.product_category_id_by_pool, dtype=np.int32)
    brand_ids = np.asarray(State.product_brand_id_by_pool, dtype=np.int32)
    color_ids = np.asarray(State.product_color_id_by_pool, dtype=np.int32)

    base = State.product_base_weight
    w = np.ones(category_ids.size) if base is None else np.array(base, dtype=np.float64)
    if State.product_seasonality is not None and cal_month > 0:
        w *= season_factors(np.asarray(State.product_seasonality), int(cal_month), bool(south))

    month = int(m_offset)
    combined = (
        np.asarray(State.product_category_factors, dtype=np.float64)[month, category_ids]
        * np.asarray(State.product_brand_factors, dtype=np.float64)[month, brand_ids]
        * np.asarray(State.product_color_factors, dtype=np.float64)[month, color_ids]
    )
    weighted_mean = float(np.dot(w, combined) / w.sum())
    if not np.isfinite(weighted_mean) or weighted_mean <= 0.0:
        raise SalesError("Product temporal factor normalization is invalid")
    w *= combined / weighted_mean
    if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        raise SalesError("Effective product weights must be finite and positive")

    return w


def _build_month_slices(date_pool: np.ndarray):
    """
    Build a list mapping month_offset -> slice/indices in date_pool belonging to that month.
    month_offset is 0..T-1 where 0 is min month in date_pool (datetime64[M] int).

    Optimized fast-path for sorted date_pool:
      - returns `slice(start, end)` per month (view slicing; low alloc)
    Fallback for unsorted pools:
      - returns index arrays per month
    """
    if not isinstance(date_pool, np.ndarray):
        date_pool = np.asarray(date_pool)

    if date_pool.size == 0:
        return []

    months_int = month_offsets_int(date_pool)
    min_m = int(months_int.min())
    max_m = int(months_int.max())
    T = int(max_m - min_m + 1)

    # Fast-path: non-decreasing months (typical for date_range-derived pools)
    if months_int.size <= 1 or np.all(months_int[:-1] <= months_int[1:]):
        cuts = np.flatnonzero(months_int[1:] != months_int[:-1]) + 1
        starts = np.concatenate(([0], cuts))
        ends = np.concatenate((cuts, [months_int.size]))

        out = [slice(0, 0)] * T
        for s, e in zip(starts, ends):
            mo = int(months_int[int(s)] - min_m)
            out[mo] = slice(int(s), int(e))
        return out

    # Fallback: non-sorted pools
    out = [slice(0, 0)] * T
    for m_int in range(min_m, max_m + 1):
        idx = np.nonzero(months_int == m_int)[0]
        out[int(m_int - min_m)] = idx
    return out


def _eligible_counts_fast(
    T: int,
    is_active_in_sales: np.ndarray,
    start_month: np.ndarray,
    end_month_norm: np.ndarray,
) -> np.ndarray:
    """
    Compute eligible customer counts per month in O(N + T) using a delta/cumsum approach.

    Thin view over :class:`EligibilityWindow` (the single-source predicate).
    """
    return EligibilityWindow.from_lifecycle(
        is_active_in_sales, start_month, end_month_norm
    ).counts(T)


def _to_pa_array(name: str, data: object, n_rows: int, schema_types: dict) -> pa.array:
    """Convert a column's numpy/scalar data to a typed pa.Array."""
    t = schema_types[name]

    if data is None:
        return pa.nulls(n_rows, type=t)

    # Broadcast scalars
    if np.isscalar(data):
        data = np.full(n_rows, data)

    # date32: build directly from days-since-epoch (datetime64[D] stores exactly
    # that), skipping the datetime64[ns] multiply + downcast round-trip.  This is
    # also robust to dates beyond the ns-representable range (post-2262).
    if pa.types.is_date32(t):
        dt = np.asarray(_as_datetime64_D(data), dtype="datetime64[D]")
        isnat = np.isnat(dt)
        days = dt.astype("int64")
        if isnat.any():
            days = np.where(isnat, 0, days)  # null-masked; value irrelevant
            return pa.array(days.astype("int32"), type=t, mask=isnat)
        return pa.array(days.astype("int32"), type=t)

    return pa.array(data, type=t, safe=False)


def _assemble_column(name, bufs, month_row_counts, total_rows, schema_types) -> pa.array:
    """Concatenate one column's per-month buffers into a single pa.Array.

    *bufs* holds one entry per appended month: a numpy array, or ``None`` for a
    month where the column produced no data. *month_row_counts* is aligned 1:1
    with *bufs*. Null months are padded with typed nulls so the column stays the
    full ``total_rows`` length and positionally aligned with the other columns
    (CHUNK-3 — the old mixed path skipped null months, yielding a short, misaligned
    column that crashed ``pa.Table.from_arrays``).
    """
    t = schema_types[name]
    has_data = any(b is not None for b in bufs)
    if not has_data:
        return pa.nulls(total_rows, type=t)
    if all(b is not None for b in bufs):
        combined = np.concatenate(bufs) if len(bufs) > 1 else bufs[0]
        return _to_pa_array(name, combined, total_rows, schema_types)
    # Mixed: some months produced the column, others did not.
    month_arrays = [
        pa.nulls(int(n), type=t) if b is None
        else _to_pa_array(name, b, len(b), schema_types)
        for b, n in zip(bufs, month_row_counts)
    ]
    return pa.concat_arrays(month_arrays)


_FAR_PAST = np.datetime64("1900-01-01", "D")
_FAR_FUTURE = np.datetime64("2262-04-11", "D")


def _weighted_choice_idx(
    rng: np.random.Generator,
    weights: np.ndarray,
    size: int,
) -> np.ndarray:
    """Sample `size` indices into `weights` with replacement, proportional to weights.

    Inverse-CDF via searchsorted — substantially faster than
    ``rng.choice(n, size=size, p=...)`` for repeated weighted sampling. Statistically
    identical to ``rng.choice`` with replacement; only the consumed RNG stream differs.
    Callers must ensure the weights sum is positive (see ``_normalize_cdf``).
    """
    cdf = _normalize_cdf(weights)
    return np.searchsorted(cdf, rng.random(size), side="right")


def _sample_salesperson_vectorized(
    store_ids: np.ndarray,
    dates_D: np.ndarray,
    eff: dict,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample one salesperson per (store, date) row using composite-key vectorization.

    Groups by store first, then vectorizes date-eligibility across all dates
    for that store using 2-D broadcasting, reducing Python loop iterations
    from O(stores × dates) to O(stores × eligibility_patterns).

    STRICT: never assigns a salesperson outside an effective-dated assignment window.
    If no eligible salesperson exists for a given (StoreKey, Date), emits -1.
    """
    n = store_ids.shape[0]
    out = np.full(n, -1, dtype=np.int32)

    if not isinstance(eff, dict) or not eff:
        return out

    # Composite key: encode (store, date) pairs
    day_i64 = dates_D.astype("datetime64[D]").astype("int64")
    day_min = int(day_i64.min())
    day_range = int(day_i64.max()) - day_min + 1

    sd_key = store_ids.astype(np.int64) * day_range + (day_i64 - day_min)
    sd_uniq, sd_inv = np.unique(sd_key, return_inverse=True)
    n_pairs = sd_uniq.size

    # Decode back to store/date
    pair_store = (sd_uniq // day_range).astype(np.int64)
    pair_day64 = sd_uniq % day_range + day_min

    # Sort by pair index for contiguous-slice access
    pair_counts = np.bincount(sd_inv, minlength=n_pairs).astype(np.int64)
    pair_order = np.argsort(sd_inv, kind="mergesort")
    pair_starts = np.zeros(n_pairs + 1, dtype=np.int64)
    np.cumsum(pair_counts, out=pair_starts[1:])

    # Group pairs by store for batch processing
    store_uniq_vals, store_inv = np.unique(pair_store, return_inverse=True)

    for si in range(store_uniq_vals.size):
        sk = int(store_uniq_vals[si])
        entry = eff.get(sk)
        if entry is None:
            continue

        emp_keys, start_d, end_d, weights = entry
        emp_keys = np.asarray(emp_keys, dtype=np.int32)
        start_d = np.asarray(start_d, dtype="datetime64[D]")
        end_d = np.asarray(end_d, dtype="datetime64[D]")
        weights = np.asarray(weights, dtype=np.float64)

        # Never allow Store Manager keys (30M..40M)
        non_mgr = (emp_keys < 30_000_000) | (emp_keys >= 40_000_000)
        emp_keys = emp_keys[non_mgr]
        start_d = start_d[non_mgr]
        end_d = end_d[non_mgr]
        weights = weights[non_mgr]

        if emp_keys.size == 0:
            continue

        if np.isnat(start_d).any():
            start_d = start_d.copy()
            start_d[np.isnat(start_d)] = _FAR_PAST
        if np.isnat(end_d).any():
            end_d = end_d.copy()
            end_d[np.isnat(end_d)] = _FAR_FUTURE

        # All pair indices belonging to this store
        pair_idxs = np.where(store_inv == si)[0]
        store_days = pair_day64[pair_idxs]  # int64 epoch days

        # 2-D eligibility: active[emp, date] — broadcast (k,1) vs (1,d)
        start_i64 = start_d.astype("int64")
        end_i64 = end_d.astype("int64")
        active = (start_i64[:, None] <= store_days[None, :]) & (store_days[None, :] <= end_i64[:, None])
        # active shape: (n_employees, n_dates_for_store)

        # Find unique eligibility patterns to avoid redundant sampling
        # Pack each column's active bool pattern into a hashable key
        # For small k (<64), pack into a single int; otherwise hash the bytes
        k = emp_keys.size
        d = store_days.size

        if k <= 63:
            # Pack each date's active pattern into a uint64 fingerprint
            powers = np.uint64(1) << np.arange(k, dtype=np.uint64)
            pattern_keys = active.astype(np.uint64).T @ powers  # shape (d,)

            # Group dates by pattern — batch-sample all rows per pattern
            pat_uniq, pat_inv = np.unique(pattern_keys, return_inverse=True)
            for pi in range(pat_uniq.size):
                p_mask = active[:, pat_inv == pi][:, 0]  # which employees are active
                if not p_mask.any():
                    continue
                emp2 = emp_keys[p_mask]
                w2 = weights[p_mask]
                sw = float(w2.sum())

                # Total rows across all dates with this eligibility pattern
                date_positions = np.where(pat_inv == pi)[0]
                gi_arr = pair_idxs[date_positions]
                total_count = int(pair_counts[gi_arr].sum())
                if total_count == 0:
                    continue

                # Single batch sample for all rows in this pattern
                if sw <= 1e-12:
                    all_picked = emp2[rng.integers(0, emp2.size, size=total_count)]
                else:
                    all_picked = emp2[_weighted_choice_idx(rng, w2, total_count)]

                _gi_s = pair_starts[gi_arr]
                _gi_e = pair_starts[gi_arr + 1]
                _slot_idx = np.concatenate([pair_order[s:e] for s, e in zip(_gi_s, _gi_e)])
                out[_slot_idx] = all_picked
        else:
            # Fallback for many employees: iterate per date (rare)
            for j in range(d):
                ok = active[:, j]
                if not ok.any():
                    continue
                emp2 = emp_keys[ok]
                w2 = weights[ok]
                gi = pair_idxs[j]
                count = int(pair_counts[gi])
                sw = float(w2.sum())
                if sw <= 1e-12:
                    picked = emp2[rng.integers(0, emp2.size, size=count)]
                else:
                    picked = emp2[_weighted_choice_idx(rng, w2, count)]
                s, e = int(pair_starts[gi]), int(pair_starts[gi + 1])
                out[pair_order[s:e]] = picked

    return out


_DAY_BITS = np.int64(40)
_DAY_BIAS = np.int64(1) << np.int64(39)


class _SalespersonTable:
    """The salesperson bridge as day segments, for :func:`_sample_salesperson`.

    For each store the assignment starts and ends cut time into segments; on
    each segment a fixed set of employees is active. Segments with the same set
    form one group, numbered in (store, set) order, which is the order in which
    :func:`_sample_salesperson_vectorized` draws. ``keys`` holds each segment's
    first day as ``store << 40 | (day + 2**39)``, so one searchsorted finds the
    segment of any (store, day).

    Stores with more than 63 employees are drawn one day at a time by that
    function, so each of their segments is its own group, marked in
    ``segment_wide``, and the sampler draws it per day.
    """

    def __init__(self, eff: dict):
        keys, seg_group, seg_wide = [], [], []
        self.groups: list = []   # (employee keys, CDF or None when the weights are all zero)
        for sk in sorted(int(s) for s in eff):
            emp_keys, start_d, end_d, weights = eff[sk]
            emp_keys = np.asarray(emp_keys, dtype=np.int32)
            start_d = np.asarray(start_d, dtype="datetime64[D]")
            end_d = np.asarray(end_d, dtype="datetime64[D]")
            weights = np.asarray(weights, dtype=np.float64)
            non_mgr = (emp_keys < 30_000_000) | (emp_keys >= 40_000_000)
            emp_keys, start_d, end_d, weights = (
                emp_keys[non_mgr], start_d[non_mgr], end_d[non_mgr], weights[non_mgr])
            if emp_keys.size == 0:
                continue
            start = np.where(np.isnat(start_d), _FAR_PAST, start_d).astype(np.int64)
            end = np.where(np.isnat(end_d), _FAR_FUTURE, end_d).astype(np.int64)
            cuts = np.unique(np.concatenate([start, end + 1]))
            active = (start[:, None] <= cuts[None, :]) & (cuts[None, :] <= end[:, None])
            wide = emp_keys.size > 63
            if wide:
                any_active = active.any(axis=0)
                group = np.full(cuts.size, -1, dtype=np.int64)
                group[any_active] = len(self.groups) + np.arange(int(any_active.sum()))
                masks = [active[:, j] for j in np.flatnonzero(any_active)]
            else:
                powers = np.uint64(1) << np.arange(emp_keys.size, dtype=np.uint64)
                pattern = active.astype(np.uint64).T @ powers
                patterns = np.unique(pattern[pattern != 0])
                group = np.where(
                    pattern == 0, -1, len(self.groups) + np.searchsorted(patterns, pattern))
                masks = [active[:, int(np.flatnonzero(pattern == pat)[0])] for pat in patterns]
            for mask in masks:
                w2 = weights[mask]
                self.groups.append((
                    emp_keys[mask],
                    None if float(w2.sum()) <= 1e-12 else _normalize_cdf(w2),
                ))
            keys.append((np.int64(sk) << _DAY_BITS) + _DAY_BIAS + cuts)
            seg_group.append(group)
            seg_wide.append(np.full(cuts.size, wide))
        self.keys = np.concatenate(keys) if keys else np.empty(0, dtype=np.int64)
        self.segment_group = (
            np.concatenate(seg_group).astype(np.int64) if seg_group else np.empty(0, dtype=np.int64))
        self.segment_wide = np.concatenate(seg_wide) if seg_wide else np.empty(0, dtype=bool)


def _sample_salesperson(
    store_ids: np.ndarray,
    dates_D: np.ndarray,
    eff: dict,
    rng: np.random.Generator,
) -> np.ndarray:
    """Same picks and RNG use as :func:`_sample_salesperson_vectorized`, faster.

    Rows are ordered as that function visits them: by store, then by set of
    active employees (or by day, in a store of more than 63), then day, then
    row. Each run of rows with the same store and set (or day) gets one draw.
    """
    n = store_ids.shape[0]
    out = np.full(n, -1, dtype=np.int32)
    if not isinstance(eff, dict) or not eff or n == 0:
        return out
    # Keyed by the bridge object: State's bridge is bound once per worker and
    # never changed in place, so a new bridge is a new dict.
    cached = _CACHES.salesperson
    if cached is None or cached[0] is not eff:
        cached = _CACHES.salesperson = (eff, _SalespersonTable(eff))
    table = cached[1]
    store = store_ids.astype(np.int64)
    day = dates_D.astype("datetime64[D]").astype(np.int64)
    key = (store << _DAY_BITS) + _DAY_BIAS + day
    seg = np.searchsorted(table.keys, key, side="right") - 1
    found = seg >= 0
    found[found] = (table.keys[seg[found]] >> _DAY_BITS) == store[found]
    group = np.full(n, -1, dtype=np.int64)
    group[found] = table.segment_group[seg[found]]
    rows = np.flatnonzero(group >= 0)
    if rows.size == 0:
        return out
    draw = np.where(table.segment_wide[seg[rows]], day[rows], group[rows])
    order_in = np.lexsort((rows, key[rows], draw, store[rows]))
    order = rows[order_in]
    run_store, run_draw = store[order], draw[order_in]
    starts = np.flatnonzero(np.concatenate((
        [True], (run_store[1:] != run_store[:-1]) | (run_draw[1:] != run_draw[:-1]))))
    ends = np.append(starts[1:], order.size)
    for a, b in zip(starts.tolist(), ends.tolist()):
        emp_keys, cdf = table.groups[int(group[order[a]])]
        if cdf is None:
            picked = emp_keys[rng.integers(0, emp_keys.size, size=b - a)]
        else:
            picked = emp_keys[np.searchsorted(cdf, rng.random(b - a), side="right")]
        out[order[a:b]] = picked
    return out


def _empty_table(schema: pa.Schema) -> pa.Table:
    """Return a zero-row table with the exact schema types."""
    arrays = [pa.array([], type=f.type, safe=False) for f in schema]
    return pa.Table.from_arrays(arrays, schema=schema)


# ------------------------------------------------------------
# Correlation helpers
# ------------------------------------------------------------

def _compute_order_grouping(line_num):
    """Group lines into orders.

    Returns ``(order_starts, order_idx, n_unique_orders)`` — the line-1 mask, the
    0-based order index per line, and the unique-order count. Pure, no RNG.
    """
    order_starts = (np.asarray(line_num) == 1)
    order_idx = np.cumsum(order_starts.astype(np.int64)) - 1
    n_unique_orders = int(order_idx.max() + 1) if order_idx.size else 0
    return order_starts, order_idx, n_unique_orders


def _resolve_row_prices(prod_idx, order_epoch_days, product_np):
    """Resolve per-line ProductKey / UnitPrice / UnitCost.

    With product SCD2 active, pick the version effective on each line's OrderDate
    (last version whose start <= order day); otherwise read straight from the
    current-version ``product_np``. Pure lookup, no RNG.
    """
    _pscd2_starts = getattr(State, "product_scd2_starts", None)
    _pscd2_data = getattr(State, "product_scd2_data", None)
    if getattr(State, "product_scd2_active", False) and _pscd2_starts is not None and _pscd2_data is not None:
        # For each sale: find the last version where start <= order_day
        _p_starts = _pscd2_starts[prod_idx]         # (n_lines, max_ver)
        _ver_idx = np.sum(_p_starts <= order_epoch_days[:, np.newaxis], axis=1) - 1
        _ver_idx = np.clip(_ver_idx, 0, _p_starts.shape[1] - 1)
        _p_data = _pscd2_data[prod_idx]             # (n_lines, max_ver, 3)
        _row_range = np.arange(len(prod_idx))
        product_keys = _p_data[_row_range, _ver_idx, 0].astype(np.int32)
        unit_price   = _p_data[_row_range, _ver_idx, 1].astype(np.float64)
        unit_cost    = _p_data[_row_range, _ver_idx, 2].astype(np.float64)
    else:
        product_keys = product_np[prod_idx, 0].astype(np.int32, copy=False)
        unit_price   = product_np[prod_idx, 1].astype(np.float64, copy=False)
        unit_cost    = product_np[prod_idx, 2].astype(np.float64, copy=False)
    return product_keys, unit_price, unit_cost


def _remap_customer_scd2(customer_keys_out, order_epoch_days):
    """SCD2: remap the IsCurrent CustomerKey to the version-specific key
    effective on each line's OrderDate.

    Returns ``customer_keys_out`` unchanged when customer SCD2 is inactive or no
    key resolves to a pool index. Pure lookup, no RNG.
    """
    _cscd2_starts = getattr(State, "customer_scd2_starts", None)
    _cscd2_keys = getattr(State, "customer_scd2_keys", None)
    _ckey_to_pidx = getattr(State, "cust_key_to_pool_idx", None)
    if (getattr(State, "customer_scd2_active", False)
            and _cscd2_starts is not None and _cscd2_keys is not None
            and _ckey_to_pidx is not None):
        _ckeys_i32 = np.asarray(customer_keys_out, dtype=np.int32)
        # Bounds check: keys outside the lookup array cannot be remapped
        _in_bounds = (_ckeys_i32 >= 0) & (_ckeys_i32 < len(_ckey_to_pidx))
        _pool_idx = np.full(len(_ckeys_i32), -1, dtype=np.int32)
        _pool_idx[_in_bounds] = _ckey_to_pidx[_ckeys_i32[_in_bounds]]
        _valid = _pool_idx >= 0
        if _valid.any():
            _v_pool = _pool_idx[_valid]
            _v_days = order_epoch_days[_valid]
            _c_starts = _cscd2_starts[_v_pool]           # (N_valid, max_ver)
            _ver_idx = np.sum(_c_starts <= _v_days[:, np.newaxis], axis=1) - 1
            _ver_idx = np.clip(_ver_idx, 0, _c_starts.shape[1] - 1)
            _c_keys = _cscd2_keys[_v_pool]               # (N_valid, max_ver)
            _row_range = np.arange(len(_v_pool))
            _remapped = np.array(customer_keys_out, dtype=np.int32, copy=True)
            _remapped[_valid] = _c_keys[_row_range, _ver_idx]
            customer_keys_out = _remapped
    return customer_keys_out


def _compute_day_based_order_ids(
    order_dates, line_num, reps, date_pool_min_day,
    day_stride, per_chunk_alloc, chunk_idx, order_id_int64, int32_max,
):
    """Assign day-banded OrderNumbers (line-level, via repeat).

    Each calendar day gets a disjoint id band and each chunk a non-overlapping
    slot within it, so OrderNumber increases monotonically with OrderDate even
    across parallel chunks. Pure id arithmetic, no RNG. Emits the schema dtype
    (int64 for large runs; int32 otherwise, with a loud overflow guard).
    """
    _od_D = order_dates[line_num == 1].astype("datetime64[D]")
    _d_off = _od_D.astype(np.int64) - date_pool_min_day

    # CHUNK-1: the customer-start clamp runs AFTER build_orders sorted by date,
    # so _d_off is no longer guaranteed sorted. Derive each order's within-day
    # rank from a stable sort (see helper) so the cursor is correct regardless of
    # clamp-induced reordering.
    _cursor = _within_day_cursor(_d_off)

    # Guard on cursor magnitude (the value that actually overflows the per-chunk
    # band). max(cursor)+1 is the largest per-day order count.
    _max_day_count = int(_cursor.max(initial=-1)) + 1
    if _max_day_count > int(per_chunk_alloc):
        raise SalesError(
            f"per_chunk_alloc too small: {_max_day_count} orders on one "
            f"day but alloc={int(per_chunk_alloc)} per chunk per day."
        )

    _new_ids = (
        _d_off * day_stride
        + np.int64(chunk_idx) * per_chunk_alloc
        + _cursor
        + np.int64(1)
    )

    # int32 cast (and the schema's safe=False conversion) would wrap silently, so
    # backstop with a loud overflow guard when int64 promotion wasn't enabled.
    if order_id_int64:
        return np.repeat(_new_ids, reps)
    if _new_ids.size > 0 and int(_new_ids.max()) >= int(int32_max):
        raise SalesError(
            f"Day-based OrderNumber would overflow int32: "
            f"max_id={int(_new_ids.max())} >= {int(int32_max)} "
            "but int64 promotion was not enabled for this run."
        )
    return np.repeat(_new_ids.astype(np.int32), reps)


def _assign_salespersons(
    order_ids_int, order_starts, order_idx,
    store_key_arr, order_dates, eff, rng,
):
    """Assign EmployeeKey (salesperson) per line, drawing off ``rng``.

    Samples one salesperson per unique order via the day-accurate
    effective-dated store bridge and broadcasts it to the order's lines. No eligible salesperson for a (store, date) yields
    -1 (dropped downstream by the HARD GUARANTEE; the coverage preflight
    reports/aborts/repairs this upstream). Never emits Store Manager keys.

    The order-level path reuses the chunk's precomputed grouping
    (order_starts/order_idx) when order ids are ascending — equal to np.unique's
    return_index/return_inverse in O(n) — but falls back to np.unique when the
    day-based ids are reordered, which would otherwise change both the unique
    ordering and the per-order draw sequence.
    """
    _ids_ascending = (
        order_ids_int.size < 2
        or bool((order_ids_int[1:] >= order_ids_int[:-1]).all())
    )
    if _ids_ascending:
        first_idx = np.flatnonzero(order_starts)
        uniq_orders = order_ids_int[first_idx]
        inv_idx = order_idx
    else:
        uniq_orders, first_idx, inv_idx = np.unique(
            order_ids_int, return_index=True, return_inverse=True)
    order_store_sp = store_key_arr[first_idx]
    order_date_sp = order_dates[first_idx].astype("datetime64[D]", copy=False)

    if isinstance(eff, dict) and eff:
        salesperson_order = _sample_salesperson(
            order_store_sp, order_date_sp, eff, rng)
    else:
        salesperson_order = np.full(uniq_orders.size, -1, dtype=np.int32)

    return salesperson_order[inv_idx]


def build_chunk_table(
    n: int,
    seed: int,
    no_discount_key: int = 1,
    *,
    chunk_idx: int,
    chunk_capacity_orders: int,
) -> pa.Table:
    """
    Build a chunk of synthetic sales data.

    Guarantees:
    - Customer lifecycle controls eligibility (IsActiveInSales + Start/End month)
    - Month loop generates orders within that month (date_pool sliced)
    - Discovery forcing follows a static per-run schedule
      (State.customer_discovery_month); it is worker/chunk-order independent
    - All per-order arrays remain aligned
    """

    # Lazy import to avoid circular import: sales_models imports State from sales_logic
    from ..sales_models import build_quantity, build_prices

    if not PA_AVAILABLE:
        raise SalesError("pyarrow is required")

    rng = np.random.default_rng(int(seed))
    chunk_idx = int(chunk_idx)
    cap = int(chunk_capacity_orders)

    if chunk_idx < 0:
        raise ValueError(f"chunk_idx must be >= 0, got {chunk_idx}")
    if cap <= 0:
        raise ValueError(f"chunk_capacity_orders must be > 0, got {cap}")

    INT32_MAX = np.int64(np.iinfo(np.int32).max)

    # Day-based order ID ranges: each calendar day gets a disjoint ID band,
    # and within each day each chunk gets its own non-overlapping slot.
    # This guarantees OrderNumber increases monotonically with OrderDate
    # even across parallel chunks.
    _day_stride = np.int64(State.order_id_day_stride or 0)
    _per_chunk_alloc = np.int64(State.per_chunk_alloc or 0)
    _use_day_ids = _day_stride > 0 and _per_chunk_alloc > 0
    _order_id_int64 = bool(getattr(State, "order_id_int64", False))

    # ------------------------------------------------------------
    # STATIC STATE
    # ------------------------------------------------------------
    product_np = (
        State.active_product_np
        if getattr(State, "active_product_np", None) is not None
        else State.product_np
    )

    # Customer dimension arrays (new contract)
    customer_keys = getattr(State, "customer_keys", None)
    if customer_keys is None:
        raise SalesError("State must provide customer_keys/customers")
    customer_keys = np.asarray(customer_keys, dtype=np.int32)

    # is_active_in_sales (new contract)
    is_active_in_sales = getattr(State, "customer_is_active_in_sales", None)
    if is_active_in_sales is None:
        # backward compat: if State.active_customer_keys exists, treat those as active
        active_keys = getattr(State, "active_customer_keys", None)
        if active_keys is not None:
            is_active_in_sales = np.zeros(customer_keys.shape[0], dtype=np.int32)
            idx = (np.asarray(active_keys, dtype=np.int32) - 1)
            idx = idx[(idx >= 0) & (idx < customer_keys.shape[0])]
            is_active_in_sales[idx] = 1
        else:
            # assume all active
            is_active_in_sales = np.ones(customer_keys.shape[0], dtype=np.int32)
    else:
        is_active_in_sales = np.asarray(is_active_in_sales, dtype=np.int32)

    start_month = getattr(State, "customer_start_month", None)
    if start_month is None:
        # If not yet wired, fall back: everyone starts at 0 (old behavior)
        start_month = np.zeros(customer_keys.shape[0], dtype="int64")
    else:
        start_month = np.asarray(start_month, dtype="int64")

    # Prefer the once-per-bind normalized broadcast (bind_globals); fall back to
    # computing it here for binders that didn't precompute it (e.g. partial-dict
    # test binds). Same pure function + inputs, so both paths are byte-identical.
    end_month_norm = getattr(State, "customer_end_month_norm", None)
    if end_month_norm is None:
        end_month = getattr(State, "customer_end_month", None)
        end_month_norm = _normalize_end_month(end_month, customer_keys.shape[0])

    base_weight = getattr(State, "customer_base_weight", None)
    if base_weight is not None:
        base_weight = np.asarray(base_weight, dtype="float64")

    date_pool = State.date_pool
    date_prob = State.date_prob

    if _use_day_ids:
        _date_pool_min_day = np.int64(
            date_pool[0].astype("datetime64[D]").astype(np.int64)
        )
    store_keys = State.store_keys
    store_eligible_by_month = State.store_eligible_by_month

    promo_keys_all = State.promo_keys_all
    promo_start_all = State.promo_start_all
    promo_salience_all = getattr(State, "promo_salience_all", None)
    promo_audience_group = getattr(State, "promo_audience_group", None)
    promo_discount_pct_by_key = getattr(State, "promo_discount_pct_by_key", None)
    # Fulfillment-friction config (drives delivery bucketing here and
    # return prob/lag in the separate returns pass). Pydantic model or None; both
    # compute_dates and the returns builder read it via .get().
    _mdl_cfg = getattr(State, "models_cfg", None)
    fulfillment_cfg = _mdl_cfg.get("fulfillment", None) if _mdl_cfg is not None else None
    # Share of later lines that go with the first product of the order.
    _basket_cfg = _mdl_cfg.get("basket", None) if _mdl_cfg is not None else None
    _basket_on = bool(_basket_cfg) and bool(_basket_cfg.get("enabled", False))
    _basket_strength = float(_basket_cfg.get("strength", 0.0)) if _basket_on else 0.0
    _segment_cfg = _mdl_cfg.get("segments", {}) if _mdl_cfg is not None else {}
    _segments_on = bool(_segment_cfg) and bool(_segment_cfg.get("enabled", False))
    _income_cfg = (
        _segment_cfg.get("income_product_preference", {}) if _segments_on else {}
    )
    _income_strength = (
        float(_income_cfg.get("strength", 0.0))
        if _income_cfg.get("enabled", False) else 0.0
    )
    _organization_cfg = _segment_cfg.get("organization", {}) if _segments_on else {}
    _organization_on = bool(_organization_cfg) and bool(
        _organization_cfg.get("enabled", False)
    )
    promo_end_all = State.promo_end_all

    st2g_arr = State.store_to_geo_arr
    g2c_arr = State.geo_to_currency_arr
    if st2g_arr is None or g2c_arr is None:
        raise SalesError("State must provide store_to_geo_arr and geo_to_currency_arr")

    file_format = State.file_format

    if file_format == "deltaparquet":
        schema = State.schema_with_order_delta
    else:
        schema = State.schema_with_order

    schema_types = {f.name: f.type for f in schema}

    # ------------------------------------------------------------
    # MONTH SLICES (date_pool indices per month)
    # ------------------------------------------------------------
    month_slices = _build_month_slices(date_pool)
    T = len(month_slices)
    if T == 0:
        return _empty_table(schema)

    # ------------------------------------------------------------
    # GLOBAL PER-MONTH PLAN — rows/month, orders/month, and the
    # distinct-customer target are computed ONCE in the coordinator against the
    # GLOBAL month totals and broadcast read-only. This chunk slices a contiguous
    # band of every month's order-id space (see chunk_month_band), so the
    # per-month row curve and distinct-customer curve are independent of
    # chunk_size / worker count (review Finding #4/#14). The per-chunk
    # build_rows_per_month + inline distinct target that made both chunk-size
    # dependent are gone.
    # ------------------------------------------------------------
    rows_per_month = getattr(State, "sales_rows_per_month", None)
    orders_per_month = getattr(State, "sales_orders_per_month", None)
    distinct_target_by_month = getattr(State, "sales_distinct_target", None)
    plan_seed = int(getattr(State, "sales_plan_seed", None) or 0)
    total_chunks = int(getattr(State, "total_chunks", None) or 1)
    if rows_per_month is None or orders_per_month is None:
        raise SalesError(
            "Sales global month plan missing (sales_rows_per_month / "
            "sales_orders_per_month). The coordinator must broadcast it."
        )
    rows_per_month = np.asarray(rows_per_month, dtype=np.int64)
    orders_per_month = np.asarray(orders_per_month, dtype=np.int64)
    if distinct_target_by_month is not None:
        distinct_target_by_month = np.asarray(distinct_target_by_month, dtype=np.int64)
    if int(rows_per_month.sum()) <= 0:
        return _empty_table(schema)

    # Closed-form discovery schedule: pool-aligned month each customer first
    # enters sales, static and broadcast read-only (Finding #5/#6).
    discovery_month = getattr(State, "customer_discovery_month", None)

    # ------------------------------------------------------------
    # Generate month-by-month
    # ------------------------------------------------------------
    # Accumulate raw numpy buffers per column; build ONE Arrow table at the end.
    # This eliminates T × C Arrow array constructions + pa.concat_tables overhead.
    col_buffers: dict[str, list] = {f.name: [] for f in schema}
    # Rows produced per appended month, aligned 1:1 with each col_buffers list, so
    # the final assembly can pad null months with typed nulls (CHUNK-3).
    month_row_counts: list[int] = []
    total_rows = 0

    # Salesperson effective-date map (day-accurate bridge, constant across months)
    eff = getattr(State, "salesperson_effective_by_store", None)

    if _CACHES.products is None:
        _CACHES.products = ProductTables(State)

    # Per-month eligible row indices, computed once per worker (chunk-invariant).
    eligible_idx_all = _eligible_idx_by_month(
        T, is_active_in_sales, start_month, end_month_norm)

    for m_offset in range(T):
        R_m = int(rows_per_month[m_offset])
        if R_m <= 0:
            continue
        O_m = int(orders_per_month[m_offset])
        if O_m <= 0:
            continue

        # --------------------------------------------------------
        # INDEX-SPACE SHARDING: this chunk's contiguous band of month m's global
        # order/line space. order_start/n_orders_band tile [0, O_m) across chunks
        # with no gaps (so the distinct pool is always fully covered); m_lines is
        # the exact line target (sum over chunks == R_m).
        # --------------------------------------------------------
        order_start, n_orders_band, m_lines = chunk_month_band(
            R_m, O_m, chunk_idx, total_chunks)
        if n_orders_band <= 0 or m_lines <= 0:
            continue

        date_idx = month_slices[m_offset]
        month_date_pool = date_pool[date_idx]
        if month_date_pool.size == 0:
            continue

        if date_prob is not None:
            # dtype conversion creates a new array (no explicit .copy() needed)
            month_date_prob = np.asarray(date_prob[date_idx], dtype="float64")
            s = float(month_date_prob.sum())
            if s > 1e-12:
                month_date_prob = month_date_prob / s  # new array, avoids mutating shared view
            else:
                month_date_prob = None
        else:
            month_date_prob = None

        # --------------------------------------------------------
        # Eligibility (precomputed per-month indices, chunk-invariant)
        # --------------------------------------------------------
        eligible_idx = eligible_idx_all[m_offset]
        if eligible_idx.size == 0:
            continue

        # --------------------------------------------------------
        # CUSTOMER ASSIGNMENT (global plan; chunk-invariant by construction)
        # --------------------------------------------------------
        # Build (once per worker) the month's distinct-customer pool, then map this
        # chunk's contiguous order band to customers. A given global order index
        # always maps to the same customer, so the union of distinct customers per
        # month is exactly the pool regardless of how orders are split into chunks.
        D_m = int(distinct_target_by_month[m_offset]) if distinct_target_by_month is not None else 0
        pool, pool_cdf = _get_month_pool(
            m_offset, D_m, eligible_idx, customer_keys,
            discovery_month, base_weight, end_month_norm, plan_seed,
            np.asarray(month_date_pool)
            .astype("datetime64[M]")
            .astype("datetime64[D]")
            .astype(np.int64)
            .min())
        if pool.size == 0:
            continue

        customer_keys_for_orders = assign_orders_to_customers(
            m_offset=int(m_offset),
            order_start=int(order_start),
            n_orders=int(n_orders_band),
            pool=pool,
            cdf=pool_cdf,
            seed=plan_seed,
        )
        if customer_keys_for_orders.size == 0:
            continue

        n_orders = int(customer_keys_for_orders.size)

        # --------------------------------------------------------
        # ORDERS (use month-specific date pool so month loop is real)
        # --------------------------------------------------------
        orders = build_orders(
            rng=rng,
            n=m_lines,
            date_pool=month_date_pool,
            date_prob=month_date_prob,
            customers=customer_keys_for_orders,
            _len_date_pool=len(month_date_pool),
            _len_customers=n_orders,
            order_id_start=0,
        )

        customer_keys_out = orders["customer_keys"]
        order_dates = orders["order_dates"]
        line_num = orders["line_num"]

        order_dates = _clamp_order_dates_to_customer_lifecycle(
            order_dates, customer_keys_out)

        if _use_day_ids:
            order_ids_int = _compute_day_based_order_ids(
                order_dates, line_num, orders["_repeats"],
                _date_pool_min_day, _day_stride, _per_chunk_alloc,
                chunk_idx, _order_id_int64, INT32_MAX,
            )
        else:
            order_ids_int = orders["order_ids_int"]

        n_lines = int(np.asarray(customer_keys_out).shape[0])

        # --------------------------------------------------------
        # STORE: one per order, near where the customer lives on that day
        # --------------------------------------------------------
        order_starts, order_idx, n_unique_orders = _compute_order_grouping(line_num)

        # Use per-month eligible stores if available, else fall back to all stores
        _month_stores = store_keys
        if store_eligible_by_month is not None and m_offset < len(store_eligible_by_month):
            _eligible = store_eligible_by_month[m_offset]
            if _eligible is not None and len(_eligible) > 0:
                _month_stores = _eligible

        # build_orders sorts by date, so take the customer per order from the
        # lines instead of from customer_keys_for_orders.
        _order_cust = np.asarray(customer_keys_out, dtype=np.int32)[order_starts]
        _order_days = np.asarray(order_dates, dtype="datetime64[D]")[order_starts].astype(np.int64)
        _order_geo = geography_on_date(_order_cust, _order_days, State)

        # Who orders, and whether the order is about replacing something large.
        # Each customer of the month has one order at the front of the month's
        # order space; only that one can hold such a purchase.
        _month_abs = int(np.asarray(month_date_pool[0]).astype("datetime64[M]").astype(np.int64))
        _CACHES.products.for_month(int(m_offset), partial(
            _build_product_weight_for_month, int(m_offset), _month_abs % 12 + 1,
        ))
        buyers = Buyers(
            customer=_order_cust.astype(np.int64),
            store=np.zeros(n_unique_orders, dtype=np.int64),
            channel_group=np.zeros(n_unique_orders, dtype=np.int64),
            south=np.asarray(State.geo_is_south)[_order_geo].astype(np.int64),
            gender=_dense_lookup(
                State.customer_gender_code_by_key, _order_cust, 0).astype(np.int64),
            is_org=_dense_lookup(
                State.customer_is_organization_by_key, _order_cust, 0).astype(bool),
            income=_dense_lookup(
                State.customer_income_score_by_key, _order_cust, 0.0).astype(np.float64),
            org_categories=_dense_lookup(
                State.customer_org_preferred_category_mask_by_key, _order_cust, 0),
            lines=np.bincount(order_idx, minlength=n_unique_orders),
            main=int(order_start) + orders["_source"] < pool.size,
            need=np.full(n_unique_orders, -1, dtype=np.int64),
        )
        buyers = replace(buyers, need=choose_needs(
            _CACHES.products, buyers, order_ids_int[order_starts], _month_abs,
            orders_per_customer=O_m / pool.size, income_strength=_income_strength,
        ))

        _order_store, _order_abroad = choose_stores(
            State, _order_cust, _order_days, _order_geo, _month_stores, buyers.need)
        # Nobody brings a television home from a trip.
        buyers = replace(buyers, need=np.where(_order_abroad, -1, buyers.need))
        store_key_arr = _order_store[order_idx]

        # CHANNEL: what the store offers and the customer can use
        sales_channel_key_arr = choose_channels(
            State, _order_store, _order_cust, _order_abroad,
            hash_u01(_CHANNEL_SALT, order_ids_int[order_starts]),
        )[order_idx]
        if _organization_on:
            sales_channel_key_arr = _apply_organization_channel_routing(
                rng,
                sales_channel_key_arr,
                customer_keys_out,
                order_numbers=order_ids_int,
                order_starts=order_starts,
                order_idx=order_idx,
                business_channel_share=float(
                    _organization_cfg.get("business_channel_share", 0.0)
                ),
                b2b_channel_share=float(
                    _organization_cfg.get("b2b_channel_share", 0.70)
                ),
            )

        # --------------------------------------------------------
        # PRODUCTS: chosen per order, within the store's range and the channel
        # --------------------------------------------------------
        _order_channel = np.asarray(sales_channel_key_arr)[order_starts].astype(np.int64)
        prod_idx = choose_products(
            _CACHES.products,
            replace(
                buyers,
                store=_order_store.astype(np.int64),
                channel_group=np.asarray(State._channel_to_elig_group)[_order_channel].astype(np.int64),
                # On a trip, what people buy follows the season there.
                south=np.where(
                    _order_abroad, np.asarray(State.store_is_south)[_order_store], buyers.south,
                ).astype(np.int64),
            ),
            order_ids_int[order_starts],
            _month_abs,
            basket=_basket_strength,
            income_strength=_income_strength,
            org_strength=(
                float(_organization_cfg.get("category_strength", 0.0))
                if _organization_on else 0.0
            ),
        )

        customer_keys_out = np.asarray(customer_keys_out, dtype=np.int32)
        order_dates = np.asarray(order_dates, dtype="datetime64[D]")

        # Convert order dates to epoch days for SCD2 per-row version lookups
        _order_epoch_days = order_dates.astype(np.int64)  # datetime64[D] → epoch days

        # SCD2: resolve per-row product version + price using actual OrderDate
        product_keys, unit_price, unit_cost = _resolve_row_prices(
            prod_idx, _order_epoch_days, product_np)

        geo_arr = st2g_arr[store_key_arr]
        if np.any(geo_arr < 0):
            raise SalesError("store_to_geo_arr missing mapping for sampled StoreKey(s)")
        currency_arr = g2c_arr[geo_arr]
        if np.any(currency_arr < 0):
            raise SalesError("geo_to_currency_arr missing mapping for sampled GeographyKey(s)")

        # --------------------------------------------------------
        # DATE LOGIC (CORRELATION #3: channel-aware delivery)
        # --------------------------------------------------------
        _ch_fulfill = getattr(State, "channel_fulfillment_days", None)
        # Pass the precomputed order grouping (order_starts/order_idx) so
        # compute_dates skips a redundant np.unique sort.  Safe regardless of
        # whether order_ids_int is ascending: the due-date hash is a pure
        # function of the id value re-indexed by inv_idx, so ordering is
        # irrelevant to the result.
        _uniq_for_dates = order_ids_int[order_starts] if (
            order_ids_int is not None and order_starts is not None) else None
        _inv_for_dates = order_idx if (
            order_ids_int is not None and order_idx is not None) else None
        dates = compute_dates(
            n=n_lines,
            product_keys=product_keys,
            order_ids_int=order_ids_int,
            order_dates=order_dates,
            channel_keys=sales_channel_key_arr,
            channel_fulfillment_days=_ch_fulfill,
            unique_orders=_uniq_for_dates,
            inv_idx=_inv_for_dates,
            line_numbers=line_num,
            fulfillment_cfg=fulfillment_cfg,
            handed_over=handed_over_at_once(
                sales_channel_key_arr,
                None if State.product_delivery_kind is None
                else np.asarray(State.product_delivery_kind)[prod_idx],
            ),
            # Status as on the last day of the data.
            data_end=(
                None if State.date_pool is None
                else np.asarray(State.date_pool).astype("datetime64[D]").max()
            ),
        )
        
        # --------------------------------------------------------
        # PROMOTIONS (CORRELATION #5: channel-filtered)
        # --------------------------------------------------------
        # Promotions are assigned per order after quantities (redemption rules
        # need order units) with counter-based draws only.
        _pcg = getattr(State, "promo_channel_group", None)

        # --------------------------------------------------------
        # EMPLOYEE (EmployeeKey)
        #   Agreement: 1 salesperson per order (broadcast to all lines),
        #   respecting effective-dated store assignments by (StoreKey, OrderDate).
        # - DAY-accurate effective-dated bridge:
        #     State.salesperson_effective_by_store[store] = (emp_keys[int32], start_dates[D], end_dates[D], weights[f64])
        # - No eligible salesperson for a (store, date) => -1 (dropped downstream by the
        #   HARD GUARANTEE; coverage pre-flight reports/aborts/repairs this upstream).
        # IMPORTANT: Never emit Store Manager keys (30_000_000 + StoreKey).
        # --------------------------------------------------------

        # STRICT: no cross-store salesperson fallback. If no eligible salesperson exists, we emit -1.
        salesperson_key_arr = _assign_salespersons(
            order_ids_int, order_starts, order_idx,
            store_key_arr, order_dates, eff, rng,
        )

        # Discovery is a static closed-form schedule (State.customer_discovery_month),
        # so there is no per-chunk "seen" state to persist here anymore.

        # --------------------------------------------------------
        # QUANTITY + PRICING
        # --------------------------------------------------------
        qty = build_quantity(
            rng, order_dates,
            product_row_idx=prod_idx,
            unit_price=unit_price,
            order_numbers=order_ids_int,
            line_numbers=line_num,
            segment_multiplier=_organization_quantity_multiplier(
                customer_keys_out, _organization_cfg,
            ) if _organization_on else None,
        )

        # SCD2: version-specific CustomerKey effective on each line's OrderDate.
        customer_version_keys = _remap_customer_scd2(customer_keys_out, _order_epoch_days)

        _pcat = getattr(State, "product_category_key", None)
        promo_keys, promo_in_scope = assign_planned_promotions(
            order_starts=order_starts,
            order_numbers=order_ids_int,
            order_dates=order_dates,
            channel_keys=sales_channel_key_arr,
            customer_keys=customer_keys_out,
            customer_version_keys=customer_version_keys,
            line_category=(_pcat[prod_idx] if _pcat is not None else None),
            qty=qty,
            promo_keys_all=promo_keys_all,
            promo_start_all=promo_start_all,
            promo_end_all=promo_end_all,
            promo_discount_pct_all=State.promo_discount_pct_all,
            promo_tier=State.promo_tier,
            promo_redeem_prob=State.promo_redeem_prob,
            promo_min_units=State.promo_min_units,
            promo_min_lines=State.promo_min_lines,
            promo_scope_ok=State.promo_scope_ok,
            promo_channel_group=_pcg,
            promo_country_id=State.promo_country_id,
            store_country=(
                State.store_to_country_id[store_key_arr]
                if State.store_to_country_id is not None else None
            ),
            promo_audience_group=promo_audience_group,
            promo_salience_all=promo_salience_all,
            precedence=State.promo_precedence or "tiers",
            customer_loyalty_tier_by_key=getattr(
                State, "customer_loyalty_tier_by_key", None),
            customer_start_day_by_key=getattr(
                State, "customer_first_eff_start_by_key", None),
            customer_new_promo_end_by_key=getattr(
                State, "customer_new_promo_end_by_key", None),
            no_discount_key=no_discount_key,
        )

        price = compute_prices(
            n=len(customer_keys_out),
            unit_price=unit_price,
            unit_cost=unit_cost,
        )

        price = build_prices(
            order_dates=order_dates,
            qty=qty,
            price=price,
            promo_keys=promo_keys,
            promo_discount_pct=(
                (
                    promo_discount_pct_by_key[promo_keys]
                    if promo_in_scope is None
                    # Lines outside the promotion's category scope: no discount.
                    else np.where(promo_in_scope, promo_discount_pct_by_key[promo_keys], 0.0)
                )
                if promo_discount_pct_by_key is not None else None
            ),
            no_discount_key=no_discount_key,
            product_ids=product_keys,
            order_numbers=order_ids_int,
            line_numbers=line_num,
        )

        # --------------------------------------------------------
        # BUILD ARROW TABLE (schema-driven)
        #
        # Base columns are produced here.
        # Extra columns are produced ONLY via sales_logic/columns.py (single extension point).
        #
        # Behavior:
        # - If a schema field isn't produced, it is filled with typed nulls.
        # - If columns.py returns a column not present in the schema, we raise (forces schema update).
        # --------------------------------------------------------
        n_rows = int(customer_keys_out.shape[0])

        # Base columns
        cols: dict[str, object] = {}

        cols["OrderNumber"] = order_ids_int
        cols["OrderLineNumber"] = line_num

        customer_keys_out = customer_version_keys

        cols["CustomerKey"] = customer_keys_out
        cols["ProductKey"] = product_keys
        cols["StoreKey"] = store_key_arr
        cols["EmployeeKey"] = salesperson_key_arr
        cols["PromotionKey"] = promo_keys
        cols["CurrencyKey"] = currency_arr

        # ChannelKey produced by store-channel correlation (above)
        if sales_channel_key_arr is not None:
            cols["ChannelKey"] = sales_channel_key_arr

        cols["OrderDate"] = _as_datetime64_D(order_dates)
        cols["DueDate"] = _as_datetime64_D(dates["due_date"])
        cols["DeliveryDate"] = _as_datetime64_D(dates["delivery_date"])

        cols["Quantity"] = qty
        cols["NetPrice"] = price["final_net_price"]
        cols["UnitCost"] = price["final_unit_cost"]
        cols["UnitPrice"] = price["final_unit_price"]
        cols["DiscountAmount"] = price["discount_amt"]

        cols["DeliveryStatus"] = dates["delivery_status"]
        cols["IsOrderDelayed"] = dates["is_order_delayed"]

        if file_format == "deltaparquet":
            _pcols = _delta_partition_cols()
            if _pcols & {"Year", "Month"}:
                m_int = order_dates.astype("datetime64[M]").astype("int64")
                if "Year" in _pcols:
                    cols["Year"] = (m_int // 12 + 1970).astype("int16")
                if "Month" in _pcols:
                    cols["Month"] = (m_int % 12 + 1).astype("int16")

        # Extra columns (single extension point)
        extra = build_extra_columns(
            {
                "State": State,
                "rng": rng,
                "n": n_rows,
                "chunk_idx": chunk_idx,
                "seed": seed,
                "schema_types": schema_types,

                # primary arrays
                "customer_keys": customer_keys_out,
                "product_keys": product_keys,
                "store_keys": store_key_arr,
                "salesperson_keys": salesperson_key_arr,
                "promo_keys": promo_keys,
                "currency_keys": currency_arr,
                "order_dates": order_dates,

                # order cols
                "order_ids_int": order_ids_int,
                "line_num": line_num,

                # derived / measures
                "qty": qty,
                "price": price,
                "due_date": dates["due_date"],
                "delivery_date": dates["delivery_date"],
                "delivery_status": dates["delivery_status"],
                "is_order_delayed": dates["is_order_delayed"],

                # current base columns (so extras can reference already-built cols)
                "cols": cols,
            }
        )

        if extra:
            unknown = [k for k in extra.keys() if k not in schema_types]
            if unknown:
                raise SalesError(
                    f"Extra columns not in Sales schema: {unknown}. "
                    "Add them to src/utils/static_schemas.get_sales_schema(...) first."
                )
            cols.update(extra)

        # HARD GUARANTEE: never emit EmployeeKey=-1 (orphan FK). Drop such whole
        # orders, but loudly — a drop means a coverage gap slipped past the
        # preflight and shortened this month below its plan target.
        n_rows = _drop_orphan_employee_key_rows(cols, n_rows, m_offset)

        # Accumulate per-column numpy buffers (defer Arrow conversion to end)
        for f in schema:
            data = cols.get(f.name)
            if data is None:
                # Typed null placeholder — will be converted at final table build
                col_buffers[f.name].append(None)
            else:
                # Ensure numpy array
                if np.isscalar(data):
                    data = np.full(n_rows, data)
                elif not isinstance(data, np.ndarray):
                    data = np.asarray(data)
                col_buffers[f.name].append(data)
        month_row_counts.append(n_rows)
        total_rows += n_rows

    # ------------------------------------------------------------------
    # FINAL: Build ONE Arrow table from all accumulated month buffers
    # ------------------------------------------------------------------
    if total_rows == 0:
        return _empty_table(schema)

    arrays = [
        _assemble_column(f.name, col_buffers[f.name], month_row_counts, total_rows, schema_types)
        for f in schema
    ]
    return pa.Table.from_arrays(arrays, schema=schema)
