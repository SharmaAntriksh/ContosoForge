"""Wishlist pipeline runner — generates customer_wishlists.parquet using
accumulated (CustomerKey, ProductKey) purchase pairs from the sales pipeline.

Runs AFTER sales generation, using the WishlistAccumulator to create realistic
wishlist-to-purchase conversion rates.  A configurable fraction of each
customer's wishlist items are drawn from products they actually bought;
the remainder are selected via popularity-weighted subcategory affinity.

For large datasets (total_rows >= WISHLIST_PARALLEL_THRESHOLD), the per-customer
loop is distributed across multiple worker processes.  Each worker receives a
slice of participants plus shared read-only product data, writes a chunk parquet,
and the main process merges them.  Small datasets use the serial path unchanged.
"""
from __future__ import annotations

from math import comb
from multiprocessing import cpu_count
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pq

from src.exceptions import ValidationError
from src.facts.wishlists.accumulator import WishlistAccumulator
from src.facts.wishlists.constants import (
    NS_PER_DAY,
    WishlistsCfg,
    bridge_schema,
    parse_global_dates,
    read_cfg,
)
from src.facts.wishlists.scd2 import (
    build_scd2_price_lookup,
    resolve_scd2_prices,
    resolve_scd2_product_keys,
)
from src.facts.wishlists.selection import (
    build_subcategory_pool,
    generate_wishlist_items,
    pool_to_dict,
    purchase_anchors,
)
from src.facts.shared.customer_versions import CustomerVersions, build_customer_versions
from src.utils.logging_utils import info, skip
from src.defaults import WISHLIST_PARALLEL_THRESHOLD, FACT_MAX_PARALLEL_CHUNKS


# ---------------------------------------------------------------------------
# Customer windows
# ---------------------------------------------------------------------------

def _compute_customer_windows(
    customers: pd.DataFrame,
    g_start: pd.Timestamp,
    g_end: pd.Timestamp,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return keys, first and last wishlist time, and share of items in the data.

    A wishlist belongs to an account, so it opens on the customer's start date.
    Customers from before the data added part of their items before it. Only the
    share of their time that lies within the data counts.
    """
    cust_keys = customers["CustomerKey"].astype(np.int64).to_numpy()
    order = np.argsort(cust_keys)
    cust_keys = cust_keys[order]

    g_start_ns = np.int64(g_start.value)
    g_end_ns = np.int64(g_end.value)

    if "CustomerStartDate" in customers.columns:
        start_vals = customers["CustomerStartDate"].to_numpy().astype("datetime64[ns]")
        start_ns = start_vals.view(np.int64).copy()
        start_ns[np.isnat(start_vals)] = g_start_ns
    else:
        start_ns = np.full(len(cust_keys), g_start_ns, dtype=np.int64)

    if "CustomerEndDate" in customers.columns:
        end_vals = customers["CustomerEndDate"].to_numpy().astype("datetime64[ns]")
        end_ns = end_vals.view(np.int64).copy()
        end_ns[np.isnat(end_vals)] = g_end_ns
    else:
        end_ns = np.full(len(cust_keys), g_end_ns, dtype=np.int64)

    start_ns = start_ns[order]
    end_ns = end_ns[order]

    # Products are on sale from the first day of the data. A window that opened
    # earlier would move all its earlier dates to that day.
    opened_ns = start_ns
    earliest_ns = np.maximum(opened_ns, g_start_ns)
    latest_ns = np.clip(end_ns, g_start_ns, g_end_ns)
    latest_ns = np.maximum(latest_ns, earliest_ns + NS_PER_DAY)

    item_share = (latest_ns - earliest_ns) / (latest_ns - np.minimum(opened_ns, earliest_ns))
    return cust_keys, earliest_ns, latest_ns, item_share


# ---------------------------------------------------------------------------
# Product popularity weights
# ---------------------------------------------------------------------------

def _build_product_weights(
    products: pd.DataFrame,
    parquet_dims: Path,
) -> np.ndarray:
    n = len(products)
    prod_keys = products["ProductKey"].to_numpy().astype(np.int64)

    brand_weight_per_product = np.ones(n, dtype=np.float64)
    if "Brand" in products.columns:
        brands = products["Brand"].fillna("Unknown").astype(str).to_numpy()
        unique_brands, brand_codes = np.unique(brands, return_inverse=True)
        brand_counts = np.bincount(brand_codes).astype(np.float64)
        brand_base = np.sqrt(np.maximum(brand_counts, 1.0))
        brand_base /= brand_base.sum()
        brand_weight_per_product = brand_base[brand_codes]

    pop_scores = np.full(n, 50.0, dtype=np.float64)
    for name in ("product_profile.parquet", "ProductProfile.parquet"):
        profile_path = parquet_dims / name
        if profile_path.exists():
            try:
                pp_df = pd.read_parquet(profile_path, columns=["ProductKey", "PopularityScore"])
                pp_df = pp_df.drop_duplicates("ProductKey", keep="first")
                pop_map = pd.Series(
                    pp_df["PopularityScore"].to_numpy(dtype=np.float64),
                    index=pp_df["ProductKey"].to_numpy(dtype=np.int64),
                )
                pop_scores = pop_map.reindex(prod_keys).fillna(50.0).to_numpy(dtype=np.float64)
            except (KeyError, OSError):
                pass
            break

    weights = brand_weight_per_product * pop_scores
    total = weights.sum()
    if total > 0:
        weights /= total
    else:
        weights = np.ones(n, dtype=np.float64) / n
    return weights


# ---------------------------------------------------------------------------
# Purchased-pairs helpers
# ---------------------------------------------------------------------------

def _build_purchased_map(
    purchased_pairs: pd.DataFrame,
    prod_key_to_idx: pd.Series,
    customers: Optional[np.ndarray] = None,
) -> Dict[int, np.ndarray]:
    """Build stable product-index/first-purchase anchors by customer.

    Each value is an ``(n, 2)`` int64 array of (product index, first purchase
    time in ns), ordered by product index then time. Arrays keep large datasets
    small: one tuple of Python ints per pair costs about ten times as much.
    *customers*, when given, limits the map to those customers.
    """
    cust_purchased: Dict[int, np.ndarray] = {}
    if len(purchased_pairs) == 0:
        return cust_purchased

    if customers is not None:
        purchased_pairs = purchased_pairs[
            purchased_pairs["CustomerKey"].isin(np.asarray(customers, dtype=np.int64))
        ]
        if len(purchased_pairs) == 0:
            return cust_purchased

    _pp_ckeys = purchased_pairs["CustomerKey"].to_numpy().astype(np.int64)
    _pp_pkeys = purchased_pairs["ProductKey"].to_numpy().astype(np.int64)
    _pp_purchase_ns = pd.to_datetime(
        purchased_pairs["FirstPurchaseDate"], errors="coerce",
    ).to_numpy(dtype="datetime64[ns]").view(np.int64)
    _pp_idx_series = prod_key_to_idx.reindex(_pp_pkeys)
    _pp_valid = _pp_idx_series.notna()
    _pp_ckeys_valid = _pp_ckeys[_pp_valid.to_numpy()]
    _pp_idxs_valid = _pp_idx_series[_pp_valid].to_numpy(dtype=np.int64)
    _pp_dates_valid = _pp_purchase_ns[_pp_valid.to_numpy()]
    if len(_pp_ckeys_valid) > 0:
        _sort_order = np.lexsort((
            _pp_dates_valid,
            _pp_idxs_valid,
            _pp_ckeys_valid,
        ))
        _sorted_ckeys = _pp_ckeys_valid[_sort_order]
        _sorted_idxs = _pp_idxs_valid[_sort_order]
        _sorted_dates = _pp_dates_valid[_sort_order]
        _uniq_ckeys, _split_pos = np.unique(_sorted_ckeys, return_index=True)
        _anchors = np.column_stack((_sorted_idxs, _sorted_dates))
        for _ck, _group in zip(_uniq_ckeys, np.split(_anchors, _split_pos[1:])):
            cust_purchased[int(_ck)] = _group
    return cust_purchased


def _calibrate_conversion_probability(
    participant_keys: np.ndarray,
    items_per: np.ndarray,
    purchased_map: Dict[int, Any],
    target_rate: float,
) -> float:
    """Convert a global dated-conversion target to an eligible-row probability.

    Each participant has a finite number of distinct purchase anchors, so the
    realized conversions are a binomial draw capped at that capacity. Solve for
    the row-level probability whose expected capped total matches the configured
    whole-wishlist target.
    """
    total_rows = int(items_per.sum())
    if total_rows <= 0:
        return 0.0

    profiles: Dict[Tuple[int, int], int] = {}
    total_capacity = 0
    for key, count in zip(participant_keys, items_per):
        n_items = int(count)
        distinct_products = {
            product_idx
            for product_idx, _ in purchase_anchors(purchased_map.get(int(key)), 0)
        }
        capacity = min(n_items, len(distinct_products))
        if capacity <= 0:
            continue
        profile = (n_items, capacity)
        profiles[profile] = profiles.get(profile, 0) + 1
        total_capacity += capacity

    if total_capacity <= 0:
        return 0.0

    target_conversions = float(np.clip(
        float(target_rate) * total_rows,
        0.0,
        float(total_capacity),
    ))
    if target_conversions <= 0.0:
        return 0.0
    if target_conversions >= total_capacity:
        return 1.0

    def expected_total(probability: float) -> float:
        complement = 1.0 - probability
        expected = 0.0
        for (n_items, capacity), customer_count in profiles.items():
            capped_mean = sum(
                min(successes, capacity)
                * comb(n_items, successes)
                * probability ** successes
                * complement ** (n_items - successes)
                for successes in range(n_items + 1)
            )
            expected += customer_count * capped_mean
        return expected

    lower = 0.0
    upper = 1.0
    for _ in range(48):
        midpoint = (lower + upper) / 2.0
        if expected_total(midpoint) < target_conversions:
            lower = midpoint
        else:
            upper = midpoint
    return (lower + upper) / 2.0


def _select_participant_indices(
    rng: np.random.Generator,
    cust_keys: np.ndarray,
    n_participants: int,
) -> np.ndarray:
    """Select wishlist participants independently of future purchases.

    Purchase anchors may determine which selected wishlist rows later convert,
    but they must never determine who enters the wishlist cohort. Otherwise the
    fact leaks the downstream sales outcome into participation and turns
    wishlist membership into a proxy for heavy purchasing.
    """
    n_customers = len(cust_keys)
    if n_participants < 0 or n_participants > n_customers:
        raise ValidationError(
            f"n_participants must be between 0 and {n_customers}, "
            f"got {n_participants}"
        )
    selected = rng.choice(
        n_customers, size=n_participants, replace=False,
    ).astype(np.int64, copy=False)
    selected.sort()
    return selected


# ---------------------------------------------------------------------------
# Bridge writer (serial path)
# ---------------------------------------------------------------------------

def _write_bridge(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    product_weights: np.ndarray,
    purchased_pairs: pd.DataFrame,
    c: WishlistsCfg,
    g_start: pd.Timestamp,
    g_end: pd.Timestamp,
    out_path: Path,
    file_format: str = "parquet",
    scd2_lookup: Optional[Tuple[np.ndarray, ...]] = None,
    product_key_to_idx: Optional[pd.Series] = None,
    product_start_ns: Optional[np.ndarray] = None,
    customer_versions: Optional[CustomerVersions] = None,
) -> int:
    rng = np.random.default_rng(c.seed)
    schema = bridge_schema()

    cust_keys, earliest_ns, latest_ns, item_share = _compute_customer_windows(
        customers, g_start, g_end,
    )

    n_customers = len(cust_keys)
    n_participants = max(1, int(round(n_customers * c.participation_rate)))

    prod_keys = products["ProductKey"].to_numpy().astype(np.int64)
    prod_prices = products["ListPrice"].to_numpy().astype(np.float64)
    prod_subcat = products["SubcategoryKey"].to_numpy().astype(np.int64)
    n_products = len(prod_keys)

    if product_key_to_idx is None:
        product_key_to_idx = pd.Series(np.arange(n_products), index=prod_keys)
    participant_idx = _select_participant_indices(
        rng, cust_keys, n_participants,
    )
    cust_purchased = _build_purchased_map(
        purchased_pairs, product_key_to_idx, customers=cust_keys[participant_idx],
    )

    pool, global_cdf = build_subcategory_pool(prod_subcat, product_weights)

    items_per = rng.poisson(lam=c.avg_items * item_share[participant_idx])
    items_per = np.clip(items_per, 1, min(c.max_items, n_products))
    total_rows = int(items_per.sum())
    effective_conversion_rate = _calibrate_conversion_probability(
        cust_keys[participant_idx], items_per, cust_purchased, c.conversion_rate,
    )

    # Run unified selection loop
    out_prod_idx, out_ckey, out_date_ns, out_priority, out_quantity = (
        generate_wishlist_items(
            rng,
            cust_keys=cust_keys[participant_idx],
            earliest_ns=earliest_ns[participant_idx],
            latest_ns=latest_ns[participant_idx],
            items_per=items_per,
            purchased_map=cust_purchased,
            prod_subcat=prod_subcat,
            n_products=n_products,
            global_cdf=global_cdf,
            pool=pool,
            conversion_rate=effective_conversion_rate,
            affinity_strength=c.affinity_strength,
            pre_browse_days=c.pre_browse_days,
        )
    )

    # Build final output
    out_wkey = np.arange(1, total_rows + 1, dtype=np.int64)
    if product_start_ns is not None:
        out_date_ns = np.maximum(out_date_ns, product_start_ns[out_prod_idx])
    out_pkey = prod_keys[out_prod_idx]
    if scd2_lookup is not None:
        out_price = resolve_scd2_prices(
            out_prod_idx, out_date_ns, scd2_lookup[0], scd2_lookup[1],
        )
        if len(scd2_lookup) >= 3:
            out_pkey = resolve_scd2_product_keys(
                out_prod_idx, out_date_ns, scd2_lookup[0], scd2_lookup[2],
            )
    else:
        out_price = prod_prices[out_prod_idx]
    if customer_versions is not None:
        out_ckey = customer_versions.version_on(out_ckey, out_date_ns)
    out_dates_dt = out_date_ns.view("datetime64[ns]").astype("datetime64[ms]")

    def _batches():
        chunk = c.write_chunk_rows
        for start in range(0, total_rows, chunk):
            end = min(start + chunk, total_rows)
            yield pa.record_batch(
                [
                    pa.array(out_wkey[start:end], type=pa.int64()),
                    pa.array(out_ckey[start:end], type=pa.int64()),
                    pa.array(out_pkey[start:end], type=pa.int64()),
                    pa.array(out_dates_dt[start:end], type=pa.date32()),
                    pa.array(out_priority[start:end], type=pa.string()),
                    pa.array(out_quantity[start:end], type=pa.int32()),
                    pa.array(out_price[start:end], type=pa.float64()),
                ],
                schema=schema,
            )

    if file_format == "csv":
        with pa_csv.CSVWriter(
            str(out_path),
            schema,
            write_options=pa_csv.WriteOptions(
                include_header=True, quoting_style="needed"
            ),
        ) as writer:
            for batch in _batches():
                writer.write_batch(batch)
    elif file_format == "deltaparquet":
        try:
            from deltalake import write_deltalake
        except ImportError:
            from deltalake.writer import write_deltalake
        reader = pa.RecordBatchReader.from_batches(schema, _batches())
        write_deltalake(str(out_path), reader, mode="overwrite")
    else:
        with pq.ParquetWriter(str(out_path), schema) as writer:
            for batch in _batches():
                writer.write_batch(batch)

    return total_rows


# ---------------------------------------------------------------------------
# Parallel path helpers
# ---------------------------------------------------------------------------

def _build_product_data_dict(
    prod_keys: np.ndarray,
    prod_prices: np.ndarray,
    prod_subcat: np.ndarray,
    product_weights: np.ndarray,
    scd2_lookup: Optional[Tuple[np.ndarray, ...]] = None,
    product_start_ns: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Serialize product arrays + CDFs into a picklable dict for workers."""
    pool, global_cdf = build_subcategory_pool(prod_subcat, product_weights)
    pool_dict = pool_to_dict(pool)

    return {
        "prod_keys": prod_keys.tolist(),
        "prod_prices": prod_prices.tolist(),
        "prod_subcat": prod_subcat.tolist(),
        "global_cdf": global_cdf.tolist(),
        **pool_dict,
        "scd2_starts": scd2_lookup[0].tolist() if scd2_lookup is not None else None,
        "scd2_prices": scd2_lookup[1].tolist() if scd2_lookup is not None else None,
        "scd2_keys": (
            scd2_lookup[2].tolist()
            if scd2_lookup is not None and len(scd2_lookup) >= 3 else None
        ),
        "product_start_ns": (
            product_start_ns.tolist() if product_start_ns is not None else None
        ),
        "customer_versions": None,
    }


def _partition_participants(
    participant_cust_keys: np.ndarray,
    participant_earliest_ns: np.ndarray,
    participant_latest_ns: np.ndarray,
    items_per: np.ndarray,
    n_chunks: int,
) -> List[Dict[str, Any]]:
    """Split participants evenly across n_chunks; each chunk gets its slice."""
    n = len(participant_cust_keys)
    cumulative_offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(items_per, out=cumulative_offsets[1:])

    chunks = []
    splits = np.array_split(np.arange(n), n_chunks)
    for indices in splits:
        if len(indices) == 0:
            continue
        global_offset_start = int(cumulative_offsets[indices[0]])
        chunk_items = items_per[indices]
        chunks.append({
            "cust_keys": participant_cust_keys[indices].tolist(),
            "earliest_ns": participant_earliest_ns[indices].tolist(),
            "latest_ns": participant_latest_ns[indices].tolist(),
            "items_per": chunk_items.tolist(),
            "offsets": [global_offset_start],
        })
    return chunks


def _partition_purchased_pairs(
    full_map: Dict[int, np.ndarray],
    participant_chunks: List[Dict[str, Any]],
) -> List[Dict[int, np.ndarray]]:
    """Split the purchased map by participant chunk, sharing its arrays."""
    chunk_maps: List[Dict[int, np.ndarray]] = []
    for chunk in participant_chunks:
        ck_set = set(chunk["cust_keys"])
        chunk_maps.append({ck: v for ck, v in full_map.items() if ck in ck_set})
    return chunk_maps


def _merge_chunk_parquets(
    chunk_paths: List[Path],
    out_path: Path,
    schema: pa.Schema,
    delete_chunks: bool = True,
) -> None:
    """Stream chunk parquets in order into a single output parquet."""
    with pq.ParquetWriter(str(out_path), schema) as writer:
        for cp in sorted(chunk_paths):
            source = pq.ParquetFile(str(cp))
            for batch in source.iter_batches(batch_size=250_000):
                writer.write_batch(batch)
    if delete_chunks:
        for cp in chunk_paths:
            try:
                cp.unlink()
            except OSError:
                pass


def _write_chunk_parquets_to_delta(
    chunk_paths: List[Path],
    out_path: Path,
    schema: pa.Schema,
    delete_chunks: bool = True,
) -> None:
    """Stream wishlist Parquet parts into one Delta overwrite transaction."""
    try:
        from deltalake import write_deltalake
    except ImportError:
        from deltalake.writer import write_deltalake

    def _batches():
        for chunk_path in sorted(chunk_paths):
            source = pq.ParquetFile(str(chunk_path))
            yield from source.iter_batches(batch_size=250_000)

    reader = pa.RecordBatchReader.from_batches(schema, _batches())
    write_deltalake(str(out_path), reader, mode="overwrite")
    if delete_chunks:
        for chunk_path in chunk_paths:
            try:
                chunk_path.unlink()
            except OSError:
                pass
        if chunk_paths:
            try:
                chunk_paths[0].parent.rmdir()
            except OSError:
                pass
        if chunk_paths:
            try:
                chunk_paths[0].parent.rmdir()
            except OSError:
                pass


def _run_parallel(
    customers: pd.DataFrame,
    products: pd.DataFrame,
    product_weights: np.ndarray,
    purchased_pairs: pd.DataFrame,
    c: WishlistsCfg,
    g_start: pd.Timestamp,
    g_end: pd.Timestamp,
    out_path: Path,
    file_format: str = "parquet",
    workers: Optional[int] = None,
    scd2_lookup: Optional[Tuple[np.ndarray, ...]] = None,
    product_key_to_idx: Optional[pd.Series] = None,
    product_start_ns: Optional[np.ndarray] = None,
    customer_versions: Optional[CustomerVersions] = None,
) -> int:
    """Parallel wishlist generation: distribute customers across worker pool."""
    from src.utils.pool import PoolRunSpec, iter_imap_unordered
    from src.facts.wishlists.worker import _wishlist_worker_task

    n_cpus = max(1, cpu_count() - 1)
    if workers is not None and workers >= 1:
        n_cpus = min(n_cpus, workers)

    rng = np.random.default_rng(c.seed)

    cust_keys, earliest_ns, latest_ns, item_share = _compute_customer_windows(
        customers, g_start, g_end,
    )
    n_customers = len(cust_keys)
    n_participants = max(1, int(round(n_customers * c.participation_rate)))

    prod_keys = products["ProductKey"].to_numpy().astype(np.int64)
    prod_prices = products["ListPrice"].to_numpy().astype(np.float64)
    prod_subcat = products["SubcategoryKey"].to_numpy().astype(np.int64)
    n_products = len(prod_keys)

    product_data = _build_product_data_dict(
        prod_keys,
        prod_prices,
        prod_subcat,
        product_weights,
        scd2_lookup,
        product_start_ns,
    )

    if product_key_to_idx is None:
        product_key_to_idx = pd.Series(np.arange(n_products), index=prod_keys)
    participant_idx = _select_participant_indices(
        rng, cust_keys, n_participants,
    )
    participant_cust_keys = cust_keys[participant_idx]
    full_purchased_map = _build_purchased_map(
        purchased_pairs, product_key_to_idx, customers=participant_cust_keys,
    )
    participant_earliest_ns = earliest_ns[participant_idx]
    participant_latest_ns = latest_ns[participant_idx]

    items_per = rng.poisson(lam=c.avg_items * item_share[participant_idx])
    items_per = np.clip(items_per, 1, min(c.max_items, n_products))
    total_rows = int(items_per.sum())

    # Chunk COUNT depends only on the data (not the worker count) so per-chunk
    # SeedSequence streams and WishlistKey offsets are identical across machines.
    # The pool SIZE still adapts to the available workers.
    n_chunks = max(2, min(n_participants, FACT_MAX_PARALLEL_CHUNKS))
    n_workers = min(n_chunks, n_cpus)

    info(f"Wishlists parallel: {n_chunks} chunks across {n_workers} workers "
         f"({n_participants:,} participants, ~{total_rows:,} rows)")

    effective_conversion_rate = _calibrate_conversion_probability(
        participant_cust_keys,
        items_per,
        full_purchased_map,
        c.conversion_rate,
    )

    participant_chunks = _partition_participants(
        participant_cust_keys,
        participant_earliest_ns,
        participant_latest_ns,
        items_per,
        n_chunks,
    )
    n_chunks = len(participant_chunks)

    chunk_purchased_maps = _partition_purchased_pairs(
        full_purchased_map, participant_chunks,
    )

    config_scalars = {
        "conversion_rate": effective_conversion_rate,
        "affinity_strength": c.affinity_strength,
        "avg_items": c.avg_items,
        "max_items": c.max_items,
        "write_chunk_rows": c.write_chunk_rows,
        "pre_browse_days": c.pre_browse_days,
    }

    chunk_dir = out_path.parent / "_wishlist_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    tasks = []
    for idx, (pdata, pmap) in enumerate(zip(participant_chunks, chunk_purchased_maps)):
        if file_format == "csv":
            chunk_out = str(out_path / f"customer_wishlists_{idx:05d}.csv")
        else:
            chunk_out = str(chunk_dir / f"wishlist_chunk_{idx:05d}.parquet")
        # Each task gets the customer versions of its own participants only.
        task_product_data = product_data
        if customer_versions is not None:
            task_product_data = {
                **product_data,
                "customer_versions": customer_versions.for_persons(
                    np.asarray(pdata["cust_keys"], dtype=np.int64),
                ),
            }
        tasks.append((
            idx,
            c.seed,
            n_chunks,
            pdata,
            task_product_data,
            pmap,
            config_scalars,
            chunk_out,
            file_format,
        ))

    pool_spec = PoolRunSpec(
        processes=n_workers,
        label="wishlists",
    )

    total_written = 0
    completed = 0
    for result in iter_imap_unordered(tasks=tasks, task_fn=_wishlist_worker_task, spec=pool_spec):
        completed += 1
        total_written += result["rows"]

    info(f"Wishlists: {completed}/{n_chunks} chunks done ({total_written:,} rows)")

    chunk_files = sorted(chunk_dir.glob("wishlist_chunk_*.parquet"))
    if chunk_files and file_format == "parquet":
        _merge_chunk_parquets(chunk_files, out_path, bridge_schema(), delete_chunks=True)
    elif chunk_files and file_format == "deltaparquet":
        _write_chunk_parquets_to_delta(
            chunk_files, out_path, bridge_schema(), delete_chunks=True
        )
    elif file_format == "csv":
        try:
            chunk_dir.rmdir()
        except OSError:
            pass

    return total_written


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def run_wishlist_pipeline(
    *,
    accumulator: WishlistAccumulator,
    parquet_dims: Path,
    fact_out: Path,
    cfg: Any,
    file_format: str = "parquet",
) -> Optional[Dict[str, Any]]:
    """Generate customer_wishlists into the facts output folder."""
    c = read_cfg(cfg)
    if not c.enabled:
        return None

    if not accumulator.has_data:
        skip("Wishlists: no sales data accumulated; skipping.")
        return None

    g_start, g_end = parse_global_dates(cfg)

    # Load dimension tables
    products_fp = _find_parquet(parquet_dims, "products")
    _all_customers, customers, customer_versions = _load_customers(parquet_dims)
    _prod_cols = ["ProductKey", "ListPrice", "SubcategoryKey", "Brand"]
    _prod_schema_names = set(pq.read_schema(str(products_fp)).names) if hasattr(pq, "read_schema") else set()
    _has_scd2 = "EffectiveStartDate" in _prod_schema_names
    if _has_scd2:
        _prod_cols.append("EffectiveStartDate")
        # ProductID is the SCD2 version-family key (WISH-2); needed to resolve
        # historical wishlist prices since ProductKey is unique per version.
        if "ProductID" in _prod_schema_names:
            _prod_cols.append("ProductID")
    if "IsCurrent" in _prod_schema_names:
        _prod_cols.append("IsCurrent")
    all_products = pd.read_parquet(products_fp, columns=_prod_cols)
    if "IsCurrent" in all_products.columns:
        products = all_products[all_products["IsCurrent"] == 1].copy()
        products = products.drop(columns=["EffectiveStartDate", "IsCurrent"] if _has_scd2 else ["IsCurrent"])
    else:
        products = all_products

    product_weights = _build_product_weights(products, parquet_dims)
    purchased_pairs = accumulator.finalize()
    accumulator.release()
    if customer_versions is not None and len(purchased_pairs):
        purchased_pairs = purchased_pairs.assign(
            CustomerKey=customer_versions.to_person(
                purchased_pairs["CustomerKey"].to_numpy(dtype=np.int64),
            ),
        )
        purchased_pairs = (
            purchased_pairs.groupby(["CustomerKey", "ProductKey"], as_index=False, sort=True)
            ["FirstPurchaseDate"].min()
        )

    # Build SCD2 price lookup (None if SCD2 not active). Keyed by ProductID, aligned
    # with the current-product row order so resolve_scd2_prices' prod_idx matches.
    prod_prices_arr = products["ListPrice"].to_numpy().astype(np.float64)
    prod_ids_arr = (
        products["ProductID"].to_numpy().astype(np.int64)
        if "ProductID" in products.columns else None
    )
    prod_keys_arr = products["ProductKey"].to_numpy().astype(np.int64)
    effective_starts = pd.to_datetime(
        all_products["EffectiveStartDate"], errors="coerce",
    )
    if prod_ids_arr is not None and "ProductID" in all_products.columns:
        family_starts = effective_starts.groupby(all_products["ProductID"]).min()
        product_start_ns = family_starts.reindex(prod_ids_arr).to_numpy(
            dtype="datetime64[ns]",
        ).view(np.int64)
    else:
        product_start_ns = effective_starts.to_numpy(
            dtype="datetime64[ns]",
        ).view(np.int64)
    scd2_lookup = build_scd2_price_lookup(
        all_products,
        prod_ids_arr,
        prod_prices_arr,
        prod_keys_current=prod_keys_arr,
        include_product_keys=True,
    )

    # Sales can reference any historical ProductKey. Map every version key to
    # the current family index used by wishlist selection, then resolve the
    # correct version key back from AddedDate when writing the row.
    product_key_to_idx: Optional[pd.Series] = None
    if prod_ids_arr is not None and "ProductID" in all_products.columns:
        family_to_idx = pd.Series(np.arange(len(prod_ids_arr)), index=prod_ids_arr)
        mapped_indices = family_to_idx.reindex(all_products["ProductID"]).to_numpy()
        product_key_to_idx = pd.Series(
            mapped_indices,
            index=all_products["ProductKey"].to_numpy(),
        ).dropna().astype(np.int64)

    wishlists_dir = fact_out / "customer_wishlists"
    wishlists_dir.mkdir(parents=True, exist_ok=True)
    if file_format == "csv":
        output_path = wishlists_dir
    elif file_format == "deltaparquet":
        output_path = wishlists_dir
    else:
        output_path = wishlists_dir / "customer_wishlists.parquet"

    # Estimate total rows to decide serial vs parallel
    _rng_est = np.random.default_rng(c.seed)
    _n_custs = len(customers)
    _n_participants_est = max(1, int(round(_n_custs * c.participation_rate)))
    _items_est = _rng_est.poisson(lam=c.avg_items, size=_n_participants_est)
    _items_est = np.clip(_items_est, 1, min(c.max_items, len(products)))
    _total_rows_est = int(_items_est.sum())

    _workers: Optional[int] = None
    _sales_cfg = getattr(cfg, "sales", None)
    if _sales_cfg is not None:
        _workers = getattr(_sales_cfg, "workers", None)

    if _total_rows_est >= WISHLIST_PARALLEL_THRESHOLD:
        n_rows = _run_parallel(
            customers=customers,
            products=products,
            product_weights=product_weights,
            purchased_pairs=purchased_pairs,
            c=c,
            g_start=g_start,
            g_end=g_end,
            out_path=output_path,
            file_format=file_format,
            workers=_workers,
            scd2_lookup=scd2_lookup,
            product_key_to_idx=product_key_to_idx,
            product_start_ns=product_start_ns,
            customer_versions=customer_versions,
        )
    else:
        n_rows = _write_bridge(
            customers=customers,
            products=products,
            product_weights=product_weights,
            purchased_pairs=purchased_pairs,
            c=c,
            g_start=g_start,
            g_end=g_end,
            out_path=(
                output_path / "customer_wishlists.csv"
                if file_format == "csv" else output_path
            ),
            file_format=file_format,
            scd2_lookup=scd2_lookup,
            product_key_to_idx=product_key_to_idx,
            product_start_ns=product_start_ns,
            customer_versions=customer_versions,
        )

    info(f"Customer wishlists: {n_rows:,} rows")

    return {
        "wishlists": str(wishlists_dir),
        "wishlists_rows": n_rows,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_customers(
    parquet_dims: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[CustomerVersions]]:
    """Return every customer row, the current customers wishlists choose from,
    and the version lookups (None without customer history).

    A wishlist belongs to a person: choose among current customers, credit
    purchases of every version to the person, and write each row with the
    version valid on its AddedDate.
    """
    customers_fp = _find_parquet(parquet_dims, "customers")
    cust_cols = ["CustomerKey", "CustomerStartDate", "CustomerEndDate"]
    schema_names = set(pq.read_schema(str(customers_fp)).names)
    if "IsCurrent" in schema_names:
        cust_cols.append("IsCurrent")
    for optional in ("CustomerID", "EffectiveStartDate"):
        if optional in schema_names:
            cust_cols.append(optional)
    all_customers = pd.read_parquet(customers_fp, columns=cust_cols)
    customer_versions: Optional[CustomerVersions] = build_customer_versions(all_customers)
    customers = all_customers
    if "IsCurrent" in customers.columns:
        customers = customers[customers["IsCurrent"] == 1].copy()
    customers = customers[["CustomerKey", "CustomerStartDate", "CustomerEndDate"]]
    if not customer_versions.has_history:
        customer_versions = None
    return all_customers, customers, customer_versions


def participant_keep_mask(parquet_dims: Path, cfg: Any) -> Optional[np.ndarray]:
    """Return which CustomerKeys' purchases wishlists can use, before sales run.

    Wishlist participants are chosen from the customer dimension alone, with
    the same seeded draw the writers make, so they are known before any sale.
    Only their purchases can become wishlist items, so the sales accumulator
    keeps only those. The result is a boolean array indexed by CustomerKey that
    covers every version of each participant, or None when wishlists are off.
    """
    c = read_cfg(cfg)
    if not c.enabled:
        return None
    g_start, g_end = parse_global_dates(cfg)
    all_customers, customers, customer_versions = _load_customers(parquet_dims)
    rng = np.random.default_rng(c.seed)
    cust_keys, _earliest, _latest, _share = _compute_customer_windows(
        customers, g_start, g_end,
    )
    n_participants = max(1, int(round(len(cust_keys) * c.participation_rate)))
    participants = cust_keys[_select_participant_indices(rng, cust_keys, n_participants)]

    version_keys = all_customers["CustomerKey"].to_numpy(dtype=np.int64)
    persons = (
        customer_versions.to_person(version_keys)
        if customer_versions is not None else version_keys
    )
    size = int(max(version_keys.max(initial=-1), cust_keys.max(initial=-1))) + 1
    mask = np.zeros(max(size, 1), dtype=bool)
    mask[version_keys] = np.isin(persons, participants)
    mask[participants] = True
    return mask


def _find_parquet(folder: Path, name: str) -> Path:
    for variant in (f"{name}.parquet", f"{name.title()}.parquet"):
        p = folder / variant
        if p.exists():
            return p
    raise FileNotFoundError(f"{name}.parquet not found in {folder}")
