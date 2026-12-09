from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from src.exceptions import ConfigError, DimensionError
from src.utils import info, skip, warn
from src.utils.config_helpers import int_or, str_or
from src.utils.output_utils import write_parquet_with_date32
from src.versioning import delete_version, should_regenerate, save_version

from src.utils.config_precedence import resolve_dates, resolve_seed
from src.defaults import SCD2_END_OF_TIME

from .contoso_loader import clean_text, load_contoso_products, resolve_catalog_source
from .contoso_expander import expand_contoso_products
from .pricing import apply_product_pricing
from .product_profile import (
    enrich_products_attributes, apply_post_merge_enrichment,
    _resolve_subcategory_names, _subcategory_source,
)
from .scd2 import generate_scd2_versions
from .sourcing import assign_suppliers_by_brand
from .static_loader import _file_sha256
from .suppliers import _NO_SUPPLIER_KEY


# ---------------------------------------------------------------------
# Supplier assignment
# ---------------------------------------------------------------------
SUPPLIER_STRATEGIES = ("by_brand", "by_base_product", "by_subcategory", "uniform")


def _load_suppliers(output_folder: Path) -> pd.DataFrame:
    """Assignable suppliers from the same dims folder, one row per SupplierKey.

    Holds SupplierKey (int64) plus SupplierName and SupplierType when present.
    """
    sup_path = output_folder / "suppliers.parquet"
    if not sup_path.exists():
        raise FileNotFoundError(
            f"Missing suppliers dimension parquet: {sup_path}. "
            "Generate dimensions first (Suppliers)."
        )

    sup = pd.read_parquet(sup_path)
    key_col = None
    for c in ["SupplierKey", "Key"]:
        if c in sup.columns:
            key_col = c
            break
    if key_col is None:
        raise DimensionError(f"suppliers.parquet missing SupplierKey/Key. Available: {list(sup.columns)}")

    keys = pd.to_numeric(sup[key_col], errors="coerce")
    sup = sup[[c for c in ("SupplierName", "SupplierType") if c in sup.columns]].assign(SupplierKey=keys)
    sup = sup[keys > _NO_SUPPLIER_KEY].astype({"SupplierKey": "int64"})
    if sup.empty:
        raise DimensionError("suppliers.parquet has zero valid SupplierKey values")
    return sup.drop_duplicates("SupplierKey").sort_values("SupplierKey").reset_index(drop=True)


def _assign_supplier_keys(
    df: pd.DataFrame,
    supplier_keys: np.ndarray | None,
    *,
    strategy: str,
    seed: int,
) -> np.ndarray:
    """Return one int64 SupplierKey per row of *df* for the simple strategies.

    The default, ``by_brand``, is in ``sourcing.assign_suppliers_by_brand``.

    When ``supplier_keys`` is None or empty (assignment disabled), every row
    gets the sentinel ``_NO_SUPPLIER_KEY`` so the column is always present and
    non-null. Otherwise keys are assigned deterministically per ``strategy``:
      - ``by_subcategory``: SupplierKey indexed by ``SubcategoryKey % n``
      - ``uniform``:        random (seeded) draw across the supplier pool
      - ``by_base_product``: ``BaseProductID % n``
    """
    n_rows = len(df)
    if supplier_keys is None or supplier_keys.size == 0:
        return np.full(n_rows, _NO_SUPPLIER_KEY, dtype="int64")

    n_sup = int(supplier_keys.size)
    base = pd.to_numeric(
        df.get("BaseProductID", df["ProductKey"]), errors="coerce"
    ).fillna(0).astype("int64").to_numpy()

    if strategy == "by_subcategory" and "SubcategoryKey" in df.columns:
        sub = pd.to_numeric(df["SubcategoryKey"], errors="coerce").fillna(0).astype("int64").to_numpy()
        idx = np.mod(sub, n_sup)
    elif strategy == "uniform":
        idx = np.random.default_rng(seed).integers(0, n_sup, size=n_rows, dtype=np.int64)
    else:
        idx = np.mod(base, n_sup)

    return supplier_keys[idx].astype("int64")


# ---------------------------------------------------------------------
# Parallel enrichment orchestrator
# ---------------------------------------------------------------------
def _generate_parallel_enrichment(
    df: pd.DataFrame,
    seed: int,
    output_folder: Path,
    n_workers: int,
) -> pd.DataFrame:
    """Enrich products in parallel: chunk -> enrich -> merge -> rank columns."""
    import shutil
    from src.utils.pool import PoolRunSpec, iter_imap_unordered
    from .worker import product_enrich_chunk_worker

    N = len(df)

    # Chunk partitioning (same formula as customers)
    n_chunks = min(n_workers * 2, max(2, N // 10_000))
    n_chunks = max(2, n_chunks)
    n_actual_workers = min(n_chunks, n_workers)

    # Scratch directory
    scratch_dir = output_folder / "_product_chunks"
    scratch_dir.mkdir(parents=True, exist_ok=True)

    # Split df into chunks and write to scratch
    chunk_boundaries = np.array_split(np.arange(N), n_chunks)

    tasks = []
    for i, indices in enumerate(chunk_boundaries):
        input_path = str(scratch_dir / f"chunk_{i:05d}_input.parquet")
        output_path = str(scratch_dir / f"chunk_{i:05d}_enriched.parquet")
        df.iloc[indices].to_parquet(input_path, index=False)
        tasks.append((
            i, seed,
            input_path, output_path,
            str(output_folder),
        ))

    info(f"Product enrichment: {n_chunks} chunks across {n_actual_workers} workers")

    pool_spec = PoolRunSpec(
        processes=n_actual_workers,
        label="product_enrichment",
    )

    try:
        for _ in iter_imap_unordered(
            tasks=tasks,
            task_fn=product_enrich_chunk_worker,
            spec=pool_spec,
        ):
            pass

        # Merge enriched chunks (read in order for determinism)
        enriched_dfs = []
        for i in range(n_chunks):
            path = scratch_dir / f"chunk_{i:05d}_enriched.parquet"
            enriched_dfs.append(pd.read_parquet(path))

        merged = pd.concat(enriched_dfs, ignore_index=True)
        del enriched_dfs

        # Apply rank-dependent columns on full dataset
        merged = apply_post_merge_enrichment(merged, seed)

        return merged
    finally:
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _subcategory_names_fingerprint(path: Path) -> str:
    """Content digest of the subcategory key/name pairs used by enrichment."""
    from src.versioning.version_store import frame_content_hash

    sc = clean_text(pd.read_parquet(path))
    return frame_content_hash(sc, ["SubcategoryKey", "Subcategory", "SubcategoryLabel"])


# ---------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------
def load_product_dimension(config, output_folder: Path, *, log_skip: bool = True):
    """
    Product dimension loader (single method):

      - Load Contoso catalog as base (2517 rows typically)
      - Scale to target row count via expand_contoso_products():
          * stratified trim by SubcategoryKey when target < base_count
          * repeat/variants when target > base_count
      - Apply pricing from products.pricing (ListPrice/UnitCost finalized here)
      - Enrich attributes (merch/channel/logistics/quality)
      - Assign SupplierKey (optional)
      - Write products.parquet

    Returns:
        (DataFrame, regenerated: bool)
    """
    p = config["products"]
    # Resolve seed via the standard precedence chain (override.seed ->
    # products.seed -> defaults.seed -> fallback) so the product dimension
    # honors the global seed and random mode like every other dimension.
    seed = resolve_seed(config, p, fallback=42)

    # Use the same resolved window for cache invalidation and effective dates.
    try:
        start_date, end_date = resolve_dates(config, p, section_name="products")
    except (KeyError, ValueError, ConfigError):
        warn("Could not resolve dates for products; using fallback 2020-01-01 to 2025-12-31")
        start_date = pd.Timestamp("2020-01-01")
        end_date = pd.Timestamp("2025-12-31")

    # Supplier assignment
    sup_cfg = p.get("supplier_assignment") or {}
    sup_enabled = bool(sup_cfg.get("enabled", True))
    sup_seed = int_or(sup_cfg.get("seed"), seed)
    sup_strategy = str_or(sup_cfg.get("strategy"), SUPPLIER_STRATEGIES[0]).strip().lower()
    if sup_strategy not in SUPPLIER_STRATEGIES:
        raise DimensionError(
            f"products.supplier_assignment.strategy must be one of {', '.join(SUPPLIER_STRATEGIES)}; "
            f"got {sup_strategy!r}"
        )

    suppliers = None
    supplier_version = {"enabled": sup_enabled}
    if sup_enabled:
        suppliers = _load_suppliers(output_folder)
        supplier_version.update(
            strategy=sup_strategy,
            seed=sup_seed,
            suppliers_sha256=sha256(suppliers.to_csv(index=False).encode("utf-8")).hexdigest(),
        )

    # Versioning / skip
    parquet_path = output_folder / "products.parquet"
    profile_path = output_folder / "product_profile.parquet"
    catalog = str_or(p.get("catalog"), "all").strip().lower()
    catalog_path, source_filter = resolve_catalog_source(catalog)
    version_key = {
        **_version_key(p, seed),
        "dates": (start_date.date().isoformat(), end_date.date().isoformat()),
        "catalog_source": (catalog_path.name, source_filter, _file_sha256(catalog_path)),
        # Enrichment reads only subcategory names, and the packaged
        # product_subcategory.parquet now carries policy columns derived from
        # this very product build. Key on the names, not the file bytes, so the
        # policy columns cannot feed back into the products cache.
        "subcategory_names": _subcategory_names_fingerprint(_subcategory_source(output_folder)),
        "supplier_assignment": supplier_version,
        # The inventory stage overwrites ABCClassification in product_profile from
        # actual sales. Rebuild on a toggle so switching inventory off restores it.
        "inventory_enabled": bool(getattr(getattr(config, "inventory", None), "enabled", False)),
    }

    if profile_path.exists() and not should_regenerate("products", version_key, parquet_path):
        if log_skip:
            skip("Products up-to-date")
        return pd.read_parquet(parquet_path), pd.read_parquet(profile_path), False

    # Base catalog
    base_df = load_contoso_products(output_folder, catalog=catalog)
    base_count = int(len(base_df))

    # Target row count
    target_n = p.get("num_products", None)
    if target_n is None:
        target_n = base_count
    target_n = int(target_n)

    if target_n <= 0:
        raise DimensionError("products.num_products must be a positive integer")

    if target_n < base_count:
        info(f"Trimming catalog ({catalog}): {base_count:,} -> {target_n:,} (stratified by SubcategoryKey)")
    elif target_n == base_count:
        info(f"Using catalog ({catalog}): {target_n:,}")
    else:
        info(f"Expanding catalog ({catalog}): {base_count:,} -> {target_n:,} (variants)")

    df = expand_contoso_products(
        base_products=base_df,
        num_products=target_n,
        seed=seed,
    )

    # Defensive: ensure ProductCode exists
    if "ProductCode" not in df.columns:
        df["ProductCode"] = df["ProductKey"].astype(str).str.zfill(7)


    # Pricing (authoritative)
    df = apply_product_pricing(
        df=df,
        pricing_cfg=p.get("pricing"),
        seed=seed,
    )

    # Enrichment columns (parallel when above threshold)
    from multiprocessing import cpu_count
    from src.defaults import PRODUCT_PARALLEL_THRESHOLD

    sales_cfg = getattr(config, "sales", None)
    configured_workers = getattr(sales_cfg, "workers", None) if sales_cfg else None
    n_workers = max(1, int_or(configured_workers, cpu_count() - 1))

    if len(df) >= PRODUCT_PARALLEL_THRESHOLD and n_workers >= 2:
        df = _generate_parallel_enrichment(df, seed=seed,
                                            output_folder=output_folder,
                                            n_workers=n_workers)
    else:
        df = enrich_products_attributes(df, seed=seed, output_folder=output_folder)

    # SupplierKey (deterministic). Always emit the column — the schema declares
    # it NOT NULL — using a sentinel when assignment is disabled.
    if suppliers is not None and sup_strategy == "by_brand":
        df["SupplierKey"] = assign_suppliers_by_brand(
            df, suppliers, _resolve_subcategory_names(df, output_folder), sup_seed,
        )
    else:
        df["SupplierKey"] = _assign_supplier_keys(
            df, None if suppliers is None else suppliers["SupplierKey"].to_numpy(),
            strategy=sup_strategy, seed=sup_seed,
        )

    # Minimal required fields for Sales
    required = [
        "ProductKey",
        "BaseProductID",
        "VariantIndex",
        "SubcategoryKey",
        "ListPrice",
        "UnitCost",
    ]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DimensionError(f"Missing required field(s) in Products: {missing}")

    # -----------------------------------------------------------------
    # SCD Type 2 metadata (always present for consistent schema)
    # -----------------------------------------------------------------
    # ProductID is the stable cross-version identity (preserved by SCD2);
    # ProductKey gets reassigned per-version downstream. See CLAUDE.md gotcha #25.
    N = len(df)
    df["ProductID"] = df["ProductKey"].copy()
    df["VersionNumber"] = np.ones(N, dtype=np.int32)

    df["EffectiveStartDate"] = start_date
    df["EffectiveEndDate"] = SCD2_END_OF_TIME
    df["IsCurrent"] = np.ones(N, dtype=bool)

    # SCD2 expansion (if enabled)
    scd2_cfg = getattr(p, "scd2", None)
    scd2_enabled = bool(getattr(scd2_cfg, "enabled", False)) if scd2_cfg else False
    if scd2_enabled:
        rng_scd2 = np.random.default_rng(seed + 7777)
        df = generate_scd2_versions(
            rng_scd2, df, scd2_cfg, start_date, end_date,
            pricing_cfg=p.get("pricing"),
        )
        # MarginCategory is the one profile attribute derived directly from
        # price; refresh it per version so drifted versions reflect their own
        # economics (other analytical attrs intentionally stay frozen at launch).
        if "MarginCategory" in df.columns:
            from .product_profile import compute_margin_category
            df["MarginCategory"] = pd.Series(
                compute_margin_category(df["ListPrice"], df["UnitCost"]),
                index=df.index, dtype="string",
            )

    df = df.drop(columns="FamilyKey", errors="ignore")

    # Backfill any null descriptions with the product name
    if "ProductDescription" in df.columns:
        df["ProductDescription"] = df["ProductDescription"].fillna(df["ProductName"])

    # -----------------------------------------------------------------
    # Split into Products (core) and ProductProfile (analytical)
    # -----------------------------------------------------------------
    products_df, profile_df = _split_products_and_profile(df)

    # Invalidate the old stamp before replacing either half of the pair so
    # a retry with the prior config also rebuilds after an interrupted write.
    delete_version("products", parquet_path.parent)
    write_parquet_with_date32(products_df, parquet_path, cast_all_datetime=True)
    write_parquet_with_date32(profile_df, profile_path, cast_all_datetime=True)

    save_version("products", version_key, parquet_path)
    return products_df, profile_df, True


_PRODUCTS_CORE_COLS = (
    "ProductKey", "ProductID",
    "VersionNumber", "EffectiveStartDate", "EffectiveEndDate", "IsCurrent",
    "ProductCode", "ProductName", "ProductDescription",
    "SubcategoryKey", "Brand", "Class", "Color",
    "StockTypeCode", "StockType",
    "UnitCost", "ListPrice",
    "BaseProductID", "VariantIndex",
    "Source",
)


def _split_products_and_profile(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the enriched (and optionally SCD2-expanded) DataFrame into
    Products (core) and ProductProfile (analytical) tables.

    ProductProfile carries one row per Products row (same grain).  Under
    SCD2 this means one row per (ProductID, VersionNumber); historical
    sales/inventory rows that store a non-current ProductKey still resolve
    against profile.  ProductID is included so consumers can roll up
    analytical attributes across versions when desired.
    """
    if df.empty:
        raise DimensionError("Products dataframe is empty — cannot build ProductProfile")

    core_cols = [c for c in _PRODUCTS_CORE_COLS if c in df.columns]
    profile_cols = ["ProductKey", "ProductID"] + [c for c in df.columns if c not in core_cols]

    # df[list] already returns a fresh frame; no extra .copy() needed.
    products_df = df[core_cols]
    profile_df = df[profile_cols].reset_index(drop=True)

    # Reorder profile columns to match static_schemas.py (SQL CREATE TABLE order).
    # BULK INSERT is positional — CSV column order must match the schema exactly.
    from src.utils.static_schemas import STATIC_SCHEMAS
    schema_cols = [name for name, _ in STATIC_SCHEMAS.get("ProductProfile", ())]
    if schema_cols:
        ordered = [c for c in schema_cols if c in profile_df.columns]
        extra = [c for c in profile_df.columns if c not in schema_cols]
        profile_df = profile_df[ordered + extra]

    return products_df, profile_df


def _enrichment_constants_hash() -> str:
    """Stable hash of the data tables that drive product enrichment, so editing
    any of them auto-triggers a products regen (CLAUDE.md gotcha #2) without
    having to remember to bump ``enrichment_v``.

    Covers subcategory archetypes (Material/Style/dims/season) plus the
    subcategory-driven gender/age profiles. Imported lazily to avoid pulling
    product_profile (and its heavy validation) at module import time.
    """
    import hashlib
    import json
    from .product_profile import (
        _SUBCATEGORY_ARCHETYPES, _DEFAULT_ARCHETYPE, _SIZE_DIMS,
        _SUBCATEGORY_GENDER_PROFILE, _SUBCATEGORY_AGE_PROFILE,
        _AGE_KEYWORDS, _GENDER_KEYWORDS, _SEASON_KEYWORDS,
    )
    from src.defaults import DEFAULT_CERTIFICATION_ODDS, SUPPLIER_SECTORS
    payload = json.dumps(
        {
            "archetypes": _SUBCATEGORY_ARCHETYPES,
            "default": _DEFAULT_ARCHETYPE,
            "size_dims": _SIZE_DIMS,
            "gender": _SUBCATEGORY_GENDER_PROFILE,
            "age": _SUBCATEGORY_AGE_PROFILE,
            "keywords": [_AGE_KEYWORDS, _GENDER_KEYWORDS, _SEASON_KEYWORDS],
            "sectors": [SUPPLIER_SECTORS, DEFAULT_CERTIFICATION_ODDS],
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


# bump whenever you add/remove enrichment columns or change their values
# (forces one regen). v10: channel eligibility variation + per-version
# MarginCategory refresh after SCD2 drift. v11: MarginCategory bucket
# thresholds (20/30/40), subcategory-driven AgeGroup/TargetGender,
# realistic ReorderPoint/SafetyStock units.
# v12: CPU-independent tie ordering for ABC and bestseller ranks.
# v13: colors of a product share attributes and cost, services are not
# goods, suppliers and certifications fit the product, fine price steps.
# v14: price limits on price points, one price history per color family.
# v15: no reorder point or safety stock for products never held in stock.
# v16: products follow the season of their subcategory, not a random one.
PRODUCTS_SCHEMA_VERSION = 16


def _version_key(p: dict, seed: int) -> dict:
    """
    Version key for Products. Pricing is the economic source of truth.

    ``seed`` is the *resolved* seed (post-precedence), so changing the global
    or per-section seed correctly triggers regeneration.
    """
    key = {
        "catalog": p.get("catalog", "all"),
        "num_products": p.get("num_products"),
        "seed": int(seed),
        "pricing": p.get("pricing"),
        "enrichment_v": PRODUCTS_SCHEMA_VERSION,
        # Auto-detect edits to enrichment data tables (archetypes + gender/age
        # profiles) so they trigger regen without a manual enrichment_v bump.
        "enrichment_constants_hash": _enrichment_constants_hash(),
    }
    # SCD2 settings affect output shape
    scd2 = p.get("scd2")
    if scd2 and bool(scd2.get("enabled", False)):
        key["scd2"] = {
            "enabled": True,
            "revision_frequency": scd2.get("revision_frequency", 12),
            "price_drift": scd2.get("price_drift", 0.05),
            "max_versions": scd2.get("max_versions", 4),
            "revision_probability": scd2.get("revision_probability", 0.40),
        }
    return key
