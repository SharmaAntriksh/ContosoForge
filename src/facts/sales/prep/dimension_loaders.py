"""Dimension loaders for the sales fact.

Each loader reads a dimension parquet and returns the arrays/dicts the sales
workers need (customer / product / store / promotion / employee) plus the
per-promotion salience weights. RNG use is pure and seed-based; no State reads and
no shared-memory broadcasts happen here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as _pq

from src.defaults import (
    DOWNLOAD_SHIPPING_CLASS,
    HOME_DELIVERY_SHIPPING_CLASSES,
    ORGANIZATION_INDUSTRY_CATEGORY_AFFINITY,
)
from src.exceptions import SalesError
from src.utils.config_helpers import float_or as _float_or
from src.utils.logging_utils import info, warn

from .sales_helpers import (
    _as_np,
    _cfg_get,
    _normalize_dt_any,
    _normalize_nullable_int_month,
    build_weighted_date_pool,
    load_parquet_df,
    resolve_salesperson_roles,
)
from .pools import CustomerPool, EmployeeBridge, ProductPool, PromoPool, StorePool
from .scd2_grid import _build_scd2_customer_versions, _build_scd2_product_versions
from .shopping import build_product_shopping


def store_weights(stores: pd.DataFrame, weight_cfg) -> np.ndarray:
    """Draw weight per store from its type and revenue class (1 when not configured)."""
    w = np.ones(len(stores), dtype=np.float64)
    for column, setting in (("StoreType", "by_type"), ("RevenueClass", "revenue_class")):
        values = {str(k): float(v) for k, v in ((weight_cfg or {}).get(setting) or {}).items()}
        if column in stores.columns and values:
            w *= stores[column].astype(str).map(lambda v: values.get(v, 1.0)).to_numpy(dtype=np.float64)
    w[~np.isfinite(w) | (w <= 0)] = 1.0  # guard against bad config values
    return w


def organization_scores(profile: pd.DataFrame):
    """Size score [0, 1] of each company, and how often it orders [0, 1] (None = unknown)."""
    def rank(column):
        if column not in profile.columns:
            return np.full(len(profile), 0.5)
        values = pd.to_numeric(profile[column], errors="coerce")
        return values.rank(method="average", pct=True).fillna(0.5).to_numpy(dtype=np.float64)

    strategic = np.zeros(len(profile), dtype=np.float64)
    if "IsStrategicAccount" in profile.columns:
        strategic = profile["IsStrategicAccount"].fillna(False).astype(bool).to_numpy(dtype=np.float64)
    scale = np.clip(
        0.65 * rank("NumberOfEmployees") + 0.25 * rank("NumberOfLocations") + 0.10 * strategic,
        0.0, 1.0,
    ).astype(np.float32)
    if "ProcurementCycle" not in profile.columns:
        return scale, None
    cycle = profile["ProcurementCycle"].fillna("").astype(str).str.casefold()
    often = cycle.map({
        "weekly": 1.0, "monthly": 0.85, "quarterly": 0.55,
        "semi-annual": 0.30, "semiannual": 0.30, "annual": 0.10,
    }).fillna(0.50)
    return scale, often.to_numpy(dtype=np.float32)


# Bits of customer_digital_access_by_key.
_HAS_ACCOUNT, _HAS_APP = 1, 2


def _digital_access(parquet_folder_p: Path, customer_keys: np.ndarray, size: int):
    """Online account and app per CustomerKey, with the share of customers who have each.

    Organizations have no row in customer_profile: they order through an account
    and do not use the app.
    """
    access = np.full(size, _HAS_ACCOUNT, dtype=np.int8)
    path = parquet_folder_p / "customer_profile.parquet"
    if not path.exists():
        return None, (1.0, 1.0)
    cols = ["CustomerKey", "HasOnlineAccount", "AppInstalled"]
    if not set(cols) <= set(_pq.read_schema(str(path)).names):
        return None, (1.0, 1.0)
    profile = load_parquet_df(path, cols)
    keys = profile["CustomerKey"].to_numpy(dtype=np.int64)
    known = keys < size
    access[keys[known]] = (
        profile["HasOnlineAccount"].to_numpy(dtype=bool)[known] * _HAS_ACCOUNT
        + profile["AppInstalled"].to_numpy(dtype=bool)[known] * _HAS_APP
    )
    current = access[customer_keys]
    return access, (
        float(((current & _HAS_ACCOUNT) > 0).mean()), float(((current & _HAS_APP) > 0).mean()),
    )


def _load_customers(
    parquet_folder_p: Path,
    cfg,
    start_date,
    seed: int,
) -> CustomerPool:
    """Load customer dimension arrays for the sales pool.

    Returns a CustomerPool with all customer-related arrays that the caller
    needs for worker_cfg and correlation lookups.
    """
    customers_path = parquet_folder_p / "customers.parquet"

    # Single parquet read: discover available columns via schema, then
    # load ALL needed columns in one I/O call instead of 3-5 separate opens.
    _cust_schema_names = set(_pq.read_schema(str(customers_path)).names)

    _cust_load_cols = ["CustomerKey", "CustomerStartDate", "CustomerEndDate"]
    # Backward compat: also load legacy columns if they still exist
    _cust_legacy = ["IsActiveInSales", "CustomerStartMonth", "CustomerEndMonth"]
    # SCD2 columns (previously a separate parquet open)
    _cust_scd2_cols_wanted = ["CustomerID", "IsCurrent"]
    # Weight columns (previously a separate parquet open)
    _cust_weight_cols = ["CustomerBaseWeight", "CustomerWeight"]
    # Geo column (previously a separate parquet open)
    _cust_geo_cols = ["GeographyKey"]
    _cust_gender_cols = ["Gender"]
    _cust_loyalty_cols = ["LoyaltyTierKey"]
    _cust_segment_cols = ["CustomerType", "YearlyIncome"]

    _cust_all_cols = list(dict.fromkeys(
        _cust_load_cols
        + [c for c in _cust_legacy if c in _cust_schema_names]
        + [c for c in _cust_scd2_cols_wanted if c in _cust_schema_names]
        + [c for c in _cust_weight_cols if c in _cust_schema_names]
        + [c for c in _cust_geo_cols if c in _cust_schema_names]
        + [c for c in _cust_gender_cols if c in _cust_schema_names]
        + [c for c in _cust_loyalty_cols if c in _cust_schema_names]
        + [c for c in _cust_segment_cols if c in _cust_schema_names]
    ))

    cust_df_full = load_parquet_df(customers_path, _cust_all_cols)

    if cust_df_full.empty:
        raise SalesError("customers.parquet is empty; cannot generate sales")

    # --- SCD2 customer deduplication ---
    _cust_scd2_detected = False
    _cust_pool_ids = None   # CustomerID array (parallel to pool) — set if SCD2 active
    # Save pre-filter geo column before SCD2 filtering (needed later for geo mapping)
    _cust_geo_full = _as_np(cust_df_full["GeographyKey"], np.int32) if "GeographyKey" in cust_df_full.columns else None
    _cust_is_current_full = cust_df_full["IsCurrent"].values if "IsCurrent" in cust_df_full.columns else None

    if ("CustomerID" in cust_df_full.columns and "IsCurrent" in cust_df_full.columns
            and (cust_df_full["IsCurrent"] == 0).any()):
        _cust_scd2_detected = True
        if "Gender" in cust_df_full.columns:
            _gender_history = cust_df_full["Gender"].fillna("Unknown").astype(str)
            _gender_variants = _gender_history.groupby(
                cust_df_full["CustomerID"]
            ).nunique()
            if (_gender_variants > 1).any():
                raise SalesError(
                    "Customer SCD2 history changes Gender for the same CustomerID; "
                    "temporal gender mapping requires an invariant value"
                )
        _n_before = len(cust_df_full)
        # Keep only IsCurrent=1 rows for the sampling pool
        _is_current_mask = cust_df_full["IsCurrent"] == 1
        cust_df = cust_df_full[_is_current_mask].reset_index(drop=True)
        cust_df = cust_df.drop(columns=["IsCurrent"], errors="ignore")
        _cust_pool_ids = _as_np(cust_df["CustomerID"], np.int32)
        info(f"Customer SCD2: dedup {_n_before:,} -> {len(cust_df):,} rows (IsCurrent=1 pool)")
    else:
        cust_df = cust_df_full.drop(columns=["IsCurrent"], errors="ignore")

    # Tier per CustomerKey for every version: promotions use the tier on the order date.
    customer_loyalty_tier_by_key = None
    if "LoyaltyTierKey" in cust_df_full.columns:
        _all_keys = _as_np(cust_df_full["CustomerKey"], np.int32)
        customer_loyalty_tier_by_key = np.zeros(int(_all_keys.max()) + 1, dtype=np.int32)
        customer_loyalty_tier_by_key[_all_keys] = _as_np(cust_df_full["LoyaltyTierKey"], np.int32)

    # End day per CustomerKey for every version (epoch day; max = still a customer).
    # Returns dated after it are dropped: the customer kept the item.
    customer_end_day_by_any_key = None
    if "CustomerEndDate" in cust_df_full.columns:
        _all_keys = _as_np(cust_df_full["CustomerKey"], np.int32)
        _end_any = pd.to_datetime(cust_df_full["CustomerEndDate"], errors="coerce")
        customer_end_day_by_any_key = np.full(
            int(_all_keys.max()) + 1, np.iinfo(np.int64).max, dtype=np.int64,
        )
        _has_end_any = _end_any.notna().to_numpy()
        customer_end_day_by_any_key[_all_keys[_has_end_any]] = (
            _end_any[_has_end_any].values.astype("datetime64[D]").astype(np.int64)
        )

    # Free the full DataFrame — cust_df now holds the filtered pool
    del cust_df_full

    customer_keys = _as_np(cust_df["CustomerKey"], np.int32)
    _max_customer_key = int(customer_keys.max()) + 1
    customer_gender_by_pool = None
    if "Gender" in cust_df.columns:
        customer_gender_by_pool = (
            cust_df["Gender"].fillna("Unknown").astype(str).to_numpy(dtype=object)
        )

    # 0 = neutral (organizations and unknown), 1 = male, 2 = female
    customer_gender_code_by_key = np.zeros(_max_customer_key, dtype=np.int8)
    if customer_gender_by_pool is not None:
        for _code, _label in ((1, "Male"), (2, "Female")):
            customer_gender_code_by_key[customer_keys[customer_gender_by_pool == _label]] = _code
    customer_digital_access_by_key, digital_access_shares = _digital_access(
        parquet_folder_p, customer_keys, _max_customer_key,
    )

    # Segment lookups are dense by CustomerKey because the chunk builder works
    # with keys (including sparse SCD2 key spaces), not customer-pool positions.
    customer_income_score_by_key = np.zeros(_max_customer_key, dtype=np.float32)
    customer_is_organization_by_key = np.zeros(_max_customer_key, dtype=np.int8)
    customer_org_scale_score_by_key = np.zeros(_max_customer_key, dtype=np.float32)
    customer_org_procurement_score_by_key = np.zeros(_max_customer_key, dtype=np.float32)
    customer_org_preferred_category_mask_by_key = np.zeros(
        _max_customer_key, dtype=np.uint32,
    )

    if "CustomerType" in cust_df.columns:
        _org_pool_mask = (
            cust_df["CustomerType"].fillna("").astype(str).str.casefold()
            == "organization"
        ).to_numpy()
        customer_is_organization_by_key[customer_keys[_org_pool_mask]] = 1
    else:
        _org_pool_mask = np.zeros(len(cust_df), dtype=bool)

    if "YearlyIncome" in cust_df.columns:
        _income = pd.to_numeric(cust_df["YearlyIncome"], errors="coerce")
        _valid_income = _income.notna().to_numpy() & ~_org_pool_mask
        if _valid_income.any():
            _rank = _income[_valid_income].rank(method="average", pct=True)
            customer_income_score_by_key[customer_keys[_valid_income]] = (
                _rank.to_numpy(dtype=np.float32) * 2.0 - 1.0
            )

    _org_path = parquet_folder_p / "organization_profile.parquet"
    if _org_pool_mask.any() and _org_path.exists():
        try:
            _org_schema = set(_pq.read_schema(str(_org_path)).names)
            _org_cols = [
                c for c in (
                    "CustomerKey", "Industry", "NumberOfEmployees",
                    "NumberOfLocations", "ProcurementCycle", "IsStrategicAccount",
                ) if c in _org_schema
            ]
            if "CustomerKey" in _org_cols:
                _org_df = load_parquet_df(_org_path, _org_cols).drop_duplicates(
                    "CustomerKey", keep="first",
                )
                _org_keys = pd.to_numeric(
                    _org_df["CustomerKey"], errors="coerce",
                ).fillna(-1).to_numpy(dtype=np.int64)
                _valid_org_keys = (
                    (_org_keys >= 0) & (_org_keys < _max_customer_key)
                )
                _org_keys = _org_keys[_valid_org_keys].astype(np.int32, copy=False)
                _org_df = _org_df.loc[_valid_org_keys].reset_index(drop=True)

                if "Industry" in _org_df.columns:
                    _industry = _org_df["Industry"].fillna("Unknown").astype(str)
                    # Category keys come from product_category.parquet. These
                    # explicit affinities make industry behavior interpretable:
                    # e.g. Education prefers computers/TV/office supplies while
                    # Construction prefers tools/automotive/office supplies.
                    _masks = []
                    for _name in _industry.str.casefold():
                        _mask = 0
                        for _category_key in ORGANIZATION_INDUSTRY_CATEGORY_AFFINITY.get(
                            _name, (3, 14),
                        ):
                            _mask |= 1 << (int(_category_key) - 1)
                        _masks.append(_mask)
                    customer_org_preferred_category_mask_by_key[_org_keys] = np.asarray(
                        _masks, dtype=np.uint32,
                    )

                _scale, _procurement = organization_scores(_org_df)
                customer_org_scale_score_by_key[_org_keys] = _scale
                if _procurement is not None:
                    customer_org_procurement_score_by_key[_org_keys] = _procurement
        except (KeyError, ValueError, TypeError, OSError) as exc:
            warn(
                "Could not load organization profile segment attributes "
                f"({type(exc).__name__}: {exc}); using organization defaults."
            )

    # Dense CustomerKey -> exact lifecycle boundary lookups (epoch days).
    # Month-granular eligibility determines the customer pool, then the chunk
    # builder clamps the sampled OrderDate inside these exact day boundaries.
    # Sentinel values make unknown/open bounds natural no-ops for max/min.
    if "CustomerStartDate" in cust_df.columns:
        _cust_start_days = pd.to_datetime(
            cust_df["CustomerStartDate"], errors="coerce"
        ).values.astype("datetime64[D]").astype(np.int64)
        customer_first_eff_start_by_key = np.full(
            int(customer_keys.max()) + 1, np.iinfo(np.int64).min, dtype=np.int64,
        )
        customer_first_eff_start_by_key[customer_keys] = _cust_start_days
    else:
        customer_first_eff_start_by_key = None

    if "CustomerEndDate" in cust_df.columns:
        _cust_end_ts = pd.to_datetime(cust_df["CustomerEndDate"], errors="coerce")
        customer_last_eff_end_by_key = np.full(
            int(customer_keys.max()) + 1, np.iinfo(np.int64).max, dtype=np.int64,
        )
        _has_end_day = _cust_end_ts.notna().to_numpy()
        if _has_end_day.any():
            _cust_end_days = (
                _cust_end_ts[_has_end_day]
                .values.astype("datetime64[D]").astype(np.int64)
            )
            customer_last_eff_end_by_key[
                customer_keys[_has_end_day]
            ] = _cust_end_days
    else:
        customer_last_eff_end_by_key = None

    # --- Derive month indices from dates ---
    config_start = pd.to_datetime(start_date).to_period("M")

    if "CustomerStartMonth" in cust_df.columns:
        # Legacy path: use stored month indices
        customer_start_month = _as_np(cust_df["CustomerStartMonth"], np.int64)
    elif "CustomerStartDate" in cust_df.columns:
        cust_start_ts = pd.to_datetime(cust_df["CustomerStartDate"], errors="coerce")
        cust_start_period = cust_start_ts.dt.to_period("M")
        customer_start_month = (cust_start_period.apply(lambda p: p.ordinal) - config_start.ordinal).to_numpy(dtype=np.int64)
    else:
        customer_start_month = np.zeros(len(customer_keys), dtype=np.int64)

    if "CustomerEndMonth" in cust_df.columns:
        customer_end_month = _normalize_nullable_int_month(_as_np(cust_df["CustomerEndMonth"]), len(customer_keys))
    elif "CustomerEndDate" in cust_df.columns:
        cust_end_ts = pd.to_datetime(cust_df["CustomerEndDate"], errors="coerce")
        customer_end_month = np.full(len(customer_keys), -1, dtype=np.int64)
        valid_end = cust_end_ts.notna()
        if valid_end.any():
            end_periods = cust_end_ts[valid_end].dt.to_period("M")
            customer_end_month[valid_end.to_numpy()] = (end_periods.apply(lambda p: p.ordinal) - config_start.ordinal).to_numpy(dtype=np.int64)
    else:
        customer_end_month = np.full(len(customer_keys), -1, dtype=np.int64)

    # --- Derive is_active_in_sales ---
    # active_ratio marks a permanent inactive fraction (never transact).
    # Derived from seed for reproducibility without a persisted column.
    if "IsActiveInSales" in cust_df.columns:
        is_active_in_sales = _as_np(cust_df["IsActiveInSales"], np.int32)
    else:
        _cust_active_ratio = _float_or(
            _cfg_get(cfg, ["customers", "active_ratio"], 1.0), 1.0
        )
        N_cust = len(customer_keys)
        active_count = int(np.floor(N_cust * _cust_active_ratio))
        if 0 < active_count < N_cust:
            _ar_rng = np.random.default_rng(seed + 7)
            active_idx = _ar_rng.choice(N_cust, size=active_count, replace=False)
            is_active_in_sales = np.zeros(N_cust, dtype=np.int32)
            is_active_in_sales[active_idx] = 1
        else:
            is_active_in_sales = np.ones(N_cust, dtype=np.int32)

    # Extract customer weight from the already-loaded DataFrame (no extra parquet open)
    customer_base_weight = None
    for wcol in ("CustomerBaseWeight", "CustomerWeight"):
        if wcol in cust_df.columns:
            customer_base_weight = _as_np(cust_df[wcol], np.float64)
            break

    # --- Resolve customer_geo_key (for correlation lookups) ---
    # Dense array indexed by CustomerKey (not pool position) so that
    # geo-bias store sampling works even when keys are sparse (SCD2).
    customer_geo_key = None
    _pool_geo = None
    if _cust_geo_full is not None:
        if _cust_scd2_detected and _cust_is_current_full is not None:
            _pool_geo = _cust_geo_full[_cust_is_current_full == 1]
        else:
            _pool_geo = _cust_geo_full
    elif "GeographyKey" in cust_df.columns:
        _pool_geo = _as_np(cust_df["GeographyKey"], np.int32)

    if _pool_geo is not None:
        _max_ck = int(customer_keys.max()) + 1
        customer_geo_key = np.zeros(_max_ck, dtype=np.int32)
        customer_geo_key[customer_keys] = _pool_geo
    del _cust_geo_full, _cust_is_current_full, _pool_geo

    # --- Build customer SCD2 version tables ---
    _customer_scd2_active = False
    _customer_scd2_starts = None
    _customer_scd2_keys = None
    _customer_scd2_geography = None
    _cust_key_to_pool_idx = np.full(_max_customer_key, -1, dtype=np.int32)
    _cust_key_to_pool_idx[customer_keys] = np.arange(len(customer_keys), dtype=np.int32)

    if _cust_scd2_detected and _cust_pool_ids is not None:
        if customer_geo_key is None:
            raise SalesError("Customer SCD2 temporal geography requires GeographyKey")
        _pool_geography = customer_geo_key[customer_keys]
        _cust_result = _build_scd2_customer_versions(
            customers_path, customer_keys, _cust_pool_ids, _pool_geography,
        )
        if _cust_result is not None:
            (
                _customer_scd2_starts,
                _customer_scd2_keys,
                _customer_scd2_geography,
                _cust_key_to_pool_idx,
            ) = _cust_result
            _customer_scd2_active = True
            info(f"Customer SCD2: {_customer_scd2_starts.shape[1]} max versions × "
                 f"{_customer_scd2_starts.shape[0]:,} customers")

    return CustomerPool(
        customer_keys=customer_keys,
        customer_start_month=customer_start_month,
        customer_end_month=customer_end_month,
        is_active_in_sales=is_active_in_sales,
        customer_base_weight=customer_base_weight,
        customer_geo_key=customer_geo_key,
        customer_gender_by_pool=customer_gender_by_pool,
        customer_gender_code_by_key=customer_gender_code_by_key,
        customer_digital_access_by_key=customer_digital_access_by_key,
        digital_access_shares=digital_access_shares,
        customer_first_eff_start_by_key=customer_first_eff_start_by_key,
        customer_last_eff_end_by_key=customer_last_eff_end_by_key,
        customer_loyalty_tier_by_key=customer_loyalty_tier_by_key,
        customer_end_day_by_any_key=customer_end_day_by_any_key,
        customer_income_score_by_key=customer_income_score_by_key,
        customer_is_organization_by_key=customer_is_organization_by_key,
        customer_org_scale_score_by_key=customer_org_scale_score_by_key,
        customer_org_procurement_score_by_key=customer_org_procurement_score_by_key,
        customer_org_preferred_category_mask_by_key=(
            customer_org_preferred_category_mask_by_key
        ),
        customer_scd2_active=_customer_scd2_active,
        customer_scd2_starts=_customer_scd2_starts,
        customer_scd2_keys=_customer_scd2_keys,
        customer_scd2_geography=_customer_scd2_geography,
        cust_key_to_pool_idx=_cust_key_to_pool_idx,
    )


def _load_products(
    parquet_folder_p: Path,
    cfg,
    seed: int,
    start_date,
    end_date,
    active_product_np=None,
    models_cfg=None,
) -> ProductPool:
    """Load product dimension arrays, profile, date pool, and SCD2 versions.

    Returns a ProductPool with all product-related arrays plus date_pool/date_prob.
    """
    product_brand_by_pool = None
    product_color_by_pool = None
    product_subcat_key = None
    products_path = parquet_folder_p / "products.parquet"
    assortment_cfg = (getattr(cfg, "stores", None) or {}).get("assortment") or {}

    # Read schema once (metadata only) to discover available columns
    _prod_schema = set(_pq.read_schema(str(products_path)).names)
    _has_brand_col = "Brand" in _prod_schema
    _has_color_col = "Color" in _prod_schema
    _has_subcat_col = "SubcategoryKey" in _prod_schema
    _need_subcat = _has_subcat_col

    # Determine SCD2 capability upfront so we include required columns in
    # the single product load below (avoids extra parquet opens later).
    _prod_has_scd2 = (
        "ProductID" in _prod_schema
        and "IsCurrent" in _prod_schema
        and "EffectiveStartDate" in _prod_schema
    )

    # Cached full product DataFrame — reused for SCD2 version table building
    _prod_df_full = None

    if active_product_np is not None:
        product_np = active_product_np
        active_keys = np.asarray(product_np[:, 0], dtype=np.int32)

        # Single load: Brand + optional SubcategoryKey + SCD2 columns (one parquet open)
        _prod_cols = ["ProductKey"]
        if _has_brand_col:
            _prod_cols.append("Brand")
        if _has_color_col:
            _prod_cols.append("Color")
        if _need_subcat:
            _prod_cols.append("SubcategoryKey")
        # Include SCD2 columns so we can reuse this DataFrame later
        if _prod_has_scd2:
            for _sc in ("ProductID", "IsCurrent"):
                if _sc not in _prod_cols:
                    _prod_cols.append(_sc)

        try:
            _prod_df = load_parquet_df(products_path, _prod_cols)
            # Keep the full DF for SCD2 use before dedup
            if _prod_has_scd2:
                _prod_df_full = _prod_df
            _prod_df_dedup = _prod_df.drop_duplicates("ProductKey", keep="first")
            _prod_keys = _prod_df_dedup["ProductKey"].to_numpy(dtype=np.int32)

            # Sorted-key lookup (avoids pandas reindex float64 promotion)
            _sort_idx = np.argsort(_prod_keys)
            _sorted_keys = _prod_keys[_sort_idx]
            _pos = np.clip(np.searchsorted(_sorted_keys, active_keys), 0, max(len(_sorted_keys) - 1, 0))
            _found = _sorted_keys[_pos] == active_keys

            if _has_brand_col:
                _brand_values = (
                    _prod_df_dedup["Brand"].fillna("Unknown").astype(str).to_numpy()
                )
                product_brand_by_pool = np.full(
                    len(active_keys), "Unknown", dtype=object,
                )
                product_brand_by_pool[_found] = _brand_values[_sort_idx][_pos[_found]]

            if _has_color_col:
                _color_values = (
                    _prod_df_dedup["Color"].fillna("Unknown").astype(str).to_numpy()
                )
                product_color_by_pool = np.full(
                    len(active_keys), "Unknown", dtype=object,
                )
                product_color_by_pool[_found] = _color_values[_sort_idx][_pos[_found]]

            if _need_subcat and "SubcategoryKey" in _prod_df_dedup.columns:
                subcat_vals = _prod_df_dedup["SubcategoryKey"].to_numpy(dtype=np.int32)
                sc = np.zeros(len(active_keys), dtype=np.int32)
                sc[_found] = subcat_vals[_sort_idx][_pos[_found]]
                product_subcat_key = sc

            del _prod_df_dedup

        except (KeyError, ValueError, TypeError, OSError) as exc:
            raise SalesError(
                f"Could not read product attributes from products.parquet "
                f"({type(exc).__name__}: {exc})"
            ) from exc

    else:
        # Full product path — single load with all needed columns
        _prod_cols = ["ProductKey", "ListPrice", "UnitCost"]
        if _has_brand_col:
            _prod_cols.append("Brand")
        if _has_color_col:
            _prod_cols.append("Color")
        if _need_subcat:
            _prod_cols.append("SubcategoryKey")
        # SCD2: load IsCurrent + ProductID to reuse for version table building
        if "IsCurrent" in _prod_schema:
            _prod_cols.append("IsCurrent")
        if _prod_has_scd2 and "ProductID" in _prod_schema:
            _prod_cols.append("ProductID")

        prod_df = load_parquet_df(products_path, _prod_cols)
        # Keep the full DF for SCD2 use before filtering
        if _prod_has_scd2:
            _prod_df_full = prod_df
        # SCD2: only use current version rows for the product pool
        if "IsCurrent" in prod_df.columns:
            prod_df = prod_df[prod_df["IsCurrent"] == 1].copy()
            prod_df = prod_df.drop(columns=["IsCurrent"], errors="ignore")
        if "ProductID" in prod_df.columns:
            prod_df = prod_df.drop(columns=["ProductID"], errors="ignore")
        prod_df["ProductKey"] = pd.to_numeric(prod_df["ProductKey"], errors="coerce")
        prod_df["ListPrice"] = pd.to_numeric(prod_df["ListPrice"], errors="coerce")
        prod_df["UnitCost"] = pd.to_numeric(prod_df["UnitCost"], errors="coerce")
        prod_df = prod_df.dropna(subset=["ProductKey", "ListPrice", "UnitCost"])
        prod_df["ProductKey"] = prod_df["ProductKey"].astype("int32", copy=False)

        product_np = np.column_stack([
            prod_df["ProductKey"].to_numpy(dtype=np.int32, copy=False),
            prod_df["ListPrice"].to_numpy(dtype=np.float64, copy=False),
            prod_df["UnitCost"].to_numpy(dtype=np.float64, copy=False),
        ])

        if _has_brand_col:
            product_brand_by_pool = (
                prod_df["Brand"].fillna("Unknown").astype(str).to_numpy(dtype=object)
            )

        if _has_color_col:
            product_color_by_pool = (
                prod_df["Color"].fillna("Unknown").astype(str).to_numpy(dtype=object)
            )

        if _need_subcat and "SubcategoryKey" in prod_df.columns:
            product_subcat_key = prod_df["SubcategoryKey"].to_numpy(dtype=np.int32)

    product_category_key = None
    _subcat_names: dict = {}
    if product_subcat_key is not None:
        _subcat_path = parquet_folder_p / "product_subcategory.parquet"
        if _subcat_path.exists():
            try:
                _subcat_cols = ["SubcategoryKey", "CategoryKey"]
                if "Subcategory" in _pq.read_schema(str(_subcat_path)).names:
                    _subcat_cols.append("Subcategory")
                _subcat_df = load_parquet_df(
                    _subcat_path, _subcat_cols,
                ).drop_duplicates("SubcategoryKey", keep="first")
                if "Subcategory" in _subcat_df.columns:
                    _subcat_names = dict(zip(
                        _subcat_df["SubcategoryKey"].astype(int).tolist(),
                        _subcat_df["Subcategory"].astype(str).tolist(),
                    ))
                _category_by_subcat = pd.Series(
                    _subcat_df["CategoryKey"].to_numpy(dtype=np.int16),
                    index=_subcat_df["SubcategoryKey"].to_numpy(dtype=np.int32),
                )
                product_category_key = _category_by_subcat.reindex(
                    product_subcat_key,
                ).fillna(0).to_numpy(dtype=np.int16)
            except (KeyError, ValueError, TypeError, OSError) as exc:
                warn(
                    "Could not map product subcategories to categories "
                    f"({type(exc).__name__}: {exc}); organization category "
                    "preferences are disabled."
                )

    # Price-percentile score is an ordinal catalog signal in [-1, 1]. It is
    # deliberately rank-based so a few luxury outliers cannot dominate the
    # income-conditioned product preference.
    _price_series = pd.Series(np.asarray(product_np[:, 1], dtype=np.float64))
    product_price_score = (
        _price_series.rank(method="average", pct=True).to_numpy(dtype=np.float32)
        * 2.0 - 1.0
    )

    # PopularityScore + SeasonalityProfile from ProductProfile (for weighted sampling)
    product_popularity = None
    product_seasonality = None
    product_target_gender = None
    product_delivery_kind = None
    product_is_download_by_key = None
    product_return_risk_by_key = None
    product_defect_risk_by_key = None

    def _shopping():
        return build_product_shopping(
            product_subcat_key, product_category_key, _subcat_names,
            product_popularity, product_np[:, 1], product_price_score,
        )

    shopping = None
    _profile_path = parquet_folder_p / "product_profile.parquet"
    if _profile_path.exists():
        try:
            _pp_schema = set(_pq.read_schema(str(_profile_path)).names)
            _pp_cols = ["ProductKey", "PopularityScore", "SeasonalityProfile"]
            _pp_cols += [
                c for c in ("ReturnRateBase", "DefectRateBase", "TargetGender", "ShippingClass")
                if c in _pp_schema
            ]
            _pp_df = load_parquet_df(_profile_path, _pp_cols)
            _pp_df = _pp_df.drop_duplicates("ProductKey", keep="first")
            _pp_df["ProductKey"] = _pp_df["ProductKey"].astype("int32")
            active_keys = np.asarray(product_np[:, 0], dtype=np.int32)
            _pp_map_pop = pd.Series(
                _pp_df["PopularityScore"].to_numpy(dtype=np.float64),
                index=_pp_df["ProductKey"].to_numpy(dtype=np.int32),
            )
            product_popularity = _pp_map_pop.reindex(active_keys).fillna(50.0).to_numpy(dtype=np.float64)
            _pp_map_sea = pd.Series(
                _pp_df["SeasonalityProfile"].to_numpy().astype(str),
                index=_pp_df["ProductKey"].to_numpy(dtype=np.int32),
            )
            _sea_str = _pp_map_sea.reindex(active_keys).fillna("None").to_numpy().astype(str)
            # Encode as int8 so it can be shared via shared memory (avoids 8x pickle of object array)
            _SEASON_ENCODE = {"Holiday": 1, "Winter": 2, "Summer": 3, "BackToSchool": 4, "Spring": 5}
            product_seasonality = np.zeros(len(_sea_str), dtype=np.int8)
            for _sname, _scode in _SEASON_ENCODE.items():
                product_seasonality[_sea_str == _sname] = _scode
            # Warn on unmapped profiles so typos / new categories don't get
            # silently bucketed as "no seasonal boost".
            _known = set(_SEASON_ENCODE) | {"None", "nan"}
            _unknown = [s for s in np.unique(_sea_str).tolist() if s not in _known]
            if _unknown:
                warn(
                    f"Unknown SeasonalityProfile values in product_profile.parquet "
                    f"(no boost applied): {_unknown}. "
                    f"Expected one of: {sorted(_SEASON_ENCODE)}."
                )

            _by_key = _pp_df.set_index("ProductKey")
            if "TargetGender" in _by_key.columns:
                product_target_gender = (
                    _by_key["TargetGender"].reindex(active_keys).astype(str)
                    .map({"Male": 1, "Female": 2}).fillna(0).to_numpy(dtype=np.int8)
                )
            if "ShippingClass" in _by_key.columns:
                _ship = _by_key["ShippingClass"].reindex(active_keys)
                product_delivery_kind = np.where(
                    _ship.isin(HOME_DELIVERY_SHIPPING_CLASSES), 1,
                    np.where(_ship.eq(DOWNLOAD_SHIPPING_CLASS), 2, 0),
                ).astype(np.int8)
                # Every ProductKey, old versions included: downloads are rarely returned.
                _pp_keys = _pp_df["ProductKey"].to_numpy(dtype=np.int64)
                product_is_download_by_key = np.zeros(int(_pp_keys.max()) + 1, dtype=np.int8)
                product_is_download_by_key[_pp_keys] = (
                    _pp_df["ShippingClass"].eq(DOWNLOAD_SHIPPING_CLASS).to_numpy(dtype=np.int8)
                )
            shopping = _shopping()

            # ProductProfile risk fields are meaningful as relative signals, not
            # absolute probabilities: config.yaml -> returns.return_rate remains
            # the portfolio anchor. Normalize against the demand-weighted
            # active catalog so the expected multiplier is 1.0 and then publish
            # dense ProductKey lookups (including historical SCD2 keys when the
            # profile contains them).
            _risk_cfg = getattr(getattr(models_cfg, "returns", None), "product_risk", None)
            _risk_on = bool(getattr(_risk_cfg, "enabled", True))
            _risk_clip = getattr(_risk_cfg, "multiplier_clip", [0.25, 4.0])
            _risk_lo, _risk_hi = float(_risk_clip[0]), float(_risk_clip[1])
            _weights = shopping.product_base_weight

            def _dense_risk_lookup(column: str):
                if not _risk_on or column not in _pp_df.columns:
                    return None
                _series = pd.Series(
                    pd.to_numeric(_pp_df[column], errors="coerce").to_numpy(dtype=np.float64),
                    index=_pp_df["ProductKey"].to_numpy(dtype=np.int32),
                )
                _active_raw = _series.reindex(active_keys).to_numpy(dtype=np.float64)
                _valid = np.isfinite(_active_raw) & (_active_raw > 0.0)
                _fallback = (
                    float(np.average(_active_raw[_valid], weights=_weights[_valid]))
                    if _valid.any() else 1.0
                )
                _active_raw = np.where(_valid, _active_raw, _fallback)
                _anchor = float(np.average(_active_raw, weights=_weights))
                _active_mult = np.clip(_active_raw / max(_anchor, 1e-12), _risk_lo, _risk_hi)
                _renorm = float(np.average(_active_mult, weights=_weights))

                _all_raw = _series.to_numpy(dtype=np.float64)
                _all_raw = np.where(
                    np.isfinite(_all_raw) & (_all_raw > 0.0), _all_raw, _anchor,
                )
                _all_mult = np.clip(_all_raw / max(_anchor, 1e-12), _risk_lo, _risk_hi)
                _all_mult = np.clip(_all_mult / max(_renorm, 1e-12), _risk_lo, _risk_hi)
                _all_keys = _series.index.to_numpy(dtype=np.int32)
                _dense = np.ones(int(_all_keys.max()) + 1, dtype=np.float64)
                _dense[_all_keys] = _all_mult
                return _dense

            product_return_risk_by_key = _dense_risk_lookup("ReturnRateBase")
            product_defect_risk_by_key = _dense_risk_lookup("DefectRateBase")
        except (KeyError, ValueError, TypeError, OSError) as exc:
            info(f"Could not load product profile ({type(exc).__name__}: {exc}); using uniform product sampling.")
            product_popularity = None
            product_seasonality = None
            shopping = None
    if shopping is None:
        shopping = _shopping()

    # Weighted date pool (deterministic) — needed by SCD2 grid builders below
    date_pool, date_prob = build_weighted_date_pool(start_date, end_date, seed)

    # --- SCD2 product version lookup tables ---
    _product_scd2_active = False
    _product_scd2_starts = None   # (N_pool, max_ver) int64
    _product_scd2_data = None     # (N_pool, max_ver, 3) float64

    # Detect product SCD2 and build version tables (reusing _prod_df_full
    # from the single product load above — no extra parquet opens).
    if _prod_has_scd2 and _prod_df_full is not None:
        try:
            _has_history = (_prod_df_full["IsCurrent"] == 0).any()
        except (KeyError, ValueError):
            _has_history = False

        if _has_history:
            for _taxonomy_col in ("SubcategoryKey", "Brand", "Color"):
                if _taxonomy_col not in _prod_df_full.columns:
                    continue
                _taxonomy_values = (
                    _prod_df_full[_taxonomy_col]
                    .fillna("<missing>")
                    .astype(str)
                )
                _taxonomy_variants = _taxonomy_values.groupby(
                    _prod_df_full["ProductID"]
                ).nunique()
                if (_taxonomy_variants > 1).any():
                    raise SalesError(
                        "Product SCD2 history changes taxonomy for the same "
                        f"ProductID ({_taxonomy_col}); temporal product mappings "
                        "require category, brand, and color to remain invariant"
                    )
            try:
                _pid_current = _prod_df_full[_prod_df_full["IsCurrent"] == 1].drop_duplicates("ProductKey", keep="first")
                _pid_map = pd.Series(
                    _pid_current["ProductID"].to_numpy(dtype=np.int32),
                    index=_pid_current["ProductKey"].to_numpy(dtype=np.int32),
                )
                _pool_keys = np.asarray(product_np[:, 0], dtype=np.int32)
                _reindexed = _pid_map.reindex(_pool_keys)
                _unmapped = _reindexed.isna()
                if _unmapped.any():
                    info(f"Product SCD2: {int(_unmapped.sum())} pool keys have no "
                         f"IsCurrent=1 ProductID mapping; they will use current-version prices.")
                _pool_product_ids = _reindexed.fillna(-1).to_numpy(dtype=np.int32)
                del _pid_current, _pid_map, _reindexed

                _prod_result = _build_scd2_product_versions(
                    products_path, _pool_product_ids, product_np,
                )
                if _prod_result is not None:
                    _product_scd2_starts, _product_scd2_data = _prod_result
                    _product_scd2_active = True
                    info(f"Product SCD2: {_product_scd2_starts.shape[1]} max versions × "
                         f"{_product_scd2_starts.shape[0]:,} products")
            except (KeyError, ValueError, TypeError, OSError) as exc:
                info(f"Product SCD2 build failed ({type(exc).__name__}: {exc}); "
                     "using current-version prices for all months.")

    # Free the full product DataFrame now that SCD2 is built
    del _prod_df_full

    return ProductPool(
        product_np=product_np,
        product_brand_by_pool=product_brand_by_pool,
        product_color_by_pool=product_color_by_pool,
        shopping=shopping,
        product_target_gender=product_target_gender,
        product_delivery_kind=product_delivery_kind,
        product_is_download_by_key=product_is_download_by_key,
        product_popularity=product_popularity,
        product_seasonality=product_seasonality,
        product_return_risk_by_key=product_return_risk_by_key,
        product_defect_risk_by_key=product_defect_risk_by_key,
        product_category_key=product_category_key,
        date_pool=date_pool,
        date_prob=date_prob,
        product_scd2_active=_product_scd2_active,
        product_scd2_starts=_product_scd2_starts,
        product_scd2_data=_product_scd2_data,
        assortment_cfg=assortment_cfg,
    )


def _load_stores(parquet_folder_p, end_date, weight_cfg=None) -> StorePool:
    """Load store dimension arrays for the sales pool.

    ``weight_cfg`` (optional ``{by_type, revenue_class}``) enables per-store
    demand weighting: when set, a row-ordered ``store_demand_weight`` array is
    returned so the sampler can draw orders toward bigger / higher-revenue
    stores. When None, this stays None and the worker defaults it to all-ones
    (uniform) — the single sampler handles both.
    """
    _store_cols = ["StoreKey", "GeographyKey"]
    _store_path = parquet_folder_p / "stores.parquet"
    if _store_path.exists():
        _store_schema_names = set(_pq.read_schema(str(_store_path)).names)
        if "StoreType" in _store_schema_names:
            _store_cols.append("StoreType")
        if weight_cfg and "RevenueClass" in _store_schema_names:
            _store_cols.append("RevenueClass")
        if "OpeningDate" in _store_schema_names:
            _store_cols.append("OpeningDate")
        if "ClosingDate" in _store_schema_names:
            _store_cols.append("ClosingDate")
        if "RenovationStartDate" in _store_schema_names:
            _store_cols.append("RenovationStartDate")
        if "RenovationEndDate" in _store_schema_names:
            _store_cols.append("RenovationEndDate")
    store_df = load_parquet_df(_store_path, _store_cols)
    store_keys = _as_np(store_df["StoreKey"], np.int32)
    store_to_geo = dict(zip(_as_np(store_df["StoreKey"], np.int32), _as_np(store_df["GeographyKey"], np.int32)))

    store_open_month = None
    store_close_month = None
    store_open_day = None
    store_close_day = None
    _FAR_PAST_DAY = np.datetime64("1900-01-01", "D")
    _FAR_FUTURE_DAY = np.datetime64("2262-04-11", "D")
    if "OpeningDate" in store_df.columns:
        _open_dt = pd.to_datetime(store_df["OpeningDate"]).values.astype("datetime64[M]")
        store_open_month = _open_dt.astype("int64").astype(np.int64)
        _open_dt_d = pd.to_datetime(store_df["OpeningDate"]).values.astype("datetime64[D]")
        _open_nat = np.isnat(_open_dt_d)
        _open_dt_d[_open_nat] = _FAR_PAST_DAY
        store_open_day = _open_dt_d
    if "ClosingDate" in store_df.columns:
        _close_dt = pd.to_datetime(store_df["ClosingDate"]).values
        _close_nat_mask = np.isnat(_close_dt)
        _close_m = _close_dt.astype("datetime64[M]").astype("int64").astype(np.int64)
        _close_m[_close_nat_mask] = np.iinfo(np.int64).max
        store_close_month = _close_m
        _close_dt_d = _close_dt.astype("datetime64[D]")
        _close_dt_d[_close_nat_mask] = _FAR_FUTURE_DAY
        store_close_day = _close_dt_d

    store_reno_start_day = None
    store_reno_end_day = None
    if "RenovationStartDate" in store_df.columns and "RenovationEndDate" in store_df.columns:
        _rs_dt = pd.to_datetime(store_df["RenovationStartDate"]).values.astype("datetime64[D]")
        _re_dt = pd.to_datetime(store_df["RenovationEndDate"]).values.astype("datetime64[D]")
        _rs_nat = np.isnat(_rs_dt)
        _re_nat = np.isnat(_re_dt)
        # Use sentinels that never overlap any month: start = far future, end = far past.
        _rs_dt[_rs_nat | _re_nat] = _FAR_FUTURE_DAY
        _re_dt[_rs_nat | _re_nat] = _FAR_PAST_DAY
        store_reno_start_day = _rs_dt
        store_reno_end_day = _re_dt

    store_type_map = None
    if "StoreType" in store_df.columns:
        store_type_map = dict(zip(
            store_df["StoreKey"].astype(int).tolist(),
            store_df["StoreType"].astype(str).tolist(),
        ))

    # Per-store demand weight (row-ordered, aligned with store_keys). Bigger /
    # higher-revenue stores get a larger weight so the sampler draws more orders
    # to them. Left None when unconfigured; the worker defaults it to all-ones
    # (uniform).
    store_demand_weight = None
    if weight_cfg:
        store_demand_weight = store_weights(store_df, weight_cfg)

    # Geography + currency mapping
    geo_df = load_parquet_df(parquet_folder_p / "geography.parquet", ["GeographyKey", "ISOCode"])
    currency_df = load_parquet_df(parquet_folder_p / "currency.parquet", ["CurrencyKey", "CurrencyCode"])

    geo_df = geo_df.merge(currency_df, left_on="ISOCode", right_on="CurrencyCode", how="left")
    if geo_df["CurrencyKey"].isna().any():
        n_missing = int(geo_df["CurrencyKey"].isna().sum())
        missing_isos = sorted(
            geo_df.loc[geo_df["CurrencyKey"].isna(), "ISOCode"].astype(str).unique().tolist()
        )
        raise SalesError(
            f"{n_missing} geography row(s) have no matching CurrencyKey for "
            f"ISOCode(s) {missing_isos}. Regenerate Geography, Currency, ExchangeRates, "
            "and Stores together; local currencies must never silently fall back."
        )

    geo_to_currency = dict(zip(_as_np(geo_df["GeographyKey"], np.int32), _as_np(geo_df["CurrencyKey"], np.int32)))

    return StorePool(
        store_keys=store_keys,
        store_to_geo=store_to_geo,
        store_open_month=store_open_month,
        store_close_month=store_close_month,
        store_open_day=store_open_day,
        store_close_day=store_close_day,
        store_reno_start_day=store_reno_start_day,
        store_reno_end_day=store_reno_end_day,
        store_type_map=store_type_map,
        store_demand_weight=store_demand_weight,
        geo_to_currency=geo_to_currency,
    )


def _load_promotions(parquet_folder_p, promo_df=None) -> PromoPool:
    """Load promotion arrays and the category-scope bridge for the sales pool."""
    from src.dimensions.promotions import PROMOTION_SCOPE_FILE

    if promo_df is None:
        promo_df = load_parquet_df(parquet_folder_p / "promotions.parquet")
    scope_path = parquet_folder_p / PROMOTION_SCOPE_FILE
    if not scope_path.exists():
        raise SalesError(
            f"{PROMOTION_SCOPE_FILE} is missing; regenerate dimensions "
            "(--regen-dimensions promotions)"
        )
    scope_bridge = load_parquet_df(scope_path)

    if promo_df.empty:
        return PromoPool(
            promo_df=promo_df,
            promo_keys_all=np.array([], dtype=np.int32),
            promo_start_all=np.array([], dtype="datetime64[D]"),
            promo_end_all=np.array([], dtype="datetime64[D]"),
            promo_discount_pct_all=np.array([], dtype=np.float64),
            promo_audience_group=np.array([], dtype=np.int8),
            promo_scope_bridge=scope_bridge,
        )

    promo_start = _normalize_dt_any(promo_df["StartDate"])
    promo_end = _normalize_dt_any(promo_df["EndDate"])

    promo_keys_all = _as_np(promo_df["PromotionKey"], np.int32)
    promo_start_all = _as_np(promo_start, "datetime64[D]")
    promo_end_all = _as_np(promo_end, "datetime64[D]")
    promo_discount_pct_all = np.clip(
        pd.to_numeric(promo_df.get("DiscountPct", 0.0), errors="coerce")
        .fillna(0.0).to_numpy(dtype=np.float64),
        0.0, 1.0,
    )

    # Audience encoding aligned with promo_keys_all: 0=general, 1=loyalty,
    # 2=new customer. PromotionType is a stable dimension contract.
    promo_audience_group = np.zeros(len(promo_df), dtype=np.int8)
    if "PromotionType" in promo_df.columns:
        _ptype = promo_df["PromotionType"].astype(str).to_numpy()
        promo_audience_group[_ptype == "Loyalty Exclusive"] = 1
        promo_audience_group[_ptype == "New Customer"] = 2

    return PromoPool(
        promo_df=promo_df,
        promo_keys_all=promo_keys_all,
        promo_start_all=promo_start_all,
        promo_end_all=promo_end_all,
        promo_discount_pct_all=promo_discount_pct_all,
        promo_audience_group=promo_audience_group,
        promo_scope_bridge=scope_bridge,
    )


def _build_promo_rules(promos, product_category_key, models_cfg) -> dict:
    """Per-promotion arrays for the order assignment (aligned to promo_keys_all).

    Returns worker_cfg fields: ``promo_precedence``, ``promo_tier``,
    ``promo_redeem_prob``, ``promo_min_units``, ``promo_min_lines`` and
    ``promo_scope_ok`` (a category x promotion boolean matrix; a promotion
    without bridge rows covers every category).
    """
    from src.defaults import PROMOTION_PLANNED_TIERS

    rules = models_cfg.get("promotions", None) if models_cfg is not None else None
    precedence = str(rules.get("precedence", "tiers")) if rules is not None else "tiers"
    red = rules.get("redemption", None) if rules is not None else None
    cond = rules.get("order_conditions", None) if rules is not None else None
    red_loyalty = float(red.get("loyalty", 0.5)) if red is not None else 0.5
    red_new = float(red.get("new_customer", 0.7)) if red is not None else 0.7
    vol_units = int(cond.get("volume_min_units", 10)) if cond is not None else 10
    bundle_lines = int(cond.get("bundle_min_lines", 2)) if cond is not None else 2

    promo_df = promos.promo_df
    n = int(len(promos.promo_keys_all))
    ptype = (
        promo_df["PromotionType"].astype(str).to_numpy()
        if n and "PromotionType" in promo_df.columns else np.array([""] * n, dtype=object)
    )
    tier = np.array([PROMOTION_PLANNED_TIERS.get(t, 1) for t in ptype], dtype=np.int16)
    redeem = np.ones(n, dtype=np.float64)
    redeem[ptype == "Loyalty Exclusive"] = red_loyalty
    redeem[ptype == "New Customer"] = red_new
    min_units = np.zeros(n, dtype=np.int32)
    min_units[ptype == "Volume Discount"] = vol_units
    min_lines = np.zeros(n, dtype=np.int32)
    min_lines[ptype == "Bundle Deal"] = bundle_lines

    scope_ok = None
    bridge = promos.promo_scope_bridge
    if bridge is not None and len(bridge) > 0:
        if product_category_key is None:
            raise SalesError(
                "Promotion category scope needs product CategoryKey "
                "(products.SubcategoryKey and product_subcategory.parquet)"
            )
        b_keys = bridge["PromotionKey"].to_numpy(dtype=np.int64)
        b_cats = bridge["CategoryKey"].to_numpy(dtype=np.int64)
        n_cat = int(max(int(np.max(product_category_key)), int(b_cats.max()))) + 1
        scope_ok = np.ones((n_cat, n), dtype=bool)
        col_by_key = {int(k): i for i, k in enumerate(np.asarray(promos.promo_keys_all))}
        cols = np.array([col_by_key.get(int(k), -1) for k in b_keys], dtype=np.int64)
        if (cols < 0).any():
            raise SalesError("promotion_category_scope has PromotionKeys missing from promotions")
        scoped = np.unique(cols)
        scope_ok[:, scoped] = False
        scope_ok[b_cats, cols] = True

    return {
        "promo_precedence": precedence,
        "promo_tier": tier,
        "promo_redeem_prob": redeem,
        "promo_min_units": min_units,
        "promo_min_lines": min_lines,
        "promo_scope_ok": scope_ok,
    }


def _compute_promo_salience(promo_df, promo_keys_all, models_cfg):
    """Per-promo selection weight for promo-salience weighting.

    ``salience[i] = exp(beta * DiscountPct_i) * type_weights[PromotionType_i]``,
    aligned to ``promo_keys_all`` (``promo_df`` is in the same row order). Returns
    ``None`` — so ``apply_promotions`` falls back to a uniform draw — when the
    feature is disabled or the required columns are absent.
    """
    if models_cfg is None:
        return None
    sal_cfg = models_cfg.get("promotions", None)
    if sal_cfg is None or not bool(sal_cfg.get("enabled", True)):
        return None
    if promo_df is None or getattr(promo_df, "empty", True):
        return None
    n = int(len(promo_keys_all))
    if n == 0 or len(promo_df) != n or "DiscountPct" not in promo_df.columns:
        return None

    beta = float(sal_cfg.get("beta", 3.0))
    type_weights = dict(sal_cfg.get("type_weights", {}) or {})
    max_ratio = float(sal_cfg.get("max_weight_ratio", 12.0))

    disc = np.clip(promo_df["DiscountPct"].to_numpy(dtype=np.float64), 0.0, 1.0)
    disc = np.where(np.isfinite(disc), disc, 0.0)
    sal = np.exp(beta * disc)

    if type_weights and "PromotionType" in promo_df.columns:
        ptype = promo_df["PromotionType"].astype(str).to_numpy()
        tw = np.array([float(type_weights.get(t, 1.0)) for t in ptype], dtype=np.float64)
        sal = sal * np.where(np.isfinite(tw) & (tw > 0.0), tw, 1.0)

    sal = np.where(np.isfinite(sal) & (sal > 0.0), sal, 1e-9)
    if max_ratio > 1.0:
        sal = np.maximum(sal, float(sal.max()) / max_ratio)
    return sal.astype(np.float64)


def _load_employees(parquet_folder_p, cfg, end_date) -> EmployeeBridge:
    """Load employee store assignments for salesperson resolution."""
    emp_assign_path = parquet_folder_p / "employee_store_assignments.parquet"

    if not emp_assign_path.exists():
        raise FileNotFoundError(
            f"employee_store_assignments.parquet is required: {emp_assign_path}. "
            f"Run dimension generation first."
        )

    salesperson_roles = resolve_salesperson_roles(cfg)

    _esa_base_cols = [
        "EmployeeKey", "StoreKey", "StartDate", "EndDate",
        "FTE", "RoleAtStore",
    ]
    emp_assign_df = load_parquet_df(emp_assign_path, cols=_esa_base_cols)

    if "RoleAtStore" in emp_assign_df.columns:
        emp_assign_df = emp_assign_df[emp_assign_df["RoleAtStore"].isin(salesperson_roles)].copy()

    if emp_assign_df.empty:
        raise SalesError(
            f"No employee assignments with role in {salesperson_roles} found in "
            f"{emp_assign_path}. Check employees.store_assignments.primary_sales_role "
            f"and ensure the bridge has been regenerated."
        )

    end_dt = pd.to_datetime(end_date, errors="coerce").normalize()

    start_dt = pd.to_datetime(emp_assign_df["StartDate"], errors="coerce").dt.normalize()
    end_dt_col = pd.to_datetime(emp_assign_df["EndDate"], errors="coerce").dt.normalize()
    end_dt_col = end_dt_col.fillna(end_dt)

    _fte = _as_np(emp_assign_df["FTE"], np.float64) if "FTE" in emp_assign_df.columns else None
    return EmployeeBridge(
        employee_assign_store_key=_as_np(emp_assign_df["StoreKey"], np.int32),
        employee_assign_employee_key=_as_np(emp_assign_df["EmployeeKey"], np.int32),
        employee_assign_start_date=_as_np(start_dt, "datetime64[D]"),
        employee_assign_end_date=_as_np(end_dt_col, "datetime64[D]"),
        employee_assign_role=_as_np(emp_assign_df["RoleAtStore"].astype(str)),
        employee_assign_fte=_fte,
        salesperson_roles=salesperson_roles,
    )
