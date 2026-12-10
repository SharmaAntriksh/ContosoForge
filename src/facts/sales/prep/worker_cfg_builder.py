"""Worker-config and accumulator setup for the sales fact.

``_build_worker_cfg`` assembles the flat, picklable ``SalesWorkerCfg`` dict the
pool workers receive. ``_setup_accumulators`` wires up the optional streamed facts
(budget / inventory / wishlists / complaints) when enabled and available.

The optional-accumulator imports are guarded (``try/except ImportError``) so the
sales fact still runs when a secondary-fact package is absent.
``_compute_promo_salience`` is imported from ``.dimension_loaders`` (not
``sales.py``) so the import graph stays acyclic.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.utils.config_helpers import (
    bool_or as _bool_or,
    int_or as _int_or,
    str_or as _str_or,
)
from src.defaults import (
    RETURN_GIFT_SHARE,
    RETURN_GIFT_SPREAD_DAYS,
    RETURN_HOLIDAY_ORDER_WINDOW,
    RETURN_HOLIDAY_RATE_FACTOR,
    RETURN_RATE_BY_CHANNEL,
    RETURN_RATE_DOWNLOAD_FACTOR,
)
from src.utils.logging_utils import debug, info

from .dimension_loaders import _build_promo_rules, _compute_promo_salience
from ..sales_worker.returns_builder import ReturnsConfig
from .worker_cfg_schema import SalesWorkerCfg

# Budget streaming aggregation (lazy import to avoid hard dependency)
try:
    from src.facts.budget.lookups import build_budget_lookups
    from src.facts.budget.accumulator import BudgetAccumulator
    _BUDGET_AVAILABLE = True
except ImportError:
    _BUDGET_AVAILABLE = False

try:
    from src.facts.inventory.accumulator import InventoryAccumulator
    _INVENTORY_AVAILABLE = True
except ImportError:
    _INVENTORY_AVAILABLE = False

try:
    from src.facts.wishlists.accumulator import WishlistAccumulator
    _WISHLISTS_AVAILABLE = True
except ImportError:
    _WISHLISTS_AVAILABLE = False

try:
    from src.facts.complaints.accumulator import ComplaintsAccumulator
    _COMPLAINTS_AVAILABLE = True
except ImportError:
    _COMPLAINTS_AVAILABLE = False


def build_returns_policy(
    *,
    returns_enabled_effective,
    returns_rate,
    returns_min_lag_days,
    returns_max_lag_days,
    returns_reason_keys,
    returns_reason_probs,
    returns_full_line_prob,
    returns_split_rate,
    returns_max_splits,
    returns_split_min_gap,
    returns_split_max_gap,
    returns_lag_distribution,
    returns_lag_mode,
    models_cfg,
):
    """Build the base ``ReturnsConfig`` once in the coordinator (``None`` when
    returns are disabled).

    Used to be relayed as 16 loose scalars through worker_cfg -> init -> State
    and reassembled per task; now the coordinator builds the one object and
    passes it to ``_build_worker_cfg``. Fulfillment friction couples returns to
    delivery; it is read from ``models.fulfillment`` off the same ``models_cfg``
    the workers are given, so the value is byte-identical.
    """
    if not bool(returns_enabled_effective):
        return None
    _ff = models_cfg.get("fulfillment", None) if models_cfg is not None else None
    _ff_on = bool(_ff.get("enabled", False)) if _ff is not None else False
    _ret = models_cfg.get("returns", None) if models_cfg is not None else None
    _risk = _ret.get("product_risk", None) if _ret is not None else None
    _risk_on = bool(_risk.get("enabled", True)) if _risk is not None else False
    return ReturnsConfig(
        enabled=True,
        return_rate=float(returns_rate),
        min_lag_days=int(max(0, returns_min_lag_days)),
        max_lag_days=int(returns_max_lag_days),
        reason_keys=list(returns_reason_keys) if returns_reason_keys is not None else [1],
        reason_probs=list(returns_reason_probs) if returns_reason_probs is not None else [1.0],
        full_line_probability=float(returns_full_line_prob),
        split_return_rate=float(returns_split_rate),
        max_splits=int(returns_max_splits),
        split_min_gap=int(returns_split_min_gap),
        split_max_gap=int(returns_split_max_gap),
        lag_distribution=str(returns_lag_distribution),
        lag_mode=int(returns_lag_mode),
        friction_return_boost=float(_ff.get("return_prob_boost", 0.0)) if _ff_on else 0.0,
        friction_lag_shorten=float(_ff.get("return_lag_shorten", 0.0)) if _ff_on else 0.0,
        product_return_risk_strength=(
            float(_risk.get("return_rate_strength", 1.0)) if _risk_on else 0.0
        ),
        product_defect_reason_strength=(
            float(_risk.get("defect_reason_strength", 1.0)) if _risk_on else 0.0
        ),
        channel_rate_factors=tuple(RETURN_RATE_BY_CHANNEL),
        download_rate_factor=float(RETURN_RATE_DOWNLOAD_FACTOR),
        holiday_rate_factor=float(RETURN_HOLIDAY_RATE_FACTOR),
        gift_share=float(RETURN_GIFT_SHARE),
        gift_spread_days=int(RETURN_GIFT_SPREAD_DAYS),
        holiday_order_window=RETURN_HOLIDAY_ORDER_WINDOW,
    )


def _build_worker_cfg(
    cust, month_plan, temporal_mix_plan, product_temporal_mix_plan,
    prod, stores, emps, corr, promos,
    cfg, sales_cfg, output_paths, run_cfg,
    returns_policy, models_cfg,
):
    """Build the worker_cfg dict from typed containers and the run config.

    ``models_cfg`` is the (possibly demand-adjusted) models config threaded in by
    the coordinator, not read off ``State`` — the worker receives it via
    ``worker_cfg['models_cfg']`` and binds it in ``init_sales_worker``.
    """
    # Unpack the resolved run config into the local names the dict-construction
    # body below uses, so that body is unchanged. out_folder_p holds the already
    # ``str`` out_folder (the ``str()`` call further down is then a no-op).
    file_format = run_cfg.file_format
    out_folder_p = run_cfg.out_folder
    chunk_size = run_cfg.chunk_size
    total_rows = run_cfg.total_rows
    seed = run_cfg.seed
    sales_output = run_cfg.sales_output
    delta_output_folder = run_cfg.delta_output_folder
    partition_enabled = run_cfg.partition_enabled
    partition_cols = run_cfg.partition_cols
    row_group_size = run_cfg.row_group_size
    compression = run_cfg.compression
    order_id_day_stride = run_cfg.order_id_day_stride
    per_chunk_alloc = run_cfg.per_chunk_alloc
    order_id_int64 = run_cfg.order_id_int64
    total_chunks = run_cfg.total_chunks

    # Salesperson performance spread (Part 2): resolved once here so both the
    # main-process prebuild and the worker-side fallback use identical values.
    # Seed is derived from the run seed so it tracks defaults.seed / random mode.
    _sp_perf = getattr(sales_cfg, "salesperson_performance", None)
    _perf_on = bool(getattr(_sp_perf, "enabled", False)) if _sp_perf is not None else False
    _perf_spread = float(getattr(_sp_perf, "spread", 0.0)) if (_sp_perf is not None and _perf_on) else 0.0
    _perf_seed = int(seed) ^ 0x5A1E5

    worker_cfg: SalesWorkerCfg = SalesWorkerCfg(
        product_np=prod.product_np,
        product_category_id_by_pool=(
            product_temporal_mix_plan.product_category_id_by_pool
        ),
        product_brand_id_by_pool=(
            product_temporal_mix_plan.product_brand_id_by_pool
        ),
        product_color_id_by_pool=(
            product_temporal_mix_plan.product_color_id_by_pool
        ),
        product_category_factors=(
            product_temporal_mix_plan.product_category_factors
        ),
        product_brand_factors=product_temporal_mix_plan.product_brand_factors,
        product_color_factors=product_temporal_mix_plan.product_color_factors,
        store_keys=stores.store_keys,
        store_open_month=stores.store_open_month,
        store_close_month=stores.store_close_month,
        store_open_day=stores.store_open_day,
        store_close_day=stores.store_close_day,
        store_reno_start_day=stores.store_reno_start_day,
        store_reno_end_day=stores.store_reno_end_day,
        store_demand_weight=stores.store_demand_weight,
        salesperson_perf_spread=_perf_spread,
        salesperson_perf_seed=_perf_seed,
        promo_keys_all=promos.promo_keys_all,
        promo_start_all=promos.promo_start_all,
        promo_end_all=promos.promo_end_all,
        promo_discount_pct_all=promos.promo_discount_pct_all,
        promo_audience_group=promos.promo_audience_group,
        # Per-promo salience weights (None => uniform promo draw).
        promo_salience_all=_compute_promo_salience(
            promos.promo_df, promos.promo_keys_all,
            models_cfg,
        ),
        # Per-promotion assignment rules (tiers, redemption, conditions, scope).
        **_build_promo_rules(promos, prod.product_category_key, models_cfg),
        new_customer_window_months=int((getattr(cfg, "promotions", None) or {}).get("new_customer_window_months", 3)),

        customer_keys=cust.customer_keys,
        customer_is_active_in_sales=cust.is_active_in_sales,
        customer_start_month=cust.customer_start_month,
        customer_end_month=cust.customer_end_month,
        customer_base_weight=cust.customer_base_weight,
        customer_discovery_month=month_plan.customer_discovery_month,
        customer_country_id_by_pool=(
            temporal_mix_plan.customer_country_id_by_pool
        ),
        customer_gender_id_by_pool=(
            temporal_mix_plan.customer_gender_id_by_pool
        ),
        customer_country_factors=temporal_mix_plan.customer_country_factors,
        customer_gender_factors=temporal_mix_plan.customer_gender_factors,
        geo_to_customer_country_id=(
            temporal_mix_plan.geo_to_customer_country_id
        ),
        customer_first_eff_start_by_key=cust.customer_first_eff_start_by_key,
        customer_last_eff_end_by_key=cust.customer_last_eff_end_by_key,
        customer_loyalty_tier_by_key=cust.customer_loyalty_tier_by_key,
        customer_end_day_by_any_key=cust.customer_end_day_by_any_key,
        customer_gender_code_by_key=cust.customer_gender_code_by_key,
        customer_digital_access_by_key=cust.customer_digital_access_by_key,
        digital_access_shares=cust.digital_access_shares,
        customer_income_score_by_key=cust.customer_income_score_by_key,
        customer_is_organization_by_key=cust.customer_is_organization_by_key,
        customer_org_scale_score_by_key=cust.customer_org_scale_score_by_key,
        customer_org_procurement_score_by_key=cust.customer_org_procurement_score_by_key,
        customer_org_preferred_category_mask_by_key=(
            cust.customer_org_preferred_category_mask_by_key
        ),

        # Global per-month plan: tiny length-T arrays + scalars.
        sales_rows_per_month=month_plan.sales_rows_per_month,
        sales_orders_per_month=month_plan.sales_orders_per_month,
        sales_distinct_target=month_plan.sales_distinct_target,
        sales_plan_seed=int(seed),
        total_chunks=int(total_chunks),

        store_to_geo=stores.store_to_geo,
        geo_to_currency=stores.geo_to_currency,
        date_pool=prod.date_pool,
        date_prob=prod.date_prob,

        output_paths={
            "file_format": output_paths.file_format,
            "out_folder": output_paths.out_folder,
            "merged_file": output_paths.merged_file,
            "delta_output_folder": output_paths.delta_output_folder,
        },
        file_format=file_format,
        out_folder=str(out_folder_p),
        row_group_size=_int_or(row_group_size, 2_000_000),
        compression=_str_or(compression, "snappy"),

        chunk_size=int(chunk_size),
        total_rows=int(total_rows),
        order_id_day_stride=int(order_id_day_stride),
        per_chunk_alloc=int(per_chunk_alloc),
        order_id_int64=bool(order_id_int64),
        max_lines_per_order=int(getattr(sales_cfg, "max_lines_per_order", 5) or 5),

        sales_output=sales_output,
        no_discount_key=1,

        validate_header_invariants=_bool_or(
            getattr(sales_cfg, "validate_header_invariants", None), False
        ),

        delta_output_folder=delta_output_folder,

        partition_enabled=partition_enabled,
        partition_cols=partition_cols,

        models_cfg=models_cfg,

        returns_policy=returns_policy,

        seed_master=int(seed),
        employee_salesperson_seed=int(seed) + 99173,

        employee_assign_store_key=emps.employee_assign_store_key,
        employee_assign_employee_key=emps.employee_assign_employee_key,
        employee_assign_start_date=emps.employee_assign_start_date,
        employee_assign_end_date=emps.employee_assign_end_date,
        employee_assign_fte=emps.employee_assign_fte,
        employee_assign_role=emps.employee_assign_role,
        salesperson_roles=emps.salesperson_roles,

        product_popularity=prod.product_popularity,
        product_seasonality=prod.product_seasonality,
        product_return_risk_by_key=prod.product_return_risk_by_key,
        product_defect_risk_by_key=prod.product_defect_risk_by_key,
        product_target_gender=prod.product_target_gender,
        product_delivery_kind=prod.product_delivery_kind,
        product_is_download_by_key=prod.product_is_download_by_key,
        product_subcat_pos=prod.shopping.product_subcat_pos,
        product_base_weight=prod.shopping.product_base_weight,
        product_extra_units=prod.shopping.product_extra_units,
        product_price_rank=prod.shopping.product_price_rank,
        subcat_cycle_months=prod.shopping.subcat_cycle_months,
        subcat_repeat=prod.shopping.subcat_repeat,
        subcat_price_level=prod.shopping.subcat_price_level,
        subcat_category=prod.shopping.subcat_category,
        subcat_companions=prod.shopping.subcat_companions,
        product_category_key=prod.product_category_key,

        customer_geo_key=cust.customer_geo_key,
        geo_to_country_id=corr["geo_to_country_id"],
        store_to_country_id=corr["store_to_country_id"],
        store_home_weight=corr["store_home_weight"],
        store_backup_weight=corr["store_backup_weight"],
        geo_is_south=corr["geo_is_south"],
        store_is_south=corr["store_is_south"],
        store_is_online=corr["store_is_online"],
        store_channel_keys=corr["store_channel_keys"],
        channel_prob_by_store=corr["channel_prob_by_store"],
        product_channel_eligible=corr["product_channel_eligible"],
        promo_channel_group=corr["promo_channel_group"],
        promo_country_id=corr["promo_country_id"],
        channel_fulfillment_days=corr["channel_fulfillment_days"],
        _channel_to_elig_group=corr["_channel_to_elig_group"],

        product_scd2_active=prod.product_scd2_active,
        product_scd2_starts=prod.product_scd2_starts,
        product_scd2_data=prod.product_scd2_data,
        customer_scd2_active=cust.customer_scd2_active,
        customer_scd2_starts=cust.customer_scd2_starts,
        customer_scd2_keys=cust.customer_scd2_keys,
        customer_scd2_geography=cust.customer_scd2_geography,
        cust_key_to_pool_idx=cust.cust_key_to_pool_idx,
    )

    return worker_cfg


def _customer_mask(build, parquet_folder_p, cfg, label):
    """Return the customers a streamed fact keeps lines for, or None for all.

    Keeping every customer's lines only costs memory, so a mask that cannot be
    built (missing or unreadable customers) falls back to keeping all of them.
    """
    try:
        mask = build(parquet_folder_p, cfg)
    except (FileNotFoundError, OSError, KeyError, ValueError) as exc:
        info(f"{label}: keeping every customer's sales lines ({exc})")
        return None
    if isinstance(mask, tuple):
        debug(f"{label}: keeping the sales lines of the {mask[1]:,} lowest-draw buyers")
    elif mask is not None:
        debug(f"{label}: keeping the sales lines of {int(mask.sum()):,} customer keys")
    return mask


def _setup_accumulators(cfg, worker_cfg, parquet_folder_p):
    """Set up streaming accumulators for budget, inventory, wishlists, complaints."""
    # The dimensions parquet folder must reach every worker regardless of which
    # optional facts are enabled: the sales channel / time-of-day producer reads
    # channels.parquet through State.parquet_folder. Binding it only in the
    # budget-enabled branch (as this used to) silently coupled ChannelKey/TimeKey
    # fidelity to the unrelated budget toggle — with budget off the workers saw
    # no folder and fell back to the uniform core channel keys + digital hour
    # profile instead of the real channel mix.
    worker_cfg["parquet_folder"] = str(parquet_folder_p)

    budget_acc = None
    inventory_acc = None
    wishlists_acc = None
    complaints_acc = None

    # Budget
    _budget_obj = getattr(cfg, "budget", None)
    budget_cfg = _budget_obj if isinstance(_budget_obj, Mapping) else {}
    budget_enabled = _BUDGET_AVAILABLE and bool(budget_cfg.get("enabled", False))

    if budget_enabled:
        try:
            budget_lookups = build_budget_lookups(parquet_folder_p)
            worker_cfg["budget_enabled"] = True
            worker_cfg["budget_store_to_country"] = budget_lookups["budget_store_to_country"]
            worker_cfg["budget_product_to_cat"] = budget_lookups["budget_product_to_cat"]

            budget_acc = BudgetAccumulator(
                country_labels=budget_lookups["budget_country_labels"],
                category_labels=budget_lookups["budget_category_labels"],
            )
            debug("Budget streaming aggregation: enabled")
        except (KeyError, ValueError, TypeError) as exc:
            info(f"Budget streaming aggregation: disabled ({type(exc).__name__}: {exc})")
            budget_enabled = False
            budget_acc = None
            worker_cfg["budget_enabled"] = False
    else:
        worker_cfg["budget_enabled"] = False

    # Inventory
    _inv_obj = getattr(cfg, "inventory", None)
    inv_cfg = _inv_obj if isinstance(_inv_obj, Mapping) else {}
    inventory_enabled = _INVENTORY_AVAILABLE and bool(inv_cfg.get("enabled", False))

    if inventory_enabled:
        inventory_acc = InventoryAccumulator()
        worker_cfg["inventory_enabled"] = True
        _wh_stores_path = parquet_folder_p / "stores.parquet"
        if _wh_stores_path.exists():
            _wh_st = pd.read_parquet(str(_wh_stores_path), columns=["StoreKey", "WarehouseKey"])
            if "WarehouseKey" in _wh_st.columns:
                _sk = _wh_st["StoreKey"].astype(np.int32).to_numpy()
                _wk = _wh_st["WarehouseKey"].astype(np.int32).to_numpy()
                _max_sk = int(_sk.max()) + 1
                _sk_to_wk = np.full(_max_sk, -1, dtype=np.int32)
                _sk_to_wk[_sk] = _wk
                worker_cfg["inventory_store_to_warehouse"] = _sk_to_wk
        debug("Inventory streaming aggregation: enabled")
    else:
        worker_cfg["inventory_enabled"] = False

    # Wishlists
    _wl_obj = getattr(cfg, "wishlists", None)
    wishlists_enabled = _WISHLISTS_AVAILABLE and bool(getattr(_wl_obj, "enabled", False))

    if wishlists_enabled:
        from src.facts.wishlists.runner import participant_keep_mask

        wishlists_acc = WishlistAccumulator(
            keep_customers=_customer_mask(participant_keep_mask, parquet_folder_p, cfg, "wishlists"),
        )
        worker_cfg["wishlists_enabled"] = True
        debug("Wishlists streaming aggregation: enabled")
    else:
        worker_cfg["wishlists_enabled"] = False

    # Complaints
    _cc_obj = getattr(cfg, "complaints", None)
    complaints_enabled = _COMPLAINTS_AVAILABLE and bool(getattr(_cc_obj, "enabled", False))

    if complaints_enabled:
        from src.facts.complaints.runner import complainer_keep

        keep = _customer_mask(complainer_keep, parquet_folder_p, cfg, "complaints")
        complaints_acc = ComplaintsAccumulator(*(keep or ()))
        worker_cfg["complaints_enabled"] = True
        debug("Complaints streaming aggregation: enabled")
    else:
        worker_cfg["complaints_enabled"] = False

    return budget_acc, inventory_acc, wishlists_acc, complaints_acc
