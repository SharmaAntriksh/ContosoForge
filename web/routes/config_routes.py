"""
web/routes/config_routes.py -- All /api/config/* endpoints.
"""

from __future__ import annotations

from typing import Any, Dict

import copy

import yaml
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from src.utils.config_helpers import int_or

from web.shared_state import (
    ConfigUpdate,
    _g,
    _promo_total,
    _set_promotions_total,
    normalize_config_yaml,
    cfg_to_dict,
)
import web.shared_state as _state

# Web form field -> promotions.annual_rates key. Volume and New Customer run as
# full-year programmes, so the form shows only the campaign types.
_PROMO_RATE_FIELDS = {
    "promoSeasonal": "seasonal",
    "promoClearance": "clearance",
    "promoLimited": "limited",
    "promoFlash": "flash",
    "promoLoyalty": "loyalty",
    "promoBundle": "bundle",
}

router = APIRouter(prefix="/api/config", tags=["config"])

from src.engine.config.config import _VALID_FILE_FORMATS as _VALID_FORMATS
from src.exceptions import ConfigError

_VALID_SALES_OUTPUTS = {"sales", "sales_order", "both"}


def _form_number(values: dict, field: str, converter):
    """Coerce one numeric form field and return a structured client error."""
    try:
        return converter(values[field])
    except (ValueError, TypeError, OverflowError) as exc:
        expected = "integer" if converter is int else "number"
        raise HTTPException(
            422,
            detail={
                "field": field,
                "message": f"Expected an {expected} value.",
            },
        ) from exc


def _partition_enabled(sales) -> bool:
    # Delta output is partitioned unless the config says otherwise.
    if "partition_enabled" not in sales.model_fields_set:
        return True
    return bool(sales.partition_enabled)


def _set_partition_enabled(sales, enabled: bool) -> None:
    """Set the flat keys a run reads, and keep the nested block in step."""
    nested = dict(sales.partitioning or {})
    columns = sales.partition_cols or nested.get("columns") or ["Year", "Month"]
    sales.partition_enabled = enabled
    sales.partition_cols = list(columns) if enabled else []
    # Switching off keeps the column choice for switching back on.
    sales.partitioning = {**nested, "enabled": enabled, "columns": list(columns)}


def _set_product_pricing(products, v: dict) -> None:
    """Write price fields to ``pricing``, which a run reads, and to the simple
    settings, which the YAML editor shows."""
    pricing = products.pricing
    base, cost, brand = pricing["base"], pricing["cost"], pricing["brand_normalization"]
    if "valueScale" in v:
        base["value_scale"] = products.value_scale = _form_number(v, "valueScale", float)
    if "minPrice" in v:
        base["min_unit_price"] = _form_number(v, "minPrice", float)
        products.price_range = [base["min_unit_price"], products.price_range[1]]
    if "maxPrice" in v:
        base["max_unit_price"] = _form_number(v, "maxPrice", float)
        products.price_range = [products.price_range[0], base["max_unit_price"]]
    if "marginMin" in v:
        cost["min_margin_pct"] = _form_number(v, "marginMin", float)
        products.margin_range = [cost["min_margin_pct"], products.margin_range[1]]
    if "marginMax" in v:
        cost["max_margin_pct"] = _form_number(v, "marginMax", float)
        products.margin_range = [products.margin_range[0], cost["max_margin_pct"]]
    if "brandNormalize" in v:
        brand["enabled"] = products.brand_normalize = bool(v["brandNormalize"])
    if "brandNormalizeAlpha" in v:
        brand["alpha"] = products.brand_normalize_alpha = _form_number(v, "brandNormalizeAlpha", float)


class ConfigYamlUpdate(BaseModel):
    yaml_text: str


# ---------------------------------------------------------------------------
# GET /api/config -- flat shape for the frontend
# ---------------------------------------------------------------------------

@router.get("")
def get_config():
    with _state._cfg_lock:
        cfg = copy.deepcopy(_state.require_config())
    defaults = _g(cfg, "defaults", "dates", default={})
    sales = _g(cfg, "sales", default={})
    cust = _g(cfg, "customers", default={})
    stores = _g(cfg, "stores", default={})
    prods = _g(cfg, "products", default={})
    promos = _g(cfg, "promotions", default={})
    pricing = _g(cfg, "products", "pricing", "base", default={})
    returns = _g(cfg, "returns", default={})
    dates_cfg = _g(cfg, "dates", default={})
    include = _g(dates_cfg, "include", default={})
    wf = _g(include, "weekly_fiscal", default={})
    if isinstance(wf, bool):
        wf = {"enabled": wf}

    # Extra sections
    wl = _g(cfg, "wishlists", default={})
    cc = _g(cfg, "complaints", default={})
    sub = _g(cfg, "subscriptions", default={})
    emp = _g(cfg, "employees", default={})
    er = _g(cfg, "exchange_rates", default={})
    budget = _g(cfg, "budget", default={})
    inv = _g(cfg, "inventory", default={})
    cost = _g(cfg, "products", "pricing", "cost", default={})
    brand_norm = _g(cfg, "products", "pricing", "brand_normalization", default={})
    return {
        # Global
        "seed": int_or(_g(cfg, "defaults", "seed", default=42), 42),
        # Output
        "format": str(getattr(sales, "file_format", "parquet")),
        "salesOutput": str(getattr(sales, "sales_output", "sales")),
        "compression": str(_g(sales, "compression", default="snappy")),
        "rowGroupSize": int(_g(sales, "row_group_size", default=1000000)),
        "mergeParquet": bool(getattr(sales, "merge_parquet", True)),
        "partitionEnabled": _partition_enabled(sales),
        "maxLinesPerOrder": int(getattr(sales, "max_lines_per_order", 5)),
        "salesOptimize": bool(getattr(sales, "sort_merged_parquet", False)),
        "qualityReport": bool(getattr(sales, "quality_report", True)),
        # Dates
        "startDate": str(_g(defaults, "start", default="2023-01-01")),
        "endDate": str(_g(defaults, "end", default="2026-12-31")),
        "fiscalMonthOffset": int(dates_cfg.fiscal_start_month),
        "asOfDate": str(_g(dates_cfg, "as_of_date", default="") or ""),
        "includeCalendar": True,
        "includeIso": bool(_g(include, "iso", default=False)),
        "includeFiscal": bool(_g(include, "fiscal", default=True)),
        "includeWeeklyFiscal": bool(_g(wf, "enabled", default=False)),
        "wfFirstDay": int(_g(wf, "first_day_of_week", default=0)),
        "wfWeeklyType": str(_g(wf, "weekly_type", default="Last")),
        "wfQuarterType": str(_g(wf, "quarter_week_type", default="445")),
        "wfTypeStartFiscalYear": int(_g(wf, "type_start_fiscal_year", default=1)),
        # Volume
        "salesRows": int(getattr(sales, "total_rows", 100000)),
        "chunkSize": int(getattr(sales, "chunk_size", 200000)),
        "workers": int(getattr(sales, "workers", 0) or 0),
        # Dimensions
        "customers": int_or(getattr(cust, "total_customers", 10000), 10000),
        "stores": int_or(getattr(stores, "num_stores", 100), 100),
        "products": int_or(getattr(prods, "num_products", 5000), 5000),
        "productCatalog": str(getattr(prods, "catalog", "all")),
        "promotions": _promo_total(promos),
        # Customers detail
        "pctIndia": float(getattr(cust, "pct_india", 10)),
        "pctUs": float(getattr(cust, "pct_us", 51)),
        "pctEu": float(getattr(cust, "pct_eu", 39)),
        "pctAsia": float(getattr(cust, "pct_asia", 0)),
        "pctOrg": float(getattr(cust, "pct_org", 10)),
        "customerActiveRatio": float(getattr(cust, "active_ratio", 0.90)),
        # None: the trend decides. The form posts every value back, so a number
        # here would replace the share of the trend.
        "firstYearPct": getattr(cust, "first_year_pct", None),
        "householdPct": float(_hhp if (_hhp := getattr(cust, "household_pct", None)) is not None else 0.35),
        # Customers SCD2
        "custScd2Enabled": bool(getattr(getattr(cust, "scd2", None), "enabled", False)),
        "custScd2ChangeRate": float(getattr(getattr(cust, "scd2", None), "change_rate", 0.15)),
        "custScd2MaxVersions": int(getattr(getattr(cust, "scd2", None), "max_versions", 4)),
        # Products detail (pricing/cost/brand_norm are plain dicts from products.pricing)
        "valueScale": float(_g(pricing, "value_scale", default=1.0)),
        "minPrice": float(_g(pricing, "min_unit_price", default=0.99)),
        "maxPrice": float(_g(pricing, "max_unit_price", default=5500)),
        "productActiveRatio": float(getattr(prods, "active_ratio", 0.94)),
        "marginMin": float(_g(cost, "min_margin_pct", default=0.20)),
        "marginMax": float(_g(cost, "max_margin_pct", default=0.35)),
        "brandNormalize": bool(_g(brand_norm, "enabled", default=False)),
        "brandNormalizeAlpha": float(_g(brand_norm, "alpha", default=0.35)),
        # Products SCD2
        "prodScd2Enabled": bool(getattr(getattr(prods, "scd2", None), "enabled", False)),
        "prodScd2RevisionFreq": int(getattr(getattr(prods, "scd2", None), "revision_frequency", 12)),
        "prodScd2PriceDrift": float(getattr(getattr(prods, "scd2", None), "price_drift", 0.05)),
        "prodScd2MaxVersions": int(getattr(getattr(prods, "scd2", None), "max_versions", 4)),
        # Returns
        "returnsEnabled": bool(getattr(returns, "enabled", True)),
        "returnRate": float(getattr(returns, "return_rate", 0.03)),
        "returnMinDays": int(getattr(returns, "min_days_after_sale", 1)),
        "returnMaxDays": int(getattr(returns, "max_days_after_sale", 60)),
        # Promotions
        "promoNewCustWindow": int(_g(promos, "new_customer_window_months", default=3)),
        # Campaign promotions per year by type (promotions.annual_rates).
        **{field: float(getattr(promos.annual_rates, key)) for field, key in _PROMO_RATE_FIELDS.items()},
        # Subscriptions
        # Wishlists
        "wlEnabled": bool(getattr(wl, "enabled", False)),
        "wlParticipationRate": float(getattr(wl, "participation_rate", 0.35)),
        "wlAvgItems": float(getattr(wl, "avg_items", 3.5)),
        "wlMaxItems": int(getattr(wl, "max_items", 20)),
        "wlPreBrowseDays": int(getattr(wl, "pre_browse_days", 90)),
        "wlAffinityStrength": float(getattr(wl, "affinity_strength", 0.6)),
        "wlConversionRate": float(getattr(wl, "conversion_rate", 0.30)),
        "wlSeed": int_or(getattr(wl, "seed", 500), 500),
        # Complaints
        "ccEnabled": bool(getattr(cc, "enabled", False)),
        "ccComplaintRate": float(getattr(cc, "complaint_rate", 0.03)),
        "ccRepeatComplaintRate": float(getattr(cc, "repeat_complaint_rate", 0.15)),
        "ccMaxComplaints": int(getattr(cc, "max_complaints", 5)),
        "ccResolutionRate": float(getattr(cc, "resolution_rate", 0.85)),
        "ccEscalationRate": float(getattr(cc, "escalation_rate", 0.10)),
        "ccAvgResponseDays": int(getattr(cc, "avg_response_days", 5)),
        "ccMaxResponseDays": int(getattr(cc, "max_response_days", 30)),
        "ccSeed": int_or(getattr(cc, "seed", 600), 600),
        # Subscriptions
        "subEnabled": bool(getattr(sub, "enabled", False)),
        "subGenerateBridge": bool(getattr(sub, "generate_bridge", False)),
        "subParticipationRate": float(getattr(sub, "participation_rate", 0.65)),
        "subAvgSubscriptions": float(getattr(sub, "avg_subscriptions_per_customer", 1.5)),
        "subMaxSubscriptions": int(getattr(sub, "max_subscriptions", 5)),
        "subChurnRate": float(getattr(sub, "churn_rate", 0.25)),
        "subTrialRate": float(getattr(sub, "trial_rate", 0.30)),
        "subTrialConversionRate": float(getattr(sub, "trial_conversion_rate", 0.85)),
        "subTrialDays": int(getattr(sub, "trial_days", 14)),
        "subSeed": int_or(getattr(sub, "seed", 700), 700),
        # Stores detail
        "storeEnsureIsoCoverage": bool(getattr(stores, "ensure_iso_coverage", True)),
        "storeOpeningStart": str(_g(stores, "opening", "start", default="2018-01-01")),
        "storeOpeningEnd": str(_g(stores, "opening", "end", default="2025-12-31")),
        "storeClosingEnd": str(getattr(stores, "closing_end", "2028-12-31")),
        "storeAssortmentEnabled": bool(_g(stores, "assortment", "enabled", default=True)),
        "storeOnlineStores": int_or(getattr(stores, "online_stores", None), 0),
        "storeClosingEnabled": bool(_g(stores, "closing", "enabled", default=True)),
        "storeCloseShare": float(_g(stores, "closing", "close_share", default=0.10)),
        "storeStaffingRanges": dict(getattr(stores, "staffing_ranges", None) or {}),
        "storeRegionWeights": dict(getattr(stores, "region_weights", None) or {}),
        # Employees
        "employeeEmailDomain": str(_g(emp, "hr", "email_domain", default="contoso.com")),
        "transfersEnabled": bool(_g(emp, "transfers", "enabled", default=False)),
        "transfersAnnualRate": float(_g(emp, "transfers", "annual_rate", default=0.05)),
        "transfersMinTenureMonths": int(_g(emp, "transfers", "min_tenure_months", default=6)),
        "transfersSameRegionPref": float(_g(emp, "transfers", "same_region_pref", default=0.70)),
        # Exchange Rates
        "erFromCurrencies": list(getattr(er, "from_currencies", ["USD"])),
        "erToCurrencies": list(getattr(er, "to_currencies", ["CAD", "GBP", "EUR", "INR", "AUD", "CNY", "JPY"])),
        "erBaseCurrency": str(getattr(er, "base_currency", "USD")),
        "erFutureDrift": float(getattr(er, "future_annual_drift", 0.02)),
        "erIncludeMonthly": bool(getattr(er, "include_monthly", True)),
        # Budget detail
        "budgetEnabled": bool(getattr(budget, "enabled", True)),
        "budgetDefaultGrowth": float(getattr(budget, "default_backcast_growth", 0.05)),
        # Inventory detail
        "inventoryEnabled": bool(getattr(inv, "enabled", True)),
        "inventoryGrain": str(getattr(inv, "grain", "monthly")),
        "inventoryShrinkageEnabled": bool(_g(inv, "shrinkage", "enabled", default=True)),
        "inventoryShrinkageRate": float(_g(inv, "shrinkage", "rate", default=0.02)),
    }


# ---------------------------------------------------------------------------
# POST /api/config -- apply partial updates from frontend
# ---------------------------------------------------------------------------

@router.post("")
def update_config(body: ConfigUpdate):
    with _state._cfg_lock:
        cfg = copy.deepcopy(_state.require_config())
        v = body.values

        # Ensure nested sub-models exist (Pydantic models have defaults,
        # but products.pricing is Optional[Dict] and geography may be None).
        if cfg.products.pricing is None:
            cfg.products.pricing = {}
        cfg.products.pricing.setdefault("base", {})
        cfg.products.pricing.setdefault("cost", {})
        cfg.products.pricing.setdefault("brand_normalization", {})
        if cfg.dates.include.weekly_fiscal is None:
            from src.engine.config.config_schema import WeeklyFiscalConfig
            cfg.dates.include.weekly_fiscal = WeeklyFiscalConfig()

        # Global
        if "seed" in v: cfg.defaults.seed = _form_number(v, "seed", int)

        # Output
        if "format" in v:
            fmt = str(v["format"]).strip().lower()
            if fmt not in _VALID_FORMATS:
                raise HTTPException(400, f"Invalid format: {fmt}. Must be one of {sorted(_VALID_FORMATS)}")
            cfg.sales.file_format = fmt
        if "salesOutput" in v:
            so = str(v["salesOutput"]).strip().lower()
            if so not in _VALID_SALES_OUTPUTS:
                raise HTTPException(400, f"Invalid salesOutput: {so}. Must be one of {sorted(_VALID_SALES_OUTPUTS)}")
            cfg.sales.sales_output = so
        if "compression" in v: cfg.sales.compression = v["compression"]
        if "rowGroupSize" in v: cfg.sales.row_group_size = _form_number(v, "rowGroupSize", int)
        if "mergeParquet" in v: cfg.sales.merge_parquet = bool(v["mergeParquet"])
        if "partitionEnabled" in v:
            _set_partition_enabled(cfg.sales, bool(v["partitionEnabled"]))
        if "maxLinesPerOrder" in v: cfg.sales.max_lines_per_order = _form_number(v, "maxLinesPerOrder", int)
        if "salesOptimize" in v: cfg.sales.sort_merged_parquet = bool(v["salesOptimize"])
        if "qualityReport" in v: cfg.sales.quality_report = bool(v["qualityReport"])

        # Dates
        if "startDate" in v: cfg.defaults.dates.start = v["startDate"]
        if "endDate" in v: cfg.defaults.dates.end = v["endDate"]
        if "fiscalMonthOffset" in v: cfg.dates.fiscal_start_month = _form_number(v, "fiscalMonthOffset", int)
        if "asOfDate" in v: cfg.dates.as_of_date = v["asOfDate"] or None
        if "includeIso" in v: cfg.dates.include.iso = bool(v["includeIso"])
        if "includeFiscal" in v: cfg.dates.include.fiscal = bool(v["includeFiscal"])
        if "includeWeeklyFiscal" in v:
            wf = cfg.dates.include.weekly_fiscal
            if not hasattr(wf, "enabled"):
                from src.engine.config.config_schema import WeeklyFiscalConfig
                cfg.dates.include.weekly_fiscal = WeeklyFiscalConfig(enabled=bool(v["includeWeeklyFiscal"]))
            else:
                cfg.dates.include.weekly_fiscal.enabled = bool(v["includeWeeklyFiscal"])
        if "wfFirstDay" in v: cfg.dates.include.weekly_fiscal.first_day_of_week = _form_number(v, "wfFirstDay", int)
        if "wfWeeklyType" in v: cfg.dates.include.weekly_fiscal.weekly_type = v["wfWeeklyType"]
        if "wfQuarterType" in v: cfg.dates.include.weekly_fiscal.quarter_week_type = v["wfQuarterType"]
        if "wfTypeStartFiscalYear" in v: cfg.dates.include.weekly_fiscal.type_start_fiscal_year = _form_number(v, "wfTypeStartFiscalYear", int)

        # Volume
        if "salesRows" in v: cfg.sales.total_rows = _form_number(v, "salesRows", int)
        if "chunkSize" in v: cfg.sales.chunk_size = _form_number(v, "chunkSize", int)
        if "workers" in v: cfg.sales.workers = _form_number(v, "workers", int)

        # Dimensions
        if "customers" in v: cfg.customers.total_customers = _form_number(v, "customers", int)
        if "stores" in v: cfg.stores.num_stores = _form_number(v, "stores", int)
        if "products" in v: cfg.products.num_products = _form_number(v, "products", int)
        if "productCatalog" in v:
            catalog = str(v["productCatalog"]).strip().lower()
            if catalog not in {"contoso", "synthetic", "all"}:
                raise HTTPException(
                    400,
                    "Invalid productCatalog. Must be contoso, synthetic, or all.",
                )
            cfg.products.catalog = catalog
        if "promotions" in v: _set_promotions_total(cfg.promotions, _form_number(v, "promotions", float))

        # Customers detail
        if "pctIndia" in v: cfg.customers.pct_india = _form_number(v, "pctIndia", float)
        if "pctUs" in v: cfg.customers.pct_us = _form_number(v, "pctUs", float)
        if "pctEu" in v: cfg.customers.pct_eu = _form_number(v, "pctEu", float)
        if "pctAsia" in v: cfg.customers.pct_asia = _form_number(v, "pctAsia", float)
        if "pctOrg" in v: cfg.customers.pct_org = _form_number(v, "pctOrg", float)
        if "customerActiveRatio" in v: cfg.customers.active_ratio = _form_number(v, "customerActiveRatio", float)
        if "firstYearPct" in v:
            cfg.customers.first_year_pct = (
                None if v["firstYearPct"] is None else _form_number(v, "firstYearPct", float))
        if "householdPct" in v: cfg.customers.household_pct = _form_number(v, "householdPct", float)

        # Customers SCD2
        if any(k.startswith("custScd2") for k in v):
            if cfg.customers.scd2 is None:
                from src.engine.config.config_schema import CustomersSCD2Config
                cfg.customers.scd2 = CustomersSCD2Config()
            if "custScd2Enabled" in v: cfg.customers.scd2.enabled = bool(v["custScd2Enabled"])
            if "custScd2ChangeRate" in v: cfg.customers.scd2.change_rate = _form_number(v, "custScd2ChangeRate", float)
            if "custScd2MaxVersions" in v: cfg.customers.scd2.max_versions = _form_number(v, "custScd2MaxVersions", int)

        # Products detail
        if "productActiveRatio" in v: cfg.products.active_ratio = _form_number(v, "productActiveRatio", float)
        _set_product_pricing(cfg.products, v)

        # Products SCD2
        if any(k.startswith("prodScd2") for k in v):
            if cfg.products.scd2 is None:
                from src.engine.config.config_schema import ProductsSCD2Config
                cfg.products.scd2 = ProductsSCD2Config()
            if "prodScd2Enabled" in v: cfg.products.scd2.enabled = bool(v["prodScd2Enabled"])
            if "prodScd2RevisionFreq" in v: cfg.products.scd2.revision_frequency = _form_number(v, "prodScd2RevisionFreq", int)
            if "prodScd2PriceDrift" in v: cfg.products.scd2.price_drift = _form_number(v, "prodScd2PriceDrift", float)
            if "prodScd2MaxVersions" in v: cfg.products.scd2.max_versions = _form_number(v, "prodScd2MaxVersions", int)

        # Returns
        if "returnsEnabled" in v: cfg.returns.enabled = bool(v["returnsEnabled"])
        if "returnRate" in v: cfg.returns.return_rate = _form_number(v, "returnRate", float)
        if "returnMinDays" in v: cfg.returns.min_days_after_sale = _form_number(v, "returnMinDays", int)
        if "returnMaxDays" in v: cfg.returns.max_days_after_sale = _form_number(v, "returnMaxDays", int)

        # Promotions
        if "promoNewCustWindow" in v: cfg.promotions.new_customer_window_months = _form_number(v, "promoNewCustWindow", int)
        for field, key in _PROMO_RATE_FIELDS.items():
            if field in v:
                rate = _form_number(v, field, float)
                if not 0 <= rate <= 100:
                    raise HTTPException(400, f"{field} must be between 0 and 100 promotions per year")
                setattr(cfg.promotions.annual_rates, key, rate)

        # Wishlists
        if "wlEnabled" in v: cfg.wishlists.enabled = bool(v["wlEnabled"])
        if "wlParticipationRate" in v: cfg.wishlists.participation_rate = _form_number(v, "wlParticipationRate", float)
        if "wlAvgItems" in v: cfg.wishlists.avg_items = _form_number(v, "wlAvgItems", float)
        if "wlMaxItems" in v: cfg.wishlists.max_items = _form_number(v, "wlMaxItems", int)
        if "wlPreBrowseDays" in v: cfg.wishlists.pre_browse_days = _form_number(v, "wlPreBrowseDays", int)
        if "wlAffinityStrength" in v: cfg.wishlists.affinity_strength = _form_number(v, "wlAffinityStrength", float)
        if "wlConversionRate" in v: cfg.wishlists.conversion_rate = _form_number(v, "wlConversionRate", float)
        if "wlSeed" in v: cfg.wishlists.seed = _form_number(v, "wlSeed", int)

        # Complaints
        if "ccEnabled" in v: cfg.complaints.enabled = bool(v["ccEnabled"])
        if "ccComplaintRate" in v: cfg.complaints.complaint_rate = _form_number(v, "ccComplaintRate", float)
        if "ccRepeatComplaintRate" in v: cfg.complaints.repeat_complaint_rate = _form_number(v, "ccRepeatComplaintRate", float)
        if "ccMaxComplaints" in v: cfg.complaints.max_complaints = _form_number(v, "ccMaxComplaints", int)
        if "ccResolutionRate" in v: cfg.complaints.resolution_rate = _form_number(v, "ccResolutionRate", float)
        if "ccEscalationRate" in v: cfg.complaints.escalation_rate = _form_number(v, "ccEscalationRate", float)
        if "ccAvgResponseDays" in v: cfg.complaints.avg_response_days = _form_number(v, "ccAvgResponseDays", int)
        if "ccMaxResponseDays" in v: cfg.complaints.max_response_days = _form_number(v, "ccMaxResponseDays", int)
        if "ccSeed" in v: cfg.complaints.seed = _form_number(v, "ccSeed", int)

        # Subscriptions
        if "subEnabled" in v: cfg.subscriptions.enabled = bool(v["subEnabled"])
        if "subGenerateBridge" in v: cfg.subscriptions.generate_bridge = bool(v["subGenerateBridge"])
        if "subParticipationRate" in v: cfg.subscriptions.participation_rate = _form_number(v, "subParticipationRate", float)
        if "subAvgSubscriptions" in v: cfg.subscriptions.avg_subscriptions_per_customer = _form_number(v, "subAvgSubscriptions", float)
        if "subMaxSubscriptions" in v: cfg.subscriptions.max_subscriptions = _form_number(v, "subMaxSubscriptions", int)
        if "subChurnRate" in v: cfg.subscriptions.churn_rate = _form_number(v, "subChurnRate", float)
        if "subTrialRate" in v: cfg.subscriptions.trial_rate = _form_number(v, "subTrialRate", float)
        if "subTrialConversionRate" in v: cfg.subscriptions.trial_conversion_rate = _form_number(v, "subTrialConversionRate", float)
        if "subTrialDays" in v: cfg.subscriptions.trial_days = _form_number(v, "subTrialDays", int)
        if "subSeed" in v: cfg.subscriptions.seed = _form_number(v, "subSeed", int)

        # Stores detail
        if "storeEnsureIsoCoverage" in v: cfg.stores.ensure_iso_coverage = bool(v["storeEnsureIsoCoverage"])
        if "storeOpeningStart" in v: cfg.stores.opening.start = v["storeOpeningStart"]
        if "storeOpeningEnd" in v: cfg.stores.opening.end = v["storeOpeningEnd"]
        if "storeClosingEnd" in v: cfg.stores.closing_end = v["storeClosingEnd"]
        if "storeAssortmentEnabled" in v: cfg.stores.assortment.enabled = bool(v["storeAssortmentEnabled"])
        if "storeOnlineStores" in v: cfg.stores.online_stores = _form_number(v, "storeOnlineStores", int)
        if "storeClosingEnabled" in v: cfg.stores.closing.enabled = bool(v["storeClosingEnabled"])
        if "storeCloseShare" in v: cfg.stores.closing.close_share = _form_number(v, "storeCloseShare", float)
        if "storeStaffingRanges" in v and isinstance(v["storeStaffingRanges"], dict): cfg.stores.staffing_ranges = v["storeStaffingRanges"]
        if "storeRegionWeights" in v and isinstance(v["storeRegionWeights"], dict): cfg.stores.region_weights = v["storeRegionWeights"]

        # Employees
        if "employeeEmailDomain" in v: cfg.employees.hr.email_domain = v["employeeEmailDomain"]
        if "transfersEnabled" in v: cfg.employees.transfers.enabled = bool(v["transfersEnabled"])
        if "transfersAnnualRate" in v: cfg.employees.transfers.annual_rate = _form_number(v, "transfersAnnualRate", float)
        if "transfersMinTenureMonths" in v: cfg.employees.transfers.min_tenure_months = _form_number(v, "transfersMinTenureMonths", int)
        if "transfersSameRegionPref" in v: cfg.employees.transfers.same_region_pref = _form_number(v, "transfersSameRegionPref", float)

        # Exchange Rates
        if "erFromCurrencies" in v and isinstance(v["erFromCurrencies"], list): cfg.exchange_rates.from_currencies = v["erFromCurrencies"]
        if "erToCurrencies" in v and isinstance(v["erToCurrencies"], list): cfg.exchange_rates.to_currencies = v["erToCurrencies"]
        if "erBaseCurrency" in v: cfg.exchange_rates.base_currency = v["erBaseCurrency"]
        if "erFutureDrift" in v: cfg.exchange_rates.future_annual_drift = _form_number(v, "erFutureDrift", float)
        if "erIncludeMonthly" in v: cfg.exchange_rates.include_monthly = bool(v["erIncludeMonthly"])

        # Budget detail
        if "budgetEnabled" in v: cfg.budget.enabled = bool(v["budgetEnabled"])
        if "budgetDefaultGrowth" in v: cfg.budget.default_backcast_growth = _form_number(v, "budgetDefaultGrowth", float)

        # Inventory detail
        if "inventoryEnabled" in v: cfg.inventory.enabled = bool(v["inventoryEnabled"])
        if "inventoryGrain" in v: cfg.inventory.grain = v["inventoryGrain"]
        if "inventoryShrinkageEnabled" in v: cfg.inventory.shrinkage.enabled = bool(v["inventoryShrinkageEnabled"])
        if "inventoryShrinkageRate" in v: cfg.inventory.shrinkage.rate = _form_number(v, "inventoryShrinkageRate", float)

        _state._cfg = cfg
        return {"ok": True}


@router.get("/download")
def download_config():
    with _state._cfg_lock:
        cfg = copy.deepcopy(_state.require_config())
    return cfg_to_dict(cfg)


# ---------------------------------------------------------------------------
# Config YAML editor (in-memory only, never writes to disk)
# ---------------------------------------------------------------------------

@router.get("/yaml")
def get_config_yaml():
    """Return the current in-memory config serialized as YAML text."""
    with _state._cfg_lock:
        text = yaml.safe_dump(cfg_to_dict(_state.require_config()), sort_keys=False, default_flow_style=False)
    return Response(content=text, media_type="text/plain")


@router.get("/yaml/disk")
def get_config_yaml_disk():
    """Return the original config.yaml from disk."""
    with _state._cfg_lock:
        text = _state._cfg_disk_yaml
    return Response(content=text, media_type="text/plain")


@router.post("/yaml")
def update_config_yaml(body: ConfigYamlUpdate):
    """Parse YAML, normalize, replace in-memory config. Original file untouched."""
    text = body.yaml_text
    if len(text) > 1_048_576:
        raise HTTPException(413, "YAML text exceeds 1 MB limit")
    try:
        parsed = yaml.safe_load(text)
        if not isinstance(parsed, dict):
            raise HTTPException(400, "Config YAML must be a mapping at the top level.")
    except yaml.YAMLError as e:
        raise HTTPException(400, f"Invalid YAML: {e}")

    try:
        normalized = normalize_config_yaml(parsed)
    except (ConfigError, ValueError, KeyError, TypeError, OSError) as exc:
        # ConfigError (PipelineError subclass) is the loader's "valid YAML but
        # invalid/incomplete config" signal; it is not a ValueError, so it must
        # be caught explicitly or it escapes as an unhandled 500.
        raise HTTPException(400, f"Config normalization failed: {exc}")
    with _state._cfg_lock:
        _state._cfg = normalized
    return {"ok": True}


@router.post("/yaml/reset")
def reset_config_yaml():
    """Reload config from disk, discarding in-memory edits."""
    with _state._cfg_lock:
        _state.reload_config()
    return {"ok": True}
