"""Pydantic schema models for config.yaml and models.yaml.

Typed config models with attribute access::

    cfg = AppConfig.from_raw_dict(raw)   # validated Pydantic model
    cfg.sales.total_rows                 # attribute access
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    model_validator,
)


# =========================================================================
# Mutation mixin (write-side helpers for pipeline_runner / web overrides)
# =========================================================================

class _MutationMixin:
    """Mixin for controlled mutation of Pydantic config models.

    Provides dict-like write/mutation helpers needed by pipeline_runner
    (override injection) and the web layer (preset application).
    Read access uses standard attribute syntax: ``cfg.sales.total_rows``.
    """

    def _all_fields(self) -> Dict[str, Any]:
        """Merge __dict__ (declared fields) + __pydantic_extra__ (unknown keys)."""
        d = dict(self.__dict__)
        extra = getattr(self, "__pydantic_extra__", None)
        if extra:
            d.update(extra)
        return d

    # -- read (dict-like access for code that does cfg["key"] or cfg.get()) --

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return getattr(self, key)
        except AttributeError:
            return default

    def __contains__(self, key: str) -> bool:
        return key in self._all_fields()

    # -- write (mutation support for pipeline_runner overrides) --

    def __setitem__(self, key: str, value: Any) -> None:
        object.__setattr__(self, key, value)

    def __delitem__(self, key: str) -> None:
        try:
            object.__delattr__(self, key)
        except AttributeError:
            raise KeyError(key)

    # -- iteration (for dict(model), model_dump fallback) --

    def keys(self):
        return self._all_fields().keys()

    def items(self):
        return self._all_fields().items()

    def values(self):  # noqa: A003
        return self._all_fields().values()

    def __iter__(self):
        return iter(self._all_fields())

    def __len__(self):
        return len(self._all_fields())

    # -- dict-like mutation helpers --

    def pop(self, key: str, *args):
        """Return value for *key* and remove it from the model."""
        try:
            val = getattr(self, key)
        except AttributeError:
            if args:
                return args[0]
            raise KeyError(key)
        try:
            object.__delattr__(self, key)
        except AttributeError:
            pass
        return val

    def setdefault(self, key: str, default: Any = None) -> Any:
        """Dict-compatible setdefault: only sets when *key* is absent.

        Matches ``dict.setdefault`` semantics — a present key whose value is
        ``None`` is returned as-is and NOT overwritten with *default* (many
        config fields legitimately default to ``None``).
        """
        if key in self._all_fields():
            return getattr(self, key)
        object.__setattr__(self, key, default)
        return default

    def update(self, other: Any = None, **kwargs: Any) -> None:
        if other:
            items = other.items() if hasattr(other, "items") else other
            for k, v in items:
                object.__setattr__(self, k, v)
        for k, v in kwargs.items():
            object.__setattr__(self, k, v)

    def clear(self) -> None:
        """Remove all fields (set to None or delete extras)."""
        for key in list(self._all_fields().keys()):
            try:
                object.__delattr__(self, key)
            except AttributeError:
                pass

    def copy(self):
        """Shallow copy — delegates to Pydantic's model_copy to avoid deprecation.

        Pylance false positive (suppressed below): _MutationMixin is type-checked
        in isolation, but at runtime it is only ever mixed into a BaseModel
        subclass (_Base), so ``model_copy`` always exists. The incompatible
        ``copy`` override is reported on the _Base class declaration (suppressed
        there). See CLAUDE.md gotcha #24.
        """
        if hasattr(self, "model_copy"):
            return self.model_copy()  # pyright: ignore[reportAttributeAccessIssue]
        return self


# =========================================================================
# Base model with dict compat + permissive extras
# =========================================================================

class _Base(_MutationMixin, BaseModel):  # pyright: ignore[reportIncompatibleMethodOverride]
    model_config = ConfigDict(
        extra="forbid",         # catch typos in config keys
        populate_by_name=True,
        arbitrary_types_allowed=True,
    )


# Register _Base as a virtual Mapping so isinstance(cfg, Mapping) is True.
# This lets us replace isinstance(x, dict) guards with isinstance(x, Mapping)
# during the migration — both plain dicts and Pydantic models pass.
# (Pylance false positive on the ABCMeta.register call — _Base structurally
# satisfies Mapping via _MutationMixin's __getitem__/__iter__/__len__.)
Mapping.register(_Base)  # pyright: ignore


# =========================================================================
# Shared value checks
# =========================================================================

def _is_lenient(info: ValidationInfo) -> bool:
    """True when re-reading the config of an existing dataset (load_config lenient)."""
    return bool(info.context and info.context.get("lenient"))


def _check_rate(value: float, info: ValidationInfo) -> float:
    if not _is_lenient(info) and not 0.0 <= value <= 1.0:
        raise ValueError(f"must be between 0 and 1 (0.05 means 5%), got {value:g}")
    return value


# A share or probability written as a fraction.
Rate = Annotated[float, AfterValidator(_check_rate)]


def _one_of(*choices: str) -> AfterValidator:
    """Case-insensitive choice; stores the canonical spelling."""
    canonical = {c.lower(): c for c in choices}

    def check(value: str, info: ValidationInfo) -> str:
        match = canonical.get(value.strip().lower())
        if match is not None:
            return match
        if _is_lenient(info):
            return value
        raise ValueError(f"must be one of {', '.join(choices)}; got {value!r}")

    return AfterValidator(check)


def _int_between(low: int, high: Optional[int] = None) -> AfterValidator:
    def check(value: int, info: ValidationInfo) -> int:
        if not _is_lenient(info) and (value < low or (high is not None and value > high)):
            limit = f"at least {low}" if high is None else f"between {low} and {high}"
            raise ValueError(f"must be {limit}, got {value}")
        return value

    return AfterValidator(check)


# =========================================================================
# config.yaml — sub-models (alphabetical by section)
# =========================================================================

# -- Budget --

class BudgetScenariosConfig(_Base):
    Low: float = -0.03
    Medium: float = 0.00
    High: float = 0.05


class BudgetGrowthCapsConfig(_Base):
    high: float = 0.30
    low: float = -0.20


class BudgetWeightsConfig(_Base):
    local: float = 0.60
    category: float = 0.30
    global_: float = 0.10

    # "global" is a Python keyword; accept it from YAML via alias.
    # extra="allow" needed because model_validator renames "global" → "global_"
    model_config = ConfigDict(
        extra="allow",
        populate_by_name=True,
    )

    @model_validator(mode="before")
    @classmethod
    def _rename_global(cls, data: Any) -> Any:
        if isinstance(data, dict) and "global" in data:
            data = dict(data)
            data["global_"] = data.pop("global")
        return data


class BudgetConfig(_Base):
    enabled: bool = True
    scenarios: BudgetScenariosConfig = BudgetScenariosConfig()
    growth_caps: BudgetGrowthCapsConfig = BudgetGrowthCapsConfig()
    weights: BudgetWeightsConfig = BudgetWeightsConfig()
    default_backcast_growth: float = 0.05


# -- Customers --

class CustomersConfig(_Base):
    seed: Optional[int] = Field(default=None, ge=0)
    total_customers: Optional[int] = None
    active_ratio: float = 0.98
    profile: Optional[str] = None  # DEPRECATED: use models.macro_demand.trend
    first_year_pct: Optional[float] = None
    # Flattened from region_mix by _expand_region_mix
    pct_us: float = 0.0
    pct_eu: float = 0.0
    pct_india: float = 0.0
    pct_asia: float = 0.0
    pct_org: float = 0.0
    # Original region_mix kept for reference
    region_mix: Optional[Dict[str, float]] = None
    org_pct: Optional[float] = None
    # Injected by resolve_trend_preset
    lifecycle: Optional[Dict[str, Any]] = None
    # Customer enrichment (loyalty tiers, acquisition channels)
    enrichment: Optional[Dict[str, Any]] = None
    # Override block (seed, dates)
    override: Optional[Dict[str, Any]] = None
    # Injected by dimensions_runner
    global_dates: Optional[Any] = None
    # Household grouping: fraction of individual customers in multi-person households
    household_pct: Optional[float] = Field(default=None, ge=0, le=1)
    # SCD Type 2 settings (nested block)
    scd2: Optional["CustomersSCD2Config"] = None



# -- Dates (dimension table config) --

class WeeklyFiscalConfig(_Base):
    # Default ON: a *present* weekly_fiscal block means the user wants the 4-4-5
    # calendar, so omitting `enabled` inside it enables (matching an omitted
    # block, which is also ON). This avoids the old surprise where adding a
    # partial block — e.g. just `first_day_of_week` — silently DISABLED the
    # feature. Set `enabled: false` to turn it off. The frozen dataclass mirror in
    # weekly_fiscal.py carries the same default; the *only* place OFF is the
    # implicit choice is the direct generate_date_table(weekly_cfg=None) call.
    enabled: bool = True
    first_day_of_week: int = 0
    weekly_type: Annotated[str, _one_of("Last", "Nearest")] = "Last"
    quarter_week_type: Annotated[str, _one_of("445", "454", "544")] = "445"
    type_start_fiscal_year: int = 1


class DatesIncludeConfig(_Base):
    calendar: bool = True
    iso: bool = False
    fiscal: bool = True
    weekly_fiscal: Optional[WeeklyFiscalConfig] = None


class DatesTableConfig(_Base):
    fiscal_start_month: Annotated[int, _int_between(1, 12)] = 5
    as_of_date: Optional[str] = None
    spaced_column_names: bool = False
    # Calendar coverage beyond the final sales date for returns, complaints,
    # and their resolution dates. This extends Dates only; it does not add sales
    # demand months or extend subscriptions.
    post_sale_tail_days: int = Field(120, ge=0, le=3660)

    @model_validator(mode="before")
    @classmethod
    def _migrate_fiscal_offset(cls, data: Any) -> Any:
        """Migrate removed ``fiscal_month_offset`` to ``fiscal_start_month``."""
        if isinstance(data, dict) and "fiscal_month_offset" in data:
            data = dict(data)
            if "fiscal_start_month" not in data:
                offset = data.pop("fiscal_month_offset")
                # 0 meant "no offset": the fiscal year starts in January.
                data["fiscal_start_month"] = 1 if offset == 0 else offset
            else:
                data.pop("fiscal_month_offset")
        return data
    buffer_years: int = 1
    include: DatesIncludeConfig = DatesIncludeConfig()
    override: Optional[Dict[str, Any]] = None
    # Parquet output knobs
    parquet_compression: str = "snappy"
    parquet_compression_level: Optional[int] = None
    force_date32: bool = True
    # Injected by dimensions_runner
    global_dates: Optional[Any] = None


# -- Defaults --

class GlobalDatesConfig(_Base):
    start: str = "2021-01-01"
    end: str = "2025-12-31"


class DefaultsConfig(_Base):
    seed: int = 42
    random: bool = False
    dates: GlobalDatesConfig = GlobalDatesConfig()
    final_output: str = "./generated_datasets"
    view_schema: str = "dbo"


# -- Employees --

class HRConfig(_Base):
    email_domain: str = "contoso.com"


class StoreAssignmentsConfig(_Base):
    # Used by employee generator (not ESA) to guarantee min SAs per store
    primary_sales_role: str = "Sales Associate"
    min_primary_sales_per_store: int = 1


class TransfersConfig(_Base):
    enabled: bool = False
    annual_rate: Rate = 0.05
    min_tenure_months: int = 6
    same_region_pref: Rate = 0.7
    eligible_roles: List[str] = Field(default_factory=lambda: [
        "Sales Associate",
        "Cashier",
        "Stock Associate",
        "Customer Support",
        "Fulfillment Associate",
    ])


class EmployeesConfig(_Base):
    hr: HRConfig = HRConfig()
    store_assignments: StoreAssignmentsConfig = StoreAssignmentsConfig()
    transfers: TransfersConfig = TransfersConfig()
    # Parquet output knobs
    parquet_compression: str = "snappy"
    parquet_compression_level: Optional[int] = None
    # Injected by dimensions_runner
    global_dates: Optional[Any] = None


# -- Currency --

class CurrencyConfig(_Base):
    currencies: Optional[List[str]] = None  # if None, derived from union of exchange_rates from/to
    parquet_compression: str = "snappy"
    parquet_compression_level: Optional[int] = None
    force_date32: bool = True


# -- Exchange Rates --

class ExchangeRatesConfig(_Base):
    from_currencies: List[str] = ["USD"]
    to_currencies: List[str] = [
        "CAD", "GBP", "EUR", "INR", "AUD", "CNY", "JPY",
        "NOK", "PLN", "SEK", "CHF", "DKK",
    ]
    # The FX master file is USD-based; cross rates are triangulated from it.
    base_currency: Annotated[str, _one_of("USD")] = "USD"
    future_annual_drift: float = 0.02
    include_monthly: bool = True
    master_file: str = "./data/exchange_rates_master/fx_master.parquet"
    # Injected by dimensions_runner
    global_dates: Optional[Any] = None

    @model_validator(mode="before")
    @classmethod
    def _migrate_currencies_key(cls, data: Any) -> Any:
        """Backward compat: rename old ``currencies`` key to ``to_currencies``."""
        if isinstance(data, dict) and "currencies" in data and "to_currencies" not in data:
            data = dict(data)
            data["to_currencies"] = data.pop("currencies")
        # Strip removed keys so extra="forbid" on _Base doesn't reject them
        if isinstance(data, dict):
            for removed in ("volatility", "use_global_dates", "dates"):
                data.pop(removed, None)
        return data


# -- Geography --

class GeographyConfig(_Base):
    override: Optional[Dict[str, Any]] = None  # override.seed, override.dates, etc.


# -- Inventory --

class ShrinkageConfig(_Base):
    enabled: bool = True
    rate: Rate = 0.02


class InventoryForecastConfig(_Base):
    # auto: Croston-SBA for intermittent pairs, exponential smoothing otherwise.
    method: Literal["auto", "ses", "sba", "tsb"] = "auto"
    alpha: float = Field(0.2, gt=0.0, le=1.0)
    # Credibility n / (n + k) on the observed forecast after n months of history.
    prior_weight_months: float = Field(3.0, ge=0.0)


class InventoryServiceLevelConfig(_Base):
    """Cycle service level (chance of no stockout in a review period) by ABC class."""
    A: float = Field(0.97, gt=0.5, lt=1.0)
    B: float = Field(0.95, gt=0.5, lt=1.0)
    C: float = Field(0.90, gt=0.5, lt=1.0)


class InventoryCasePackConfig(_Base):
    # max_weeks: whole cases only when a case is at most max_weeks of demand.
    # min_order: order at least min(case, max_weeks of demand).
    rule: Literal["always", "max_weeks", "min_order", "never"] = "max_weeks"
    max_weeks: float = Field(8.0, gt=0.0)


class InventoryOrderOutcomesConfig(_Base):
    """Share of orders arriving on time and one review period late; the rest are missed."""
    on_time: float = Field(0.90, ge=0.0, le=1.0)
    late: float = Field(0.08, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_total(self) -> "InventoryOrderOutcomesConfig":
        if self.on_time + self.late > 1.0 + 1e-9:
            raise ValueError("inventory.order_outcomes: on_time + late must be at most 1")
        return self


class InventoryStockingConfig(_Base):
    # Pairs whose trailing 12-month demand averages under this many units a
    # month are stocked at one hub per product and pool. 0 disables pooling.
    pool_below_units_per_month: float = Field(1.0, ge=0.0)
    pool_scope: Literal["continent", "country", "product"] = "continent"
    # A stock point opens once it has had demand in this many of the trailing 12 months.
    activation_demand_months: int = Field(3, ge=1, le=12)


class InventoryConfig(_Base):
    """Demand-driven inventory: causal forecast, service-level policy and
    regional pooling (docs/INVENTORY_MODEL_DESIGN.md)."""
    enabled: bool = True
    seed: int = 42
    grain: Literal["monthly", "quarterly"] = "monthly"
    partition_by: Optional[List[str]] = ["Year"]
    abc_filter: Optional[List[Annotated[str, _one_of("A", "B", "C")]]] = None
    shrinkage: ShrinkageConfig = ShrinkageConfig()
    forecast: InventoryForecastConfig = Field(default_factory=InventoryForecastConfig)
    service_level: InventoryServiceLevelConfig = Field(default_factory=InventoryServiceLevelConfig)
    case_pack: InventoryCasePackConfig = Field(default_factory=InventoryCasePackConfig)
    lead_time: Literal["fractional", "whole_months"] = "fractional"
    order_outcomes: InventoryOrderOutcomesConfig = Field(default_factory=InventoryOrderOutcomesConfig)
    seasonality: Literal["shared", "none"] = "shared"
    stocking: InventoryStockingConfig = Field(default_factory=InventoryStockingConfig)
    # Publish QuantityOrdered, ShortageQuantity, ReorderPointQuantity, OrderUpToQuantity.
    publish_policy_columns: bool = True
    write_chunk_rows: int = Field(2_000_000, ge=1)


# -- Packaging --

class PackagingConfig(_Base):
    reset_scratch_fact_out: bool = True
    clean_scratch_fact_out: bool = True
    dim_parquet_compression: str = "snappy"
    dim_parquet_compression_level: Optional[int] = None
    dim_force_date32: bool = True


# -- SCD Type 2 sub-models --

class CustomersSCD2Config(_Base):
    enabled: bool = False
    change_rate: Rate = 0.15
    max_versions: int = 4


class ProductsSCD2Config(_Base):
    enabled: bool = False
    revision_frequency: int = Field(default=12, ge=1)   # months between price revisions
    price_drift: Rate = 0.05                             # ~5% price change per revision
    max_versions: int = Field(default=4, ge=1)           # max version rows per product
    # Probability a product accrues an additional revision (geometric draw).
    # Default 0.40 yields roughly 60/24/10/6 across versions 1..4 — most
    # products keep V1 only and a tail accumulates history, mirroring real
    # repricing patterns. Lower → more concentrated at V1; higher → more revisions.
    revision_probability: float = Field(default=0.40, ge=0.0, le=0.99)


# -- Products --

class _NewlyStrict(_Base):
    """A section that accepted any key before it had a schema.

    Configs packaged with existing datasets may hold such keys, so they are
    dropped when reading one of those, and rejected otherwise.
    """
    @model_validator(mode="before")
    @classmethod
    def _drop_unknown_when_lenient(cls, data: Any, info: ValidationInfo) -> Any:
        if _is_lenient(info) and isinstance(data, dict):
            return {k: v for k, v in data.items() if k in cls.model_fields}
        return data


class SupplierAssignmentConfig(_NewlyStrict):
    enabled: bool = True
    # by_brand: a few suppliers per brand, in the trade the product belongs to.
    strategy: Annotated[str, _one_of("by_brand", "by_base_product", "by_subcategory", "uniform")] = "by_brand"
    seed: Optional[int] = None


class SuppliersConfig(_NewlyStrict):
    num_suppliers: Annotated[int, _int_between(1)] = 250
    start_key: Annotated[int, _int_between(1)] = 1
    seed: Optional[int] = None
    override: Optional[Dict[str, Any]] = None  # override.seed
    include_country: bool = True
    include_reliability: bool = True
    countries: Optional[List[str]] = None
    parquet_compression: str = "snappy"
    parquet_compression_level: Optional[int] = None


class ProductsConfig(_Base):
    catalog: Literal["contoso", "synthetic", "all"] = "all"
    num_products: Optional[int] = None
    active_ratio: float = 0.98
    value_scale: float = 1.0
    # Limits on ListPrice. The shipped catalog runs from $0.95 to $5,412.
    price_range: List[float] = [0.99, 5500.0]
    margin_range: List[float] = [0.20, 0.35]
    brand_normalize: bool = False
    brand_normalize_alpha: float = 0.35
    # Seed override for the product dimension. When unset, the standard
    # precedence chain (override.seed -> defaults.seed -> fallback) applies
    # via resolve_seed(), so products honor the global seed and random mode.
    seed: Optional[int] = None
    supplier_assignment: Optional[SupplierAssignmentConfig] = None
    # Expanded pricing dict (populated by _expand_products_pricing)
    pricing: Optional[Dict[str, Any]] = None
    # SCD Type 2 settings (nested block)
    scd2: Optional["ProductsSCD2Config"] = None


# -- Promotions --

PromotionTypeKey = Literal[
    "seasonal", "clearance", "limited", "flash",
    "volume", "loyalty", "bundle", "new_customer",
]


class PromotionAnnualRatesConfig(_Base):
    """Promotions per year by type."""
    seasonal: float = Field(2.2, ge=0, le=100)
    clearance: float = Field(0.8, ge=0, le=100)
    limited: float = Field(1.0, ge=0, le=100)
    flash: float = Field(1.2, ge=0, le=100)
    volume: float = Field(0.8, ge=0, le=100)
    loyalty: float = Field(0.6, ge=0, le=100)
    bundle: float = Field(0.6, ge=0, le=100)
    new_customer: float = Field(0.6, ge=0, le=100)


class PromotionHolidaysConfig(_Base):
    """Year-to-year variation of the holiday calendar."""
    # +/- fraction points around each holiday's run-level base depth.
    depth_jitter: float = Field(0.03, ge=0, le=0.5)
    # Yearly probability that a holiday changes its channel scope (only for
    # holidays that can run in more than one).
    channel_change: float = Field(0.05, ge=0, le=1)
    # A sale may start this many days later and end this many days earlier, at
    # most a quarter of its length and never missing the holiday itself.
    boundary_jitter_days: int = Field(3, ge=0, le=30)
    # Holiday name -> number of product categories it covers (drawn once per run).
    category_events: Dict[str, int] = Field(
        default_factory=lambda: {"Back-to-School": 4, "Diwali": 4},
    )

    @model_validator(mode="after")
    def _check_events(self) -> "PromotionHolidaysConfig":
        from src.defaults import PROMOTION_HOLIDAYS
        known = {h.name for h in PROMOTION_HOLIDAYS}
        for name, k in self.category_events.items():
            if name not in known:
                raise ValueError(
                    f"category_events: unknown holiday {name!r}; "
                    f"expected one of {sorted(known)}"
                )
            if int(k) < 1:
                raise ValueError(f"category_events[{name!r}] must be >= 1, got {k}")
        return self


class PromotionScopeConfig(_Base):
    """Product-category scope of campaign promotions (0 = all categories)."""
    seasonal_categories: int = Field(4, ge=0)
    clearance_categories: int = Field(2, ge=0)


class PromotionsConfig(_Base):
    """Planned promotion calendar: persistent holidays, annual campaigns,
    category scope, precedence tiers and redemption
    (docs/PROMOTION_MODEL_DESIGN.md)."""
    annual_rates: PromotionAnnualRatesConfig = Field(default_factory=PromotionAnnualRatesConfig)
    # Types run as one full-year promotion per year.
    programmes: List[PromotionTypeKey] = Field(
        default_factory=lambda: ["volume", "new_customer"],
    )
    holidays: PromotionHolidaysConfig = Field(default_factory=PromotionHolidaysConfig)
    scope: PromotionScopeConfig = Field(default_factory=PromotionScopeConfig)
    # Exact calendar months after CustomerStartDate (inclusive deadline).
    new_customer_window_months: int = Field(3, ge=0, le=120)
    seed: Optional[int] = None
    override: Optional[Dict[str, Any]] = None
    # Parquet output knobs
    parquet_compression: str = "snappy"
    parquet_compression_level: Optional[int] = None
    force_date32: bool = True
    # Injected by dimensions_runner
    global_dates: Optional[Any] = None


# -- Returns --

class ReturnsConfig(_Base):
    enabled: bool = False
    return_rate: Rate = 0.03
    min_days_after_sale: int = 1
    max_days_after_sale: int = 60
    min_lag_days: int = 0

    @model_validator(mode="after")
    def _check_day_range(self, info: ValidationInfo) -> "ReturnsConfig":
        if not _is_lenient(info) and self.min_days_after_sale > self.max_days_after_sale:
            raise ValueError(
                "returns.min_days_after_sale must be <= returns.max_days_after_sale "
                f"(got {self.min_days_after_sale} and {self.max_days_after_sale})"
            )
        return self


# -- Sales --

class StoreDemandWeightConfig(_Base):
    """Per-store demand multipliers for sales store-sampling.

    ``by_type`` maps StoreType -> weight, ``revenue_class`` maps RevenueClass
    -> weight; a store's draw weight is the product (each defaulting to 1.0 for
    unlisted values). The inner keys are store-defined values, so they can't be
    pre-declared, but ``extra="forbid"`` on this model catches typos in the two
    top-level keys (e.g. ``by_typ``) instead of silently ignoring them."""
    by_type: Dict[str, float] = Field(default_factory=dict)
    revenue_class: Dict[str, float] = Field(default_factory=dict)


class SalespersonPerformanceConfig(_Base):
    """Per-salesperson sales-performance spread for store-level rep selection.

    When enabled, each employee gets a stable lognormal performance multiplier
    (median 1.0, sigma = ``spread``) applied on top of FTE / primary weighting,
    so within a store some reps sell more than others (Part 1 evens load across
    stores; this varies it within a store). ``spread`` 0 disables. ``extra=
    forbid`` catches key typos."""
    enabled: bool = True
    spread: float = 0.5


class SalesConfig(_Base):
    total_rows: int = 1_000_000
    max_lines_per_order: Annotated[int, _int_between(1)] = 5
    file_format: str = "parquet"
    sales_output: Annotated[str, _one_of("sales", "sales_order", "both")] = "sales"

    # Merge (flattened from sales.merge block)
    merge_parquet: bool = True
    merged_file: str = "sales.parquet"
    delete_chunks: bool = True

    # Partitioning (flattened from sales.partitioning block)
    partition_enabled: bool = False
    partition_cols: Optional[List[str]] = None
    partitioning: Optional[Dict[str, Any]] = None

    # Parquet: sort the merged parquet file for better downstream query perf
    # (predicate pushdown, row group skipping). Adds O(N log N) post-merge overhead.
    sort_merged_parquet: bool = False

    # Delta Lake: sort each partition part before writing. Improves downstream
    # query performance (predicate pushdown, row group skipping) but adds
    # O(N log N) overhead per part during generation. Disable for faster
    # generation when the consuming tool (Power BI, SQL Server, etc.) applies
    # its own indexes or columnstore compression.
    sort_delta_parts: bool = False

    # Performance (promoted from sales.advanced)
    chunk_size: int = 1_000_000
    workers: Optional[int] = None
    row_group_size: int = 1_000_000
    compression: Annotated[
        str, _one_of("snappy", "zstd", "gzip", "brotli", "lz4", "none")
    ] = "snappy"
    quality_report: bool = False

    # DEPRECATED: accepted but ignored (order numbers come from date and chunk)
    order_id_run_id: Optional[int] = None
    # Advanced chunk size tuning
    tune_chunk: bool = False

    # Salesperson-coverage policy — controls what the pre-flight does when the
    # dimensions would leave a (store, month) with no salesperson, which is the
    # only way sales can emit EmployeeKey=-1 (an orphan FK). Checked cheaply
    # after dimensions, before the expensive sales stage.
    #   abort  : stop with a diagnostic + suggested config fixes (default)
    #   skip   : warn and continue; uncovered store-months simply get no sales
    #   repair : extend salesperson assignments to close the gaps, then continue
    coverage_policy: Literal["abort", "skip", "repair"] = "abort"

    # Per-store demand weight for store sampling. When set, orders are drawn
    # toward stores in proportion to weight = by_type[StoreType] *
    # revenue_class[RevenueClass] (defaults 1.0), so bigger / higher-revenue
    # stores sell more. None (default) = uniform sampling within each pool
    # (legacy behavior). Shape: {by_type: {...}, revenue_class: {...}}.
    store_demand_weight: Optional[StoreDemandWeightConfig] = None

    # Per-salesperson performance spread for store-level rep selection. None
    # (default) = flat (FTE + primary boost only). Shape: {enabled, spread}.
    salesperson_performance: Optional[SalespersonPerformanceConfig] = None

    # Derived paths
    parquet_folder: str = "./data/parquet_dims"
    out_folder: str = "./data/fact_out"
    delta_output_folder: str = "./data/fact_out/delta"

    @model_validator(mode="before")
    @classmethod
    def _migrate_optimize(cls, data: Any) -> Any:
        """Migrate removed ``optimize`` to ``sort_merged_parquet``."""
        if isinstance(data, dict) and "optimize" in data:
            data = dict(data)
            if "sort_merged_parquet" not in data:
                data["sort_merged_parquet"] = data.pop("optimize")
            else:
                data.pop("optimize")
        return data


# -- Scale --

class ScaleProductsConfig(_Base):
    catalog: Literal["contoso", "synthetic", "all"] = "all"
    rows: Optional[int] = None


class ScaleConfig(_Base):
    sales_rows: Optional[int] = None
    products: Optional[Union[ScaleProductsConfig, int]] = None
    customers: Optional[int] = None
    stores: Optional[int] = None


# -- Stores --

class StoreOpeningConfig(_Base):
    start: str = "2018-01-01"
    end: str = "2025-12-31"


class AssortmentCoverageConfig(_Base):
    Online: Rate = 1.00
    Hypermarket: Rate = 0.85
    Supermarket: Rate = 0.50
    Convenience: Rate = 0.25


class AssortmentConfig(_Base):
    enabled: bool = True
    seed: int = 42
    coverage: AssortmentCoverageConfig = AssortmentCoverageConfig()


class StoreClosingConfig(_Base):
    enabled: bool = True
    close_share: Rate = 0.10


class WarehousesConfig(_Base):
    # None so resolve_seed() falls through to defaults.seed (a concrete default
    # here would shadow the global seed and freeze warehouse layout regardless
    # of defaults.seed / random mode).
    seed: Optional[int] = None
    min_stores_per_warehouse: int = 15   # split countries above this by state
    min_stores_for_own_warehouse: int = 5  # merge countries below this into zone hubs


class StoresConfig(_Base):
    num_stores: Optional[int] = None
    total_stores: Optional[int] = None  # back-compat alias
    ensure_iso_coverage: bool = True
    district_size: int = 10
    districts_per_region: int = 8
    opening: StoreOpeningConfig = StoreOpeningConfig()
    # When False (default), the opening window is shifted entirely before
    # defaults.dates.start so every store is open before the data begins. When
    # True, stores may open mid-window (their pre-opening months carry no sales
    # or staff); requires the opening-aware employee/bridge generation.
    allow_mid_window_openings: bool = False
    closing_end: str = "2028-12-31"
    closing: StoreClosingConfig = StoreClosingConfig()
    assortment: AssortmentConfig = AssortmentConfig()
    # Store attribute config
    square_footage: Optional[Dict[str, Any]] = None
    staffing_ranges: Optional[Dict[str, Any]] = None
    region_weights: Optional[Dict[str, float]] = None  # currency code → fraction of stores
    use_name_pools: bool = True
    # Online store settings
    online_stores: Optional[int] = None      # explicit count carved from num_stores
    # Parquet output knobs
    parquet_compression: str = "snappy"
    parquet_compression_level: Optional[int] = None
    force_date32: bool = True
    # Injected by dimensions_runner
    global_dates: Optional[Any] = None


# -- Wishlists --

class WishlistsConfig(_Base):
    enabled: bool = False
    participation_rate: Rate = 0.35
    avg_items: float = 3.5
    max_items: int = 20
    pre_browse_days: int = 90
    affinity_strength: Rate = 0.6
    conversion_rate: Rate = 0.30
    seed: Optional[int] = 500
    write_chunk_rows: int = 250_000


# -- Complaints --

class ComplaintsConfig(_Base):
    enabled: bool = False
    complaint_rate: Rate = 0.03
    repeat_complaint_rate: Rate = 0.15
    max_complaints: int = 5
    resolution_rate: Rate = 0.85
    escalation_rate: Rate = 0.10
    min_days_after_anchor: int = Field(0, ge=0, le=3660)
    max_days_after_anchor: int = Field(30, ge=0, le=3660)
    avg_response_days: int = 5
    max_response_days: int = 30
    seed: Optional[int] = 600
    write_chunk_rows: int = 250_000

    @model_validator(mode="after")
    def _validate_anchor_lag_range(self) -> "ComplaintsConfig":
        if self.min_days_after_anchor > self.max_days_after_anchor:
            raise ValueError(
                "complaints.min_days_after_anchor must be <= "
                "complaints.max_days_after_anchor"
            )
        return self


# -- Subscriptions --

class SubscriptionsConfig(_Base):
    enabled: bool = False
    generate_bridge: bool = False
    participation_rate: Rate = 0.65
    avg_subscriptions_per_customer: float = 1.5
    max_subscriptions: int = 5
    churn_rate: Rate = 0.25
    trial_rate: Rate = 0.30
    trial_conversion_rate: Rate = 0.85
    trial_days: int = 14
    seed: Optional[int] = 700
    write_chunk_rows: int = 250_000
    # Injected by dimensions_runner
    global_dates: Optional[Any] = None


# =========================================================================
# config.yaml — root model
# =========================================================================

class AppConfig(_Base):
    """Root Pydantic model for config.yaml.

    All sections are optional with sensible defaults so the model
    can validate partial configs and configs at various stages of the
    normalization pipeline.
    """

    model_config = ConfigDict(
        extra="allow",          # tolerate runtime-injected keys
        populate_by_name=True,
        arbitrary_types_allowed=True,
    )

    scale: Optional[ScaleConfig] = None
    defaults: DefaultsConfig = DefaultsConfig()

    sales: SalesConfig = SalesConfig()
    returns: ReturnsConfig = ReturnsConfig()

    products: ProductsConfig = ProductsConfig()
    customers: CustomersConfig = CustomersConfig()
    subscriptions: SubscriptionsConfig = SubscriptionsConfig()
    wishlists: WishlistsConfig = WishlistsConfig()
    complaints: ComplaintsConfig = ComplaintsConfig()

    geography: Optional[GeographyConfig] = None
    promotions: PromotionsConfig = PromotionsConfig()
    stores: StoresConfig = StoresConfig()
    warehouses: WarehousesConfig = WarehousesConfig()
    employees: EmployeesConfig = EmployeesConfig()
    dates: DatesTableConfig = DatesTableConfig()

    exchange_rates: ExchangeRatesConfig = ExchangeRatesConfig()
    budget: BudgetConfig = BudgetConfig()
    inventory: InventoryConfig = InventoryConfig()
    packaging: PackagingConfig = PackagingConfig()

    # Dimension configs with minimal models
    currency: Optional[CurrencyConfig] = None
    employee_store_assignments: Optional[Dict[str, Any]] = None
    suppliers: Optional[SuppliersConfig] = None
    time: Optional[Dict[str, Any]] = None
    sales_channels: Optional[Dict[str, Any]] = None
    loyalty_tiers: Optional[Dict[str, Any]] = None
    customer_acquisition_channels: Optional[Dict[str, Any]] = None
    return_reason: Optional[Dict[str, Any]] = None

    # Top-level keys set by pipeline_runner
    config_yaml_path: Optional[str] = None
    model_yaml_path: Optional[str] = None

    @classmethod
    def from_raw_dict(cls, raw: Dict[str, Any], *, lenient: bool = False) -> "AppConfig":
        """Build an AppConfig from a raw (pre-normalized) dict.

        This does NOT run the transformation pipeline (scale distribution,
        flattening, etc.) — that stays in config.py for now.  This method
        validates a dict that has ALREADY been through the transform pipeline.
        """
        # Strip internal normalizer metadata keys (prefixed with _)
        cleaned = _strip_internal_keys(raw)
        return cls.model_validate(cleaned, context={"lenient": lenient})


def _strip_internal_keys(d: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively strip keys starting with '_' from nested dicts.

    These are normalizer metadata (e.g. ``_ignored_keys``) that should
    not be passed to Pydantic validation.
    """
    out: Dict[str, Any] = {}
    for k, v in d.items():
        if k.startswith("_"):
            continue
        if isinstance(v, dict):
            out[k] = _strip_internal_keys(v)
        else:
            out[k] = v
    return out


# =========================================================================
# models.yaml — sub-models
# =========================================================================

# -- Macro Demand --

class YearLevelFactorsConfig(_Base):
    mode: str = "once"
    factor_values: List[float] = [1.0]

    @model_validator(mode="before")
    @classmethod
    def _rename_values(cls, data: Any) -> Any:
        if isinstance(data, dict) and "values" in data:
            data = dict(data)
            if "factor_values" not in data:
                data["factor_values"] = data.pop("values")
            else:
                # Deep merge can produce both keys; factor_values wins
                del data["values"]
        return data


class EarlyMonthCapConfig(_Base):
    enabled: bool = True
    max_rows_per_customer: int = 12
    redistribute_excess: bool = True


class MacroDemandConfig(_Base):
    base_level: float = 1.0
    yearly_growth: float = 0.0
    seasonality_amplitude: float = 0.0
    seasonality_phase: float = 0.0
    noise_std: float = 0.0
    row_share_of_growth: float = 1.0
    shock_probability: float = 0.0
    shock_impact: List[float] = [-0.25, -0.08]
    yoy_growth_schedule: Optional[YearLevelFactorsConfig] = None
    year_level_factors: Optional[YearLevelFactorsConfig] = None
    early_month_cap: Optional[EarlyMonthCapConfig] = None
    eligible_blend: float = 0.0
    # Trend preset system
    trend: Optional[str] = None
    monthly_seasonality: Optional[List[float]] = None
    seasonality: Optional[Any] = None
    # Limits on the customers who may buy in a month (set by the trend preset)
    max_distinct_ratio: Optional[float] = None
    min_distinct_customers: Optional[int] = None
    bootstrap_months: Optional[int] = None  # DEPRECATED: accepted but ignored


# -- Quantity --

class QuantityElasticityConfig(_Base):
    """Make purchase quantity depend on product price and a
    per-product unit propensity, so cheap staples sell in higher quantities than
    expensive durables (instead of a product-agnostic Poisson).

    Pure per-line arithmetic applied to the float quantity before the final
    round/clamp — no RNG, so it does not perturb determinism.
    """
    enabled: bool = True
    # ε in the price term qty *= (price / reference_price) ** (-ε). Larger ε =
    # stronger price sensitivity. 0 disables the price term.
    price_elasticity: float = 0.5
    # Reference price the elasticity is measured against. None = the median
    # ListPrice of the product's own subcategory.
    reference_price: Optional[float] = None
    # Clamp the multiplicative price factor so extreme prices don't blow up qty.
    factor_clip: List[float] = [0.4, 2.5]
    # γ in the propensity term qty *= (PopularityScore / 50) ** γ. Popular
    # products (staples) sell in larger baskets. 0 disables the propensity term.
    propensity_strength: float = 0.4
    propensity_clip: List[float] = [0.6, 1.6]


class QuantityModelConfig(_Base):
    base_poisson_lambda: float = 1.6
    min_qty: int = 1
    max_qty: int = 8
    truncate_at_max: bool = True
    max_redraw_attempts: Optional[int] = None   # no longer used; accepted with a warning
    monthly_factors: List[float] = Field([1.0] * 12, min_length=12, max_length=12)
    noise_sigma: float = 0.12
    elasticity: QuantityElasticityConfig = QuantityElasticityConfig()

    @model_validator(mode="after")
    def _check_qty_range(self) -> "QuantityModelConfig":
        if self.min_qty > self.max_qty:
            raise ValueError(
                f"quantity.min_qty must be <= quantity.max_qty (got {self.min_qty} and {self.max_qty})"
            )
        return self


# -- Pricing --

def _check_factor_clip(value: List[float]) -> List[float]:
    if len(value) != 2 or not all(0 <= v < float("inf") for v in value) or max(value) <= 0:
        raise ValueError(f"must be [min, max], two numbers >= 0 with a maximum above 0; got {value}")
    return value


class InflationConfig(_Base):
    """Price changes of products without price history. Each product changes its
    price once or twice a year and then catches up with inflation."""
    annual_rate: float = 0.03
    # How much a price change differs from inflation (standard deviation).
    month_volatility_sigma: float = 0.008
    factor_clip: Annotated[List[float], AfterValidator(_check_factor_clip)] = [1.00, 3.00]
    volatility_seed: int = 123
    apply_with_scd2: bool = True


class MarkdownLadderEntry(_Base):
    kind: str = "none"
    value: float = 0.0
    weight: float = 1.0


class MarkdownConfig(_Base):
    enabled: bool = True
    max_pct_of_price: Rate = 0.50
    min_net_price: float = 0.01
    allow_negative_margin: bool = False
    # DiscountAmount is always reconciled with the assigned PromotionKey: only
    # promoted lines carry a discount, so a "no promotion" row never shows a
    # markdown and every promoted line does.
    ladder: List[MarkdownLadderEntry] = []


class PriceBandEntry(_Base):
    max: float
    step: float


class EndingEntry(_Base):
    value: float
    weight: float = 1.0


class PriceAppearanceUnitConfig(_Base):
    rounding: str = "floor"
    endings: List[EndingEntry] = []
    bands: List[PriceBandEntry] = []


class DiscountAppearanceConfig(_Base):
    rounding: str = "floor"
    bands: List[PriceBandEntry] = []


class AppearanceConfig(_Base):
    enabled: bool = True
    # Every sales line of a product and month carries the same posted UnitPrice
    # and UnitCost (per-line variation lives only in DiscountAmount).
    unit_price: PriceAppearanceUnitConfig = PriceAppearanceUnitConfig()
    unit_cost: PriceAppearanceUnitConfig = PriceAppearanceUnitConfig()
    discount: DiscountAppearanceConfig = DiscountAppearanceConfig()


class PricingModelsConfig(_Base):
    inflation: InflationConfig = InflationConfig()
    markdown: MarkdownConfig = MarkdownConfig()
    appearance: AppearanceConfig = AppearanceConfig()


# -- Brand Popularity --

class BrandPopularityConfig(_Base):
    enabled: bool = True
    seed: int = 123
    winner_boost: float = 2.5
    noise_sd: float = 0.15
    min_share: float = 0.02
    year_len_months: int = 12
    count_exponent: float = Field(0.25, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _strip_removed_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            data = dict(data)
            data.pop("brand_weights", None)
        return data


# -- Returns (models.yaml) --

class ReturnReasonEntry(_Base):
    key: int
    label: Optional[str] = None
    weight: float


class LagDaysConfig(_Base):
    # Return-lag shape, consumed by sales_worker/returns_builder.py.
    # Constrained so a typo errors at config-load instead of silently
    # falling back to uniform in the worker.
    distribution: Literal["uniform", "triangular", "normal"] = "triangular"
    mode: int = 7
    split_min_gap: int = 3
    split_max_gap: int = 20


class ReturnQuantityConfig(_Base):
    full_line_probability: Rate = 0.85
    split_return_rate: Rate = 0.0
    max_splits: int = 3

    @model_validator(mode="before")
    @classmethod
    def _strip_removed_keys(cls, data: Any) -> Any:
        # `reconcile_cents` removed: ReturnNetPrice is now per-unit, so split
        # events need no cent apportionment. Strip it from older models.yaml
        # files so extra="forbid" doesn't reject them.
        if isinstance(data, dict):
            data = dict(data)
            data.pop("reconcile_cents", None)
        return data


class ProductReturnRiskConfig(_Base):
    """How ProductProfile risk fields shape return behavior.

    The coordinator normalizes ReturnRateBase and DefectRateBase to portfolio
    multipliers with weighted mean 1.0. Strengths then control how much of that
    dimension signal reaches return selection and quality-reason routing.
    """
    enabled: bool = True
    return_rate_strength: float = Field(default=1.0, ge=0.0, le=3.0)
    defect_reason_strength: float = Field(default=1.0, ge=0.0, le=3.0)
    multiplier_clip: List[float] = [0.25, 4.0]

    @model_validator(mode="after")
    def _validate_multiplier_clip(self) -> "ProductReturnRiskConfig":
        if len(self.multiplier_clip) != 2:
            raise ValueError("returns.product_risk.multiplier_clip must contain [min, max]")
        lo, hi = (float(v) for v in self.multiplier_clip)
        if not (0.0 < lo <= 1.0 <= hi):
            raise ValueError(
                "returns.product_risk.multiplier_clip must satisfy 0 < min <= 1 <= max"
            )
        return self


class ReturnsModelsConfig(_Base):
    reasons: List[ReturnReasonEntry] = []
    lag_days: LagDaysConfig = LagDaysConfig()
    quantity: ReturnQuantityConfig = ReturnQuantityConfig()
    product_risk: ProductReturnRiskConfig = ProductReturnRiskConfig()

    @model_validator(mode="before")
    @classmethod
    def _strip_removed_keys(cls, data: Any) -> Any:
        # `enabled` removed: returns on/off is controlled solely by
        # config.yaml -> returns.enabled. Strip it from legacy models.yaml
        # files so extra="forbid" doesn't reject them.
        if isinstance(data, dict):
            data = dict(data)
            data.pop("enabled", None)
        return data

    @model_validator(mode="after")
    def _validate_reason_keys(self) -> "ReturnsModelsConfig":
        if self.reasons:
            from src.defaults import RETURN_REASON_KEYS
            valid = set(RETURN_REASON_KEYS)
            invalid = [r.key for r in self.reasons if r.key not in valid]
            if invalid:
                raise ValueError(
                    f"models.yaml returns.reasons contains keys not in "
                    f"defaults.RETURN_REASONS: {invalid}. Valid: {sorted(valid)}"
                )
        return self


# -- Customers (models.yaml: injected by resolve_trend_preset) --

class SeasonalSpikeConfig(_Base):
    month: int
    boost: float


class CustomersDemandConfig(_Base):
    # Share of the customers who may buy in a month, its 24-month wave and its
    # random variation. Buyers also depend on the orders of the month.
    distinct_ratio: float = 0.55
    cycle_amplitude: float = 0.14
    # Mean forward lag (in months) between a customer becoming eligible and
    # first transacting, in the closed-form discovery schedule. 0 = customers
    # debut the month they become eligible; larger spreads discovery later.
    discovery_lag_scale: float = 1.0
    participation_noise: float = 0.04
    seasonal_spikes: Optional[List[SeasonalSpikeConfig]] = None
    # DEPRECATED: accepted but ignored. New customers start to buy soon after
    # they join (see discovery_lag_scale).
    new_customer_share: Optional[float] = None
    max_new_fraction_per_month: Optional[float] = None
    discovery_shape: Optional[float] = None


# =========================================================================
# models.yaml — root model
# =========================================================================

class PromoSalienceConfig(_Base):
    """Per-order promotion assignment. Salience weights the pick so deeper /
    more prominent promotions are redeemed more often than shallow ones
    (instead of a uniform draw among the eligible promotions).

    salience = exp(beta * DiscountPct) * type_weights[PromotionType].
    """
    enabled: bool = True
    # Exponent on DiscountPct (a fraction in [0,1)). Larger = redemption skews
    # harder toward deep discounts. 0 => discount-flat (type weights only).
    beta: float = 3.0
    # Optional per-PromotionType multiplier (e.g. {"Flash Sale": 1.5}); an
    # unlisted type defaults to 1.0.
    type_weights: Dict[str, float] = Field(default_factory=dict)
    # Clamp the deepest/shallowest salience spread so a deep promo can't fully
    # starve shallow ones (the shallowest keeps >= 1/max_weight_ratio share).
    max_weight_ratio: float = 12.0
    # Per-order assignment rules.
    # tiers: event > campaign > targeted offer, salience pick within the tier;
    # salience: salience pick among all eligible; deepest: deepest offer wins.
    precedence: Literal["tiers", "salience", "deepest"] = "tiers"
    redemption: "PromotionRedemptionConfig" = Field(
        default_factory=lambda: PromotionRedemptionConfig(),
    )
    order_conditions: "PromotionOrderConditionsConfig" = Field(
        default_factory=lambda: PromotionOrderConditionsConfig(),
    )


class PromotionRedemptionConfig(_Base):
    """Share of eligible orders that redeem a coupon-like offer."""
    loyalty: float = Field(0.5, ge=0, le=1)
    new_customer: float = Field(0.7, ge=0, le=1)


class PromotionOrderConditionsConfig(_Base):
    """Order conditions for volume and bundle offers."""
    volume_min_units: int = Field(10, ge=0)
    bundle_min_lines: int = Field(2, ge=0)


class FulfillmentConfig(_Base):
    """A shared per-line fulfillment-friction latent (hash-seeded on
    OrderNumber+OrderLineNumber) drives delivery timing AND return behavior, so
    late deliveries yield more / faster returns.

    Delivery: friction buckets a line into early / on-time / delayed via
    (p_early, p_delayed) with an explicit named delay-magnitude distribution,
    replacing the opaque mod-100 ladder. Returns (recomputing the same friction):
    higher friction => higher return probability and shorter return lag.
    """
    enabled: bool = True
    p_early: Rate = 0.10        # share of lines delivered early
    p_delayed: Rate = 0.08      # per-line late share (p_ontime = 1 - both); order-grain
                                # late rate = 1-(1-p)^lines_per_order (~13-14% typical)
    delay_distribution: Literal["uniform", "triangular"] = "triangular"
    delay_min: int = 1
    delay_max: int = 10
    delay_mode: int = 3         # peak (days) for the triangular delay magnitude
    # Return coupling: p_return_i = base_rate * (1 + return_prob_boost * friction_i);
    # lag_i *= (1 - return_lag_shorten * friction_i).
    return_prob_boost: float = 1.0
    return_lag_shorten: float = 0.5

    @model_validator(mode="after")
    def _validate_shares(self) -> "FulfillmentConfig":
        pe = max(0.0, float(self.p_early))
        pd = max(0.0, float(self.p_delayed))
        if pe + pd > 1.0:
            raise ValueError(
                f"models.fulfillment: p_early + p_delayed must be <= 1.0 "
                f"(got {pe} + {pd} = {pe + pd})"
            )
        return self


class BasketConfig(_Base):
    """Products bought together. A share of the lines after the first of an order
    come from a subcategory that goes with the first product (a laptop with
    computer accessories; see ``BASKET_GROUPS`` in ``src/defaults.py``), so
    market-basket analysis finds believable rules. It only changes which product
    a line carries, never row counts or customers.
    """
    enabled: bool = True
    strength: Rate = 0.5                # share of later lines that match the first
    num_themes: Optional[int] = None    # no longer used; accepted with a warning


class IncomeProductPreferenceConfig(_Base):
    """Modest income-to-product-price preference for individual customers."""

    enabled: bool = True
    strength: float = Field(default=0.45, ge=0.0, le=3.0)


class OrganizationSegmentConfig(_Base):
    """Organization-specific channel, quantity, and category behavior.

    These settings only change line attributes and measures. They deliberately do
    not change row counts or customer assignment, preserving the sales generator's
    worker/chunk determinism contract.
    """

    enabled: bool = True
    business_channel_share: float = Field(default=0.70, ge=0.0, le=1.0)
    b2b_channel_share: float = Field(default=0.70, ge=0.0, le=1.0)
    # Units per line compared with a person, for a company of middle size.
    quantity_multiplier: float = Field(default=4.0, ge=1.0, le=50.0)
    # The largest company buys exp(strength) times as much as the smallest.
    company_scale_strength: float = Field(default=2.2, ge=0.0, le=5.0)
    # Companies that order rarely buy up to exp(strength) times as much at a time.
    procurement_strength: float = Field(default=0.3, ge=0.0, le=2.0)
    category_strength: float = Field(default=0.55, ge=0.0, le=3.0)


class SegmentBehaviorConfig(_Base):
    """Customer/organization correlations applied to the sales fact."""

    enabled: bool = True
    income_product_preference: IncomeProductPreferenceConfig = (
        IncomeProductPreferenceConfig()
    )
    organization: OrganizationSegmentConfig = OrganizationSegmentConfig()


class ModelsInnerConfig(_Base):
    """The ``models`` section inside models.yaml."""
    macro_demand: MacroDemandConfig = MacroDemandConfig()
    quantity: QuantityModelConfig = QuantityModelConfig()
    pricing: PricingModelsConfig = PricingModelsConfig()
    brand_popularity: BrandPopularityConfig = BrandPopularityConfig()
    promotions: PromoSalienceConfig = PromoSalienceConfig()
    basket: BasketConfig = BasketConfig()
    segments: SegmentBehaviorConfig = SegmentBehaviorConfig()
    fulfillment: FulfillmentConfig = FulfillmentConfig()
    returns: ReturnsModelsConfig = ReturnsModelsConfig()
    # Injected at runtime by resolve_trend_preset
    customers: Optional[CustomersDemandConfig] = None


class ModelsConfig(_Base):
    """Root model for models.yaml (has a single ``models`` key).

    Uses ``extra="allow"`` because the config normalizer injects keys
    like ``packaging`` into all loaded files.
    """
    model_config = ConfigDict(extra="allow")
    models: ModelsInnerConfig = ModelsInnerConfig()

    @classmethod
    def from_raw_dict(cls, raw: Dict[str, Any]) -> "ModelsConfig":
        return cls.model_validate(raw)
