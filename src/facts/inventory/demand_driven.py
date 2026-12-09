"""Demand-driven inventory model (docs/INVENTORY_MODEL_DESIGN.md).

The InventorySnapshot model. Settings live directly under ``inventory:``.

Two grains:

* **Demand pairs** (product, warehouse): the store -> warehouse rollup of Sales
  demand. Each pair carries its own causal forecast (Croston-SBA for
  intermittent demand, exponential smoothing otherwise, blended with a
  popularity prior while history is short) and a variance-to-mean ratio learned
  from its history and shrunk toward the pooled ratio.
* **Stock points** (product, stocking warehouse): what InventorySnapshot rows
  describe. At each review (the first month, then every January) a pair whose
  trailing demand averages under ``pool_below_units_per_month`` is routed to
  one hub per product and pool (the pool's highest-capacity physical
  warehouse); faster pairs are their own stock point. The online warehouse is
  its own pool. A stock point's forecast is the sum of its routed pairs'.

Policy per stock point and month: order-up-to S is the cycle-service-level
quantile of demand over the protection interval (fractional lead time plus one
review month; negative binomial up to a mean of 30 units, normal above). The
reorder point is S minus next month's expected demand. Orders round to whole
cases only when a case is at most ``max_weeks`` of demand, and arrive on time,
one month late or not at all from counter-based draws.

Everything that spans products (the pooled variance ratio and the ABC ranking)
is computed once from demand alone in :func:`build_inputs`; :func:`simulate`
is then independent per product, so the parallel path partitions by product and
reproduces the single-process output exactly. Random draws are
``hash_u01(salt, stock point, absolute month)``.

Product versions (product SCD2): stock is held per product family, so it
carries over when a new version starts. Each row carries the ProductKey of the
version valid on its SnapshotDate.

Opening stock: during the first year of the data, months without history count
with the demand the settings lead to expect, so stock points open in the first
month instead of after ``activation_demand_months`` months of sales. This
counts only products that have already sold somewhere. Which product-warehouse
pairs exist is, as for the first routing, taken from the whole horizon.

Causality: every decision for month t uses demand up to t only. Opening stock
at activation arrives as a receipt, so each row satisfies
previous QuantityOnHand + QuantityReceived - ShrinkageQuantity - QuantitySold
+ ShortageQuantity = QuantityOnHand, with a previous balance of 0 when the
stock point had no row in the previous period. When rerouting retires a stock
point its stock and open orders move to the product's stock point in the same
pool, recorded as a receipt there; stock leaves the fact only when the product
stops being stocked (``abc_filter``).
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.defaults import (
    ONLINE_WAREHOUSE_KEY,
    SEASONALITY_MONTH_FACTORS,
    SEASONS_BY_HEMISPHERE,
)
from src.exceptions import ConfigError
from src.utils.hashing import hash_u01

DAYS_PER_MONTH = 365.25 / 12
WEEKS_PER_MONTH = 52.1775 / 12
NB_MAX_MEAN = 30.0          # negative binomial up to this protection-interval mean, normal above
ADI_CUT = 1.32              # Syntetos-Boylan: average demand interval above this = intermittent
DISP_SHRINK_MONTHS = 6.0    # months of pooled variance ratio in the per-pair blend
DISP_DEFAULT = 3.0
DISP_MAX = 20.0
REVIEW_WINDOW = 12          # trailing months for activation, ABC ranking and pooling
ABC_SHARES = (0.20, 0.50)   # cumulative family shares: top 20% A, next 30% B, rest C
SALT_OUTCOME = 0x1A7E
SALT_ARRIVAL = 0x2B8F
SALT_SHRINK = 0x3C90
VERSION_STRIDE = 100_000    # composite key: family * stride + absolute month

BASE_COLUMNS: Tuple[str, ...] = (
    "ProductKey", "WarehouseKey", "SnapshotDate",
    "QuantityOnHand", "QuantityOnOrder",
    "QuantitySold", "QuantityReceived", "ShrinkageQuantity",
    "ReorderFlag", "StockoutFlag", "DaysOutOfStock",
)
POLICY_COLUMNS: Tuple[str, ...] = (
    "QuantityOrdered", "ShortageQuantity", "ReorderPointQuantity", "OrderUpToQuantity",
)
_INT_COLUMNS = (
    "QuantityOnHand", "QuantityOnOrder", "QuantitySold", "QuantityReceived",
    "ShrinkageQuantity", "DaysOutOfStock",
) + POLICY_COLUMNS

_SEASON_CODES: Dict[str, int] = {name: i + 1 for i, name in enumerate(SEASONALITY_MONTH_FACTORS)}
_ABC_CODE = {"A": 0, "B": 1, "C": 2}


def snapshot_columns(publish_policy_columns: bool) -> Tuple[str, ...]:
    """Published InventorySnapshot columns for the demand-driven model."""
    return BASE_COLUMNS + (POLICY_COLUMNS if publish_policy_columns else ())


# ================================================================
# Parameters
# ================================================================

@dataclass(frozen=True)
class DemandDrivenParams:
    """Plain, picklable view of the config the simulation reads."""
    seed: int = 42
    grain: str = "monthly"
    abc_filter: Optional[Tuple[str, ...]] = None
    shrinkage_enabled: bool = True
    shrinkage_rate: float = 0.02
    forecast_method: str = "auto"
    alpha: float = 0.2
    prior_k: float = 3.0
    service_levels: Tuple[float, float, float] = (0.97, 0.95, 0.90)
    case_rule: str = "max_weeks"
    case_max_weeks: float = 8.0
    lead_time: str = "fractional"
    on_time: float = 0.90
    late: float = 0.08
    seasonality: bool = True
    pool_below: float = 1.0
    pool_scope: str = "continent"
    activation_months: int = 3
    publish_policy_columns: bool = True

    @classmethod
    def from_cfg(cls, cfg: Any) -> "DemandDrivenParams":
        inv = getattr(cfg, "inventory", None)
        if inv is None:
            return cls()
        dd = inv
        grain = str(inv.grain).lower()
        if grain not in {"monthly", "quarterly"}:
            raise ConfigError(f"inventory.grain must be 'monthly' or 'quarterly', got {grain!r}")
        abc_filter = None
        if inv.abc_filter is not None:
            abc_filter = tuple(str(x).upper() for x in inv.abc_filter)
        return cls(
            seed=int(inv.seed),
            grain=grain,
            abc_filter=abc_filter,
            shrinkage_enabled=bool(inv.shrinkage.enabled),
            shrinkage_rate=float(inv.shrinkage.rate),
            forecast_method=dd.forecast.method,
            alpha=float(dd.forecast.alpha),
            prior_k=float(dd.forecast.prior_weight_months),
            service_levels=(float(dd.service_level.A), float(dd.service_level.B), float(dd.service_level.C)),
            case_rule=dd.case_pack.rule,
            case_max_weeks=float(dd.case_pack.max_weeks),
            lead_time=dd.lead_time,
            on_time=float(dd.order_outcomes.on_time),
            late=float(dd.order_outcomes.late),
            seasonality=dd.seasonality == "shared",
            pool_below=float(dd.stocking.pool_below_units_per_month),
            pool_scope=dd.stocking.pool_scope,
            activation_months=int(dd.stocking.activation_demand_months),
            publish_policy_columns=bool(dd.publish_policy_columns),
        )


# ================================================================
# Distribution helpers
# ================================================================

def nb_ppf(p: np.ndarray, mean: np.ndarray, disp: np.ndarray, kmax: int = 2000) -> np.ndarray:
    """Smallest k with P(X <= k) >= p for a negative binomial with the given
    mean and variance-to-mean ratio ``disp``; Poisson where ``disp`` is 1."""
    mean = np.asarray(mean, dtype=np.float64)
    p = np.broadcast_to(np.asarray(p, dtype=np.float64), mean.shape)
    disp = np.maximum(np.asarray(disp, dtype=np.float64), 1.0 + 1e-6)
    r = mean / (disp - 1.0)
    q = 1.0 - 1.0 / disp
    pmf = np.exp(r * np.log(1.0 / disp))
    cdf = pmf.copy()
    out = np.where(cdf >= p, 0, -1)
    for k in range(1, kmax + 1):
        if (out >= 0).all():
            break
        pmf = pmf * (k - 1 + r) / k * q
        cdf = cdf + pmf
        out = np.where((out < 0) & (cdf >= p), k, out)
    return np.where(out < 0, kmax, out)


def _season_table(enabled: bool) -> np.ndarray:
    """(2 * n_codes, 13) multiplicative index by calendar month, mean 1 over the year.

    The second half is for warehouses in the southern hemisphere."""
    n_codes = len(_SEASON_CODES) + 1
    table = np.ones((2 * n_codes, 13), dtype=np.float64)
    if enabled:
        for name, code in _SEASON_CODES.items():
            raw = np.array(SEASONALITY_MONTH_FACTORS[name], dtype=np.float64)
            table[code, 1:] = raw / raw.mean()
            south = np.roll(raw, -6) if name in SEASONS_BY_HEMISPHERE else raw
            table[n_codes + code, 1:] = south / raw.mean()
    return table


def _round_order(qty: np.ndarray, case: np.ndarray, mu_month: np.ndarray, rule: str, max_weeks: float) -> np.ndarray:
    qty = np.maximum(qty, 0).astype(np.int64)
    cases = (np.ceil(qty / case) * case).astype(np.int64)
    if rule == "always":
        out = cases
    elif rule == "never":
        out = qty
    else:
        weeks_units = mu_month * max_weeks / WEEKS_PER_MONTH
        if rule == "max_weeks":
            out = np.where(case <= weeks_units, cases, qty)
        else:  # min_order
            out = np.maximum(qty, np.minimum(case, np.ceil(weeks_units))).astype(np.int64)
    return np.where(qty > 0, out, 0)


def _salt(base: int, seed: int) -> int:
    return (base + int(seed) * 1_000_003) % (1 << 61)


# ================================================================
# Inputs (main process, global)
# ================================================================

def _read(path: Path, columns) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)
    import pyarrow.parquet as pq
    names = set(pq.read_schema(str(path)).names)
    return pd.read_parquet(path, columns=[c for c in columns if c in names])


def _companies(cfg_models: Any, parquet_dims: Path) -> Tuple[float, float]:
    """Share of customers that are companies, and how many times the units of a
    person they take per line on average."""
    from src.facts.sales.prep.dimension_loaders import organization_scores
    from src.facts.sales.sales_models.quantity_model import organization_times

    segments = getattr(cfg_models, "segments", None)
    organization = getattr(segments, "organization", None)
    if organization is None or not (segments.enabled and organization.enabled):
        return 0.0, 1.0
    customers = _read(parquet_dims / "customers.parquet", ["CustomerID", "CustomerKey", "CustomerType"])
    profile = _read(
        parquet_dims / "organization_profile.parquet",
        ["CustomerKey", "NumberOfEmployees", "NumberOfLocations", "ProcurementCycle", "IsStrategicAccount"],
    ).drop_duplicates("CustomerKey")
    if customers.empty or profile.empty or "CustomerType" not in customers.columns:
        return 0.0, 1.0
    # One row per customer, also with customer history on.
    customers = customers.drop_duplicates("CustomerID" if "CustomerID" in customers.columns else "CustomerKey")
    share = float((customers["CustomerType"].astype(str).str.casefold() == "organization").mean())
    scale, procurement = organization_scores(profile)
    times = organization_times(scale, 0.5 if procurement is None else procurement, organization)
    return share, float(np.mean(times))


def _range_factor(cfg: Any, parquet_dims: Path, shopping: Any) -> np.ndarray:
    """How much the ranges of the stores raise or lower the share of each subcategory.

    Every store spreads its sales over what it carries, so food gains what a
    convenience store does not sell in furniture.
    """
    from src.facts.sales.prep.dimension_loaders import store_weights
    from src.facts.sales.prep.shopping import build_store_ranges

    flat = np.ones(shopping.subcat_keys.size, dtype=np.float64)
    assortment = getattr(getattr(cfg, "stores", None), "assortment", None)
    stores = _read(parquet_dims / "stores.parquet", ["StoreKey", "StoreType", "RevenueClass"])
    if assortment is None or not assortment.enabled or stores.empty or "StoreType" not in stores.columns:
        return flat
    keys = stores["StoreKey"].to_numpy(np.int64)
    carries = build_store_ranges(
        keys, stores["StoreType"].astype(str).to_numpy(), shopping, assortment.coverage, assortment.seed,
    )[keys]
    demand = np.bincount(shopping.product_subcat_pos, weights=shopping.product_base_weight)
    size = store_weights(stores, getattr(getattr(cfg, "sales", None), "store_demand_weight", None))
    # For a replacement (a television, a laptop) people go to a store that has it.
    planned = np.asarray(shopping.subcat_cycle_months) > 0
    usual = np.where(planned, 0.0, demand)
    served = np.maximum(carries @ usual, 1e-12)
    factor = (carries * (size / size.sum() / served)[:, None]).sum(axis=0) * usual.sum()
    return np.where(planned, 1.0, factor)


def _warehouse_share(cfg: Any, parquet_dims: Path, shopping: Any) -> pd.DataFrame:
    """Share of the chain's sales of each subcategory [warehouse, subcategory
    position] that each warehouse can expect from the settings.

    Where the customers live and how sales chooses a store for them (nearby and
    larger stores, the online stores everywhere) decide it, and what each store
    carries: for a replacement such as a television people go to a store that
    has it, other shopping stays in the usual store, which spreads its sales
    over its range. Falls back to the share of stores.
    """
    from src.facts.sales.prep.dimension_loaders import store_weights
    from src.facts.sales.prep.shopping import build_store_choice, build_store_ranges

    n_sub = int(np.asarray(shopping.subcat_keys).size)

    stores = _read(
        parquet_dims / "stores.parquet",
        ["StoreKey", "StoreType", "RevenueClass", "GeographyKey", "WarehouseKey"],
    )
    if stores.empty or "WarehouseKey" not in stores.columns:
        return pd.DataFrame(dtype=np.float64)
    by_store = stores.groupby("WarehouseKey").size() / len(stores)
    by_store = pd.DataFrame(np.repeat(by_store.to_numpy()[:, None], n_sub, axis=1), index=by_store.index)
    geography = _read(parquet_dims / "geography.parquet", ["GeographyKey", "Country", "Latitude", "Longitude"])
    customers = _read(parquet_dims / "customers.parquet", ["GeographyKey", "IsCurrent"])
    if geography.empty or customers.empty or "GeographyKey" not in stores.columns:
        return by_store
    if "IsCurrent" in customers.columns:
        customers = customers[customers["IsCurrent"].fillna(1).astype(np.int64) == 1]
    keys = stores["StoreKey"].to_numpy(np.int64)
    weight_cfg = getattr(getattr(cfg, "sales", None), "store_demand_weight", None)
    choice = build_store_choice(
        geography, keys,
        dict(zip(keys.tolist(), stores["GeographyKey"].astype(np.int64).tolist())),
        dict(zip(keys.tolist(), stores["StoreType"].astype(str).tolist()))
        if "StoreType" in stores.columns else None,
        store_weights(stores, weight_cfg) if weight_cfg else None,
    )
    home = choice["store_home_weight"]
    geo = customers["GeographyKey"].dropna().astype(np.int64).to_numpy()
    geo = geo[(geo >= 0) & (geo < home.shape[0])]
    people = np.bincount(geo, minlength=home.shape[0]).astype(np.float64)
    lives = people > 0
    home, people = home[lives], people[lives]
    home_share = home / np.maximum(home.sum(axis=1, keepdims=True), 1e-300)
    visits = people @ home_share                               # [store]
    if visits.sum() <= 0:
        return by_store

    carries = np.ones((keys.size, n_sub), dtype=bool)
    assortment = getattr(getattr(cfg, "stores", None), "assortment", None)
    if assortment is not None and assortment.enabled and "StoreType" in stores.columns:
        carries = build_store_ranges(
            keys, stores["StoreType"].astype(str).to_numpy(), shopping,
            assortment.coverage, assortment.seed,
        )[keys]
    c = carries.astype(np.float64)
    demand = np.bincount(shopping.product_subcat_pos, weights=shopping.product_base_weight, minlength=n_sub)
    planned = np.asarray(shopping.subcat_cycle_months) > 0
    usual = np.where(planned, 0.0, demand)
    served = np.maximum(c @ usual, 1e-12)
    store_sub = (visits / served)[:, None] * c                 # ordinary shopping
    # Replacements: people go to the stores near them that carry the item.
    reach = home[:, :, None] * c[None, :, :]                   # [city, store, subcategory]
    reach = reach / np.maximum(reach.sum(axis=1, keepdims=True), 1e-300)
    store_sub[:, planned] = np.einsum("g,gsj->sj", people, reach[:, :, planned])
    store_sub = store_sub / np.maximum(store_sub.sum(axis=0, keepdims=True), 1e-300)
    return pd.DataFrame(store_sub, index=stores["WarehouseKey"].to_numpy()).groupby(level=0).sum()


def _expected_units(
    cfg: Any, parquet_dims: Path, prof: pd.DataFrame, fam_of_pk: pd.Series, n_months: int,
) -> pd.Series:
    """Units per month that the settings lead to expect of each product family.

    Sales draws from one version per product, so each family counts once.
    """
    return _family_demand(cfg, parquet_dims, prof, fam_of_pk, n_months)[0]


def _family_demand(
    cfg: Any, parquet_dims: Path, prof: pd.DataFrame, fam_of_pk: pd.Series, n_months: int,
) -> Tuple[pd.Series, pd.Series, Any]:
    """Expected units per month of each family, the subcategory position of
    each family, and the product shopping tables."""
    from src.facts.sales.prep.shopping import build_product_shopping
    from src.facts.sales.sales_logic.globals import State
    from src.facts.sales.sales_models.quantity_model import expected_units

    rows = getattr(getattr(cfg, "sales", None), "total_rows", None) or 0
    products = _read(
        parquet_dims / "products.parquet", ["ProductKey", "SubcategoryKey", "ListPrice", "IsCurrent"],
    )
    products = products.drop_duplicates("ProductKey").set_index("ProductKey").reindex(prof.index)
    current = (
        products["IsCurrent"].eq(1).to_numpy() if "IsCurrent" in products.columns
        else np.ones(len(products), dtype=bool)
    )
    family = fam_of_pk.to_numpy(np.int64)
    # The current version of each family, or its last one.
    order = np.lexsort((np.arange(family.size), current, family))
    one = np.sort(order[np.append(np.diff(family[order]) != 0, True)]) if family.size else order
    products, prof, family = products.iloc[one], prof.iloc[one], family[one]

    subcats = _read(parquet_dims / "product_subcategory.parquet", ["SubcategoryKey", "Subcategory"])
    names = dict(zip(subcats["SubcategoryKey"], subcats["Subcategory"])) if not subcats.empty else {}
    subcat = (
        pd.to_numeric(products["SubcategoryKey"], errors="coerce").fillna(0).to_numpy(np.int32)
        if "SubcategoryKey" in products.columns else None
    )
    price = (
        pd.to_numeric(products["ListPrice"], errors="coerce").to_numpy(np.float64)
        if "ListPrice" in products.columns else None
    )
    pop = (
        pd.to_numeric(prof["PopularityScore"], errors="coerce").to_numpy(np.float64)
        if "PopularityScore" in prof.columns else None
    )
    shopping = build_product_shopping(
        subcat, None, names, pop, np.ones(len(prof)), np.zeros(len(prof)),
    )
    weight = shopping.product_base_weight * _range_factor(cfg, parquet_dims, shopping)[
        shopping.product_subcat_pos
    ]
    per_line = expected_units(
        shopping.product_extra_units, price, shopping.product_subcat_pos, pop,
        *_companies(getattr(State, "models_cfg", None), parquet_dims),
    )
    lines = float(rows) * weight / max(float(weight.sum()), 1e-12)
    return (
        pd.Series(lines * per_line / max(n_months, 1), index=family),
        pd.Series(np.asarray(shopping.product_subcat_pos, dtype=np.int64), index=family),
        shopping,
    )


def _warehouse_pools(wh: pd.DataFrame, geo: pd.DataFrame, scope: str) -> Tuple[Dict[int, int], Dict[int, int]]:
    """Return {warehouse: pool id} and {pool id: hub warehouse}."""
    if wh.empty:
        return {}, {}
    wh = wh.copy()
    if "GeographyKey" in wh.columns and not geo.empty and "Continent" in geo.columns:
        wh = wh.merge(geo[["GeographyKey", "Continent"]], on="GeographyKey", how="left")
    if "Continent" not in wh.columns:
        wh["Continent"] = "?"
    if "Country" not in wh.columns:
        wh["Country"] = "?"
    if "Capacity" not in wh.columns:
        wh["Capacity"] = 0
    keys = wh["WarehouseKey"].astype(np.int64).to_numpy()
    if scope == "continent":
        label = wh["Continent"].fillna("?").astype(str).to_numpy()
    elif scope == "country":
        label = wh["Country"].fillna("?").astype(str).to_numpy()
    else:
        label = np.full(len(wh), "all", dtype=object)
    label = np.where(keys == ONLINE_WAREHOUSE_KEY, "online", label)
    pools = {lab: i for i, lab in enumerate(sorted(set(label.tolist())))}
    pool_of = {int(k): pools[lab] for k, lab in zip(keys, label)}
    cap = pd.to_numeric(wh["Capacity"], errors="coerce").fillna(0).to_numpy()
    order = np.lexsort((keys, -cap))       # capacity desc, then key asc
    hub_of: Dict[int, int] = {}
    for i in order:
        hub_of.setdefault(pools[label[i]], int(keys[i]))
    return pool_of, hub_of


def build_inputs(demand: pd.DataFrame, parquet_dims: Path, cfg: Any, params: DemandDrivenParams) -> Dict[str, Any]:
    """Assemble per-pair arrays and the cross-product series from demand and dimensions.

    Uses only dimension data, configuration and the demand itself; every
    quantity that spans products (pooled variance ratio, ABC ranking) is
    causal: the value at month t uses demand up to t.
    """
    parquet_dims = Path(parquet_dims)
    versions = _product_versions(parquet_dims)
    if versions is not None:
        # Stock is held per family, under the key of its current version.
        rep = pd.Series(versions["family_rep"], index=versions["key"])
        demand = demand.assign(
            ProductKey=demand["ProductKey"].map(rep).fillna(demand["ProductKey"]).astype(np.int64),
        )
    ym = demand["Year"].astype(np.int64) * 12 + demand["Month"].astype(np.int64) - 1
    m0, m1 = int(ym.min()), int(ym.max())
    abs_month = np.arange(m0, m1 + 1, dtype=np.int64)
    T = len(abs_month)
    cal = (abs_month % 12 + 1).astype(np.int64)

    pairs = demand[["ProductKey", "WarehouseKey"]].drop_duplicates().sort_values(["ProductKey", "WarehouseKey"])
    pairs = pairs.reset_index(drop=True)
    pk = pairs["ProductKey"].to_numpy(np.int64)
    wk = pairs["WarehouseKey"].to_numpy(np.int64)
    n = len(pairs)
    row = pd.MultiIndex.from_frame(pairs).get_indexer(
        pd.MultiIndex.from_frame(demand[["ProductKey", "WarehouseKey"]].astype(np.int64))
    )
    D = np.zeros((n, T), dtype=np.float64)
    np.add.at(D, (row, (ym.to_numpy() - m0)), demand["QuantitySold"].to_numpy(np.float64))
    has = D > 0
    first = np.where(has.any(axis=1), has.argmax(axis=1), T).astype(np.int64)

    # Product attributes.
    prof = _read(parquet_dims / "product_profile.parquet",
                 ["ProductKey", "ProductID", "LeadTimeDays", "CasePackQty", "SeasonalityProfile",
                  "IsFragile", "PopularityScore"])
    prof = prof.drop_duplicates("ProductKey", keep="last").set_index("ProductKey")
    p = prof.reindex(pk)
    lead_days = pd.to_numeric(p.get("LeadTimeDays"), errors="coerce").fillna(14).clip(lower=0).to_numpy(np.float64)
    case = pd.to_numeric(p.get("CasePackQty"), errors="coerce").fillna(1).clip(lower=1).to_numpy(np.int64)
    fragile = pd.to_numeric(p.get("IsFragile"), errors="coerce").fillna(0).to_numpy(np.int64) == 1
    season_code = p.get("SeasonalityProfile", pd.Series(index=p.index, dtype=object)).map(_SEASON_CODES)
    season_code = season_code.fillna(0).to_numpy(np.int64)

    # Families: ProductID groups product-SCD2 versions; otherwise the product itself.
    if "ProductID" in prof.columns:
        fam_of_pk = pd.to_numeric(prof["ProductID"], errors="coerce").fillna(pd.Series(prof.index, index=prof.index))
    else:
        fam_of_pk = pd.Series(prof.index, index=prof.index)
    fam_of_pk = fam_of_pk.astype(np.int64)
    pair_fam = pd.Series(pk).map(fam_of_pk).fillna(pd.Series(pk)).astype(np.int64).to_numpy()

    # Popularity prior: expected units of the family x warehouse share.
    fam_units, fam_subcat, shopping = _family_demand(cfg, parquet_dims, prof, fam_of_pk, T)
    all_fams = np.union1d(fam_units.index.to_numpy(np.int64), np.unique(pair_fam))
    fam_prior = fam_units.reindex(all_fams).fillna(0.0).to_numpy(np.float64)

    wh_share = _warehouse_share(cfg, parquet_dims, shopping)
    pair_sub = pd.Series(pair_fam).map(fam_subcat[~fam_subcat.index.duplicated()]).fillna(-1).to_numpy(np.int64)
    wh_row = wh_share.index.get_indexer(wk)
    ok = (wh_row >= 0) & (pair_sub >= 0) & (pair_sub < wh_share.shape[1])
    pair_wh_share = np.zeros(wk.size, dtype=np.float64)
    pair_wh_share[ok] = wh_share.to_numpy()[wh_row[ok], pair_sub[ok]]
    fam_index = pd.Index(all_fams)
    pair_fam_idx = fam_index.get_indexer(pair_fam)
    prior = fam_prior[pair_fam_idx] * pair_wh_share

    # Warehouses: shrinkage rate and pools.
    wh = _read(parquet_dims / "warehouses.parquet",
               ["WarehouseKey", "GeographyKey", "Country", "Capacity", "TargetShrinkageRatePct"])
    geo = _read(parquet_dims / "geography.parquet", ["GeographyKey", "Continent", "Latitude"])
    pool_of, hub_of = _warehouse_pools(wh, geo, params.pool_scope)
    shrink_pct = (wh.set_index("WarehouseKey")["TargetShrinkageRatePct"]
                  if "TargetShrinkageRatePct" in wh.columns else pd.Series(dtype=np.float64))
    shrink_pct = pd.to_numeric(shrink_pct, errors="coerce")
    shrink_pct = shrink_pct[np.isfinite(shrink_pct) & (shrink_pct >= 0)]
    wh_shrink = {int(k): float(v) / 100.0 for k, v in shrink_pct.items()}

    # Seasonality, deseasonalized observations and the pooled variance ratio.
    season = _season_table(params.seasonality)
    south = set()
    if {"GeographyKey", "WarehouseKey"} <= set(wh.columns) and "Latitude" in geo.columns:
        below = geo.loc[pd.to_numeric(geo["Latitude"], errors="coerce") < 0, "GeographyKey"]
        south = set(wh.loc[wh["GeographyKey"].isin(below), "WarehouseKey"].astype(int))
    south.discard(ONLINE_WAREHOUSE_KEY)
    season_code = season_code + (len(_SEASON_CODES) + 1) * np.isin(wk, sorted(south))
    pair_season = season[season_code]                                  # (n, 13)
    obs = np.arange(T)[None, :] >= first[:, None]
    d_ds = np.where(obs, D / pair_season[:, cal], 0.0)
    nobs = np.cumsum(obs, axis=1, dtype=np.float64)
    s1 = np.cumsum(d_ds, axis=1)
    s2 = np.cumsum(d_ds * d_ds, axis=1)
    m_hat = s1 / np.maximum(nobs, 1.0)
    v_hat = np.maximum(s2 / np.maximum(nobs, 1.0) - m_hat ** 2, 0.0)
    ok = nobs >= 3
    num = np.where(ok, v_hat, 0.0).sum(axis=0)
    den = np.where(ok, m_hat, 0.0).sum(axis=0)
    pooled_disp = np.where(den > 1e-9, num / np.maximum(den, 1e-9), DISP_DEFAULT)
    del d_ds, s1, s2, m_hat, v_hat, ok

    # Reviews: the first month, then every January.
    review_starts = np.array([0] + [t for t in range(1, T) if cal[t] == 1], dtype=np.int64)
    review_of_t = np.searchsorted(review_starts, np.arange(T), side="right") - 1
    R = len(review_starts)

    # Trailing-window statistics at each review (months [start-12, start-1]).
    cumD = np.concatenate([np.zeros((n, 1)), np.cumsum(D, axis=1)], axis=1)
    cumO = np.concatenate([np.zeros((n, 1)), np.cumsum(obs, axis=1, dtype=np.float64)], axis=1)
    k = params.prior_k
    abc = np.full((n, R), 2, dtype=np.int8)
    route = np.full((n, R), -1, dtype=np.int64)
    allowed = (set(_ABC_CODE[c] for c in params.abc_filter if c in _ABC_CODE)
               if params.abc_filter is not None else {0, 1, 2})
    pair_pool = np.array([pool_of.get(int(w), -1 - int(w)) for w in wk], dtype=np.int64)
    pair_hub = np.array([hub_of.get(int(pp), int(w)) if pp >= 0 else int(w)
                         for pp, w in zip(pair_pool, wk)], dtype=np.int64)
    n_fam = len(all_fams)
    for r, start in enumerate(review_starts):
        lo = max(0, int(start) - REVIEW_WINDOW)
        win_sum = cumD[:, start] - cumD[:, lo]
        win_obs = cumO[:, start] - cumO[:, lo]
        # Family ABC on the credibility-weighted monthly rate.
        f_sum = np.bincount(pair_fam_idx, weights=win_sum, minlength=n_fam)
        f_first = np.full(n_fam, T, dtype=np.int64)
        np.minimum.at(f_first, pair_fam_idx, first)
        f_obs = np.clip(int(start) - np.maximum(f_first, lo), 0, None).astype(np.float64)
        f_rate = (f_sum + k * fam_prior) / (f_obs + k) if k > 0 else np.where(f_obs > 0, f_sum / np.maximum(f_obs, 1), fam_prior)
        order = np.lexsort((all_fams, -f_rate))
        f_class = np.full(n_fam, 2, dtype=np.int8)
        n_a = int(round(n_fam * ABC_SHARES[0]))
        n_b = int(round(n_fam * ABC_SHARES[1]))
        f_class[order[:n_a]] = 0
        f_class[order[n_a:n_b]] = 1
        abc[:, r] = f_class[pair_fam_idx]
        # Pooling on the pair's credibility-weighted monthly rate.
        rate = (win_sum + k * prior) / (win_obs + k) if k > 0 else np.where(win_obs > 0, win_sum / np.maximum(win_obs, 1), prior)
        fast = (rate >= params.pool_below) if params.pool_below > 0 else np.ones(n, dtype=bool)
        dest = np.where(fast | (wk == ONLINE_WAREHOUSE_KEY), wk, pair_hub)
        stocked = np.isin(abc[:, r], list(allowed))
        route[:, r] = np.where(stocked, dest, -1)

    shrink_rate_wk = {int(w): wh_shrink.get(int(w), params.shrinkage_rate) for w in np.unique(np.concatenate([wk, pair_hub]))}

    return {
        "abs_month": abs_month, "cal": cal, "T": T,
        "review_starts": review_starts, "review_of_t": review_of_t,
        "pk": pk, "wk": wk, "D": D, "first": first, "prior": prior,
        "lead_days": lead_days, "case": case, "fragile": fragile, "season_code": season_code,
        "south": np.array(sorted(south), dtype=np.int64),
        "pool": pair_pool, "abc": abc, "route": route,
        "pooled_disp": pooled_disp, "season": season,
        "shrink_rate_wk": shrink_rate_wk,
        "versions": versions,
    }


def _product_versions(parquet_dims: Path) -> Optional[Dict[str, np.ndarray]]:
    """Versions of each product family, or None when every family has one.

    ``family_rep`` is the key stock is held under: the current version, or the
    latest one. ``comp`` (sorted) is family_rep * VERSION_STRIDE + the first
    absolute month whose first day the version covers; ``comp_key`` its key.
    """
    products = _read(
        parquet_dims / "products.parquet",
        ["ProductKey", "ProductID", "EffectiveStartDate", "IsCurrent"],
    )
    if products.empty or not {"ProductID", "EffectiveStartDate"} <= set(products.columns):
        return None
    products = products.drop_duplicates("ProductKey")
    if not products["ProductID"].duplicated().any():
        return None
    key = products["ProductKey"].to_numpy(np.int64)
    family = pd.to_numeric(products["ProductID"], errors="coerce").fillna(-1).to_numpy(np.int64)
    start = pd.to_datetime(products["EffectiveStartDate"], errors="coerce")
    first_month = (start.dt.year * 12 + start.dt.month - 1 + (start.dt.day > 1)).fillna(0)
    first_month = first_month.to_numpy(np.int64)
    current = (
        products["IsCurrent"].fillna(0).astype(np.int64).to_numpy() == 1
        if "IsCurrent" in products.columns else np.zeros(key.size, dtype=bool)
    )
    # Representative: the current version, else the one that starts last.
    order = np.lexsort((key, first_month, current, family))
    last = np.append(family[order][1:] != family[order][:-1], True)
    rep_of_family = pd.Series(key[order][last], index=family[order][last])
    family_rep = rep_of_family.reindex(family).to_numpy(np.int64)
    comp = family_rep * VERSION_STRIDE + first_month
    by = np.lexsort((key, comp))
    return {
        "key": key, "family_rep": family_rep,
        "comp": comp[by], "comp_key": key[by],
    }


def _version_keys(versions: Dict[str, np.ndarray], rep: np.ndarray, abs_month: np.ndarray) -> np.ndarray:
    """Key of the version valid on the first day of each month; the family's
    first version before it starts."""
    comp, comp_key = versions["comp"], versions["comp_key"]
    rep = np.asarray(rep, dtype=np.int64)
    at = np.searchsorted(comp, rep * VERSION_STRIDE + np.asarray(abs_month, dtype=np.int64), side="right") - 1
    first = np.searchsorted(comp, rep * VERSION_STRIDE, side="left")
    own = (at >= 0) & (comp[np.maximum(at, 0)] // VERSION_STRIDE == rep)
    pick = np.where(own, at, first)
    found = (pick < comp.size) & (comp[np.minimum(pick, comp.size - 1)] // VERSION_STRIDE == rep)
    return np.where(found, comp_key[np.minimum(pick, comp.size - 1)], rep)


_PAIR_KEYS = ("pk", "wk", "D", "first", "prior", "lead_days", "case", "fragile",
              "season_code", "pool", "abc", "route")


def subset_inputs(inputs: Dict[str, Any], products: np.ndarray) -> Dict[str, Any]:
    """Restrict the per-pair arrays to *products*; global series are shared."""
    mask = np.isin(inputs["pk"], products)
    out = dict(inputs)
    for key in _PAIR_KEYS:
        out[key] = inputs[key][mask]
    return out


# ================================================================
# Simulation (per product set)
# ================================================================

def simulate(inputs: Dict[str, Any], params: DemandDrivenParams) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Simulate stock points for the products in *inputs*.

    Returns the monthly (or quarterly) snapshot and diagnostics counting units
    moved between stock points at reviews (``transferred``) and units that left
    with a product that stopped being stocked (``exited``).
    """
    T = int(inputs["T"])
    cal = inputs["cal"]
    abs_month = inputs["abs_month"]
    review_starts = inputs["review_starts"]
    review_of_t = inputs["review_of_t"]
    pooled = inputs["pooled_disp"]
    season = inputs["season"]
    D = inputs["D"]
    first = inputs["first"]
    prior = inputs["prior"]
    route = inputs["route"]
    n, R = route.shape
    diag = {"transferred": 0, "exited": 0}
    if n == 0 or T == 0:
        return empty_snapshot(params), diag

    # ---- stock points: unique (product, stocking warehouse) over all reviews
    pk = inputs["pk"]
    sp_pk_all = np.repeat(pk[:, None], R, axis=1)
    valid = route >= 0
    keys = np.unique(np.stack([sp_pk_all[valid], route[valid]], axis=1), axis=0) if valid.any() else np.zeros((0, 2), np.int64)
    n_sp = len(keys)
    if n_sp == 0:
        return empty_snapshot(params), diag
    sp_pk = keys[:, 0].astype(np.int64)
    sp_wk = keys[:, 1].astype(np.int64)
    sp_key = sp_pk * 100_000 + sp_wk
    sp_index = pd.Index(sp_key)
    sp_of_pair = np.full((n, R), -1, dtype=np.int64)
    for r in range(R):
        v = valid[:, r]
        sp_of_pair[v, r] = sp_index.get_indexer(pk[v] * 100_000 + route[v, r])
    exists = np.zeros((n_sp, R), dtype=bool)
    sp_class = np.full((n_sp, R), 2, dtype=np.int8)
    for r in range(R):
        v = sp_of_pair[:, r] >= 0
        exists[sp_of_pair[v, r], r] = True
        sp_class[sp_of_pair[v, r], r] = inputs["abc"][v, r]

    # Per stock point product attributes (identical across a product's pairs).
    first_pair_of_product = pd.Series(np.arange(n)).groupby(pk).first()
    rep = first_pair_of_product.reindex(sp_pk).to_numpy()
    lead_days = inputs["lead_days"][rep]
    case = inputs["case"][rep]
    fragile = inputs["fragile"][rep]
    n_codes = season.shape[0] // 2
    sp_code = inputs["season_code"][rep] % n_codes + n_codes * np.isin(sp_wk, inputs["south"])
    sp_season = season[sp_code]                                        # (n_sp, 13)
    pair_pool = inputs["pool"]
    # Pool of a stock point = pool of the pairs routed to it (all share one pool).
    sp_pool = np.full(n_sp, np.iinfo(np.int64).min, dtype=np.int64)
    for r in range(R):
        v = sp_of_pair[:, r] >= 0
        sp_pool[sp_of_pair[v, r]] = pair_pool[v]
    shrink_rate = np.array([inputs["shrink_rate_wk"].get(int(w), params.shrinkage_rate) for w in sp_wk])
    monthly_shrink = (shrink_rate / 12.0) * np.where(fragile, 2.5, 1.0) if params.shrinkage_enabled else np.zeros(n_sp)

    # Lead time and protection interval (lead time + one review month).
    if params.lead_time == "fractional":
        L = lead_days / DAYS_PER_MONTH
        base_offset = 1 + np.floor(L).astype(np.int64)
        frac = L - np.floor(L)
    else:
        L = np.maximum(1.0, np.round(lead_days / 30.0))
        base_offset = L.astype(np.int64)
        frac = np.zeros(n_sp)
    P = L + 1.0
    J = int(np.ceil(P.max())) + 1
    # F[sp, c]: seasonal demand multiplier over P months starting at calendar month c.
    F = np.zeros((n_sp, 13))
    for c in range(1, 13):
        for j in range(J):
            F[:, c] += sp_season[:, (c - 1 + j) % 12 + 1] * np.clip(P - j, 0.0, 1.0)
    svc_by_class = np.array(params.service_levels, dtype=np.float64)
    z_by_class = np.array([statistics.NormalDist().inv_cdf(s) for s in params.service_levels])

    # ---- pair forecast state
    a = params.alpha
    k_prior = params.prior_k
    pair_season = season[inputs["season_code"]]
    level = np.zeros(n)
    cz = np.zeros(n)
    cp = np.ones(n)
    since = np.ones(n)
    tprob = np.zeros(n)
    nobs = np.zeros(n)
    nz = np.zeros(n)
    sd1 = np.zeros(n)
    sd2 = np.zeros(n)
    mu_pair = prior.copy()
    disp_pair = np.full(n, DISP_DEFAULT)

    # ---- stock point state
    on_hand = np.zeros(n_sp, dtype=np.int64)
    on_order = np.zeros(n_sp, dtype=np.int64)
    arrivals = np.zeros((n_sp, T + int(base_offset.max()) + 3), dtype=np.int64)
    active = np.zeros(n_sp, dtype=bool)

    out_shape = (n_sp, T)
    o_qoh = np.zeros(out_shape, np.int64)
    o_onord = np.zeros(out_shape, np.int64)
    o_sold = np.zeros(out_shape, np.int64)
    o_recv = np.zeros(out_shape, np.int64)
    o_shrink = np.zeros(out_shape, np.int64)
    o_flag = np.zeros(out_shape, bool)
    o_short = np.zeros(out_shape, np.int64)
    o_days = np.zeros(out_shape, np.int64)
    o_ord = np.zeros(out_shape, np.int64)
    o_rop = np.zeros(out_shape, np.int64)
    o_S = np.zeros(out_shape, np.int64)
    o_active = np.zeros(out_shape, bool)

    salt_out = _salt(SALT_OUTCOME, params.seed)
    salt_arr = _salt(SALT_ARRIVAL, params.seed)
    salt_shrink = _salt(SALT_SHRINK, params.seed)
    # First month in which the product sold anywhere.
    family_first = pd.Series(first).groupby(pk).transform("min").to_numpy(np.int64)
    SPD = np.zeros((n_sp, T))
    window_count = np.zeros((n_sp, T), dtype=np.int64)

    def sp_aggregates(t_pool: int, routed: np.ndarray, observed: np.ndarray):
        use = (routed >= 0) & observed
        mu = np.bincount(routed[use], weights=mu_pair[use], minlength=n_sp)
        var = np.bincount(routed[use], weights=mu_pair[use] * disp_pair[use], minlength=n_sp)
        disp = np.where(mu > 1e-12, var / np.maximum(mu, 1e-12), pooled[t_pool])
        return mu, np.clip(disp, 1.0, DISP_MAX)

    def levels(mu: np.ndarray, disp: np.ndarray, start_cal: int, cls: np.ndarray):
        lam = mu * F[:, start_cal]
        svc = svc_by_class[cls]
        S = np.empty(n_sp)
        slow = lam <= NB_MAX_MEAN
        if slow.any():
            S[slow] = nb_ppf(svc[slow], lam[slow], disp[slow])
        fast = ~slow
        if fast.any():
            S[fast] = np.ceil(lam[fast] + z_by_class[cls[fast]] * np.sqrt(lam[fast] * disp[fast]))
        return np.maximum(S, 0).astype(np.int64)

    for t in range(T):
        r = int(review_of_t[t])
        routed = sp_of_pair[:, r]
        transfer_in = np.zeros(n_sp, dtype=np.int64)

        if t == review_starts[r]:
            # Routed demand under this review's routing, and trailing demand-month counts.
            SPD[:] = 0.0
            v = routed >= 0
            if v.any():
                np.add.at(SPD, routed[v], D[v])
            pos_c = np.concatenate([np.zeros((n_sp, 1), np.int64), np.cumsum(SPD > 0, axis=1)], axis=1)
            idx = np.arange(T)
            window_count[:] = pos_c[:, idx + 1] - pos_c[:, np.maximum(idx + 1 - REVIEW_WINDOW, 0)]
            if r > 0:
                retired = np.flatnonzero(active & ~exists[:, r])
                if retired.size:
                    trailing = SPD[:, max(0, t - REVIEW_WINDOW):t].sum(axis=1)
                    # Only stock points the history already justifies: a stock point
                    # that exists solely because of later demand must not receive units.
                    candidates = exists[:, r] & (active | (trailing > 0))
                    for i in retired:
                        dest = _transfer_destination(i, sp_pk, sp_wk, sp_pool, candidates, routed,
                                                     inputs["pk"], inputs["wk"], first < t, trailing)
                        units = int(on_hand[i])
                        if dest >= 0:
                            transfer_in[dest] += units
                            arrivals[dest, t:] += arrivals[i, t:]
                            on_order[dest] += on_order[i]
                            diag["transferred"] += units
                            active[dest] = True
                        else:
                            diag["exited"] += units
                        on_hand[i] = 0
                        on_order[i] = 0
                        arrivals[i, t:] = 0
                        active[i] = False

        # Activation: demand in enough of the trailing 12 months (this one
        # included). In the first year, the months before the data count with
        # the chance of a sale that the expected demand gives.
        observed = first <= t
        early = t < REVIEW_WINDOW - 1
        counted = observed | (early & (family_first <= t))
        demand_months = window_count[:, t].astype(np.float64)
        if early:
            v = (routed >= 0) & counted
            expected = np.bincount(routed[v], weights=prior[v], minlength=n_sp)
            demand_months = demand_months + (REVIEW_WINDOW - 1 - t) * (1.0 - np.exp(-expected))
        newly = exists[:, r] & ~active & (demand_months >= params.activation_months - 1e-9)
        opening = np.zeros(n_sp, dtype=np.int64)
        if newly.any():
            mu0, disp0 = sp_aggregates(t, routed, counted)
            S0 = levels(mu0, disp0, int(cal[t]), sp_class[:, r])
            opening = np.where(newly, np.maximum(S0 - (on_hand + transfer_in + on_order), 0), 0)
            active |= newly

        rec = (arrivals[:, t] + transfer_in + opening) * active
        on_hand += rec
        on_order = np.maximum(on_order - arrivals[:, t] * active, 0)

        # Shrinkage (annual rate spread over months), rounded up or down at
        # random so the expected units are lost also where they are fractional.
        lost = on_hand * monthly_shrink * active
        whole = np.floor(lost)
        extra_unit = hash_u01(salt_shrink, sp_key, np.full(n_sp, abs_month[t])) < (lost - whole)
        shrink = np.minimum(whole.astype(np.int64) + extra_unit, on_hand)
        on_hand -= shrink
        sold = np.rint(SPD[:, t]).astype(np.int64) * active
        short = np.maximum(sold - on_hand, 0)
        on_hand = np.maximum(on_hand - sold, 0)
        daily = np.maximum(1.0, sold / 30.0)
        days = np.where(short > 0, np.minimum(30, np.ceil(short / daily)), 0).astype(np.int64)

        # Pair forecasts: update with this month's demand, deseasonalized.
        newly_obs = first == t
        if newly_obs.any():
            level[newly_obs] = prior[newly_obs]
            cz[newly_obs] = np.maximum(prior[newly_obs], 1.0)
            cp[newly_obs] = 1.0
            since[newly_obs] = 1.0
            tprob[newly_obs] = np.minimum(prior[newly_obs], 1.0)
        d = np.where(observed, D[:, t] / pair_season[:, cal[t]], 0.0)
        pos = observed & (d > 0)
        level = np.where(observed, a * d + (1 - a) * level, level)
        cz = np.where(pos, a * d + (1 - a) * cz, cz)
        cp = np.where(pos, a * since + (1 - a) * cp, cp)
        since = np.where(pos, 1.0, np.where(observed, since + 1.0, since))
        tprob = np.where(observed, a * (d > 0) + (1 - a) * tprob, tprob)
        nobs += observed
        nz += pos
        sd1 += d
        sd2 += d * d
        m_hat = sd1 / np.maximum(nobs, 1.0)
        v_hat = np.maximum(sd2 / np.maximum(nobs, 1.0) - m_hat ** 2, 0.0)
        d_pair = np.where(m_hat > 0, v_hat / np.maximum(m_hat, 1e-9), pooled[t])
        disp_pair = np.clip((nobs * d_pair + DISP_SHRINK_MONTHS * pooled[t]) / (nobs + DISP_SHRINK_MONTHS), 1.0, DISP_MAX)
        intermittent = np.where(nz > 0, nobs / np.maximum(nz, 1.0), np.inf) > ADI_CUT
        sba = (1 - a / 2) * cz / np.maximum(cp, 1e-9)
        tsb = tprob * cz
        if params.forecast_method == "ses":
            fc = level
        elif params.forecast_method == "sba":
            fc = sba
        elif params.forecast_method == "tsb":
            fc = np.where(intermittent, tsb, level)
        else:
            fc = np.where(intermittent, sba, level)
        w = nobs / (nobs + k_prior) if k_prior > 0 else np.ones(n)
        mu_pair = np.where(observed, np.maximum(w * fc + (1 - w) * prior, 0.0), prior)

        # Policy for the order placed at the end of month t.
        mu_sp, disp_sp = sp_aggregates(t, routed, counted)
        next_cal = int(cal[t]) % 12 + 1
        S = levels(mu_sp, disp_sp, next_cal, sp_class[:, r])
        rop = np.maximum(S - np.ceil(mu_sp * sp_season[:, next_cal]).astype(np.int64), 0)
        position = on_hand + on_order
        flag = active & (position <= rop)
        qty = _round_order(np.where(flag, S - position, 0), case, mu_sp, params.case_rule, params.case_max_weeks)
        u = hash_u01(salt_out, sp_key, np.full(n_sp, abs_month[t]))
        missed = u >= params.on_time + params.late
        delay = (u >= params.on_time).astype(np.int64)
        extra = (hash_u01(salt_arr, sp_key, np.full(n_sp, abs_month[t])) < frac).astype(np.int64)
        placed = np.where(missed, 0, qty).astype(np.int64)
        offset = base_offset + extra + delay
        idx = np.flatnonzero(placed > 0)
        if idx.size:
            np.add.at(arrivals, (idx, t + offset[idx]), placed[idx])
        on_order += placed

        o_active[:, t] = active
        o_qoh[:, t] = on_hand
        o_onord[:, t] = on_order
        o_sold[:, t] = sold
        o_recv[:, t] = rec
        o_shrink[:, t] = shrink
        o_flag[:, t] = flag
        o_short[:, t] = short
        o_days[:, t] = days
        o_ord[:, t] = placed
        o_rop[:, t] = rop
        o_S[:, t] = S

    ri, ci = np.nonzero(o_active)
    if ri.size == 0:
        return empty_snapshot(params), diag
    years = abs_month // 12
    months = abs_month % 12 + 1
    dates = pd.to_datetime(pd.DataFrame({"year": years, "month": months, "day": 1}))
    df = pd.DataFrame({
        "ProductKey": sp_pk[ri].astype(np.int32),
        "WarehouseKey": sp_wk[ri].astype(np.int32),
        "SnapshotDate": dates.to_numpy()[ci],
        "QuantityOnHand": o_qoh[ri, ci].astype(np.int32),
        "QuantityOnOrder": o_onord[ri, ci].astype(np.int32),
        "QuantitySold": o_sold[ri, ci].astype(np.int32),
        "QuantityReceived": o_recv[ri, ci].astype(np.int32),
        "ShrinkageQuantity": o_shrink[ri, ci].astype(np.int32),
        "ReorderFlag": o_flag[ri, ci],
        "StockoutFlag": o_short[ri, ci] > 0,
        "DaysOutOfStock": o_days[ri, ci].astype(np.int32),
        "QuantityOrdered": o_ord[ri, ci].astype(np.int32),
        "ShortageQuantity": o_short[ri, ci].astype(np.int32),
        "ReorderPointQuantity": o_rop[ri, ci].astype(np.int32),
        "OrderUpToQuantity": o_S[ri, ci].astype(np.int32),
    })
    if params.grain == "quarterly":
        df = aggregate_quarterly(df)
    if inputs.get("versions") is not None:
        snap = pd.to_datetime(df["SnapshotDate"])
        df["ProductKey"] = _version_keys(
            inputs["versions"], df["ProductKey"].to_numpy(np.int64),
            (snap.dt.year * 12 + snap.dt.month - 1).to_numpy(np.int64),
        ).astype(np.int32)
    df = df.sort_values(["ProductKey", "WarehouseKey", "SnapshotDate"], kind="stable").reset_index(drop=True)
    return df[list(snapshot_columns(params.publish_policy_columns))], diag


def _transfer_destination(i, sp_pk, sp_wk, sp_pool, candidates, routed, pair_pk, pair_wk,
                          pair_observed, trailing) -> int:
    """Stock point that receives a retired stock point's units at a review.

    The stock point the retired warehouse's own (already observed) demand now
    goes to; otherwise the product's busiest candidate stock point in the same
    pool; -1 when the product is not stocked in the pool any more. Candidates
    are limited to stock points justified by past demand, so the choice never
    depends on demand that has not happened yet.
    """
    p, w = sp_pk[i], sp_wk[i]
    own = np.flatnonzero((pair_pk == p) & (pair_wk == w) & pair_observed)
    if own.size and routed[own[0]] >= 0 and candidates[routed[own[0]]]:
        return int(routed[own[0]])
    cand = np.flatnonzero((sp_pk == p) & candidates & (sp_pool == sp_pool[i]))
    if cand.size == 0:
        return -1
    order = np.lexsort((sp_wk[cand], -trailing[cand]))
    return int(cand[order[0]])


def aggregate_quarterly(df: pd.DataFrame) -> pd.DataFrame:
    """Quarterly grain: balances take the quarter's last month, flows sum, flags any."""
    df = df.copy()
    df["_Q"] = pd.to_datetime(df["SnapshotDate"]).dt.to_period("Q")
    agg = df.groupby(["ProductKey", "WarehouseKey", "_Q"], sort=True).agg(
        QuantityOnHand=("QuantityOnHand", "last"),
        QuantityOnOrder=("QuantityOnOrder", "last"),
        QuantitySold=("QuantitySold", "sum"),
        QuantityReceived=("QuantityReceived", "sum"),
        ShrinkageQuantity=("ShrinkageQuantity", "sum"),
        ReorderFlag=("ReorderFlag", "max"),
        StockoutFlag=("StockoutFlag", "max"),
        DaysOutOfStock=("DaysOutOfStock", "sum"),
        QuantityOrdered=("QuantityOrdered", "sum"),
        ShortageQuantity=("ShortageQuantity", "sum"),
        ReorderPointQuantity=("ReorderPointQuantity", "last"),
        OrderUpToQuantity=("OrderUpToQuantity", "last"),
    ).reset_index()
    agg["SnapshotDate"] = agg["_Q"].dt.start_time
    agg = agg.drop(columns=["_Q"])
    agg["DaysOutOfStock"] = agg["DaysOutOfStock"].clip(upper=90)
    for col in ("ProductKey", "WarehouseKey") + _INT_COLUMNS:
        agg[col] = agg[col].astype(np.int32)
    agg["ReorderFlag"] = agg["ReorderFlag"].astype(bool)
    agg["StockoutFlag"] = agg["StockoutFlag"].astype(bool)
    return agg[list(BASE_COLUMNS + POLICY_COLUMNS)]


def empty_snapshot(params: DemandDrivenParams) -> pd.DataFrame:
    """No rows, but typed like a real snapshot: writers reject untyped columns."""
    dtypes = {"SnapshotDate": "datetime64[ns]", "ReorderFlag": bool, "StockoutFlag": bool}
    return pd.DataFrame({
        c: pd.Series(dtype=dtypes.get(c, np.int32)) for c in snapshot_columns(params.publish_policy_columns)
    })


def compute_demand_driven_snapshots(
    demand: pd.DataFrame, parquet_dims: Path, cfg: Any, params: Optional[DemandDrivenParams] = None,
) -> pd.DataFrame:
    """Single-process entry point: build inputs and simulate every product."""
    params = params or DemandDrivenParams.from_cfg(cfg)
    if demand.empty:
        return empty_snapshot(params)
    inputs = build_inputs(demand, parquet_dims, cfg, params)
    df, _ = simulate(inputs, params)
    return df


def csv_int_columns(columns) -> Tuple[str, ...]:
    """Columns written as integers in CSV output (flags become 0/1)."""
    return tuple(c for c in columns if c != "SnapshotDate")


def _demand_driven_worker_task(args: Tuple) -> Dict[str, Any]:
    """Pool entry point: simulate one product partition and write its chunk."""
    from .writer import _write_snapshot_chunk

    chunk_idx, inputs, params, output_base, file_format, write_chunk_rows = args
    df, diag = simulate(inputs, params)
    cols = snapshot_columns(params.publish_policy_columns)
    stockout_sum, files = _write_snapshot_chunk(
        df, output_base, file_format, write_chunk_rows, cols, csv_int_columns(cols),
    )
    return {
        "chunk_idx": chunk_idx,
        "rows": len(df),
        "stockout_sum": stockout_sum,
        "files": files,
        "diagnostics": diag,
    }
