# ---------------------------------------------------------
#  DIMENSIONS ORCHESTRATOR (DECLARATIVE + DEPENDENCY-AWARE)
# ---------------------------------------------------------
from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from src.exceptions import ConfigError, DimensionError
from src.utils.config_precedence import _is_random_mode
from src.utils.logging_utils import info, stage, warn
from src.versioning import delete_version
from src.versioning.version_store import _compute_hash

from src.dimensions.geography import run_geography
from src.dimensions.customers import run_customers
from src.dimensions.customers.subscriptions import run_subscriptions
from src.dimensions.stores import run_stores
from src.dimensions.promotions import run_promotions
from src.dimensions.dates import run_dates
from src.dimensions.exchange_rates import run_currency, run_exchange_rates
from src.dimensions.products import run_suppliers, generate_product_dimension as run_products
from src.dimensions.employees import run_employees, run_employee_store_assignments
from src.dimensions.warehouses import run_warehouses
from src.dimensions.dates import run_time_table
from src.dimensions.return_reasons import run_return_reasons

from src.dimensions.customers.generator import CUSTOMERS_SCHEMA_VERSION
from src.dimensions.customers.subscriptions.runner import SUBSCRIPTIONS_SCHEMA_VERSION
from src.dimensions.dates.runner import DATES_SCHEMA_VERSION
from src.dimensions.employees.employee_store_assignments import ASSIGNMENTS_SCHEMA_VERSION
from src.dimensions.employees.runner import EMPLOYEES_SCHEMA_VERSION
from src.dimensions.exchange_rates.exchange_rates import EXCHANGE_RATES_SCHEMA_VERSION
from src.dimensions.geography import GEOGRAPHY_SCHEMA_VERSION
from src.dimensions.products.generator import PRODUCTS_SCHEMA_VERSION
from src.dimensions.products.suppliers import SUPPLIERS_SCHEMA_VERSION
from src.dimensions.products.taxonomy_policy import TAXONOMY_POLICY_VERSION
from src.dimensions.promotions import PROMOTIONS_SCHEMA_VERSION
from src.dimensions.stores.runner import STORES_SCHEMA_VERSION
from src.dimensions.warehouses.runner import WAREHOUSES_SCHEMA_VERSION

from src.dimensions.lookups import (
    run_sales_channels,
    run_loyalty_tiers,
    run_customer_acquisition_channels,
)


# =========================================================
# Helpers (keep backward-compatible config behavior)
# =========================================================

def _get_defaults_dates(cfg):
    """Return defaults.dates from cfg."""
    defaults_section = getattr(cfg, "defaults", None)
    if not defaults_section:
        return None
    return getattr(defaults_section, "dates", None)


def _cfg_for_dimension(cfg, dim_key: str):
    """Return a deep-copied cfg (mutations won't affect the original)."""
    return cfg.model_copy(deep=True) if hasattr(cfg, "model_copy") else dict(cfg)


def _inject_global_dates(cfg_copy, dim_key: str, global_dates) -> None:
    """Inject ``global_dates`` into the dim section of an already-copied cfg, in place.

    Operates on the per-dimension copy from :func:`_cfg_for_dimension` so we
    take a single deep copy per dimension rather than two.
    """
    if global_dates is None:
        return
    dim_section = getattr(cfg_copy, dim_key, None)
    if dim_section is not None:
        object.__setattr__(dim_section, "global_dates", global_dates)


def _returns_enabled(cfg) -> bool:
    returns_cfg = cfg.returns if hasattr(cfg, "returns") else None
    if not returns_cfg or not isinstance(returns_cfg, Mapping):
        return False
    return bool(getattr(returns_cfg, "enabled", False))


def _subscriptions_enabled(cfg) -> bool:
    sub_cfg = getattr(cfg, "subscriptions", None)
    if not sub_cfg or not isinstance(sub_cfg, Mapping):
        return False
    return bool(getattr(sub_cfg, "enabled", False))




# =========================================================
# Spec registry
# =========================================================

EnabledFn = Callable[[Dict[str, Any]], bool]
RunFn = Callable[[Dict[str, Any], Path], Any]


@dataclass(frozen=True)
class DimensionSpec:
    """
    Declarative dimension metadata.

    name:
      - used in force_regenerate set and in summary keys
    cfg_key:
      - config section name passed to _cfg_for_dimension/_cfg_with_global_dates
    deps:
      - upstream dependencies; used for ordering and force cascading (downstream)
    date_dependent:
      - if any date-dependent dim is forced, we expand force to all date-dependent dims
    inject_global_dates:
      - whether to pass defaults.dates into cfg[<cfg_key>]["global_dates"]
    enabled:
      - whether dim is active; forcing overrides enabled=False
    outputs_any:
      - if any of these files exist/changes, we treat the dim as producing outputs
    outputs_all:
      - if provided, we monitor these files (all are monitored; changes indicate regen)
    force_also:
      - extra forced dims to include when this dim is forced (special-cases like products -> suppliers)
    schema_version:
      - version of the rules that build the table, the same as in its version key;
        --only sales refuses tables built by other rules
    """
    name: str
    cfg_key: str
    run_fn: RunFn
    deps: Tuple[str, ...] = ()
    date_dependent: bool = False
    inject_global_dates: bool = False
    enabled: EnabledFn = lambda cfg: True
    outputs_any: Tuple[str, ...] = ()
    outputs_all: Tuple[str, ...] = ()
    force_also: Tuple[str, ...] = ()
    schema_version: Any = 1  # a JSON value
    regenerated_from_return_key: Optional[str] = None  # e.g. "_regenerated" for products


DIM_SPECS: List[DimensionSpec] = [
    # 1) Geography (upstream for stores)
    DimensionSpec(
        name="geography",
        cfg_key="geography",
        run_fn=run_geography,
        schema_version=GEOGRAPHY_SCHEMA_VERSION,
        outputs_all=("geography.parquet",),
    ),

    # 1.5) Lookups (trimmed)
    DimensionSpec(name="sales_channels", cfg_key="sales_channels", run_fn=run_sales_channels, outputs_all=("channels.parquet",)),
    DimensionSpec(name="loyalty_tiers", cfg_key="loyalty_tiers", run_fn=run_loyalty_tiers, outputs_all=("loyalty_tiers.parquet",)),
    DimensionSpec(name="customer_acquisition_channels", cfg_key="customer_acquisition_channels", run_fn=run_customer_acquisition_channels, outputs_all=("customer_acquisition_channels.parquet",)),

    # 2) Customers (depends on geography for GeographyKey assignment)
    DimensionSpec(
        name="customers",
        cfg_key="customers",
        run_fn=run_customers,
        schema_version=CUSTOMERS_SCHEMA_VERSION,
        deps=("geography",),
        date_dependent=True,
        inject_global_dates=True,
        outputs_all=("customers.parquet", "customer_profile.parquet", "organization_profile.parquet"),
    ),

    # 2.5) Subscriptions (depends on customers)
    DimensionSpec(
        name="subscriptions",
        cfg_key="subscriptions",
        run_fn=run_subscriptions,
        schema_version=SUBSCRIPTIONS_SCHEMA_VERSION,
        deps=("customers",),
        date_dependent=True,
        inject_global_dates=True,
        enabled=_subscriptions_enabled,
        outputs_any=("plans.parquet", "customer_subscriptions.parquet"),
    ),

    # 3) Stores (depends on geography)
    DimensionSpec(
        name="stores",
        cfg_key="stores",
        run_fn=run_stores,
        schema_version=STORES_SCHEMA_VERSION,
        deps=("geography",),
        date_dependent=True,
        inject_global_dates=True,
        outputs_all=("stores.parquet",),
    ),

    # 3.25) Warehouses — co-produced by the stores flow (single-writer
    # stores.parquet); this spec keeps ordering + the --regen-dimensions
    # warehouses entry point (run_warehouses re-invokes stores when stale).
    DimensionSpec(
        name="warehouses",
        cfg_key="warehouses",
        run_fn=run_warehouses,
        schema_version=WAREHOUSES_SCHEMA_VERSION,
        deps=("stores", "geography"),
        outputs_all=("warehouses.parquet",),
    ),

    # 3.5) Employees (depends on stores + warehouses)
    DimensionSpec(
        name="employees",
        cfg_key="employees",
        run_fn=run_employees,
        schema_version=EMPLOYEES_SCHEMA_VERSION,
        deps=("stores", "warehouses"),
        date_dependent=True,
        inject_global_dates=True,
        outputs_all=("employees.parquet",),
    ),

    # 3.6) EmployeeStoreAssignments (depends on employees + stores)
    DimensionSpec(
        name="employee_store_assignments",
        cfg_key="employee_store_assignments",
        run_fn=run_employee_store_assignments,
        schema_version=ASSIGNMENTS_SCHEMA_VERSION,
        deps=("stores", "employees"),
        date_dependent=True,
        inject_global_dates=True,
        outputs_all=("employee_store_assignments.parquet",),
    ),

    # 4) Promotions
    DimensionSpec(
        name="promotions",
        cfg_key="promotions",
        run_fn=run_promotions,
        schema_version=PROMOTIONS_SCHEMA_VERSION,
        # Promotions are scoped to product categories, so they run after
        # products and rebuild when products regenerate. Holidays of one country
        # need the countries of the dataset.
        deps=("products", "geography"),
        date_dependent=True,
        inject_global_dates=True,
        outputs_all=("promotions.parquet",),
    ),

    # 4.5) Return Reasons (only if returns enabled; force overrides)
    DimensionSpec(
        name="return_reason",
        cfg_key="return_reason",
        run_fn=run_return_reasons,
        enabled=_returns_enabled,
        # tolerate naming differences
        outputs_any=("return_reasons.parquet", "return_reason.parquet"),
    ),

    # 4.8) Suppliers
    DimensionSpec(
        name="suppliers",
        cfg_key="suppliers",
        run_fn=run_suppliers,
        schema_version=SUPPLIERS_SCHEMA_VERSION,
        outputs_all=("suppliers.parquet",),
    ),

    # 5) Products (depends on suppliers; also force suppliers when products forced)
    DimensionSpec(
        name="products",
        cfg_key="products",
        run_fn=run_products,
        schema_version=[PRODUCTS_SCHEMA_VERSION, TAXONOMY_POLICY_VERSION],
        deps=("suppliers",),
        force_also=("suppliers",),
        # The product cache keys on resolved dates. Explicit product rebuilds
        # only need to force Suppliers alongside Products.
        regenerated_from_return_key="_regenerated",
        outputs_all=("products.parquet", "product_profile.parquet"),
    ),

    # 6) Dates
    DimensionSpec(
        name="dates",
        cfg_key="dates",
        run_fn=run_dates,
        schema_version=DATES_SCHEMA_VERSION,
        date_dependent=True,
        inject_global_dates=True,
        outputs_all=("dates.parquet",),
    ),

    # 7) Currency
    DimensionSpec(
        name="currency",
        cfg_key="currency",
        run_fn=run_currency,
        deps=("dates",),
        date_dependent=True,
        outputs_all=("currency.parquet",),
    ),

    # 8) Exchange Rates
    DimensionSpec(
        name="exchange_rates",
        cfg_key="exchange_rates",
        run_fn=run_exchange_rates,
        schema_version=EXCHANGE_RATES_SCHEMA_VERSION,
        deps=("dates", "currency"),
        date_dependent=True,
        inject_global_dates=True,
        outputs_all=("exchange_rates.parquet", "exchange_rates_monthly.parquet"),
    ),

    # 9) Time
    DimensionSpec(
        name="time",
        cfg_key="time",
        run_fn=run_time_table,
        outputs_all=("time.parquet",),
    ),
]


# Names --regen-dimensions also accepts (the web UI sends these).
_REGEN_ALIASES: Dict[str, Tuple[str, ...]] = {
    "return_reasons": ("return_reason",),
    "lookups": ("sales_channels", "loyalty_tiers", "customer_acquisition_channels"),
}


def resolve_regen_names(names: Optional[Iterable[str]]) -> Set[str]:
    """Expand aliases in a --regen-dimensions list; unknown names are an error."""
    known = {s.name for s in DIM_SPECS} | {"all"}
    resolved: Set[str] = set()
    unknown: List[str] = []
    for name in names or ():
        if name in known:
            resolved.add(name)
        elif name in _REGEN_ALIASES:
            resolved.update(_REGEN_ALIASES[name])
        else:
            unknown.append(str(name))
    if unknown:
        raise ConfigError(
            f"Unknown dimension(s) to regenerate: {', '.join(sorted(unknown))}. "
            f"Choose from: {', '.join(sorted(known | set(_REGEN_ALIASES)))}"
        )
    return resolved


# =========================================================
# Settings stamp (guards --only sales)
# =========================================================

STAMP_FILE = "_dimensions_stamp.json"

# Settings inside dimension sections that only the sales stage reads. Changing
# them between --only dimensions and --only sales is fine.
_SALES_ONLY_KEYS: Dict[str, Tuple[str, ...]] = {
    "products": ("active_ratio",),
    "promotions": ("new_customer_window_months",),
    "stores": ("assortment",),
}


def _settings_stamp(cfg) -> Dict[str, Any]:
    """Fingerprint the settings and rules the dimension tables are built from."""
    sections: Dict[str, Optional[str]] = {}
    for spec in DIM_SPECS:
        if not spec.enabled(cfg):
            sections[spec.name] = None
            continue
        section = getattr(cfg, spec.cfg_key, None)
        values = section.model_dump() if hasattr(section, "model_dump") else dict(section or {})
        for key in _SALES_ONLY_KEYS.get(spec.name, ()):
            values.pop(key, None)
        if spec.name == "products":
            values["_inventory_enabled"] = bool(cfg.inventory.enabled)
        sections[spec.name] = _compute_hash(values)
    return {
        "dates": cfg.defaults.dates.model_dump(),
        "seed": [cfg.defaults.seed, cfg.defaults.random],
        "sections": sections,
        "versions": {spec.name: spec.schema_version for spec in DIM_SPECS if spec.enabled(cfg)},
    }


def check_dimensions_match(cfg, parquet_dims_folder: Path) -> None:
    """Stop --only sales when the saved dimensions were built from other settings.

    Sales reads the trend, dates and entity settings again, so combining them
    with dimensions from a different config gives numbers no full run produces.
    The same goes for dimensions built before an update that changed them.
    """
    path = Path(parquet_dims_folder) / STAMP_FILE
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("complete") is False:
            raise ConfigError(
                "The last dimension build did not finish, so the saved dimensions may "
                "not belong together. Run once without --only sales; finished "
                "dimensions are reused."
            )
        saved_sections = dict(saved["sections"])
        saved_dates, saved_seed = saved["dates"], saved["seed"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        warn(
            "Cannot confirm that the saved dimensions match the current settings "
            "(they were made by an older version). "
            "Run once without --only sales to be sure."
        )
        return

    current = _settings_stamp(cfg)
    changed = [
        name for name, digest in current["sections"].items()
        if digest is not None and saved_sections.get(name) != digest
    ]
    if saved_dates != current["dates"]:
        changed.insert(0, "dates range")
    if changed:
        raise ConfigError(
            "The saved dimensions were built with different settings for: "
            f"{', '.join(changed)}. --only sales would mix old dimensions with new "
            "settings (the trend preset also shapes customers). Run once without "
            "--only sales; unchanged dimensions are reused."
        )
    # Stamps from before versions were recorded have none, so every table counts.
    saved_versions = saved.get("versions") or {}
    outdated = [name for name, v in current["versions"].items() if saved_versions.get(name) != v]
    if outdated:
        raise ConfigError(
            "The saved dimensions were built by another version of the generator"
            + (f" ({', '.join(outdated)} changed)" if saved_versions else "")
            + ". Run once without --only sales; unchanged dimensions are reused."
        )
    if saved_seed != current["seed"]:
        warn(
            "The saved dimensions were built with a different seed. The dataset is "
            "valid, but a full run with this config will not reproduce it."
        )


# =========================================================
# Graph utilities
# =========================================================

def _stable_toposort(specs: Sequence[DimensionSpec]) -> List[DimensionSpec]:
    """
    Stable Kahn topological sort: preserves original order among nodes
    that have equal dependency readiness.
    """
    by_name = {s.name: s for s in specs}
    indeg: Dict[str, int] = {s.name: 0 for s in specs}
    out: Dict[str, List[str]] = {s.name: [] for s in specs}

    # Build graph
    for s in specs:
        for d in s.deps:
            if d not in by_name:
                raise DimensionError(f"Dimension '{s.name}' depends on unknown dimension '{d}'")
            out[d].append(s.name)
            indeg[s.name] += 1

    # Queue in original spec order (deque for O(1) popleft)
    queue: deque[str] = deque(s.name for s in specs if indeg[s.name] == 0)
    result: List[str] = []

    while queue:
        n = queue.popleft()
        result.append(n)
        for m in out[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                queue.append(m)

    if len(result) != len(specs):
        remaining = [k for k, v in indeg.items() if v > 0]
        raise DimensionError(f"Cycle detected in dimension dependency graph. Remaining: {remaining}")

    return [by_name[n] for n in result]


def _dependents_map(specs: Sequence[DimensionSpec], cfg: Any = None) -> Dict[str, Set[str]]:
    deps: Dict[str, Set[str]] = {s.name: set() for s in specs}
    for s in specs:
        for d in s.deps:
            deps[d].add(s.name)
    return deps


# =========================================================
# Output-change detection
# =========================================================

def _stat_sig(p: Path) -> Optional[Tuple[int, int]]:
    """
    Signature for change detection: (mtime_ns, size). None if missing.
    """
    try:
        st = p.stat()
        return (st.st_mtime_ns, st.st_size)
    except FileNotFoundError:
        return None


def _resolve_watch_paths(folder: Path, spec: DimensionSpec) -> List[Path]:
    paths: List[Path] = []
    if spec.outputs_all:
        paths.extend([folder / x for x in spec.outputs_all])
    if spec.outputs_any:
        paths.extend([folder / x for x in spec.outputs_any])
    # de-dupe
    seen = set()
    uniq: List[Path] = []
    for p in paths:
        if p not in seen:
            uniq.append(p)
            seen.add(p)
    return uniq


def _snapshot(folder: Path, spec: DimensionSpec) -> Dict[Path, Optional[Tuple[int, int]]]:
    return {p: _stat_sig(p) for p in _resolve_watch_paths(folder, spec)}


def _detect_regen_from_io(before: Dict[Path, Optional[Tuple[int, int]]], after: Dict[Path, Optional[Tuple[int, int]]]) -> Optional[bool]:
    if not before and not after:
        return None
    for p, b in before.items():
        a = after.get(p)
        if a != b:
            return True
    return False


# =========================================================
# Main Orchestrator
# =========================================================

def generate_dimensions(
    cfg: Dict[str, Any],
    parquet_dims_folder: Path,
    force_regenerate: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """
    Orchestrates dimension generation in dependency order.

    Key behaviors:
    - Force cascades downstream to dependents (via deps graph)
    - Any forced date-dependent dim expands to all date-dependent dims
    - Forced dims run even if disabled by config
    - regenerated[] is inferred via output file changes where possible
    """
    parquet_dims_folder = Path(parquet_dims_folder).resolve()
    parquet_dims_folder.mkdir(parents=True, exist_ok=True)

    global_dates = _get_defaults_dates(cfg)
    if global_dates is not None:
        info(f"Using global dates: start={getattr(global_dates, 'start', None)} end={getattr(global_dates, 'end', None)}")

    # Marked unfinished until every dimension is done, so --only sales refuses
    # what an interrupted build leaves behind.
    stamp_path = parquet_dims_folder / STAMP_FILE
    stamp_path.write_text(json.dumps({"complete": False}), encoding="utf-8")

    specs_ordered = _stable_toposort(DIM_SPECS)
    by_name = {s.name: s for s in DIM_SPECS}
    known = set(by_name.keys())

    requested = set(force_regenerate or set())
    if "all" in requested:
        force_set = set(known)
    else:
        unknown = {x for x in requested if x not in known}
        if unknown:
            info(f"Ignoring unknown force_regenerate keys: {sorted(unknown)}")
        force_set = {x for x in requested if x in known}

    # random mode: every run must regenerate all dimensions
    if _is_random_mode(cfg):
        force_set = set(known)

    # Special per-dimension force expansions (e.g., products -> suppliers).
    # Iterate to a fixed point so chained force_also entries are all included.
    _pending = list(force_set)
    while _pending:
        n = _pending.pop()
        for extra in by_name[n].force_also:
            if extra not in force_set:
                force_set.add(extra)
                _pending.append(extra)

    # Date-dependent expansion:
    date_dependent_names = {s.name for s in DIM_SPECS if s.date_dependent}
    if force_set.intersection(date_dependent_names):
        force_set.update(date_dependent_names)

    # Downstream cascade: if A is forced, force all dependents of A so consumers
    # rebuild on fresh upstream data (e.g. forcing stores also forces employees).
    # stores co-produces warehouses.parquet in a single write, so forcing stores
    # keeps warehouses fresh too: run_stores re-stamps the warehouse version and
    # the warehouses guard then skips.
    dependents = _dependents_map(DIM_SPECS, cfg)
    queue = list(force_set)
    while queue:
        n = queue.pop()
        for dep in dependents.get(n, ()):
            if dep not in force_set:
                force_set.add(dep)
                queue.append(dep)

    # Delete version files for forced dims — each dimension's
    # should_regenerate() will return True when the file is missing.
    if force_set:
        # When all dims are forced, clean the output folder to remove
        # orphaned files from prior runs (e.g. moved or renamed outputs).
        all_dim_names = {s.name for s in DIM_SPECS}
        if force_set >= all_dim_names:
            for f in parquet_dims_folder.glob("*.parquet"):
                f.unlink()

        for n in sorted(force_set):
            delete_version(n, parquet_dims_folder)

    regenerated: Dict[str, bool] = {}

    with stage("Generating Dimensions"):
        for spec in specs_ordered:
            forced = spec.name in force_set
            enabled = spec.enabled(cfg) or forced
            if not enabled:
                regenerated[spec.name] = False
                continue

            cfg_run = _cfg_for_dimension(cfg, spec.cfg_key)
            if spec.inject_global_dates:
                _inject_global_dates(cfg_run, spec.cfg_key, global_dates)

            before = _snapshot(parquet_dims_folder, spec)
            out = spec.run_fn(cfg_run, parquet_dims_folder)
            after = _snapshot(parquet_dims_folder, spec)

            if spec.regenerated_from_return_key and isinstance(out, Mapping):
                regen = bool(out.get(spec.regenerated_from_return_key))
            else:
                io_regen = _detect_regen_from_io(before, after)
                regen = bool(io_regen) if io_regen is not None else False

            regenerated[spec.name] = bool(regen)
            if regen:
                # Drop dependents' versions now, not just in the propagation pass:
                # if the run stops here, the next one must not treat tables built
                # from the old upstream as up to date. Stores already wrote the
                # matching warehouses and their version.
                for dep in sorted(dependents[spec.name]):
                    if (spec.name, dep) != ("stores", "warehouses"):
                        delete_version(dep, parquet_dims_folder)

        # stores co-produces warehouses.parquet in its single write (WarehouseKey
        # stamped inline), so a stores regen already refreshed the warehouse
        # output — mark it regenerated so the propagation below neither re-runs
        # the warehouse guard nor drops its just-written version.
        if regenerated.get("stores"):
            regenerated["warehouses"] = True

        # Propagate to downstream dims that consume a regenerated upstream but
        # were skipped (their own version hash didn't change) — e.g. employees
        # and ESA need fresh stores data even when their own signature didn't
        # move. Walk in topological order so each re-run cascades to its own
        # dependents (stores -> employees -> ESA).
        for spec in specs_ordered:
            if regenerated.get(spec.name):
                continue
            if not (spec.enabled(cfg) or spec.name in force_set):
                continue
            if not any(regenerated.get(dep) for dep in spec.deps):
                continue
            info(f"{spec.name} re-running: an upstream dependency regenerated")
            delete_version(spec.name, parquet_dims_folder)
            cfg_run = _cfg_for_dimension(cfg, spec.cfg_key)
            if spec.inject_global_dates:
                _inject_global_dates(cfg_run, spec.cfg_key, global_dates)
            spec.run_fn(cfg_run, parquet_dims_folder)
            regenerated[spec.name] = True

    stamp_path.write_text(json.dumps(_settings_stamp(cfg), indent=2), encoding="utf-8")

    return {
        "global_dates": global_dates,
        "folder": str(parquet_dims_folder),
        "regenerated": regenerated,
    }
