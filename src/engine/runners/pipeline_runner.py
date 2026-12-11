"""Pipeline orchestrator — loads config, applies overrides, runs dimensions + sales.

Type annotations follow the project convention of ``Dict[str, Any]`` for
config dicts.  More specific ``TypedDict`` definitions can be introduced
later as the config schema is formalised.
"""
from __future__ import annotations

import shutil
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from pprint import pprint
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
from urllib.parse import unquote

from src.engine.config.config_loader import load_config, load_config_file
from src.engine.config.config import _parse_date
from src.engine.runners.dimensions_runner import (
    check_dimensions_match,
    generate_dimensions,
    resolve_regen_names,
)
from src.engine.runners.sales_runner import run_sales_pipeline
from src.exceptions import ConfigError, PipelineError
from src.utils.logging_utils import debug, done, info, fail, fmt_sec, warn
from src.utils.write_metrics import artifact_stats, log_write_metric
from src.utils.promotion_rates import set_campaign_rate_total


# ----------------------------
# Public API
# ----------------------------

@dataclass(frozen=True)
class PipelineOverrides:
    # Sales / output
    file_format: Optional[str] = None           # csv | parquet | deltaparquet | delta
    sales_rows: Optional[int] = None            # sales.total_rows
    workers: Optional[int] = None               # sales.workers
    chunk_size: Optional[int] = None            # sales.chunk_size
    row_group_size: Optional[int] = None        # sales.row_group_size (parquet/deltaparquet only)

    # Global dates (defaults.dates)
    start_date: Optional[str] = None            # YYYY-MM-DD
    end_date: Optional[str] = None              # YYYY-MM-DD

    # Dimension sizes
    customers: Optional[int] = None             # customers.total_customers
    stores: Optional[int] = None                # stores.num_stores
    products: Optional[int] = None              # products.num_products
    promotions: Optional[float] = None          # campaign promotions per year; scales promotions.annual_rates

    # SCD2 toggles
    products_scd2: Optional[bool] = None        # products.scd2.enabled
    customers_scd2: Optional[bool] = None       # customers.scd2.enabled



def _band_to_dict(b):
    """Coerce a band entry (Pydantic ``PriceBandEntry`` or dict) to a plain dict."""
    if hasattr(b, "model_dump"):
        return b.model_dump()
    return dict(b) if isinstance(b, Mapping) else b


def _inject_models_appearance(cfg, models_cfg) -> None:
    """Translate ``models.pricing.appearance`` into the product pricing format.

    This ensures product dimension generation and sales-time pricing_pipeline
    both use the same price/cost bands from a single source in models.yaml.
    Mutates ``cfg.products.pricing["appearance"]`` in place.

    Both ``models_cfg`` and the nested sections are ``_Base`` Pydantic models
    (registered as virtual ``Mapping``), so ``.get()`` works uniformly here.
    """
    pricing = models_cfg.get("pricing") if isinstance(models_cfg, Mapping) else None
    if not isinstance(pricing, Mapping):
        return
    appearance = pricing.get("appearance") if isinstance(pricing, Mapping) else None
    if not isinstance(appearance, Mapping):
        return

    products = cfg.products
    if not isinstance(products, Mapping):
        return
    prod_pricing = products.pricing
    if not isinstance(prod_pricing, Mapping):
        return

    up_cfg = appearance.get("unit_price", {}) or {}
    uc_cfg = appearance.get("unit_cost", {}) or {}

    # Extract the first ending value (product pricing uses a single float)
    endings = up_cfg.get("endings")
    ending = 0.99
    if isinstance(endings, list) and endings:
        first = endings[0]
        if isinstance(first, Mapping):
            ending = float(first.get("value", 0.99))

    # Coerce band entries to plain dicts so cfg.products.pricing stays a pure
    # dict tree. Leaving Pydantic PriceBandEntry instances in place forces the
    # products version hash onto the str() fallback in version_store
    # (json.dumps can't serialize them) instead of the canonical-JSON path.
    price_bands = [_band_to_dict(b) for b in (up_cfg.get("bands") or [])]
    cost_bands = [_band_to_dict(b) for b in (uc_cfg.get("bands") or [])]

    prod_pricing["appearance"] = {
        "snap_unit_price": bool(appearance.get("enabled", True)),
        "price_ending": ending,
        "price_bands": price_bands,
        "round_unit_cost": bool(cost_bands),
        "cost_bands": cost_bands,
    }


def load_run_config(
    config_path: str,
    models_config_path: str,
    *,
    only: Optional[str] = None,
    overrides: Optional[PipelineOverrides] = None,
):
    """Load, override and validate everything a run needs. Writes no files.

    Returns ``(cfg, models_cfg)``. Also used by the web UI, so the settings it
    reports as invalid are the ones that would stop a run.
    """
    overrides = _normalize_overrides(overrides or PipelineOverrides())

    cfg_raw = load_config(config_path)
    if not isinstance(cfg_raw.sales, Mapping):
        raise ConfigError("Config must contain a 'sales' section")

    from src.engine.config.config_schema import ModelsConfig
    models_raw = load_config_file(models_config_path)
    if "models" not in models_raw or not isinstance(models_raw["models"], Mapping):
        raise ConfigError("models.yaml must contain a top-level 'models' section")
    _reject_unknown_models_sections(models_raw)
    models_cfg = ModelsConfig.from_raw_dict(models_raw).models

    # Deep-copy so repeated runs in one process don't mutate the original.
    cfg = cfg_raw.model_copy(deep=True) if hasattr(cfg_raw, "model_copy") else dict(cfg_raw)

    # Snapshot config files at pipeline start so packaging preserves the
    # exact config that was used, even if the user edits the files mid-run.
    _config_resolved = _resolve_input_path(config_path)
    _models_resolved = _resolve_input_path(models_config_path)
    cfg.config_yaml_path = str(_config_resolved)
    cfg.model_yaml_path = str(_models_resolved)
    cfg["_config_snapshot"] = Path(_config_resolved).read_bytes()
    cfg["_models_snapshot"] = Path(_models_resolved).read_bytes()

    # FX always follows global dates (enforced by resolve_fx_dates at generation time)
    cfg, _ = _apply_overrides(cfg, cfg.sales, overrides)

    if only != "sales":
        _check_customer_regions(cfg.customers)

    # Resolve trend preset (injects macro demand, lifecycle, and customers)
    # and share models.pricing.appearance with the products config, so
    # dimension generation and sales use the same price grid.
    from src.utils.trend_presets import resolve_trend_preset
    _profile_name = getattr(getattr(cfg, "customers", None), "profile", None)
    resolve_trend_preset(models_cfg, cfg=cfg, profile_name=_profile_name)
    _inject_models_appearance(cfg, models_cfg)
    return cfg, models_cfg


def run_pipeline(
    *,
    config_path: str = "config.yaml",
    models_config_path: str = "models.yaml",
    only: Optional[str] = None,                 # None | "dimensions" | "sales"
    clean: bool = False,
    dry_run: bool = False,
    regen_dimensions: Optional[Iterable[str]] = None,
    overrides: Optional[PipelineOverrides] = None,
    report: bool = True,
) -> Dict[str, Any]:
    """
    Shared pipeline runner (CLI + Streamlit UI friendly).

    - Loads config + models config
    - Applies overrides (sales, global dates, dimension sizes)
    - Forces FX dimension to follow global dates
    - Validates every setting before a dry run returns or any file is touched
    - Runs dimensions and/or sales pipelines
    - With ``clean``, removes earlier final outputs once the new run succeeded
    - Optionally resets scratch fact output (packaging.reset_scratch_fact_out)
    - Optionally cleans scratch fact output at end (packaging.clean_scratch_fact_out)

    Returns a small run summary dict. Raises on failures.
    """
    if only not in (None, "dimensions", "sales"):
        raise ConfigError("only must be one of: None, 'dimensions', 'sales'")

    start_ts = time.time()

    try:
        force_regenerate: Set[str] = resolve_regen_names(regen_dimensions)

        # Everything is validated here, before a dry run returns.
        cfg, models_cfg = load_run_config(
            config_path, models_config_path, only=only, overrides=overrides,
        )
        sales_cfg = cfg.sales

        # ----------------------------
        # Dry run
        # ----------------------------
        if dry_run:
            info("Dry run enabled. Resolved configuration:")
            _display = cfg.model_dump() if hasattr(cfg, "model_dump") else dict(cfg)
            _display.pop("_config_snapshot", None)
            _display.pop("_models_snapshot", None)
            pprint(_display)
            return {
                "ok": True,
                "dry_run": True,
                "only": only,
                "force_regenerate": sorted(force_regenerate),
                "config_yaml_path": cfg.config_yaml_path,
                "model_yaml_path": cfg.model_yaml_path,
                "elapsed_sec": time.time() - start_ts,
            }

        # ----------------------------
        # Resolve required paths
        # ----------------------------
        parquet_dims, fact_out = _resolve_required_paths(sales_cfg)

        if only == "sales":
            check_dimensions_match(cfg, parquet_dims)

        # Listed now, removed only after the new run has succeeded.
        old_outputs = _list_final_outputs(cfg, keep=(parquet_dims, fact_out)) if clean else []

        parquet_dims.mkdir(parents=True, exist_ok=True)
        fact_out.mkdir(parents=True, exist_ok=True)

        # ----------------------------
        # Scratch output handling (reset/cleanup)
        # ----------------------------
        packaging_cfg = cfg.packaging
        reset_scratch = bool(packaging_cfg.reset_scratch_fact_out)
        clean_scratch = bool(packaging_cfg.clean_scratch_fact_out)

        if reset_scratch:
            debug(f"Resetting fact output folder: {fact_out}")
            if fact_out.exists():
                try:
                    shutil.rmtree(fact_out)
                except OSError as e:
                    import logging
                    logging.getLogger(__name__).warning(
                        "Could not fully remove %s: %s", fact_out, e
                    )
            fact_out.mkdir(parents=True, exist_ok=True)
        else:
            debug(f"Keeping existing fact_out folder (packaging.reset_scratch_fact_out=false): {fact_out}")
            fact_out.mkdir(parents=True, exist_ok=True)

        # ----------------------------
        # Attach models config to runtime state (ONLY if sales will run)
        # ----------------------------
        if only != "dimensions":
            from src.facts.sales.sales_logic import State
            State.models_cfg = models_cfg

        # ----------------------------
        # Run pipelines
        # ----------------------------
        from src.utils.config_precedence import _is_random_mode
        if _is_random_mode(cfg):
            info("Random mode ON — all seeds will use OS entropy (non-deterministic run).")
        info("Starting full pipeline.")
        dim_summary = None
        final_folder = None

        if only != "sales":
            dim_summary = generate_dimensions(cfg, parquet_dims, force_regenerate=force_regenerate)

        if only != "dimensions":
            # Config-level quality_report toggle (CLI --no-report overrides)
            _report = report and bool(getattr(sales_cfg, "quality_report", True))
            final_folder = run_sales_pipeline(sales_cfg, fact_out, parquet_dims, cfg, report=_report)

        # ----------------------------
        # Final cleanup (scratch)
        # ----------------------------
        if clean_scratch:
            debug(f"Cleaning scratch fact_out folder: {fact_out}")
            cleanup_started = time.perf_counter()
            cleanup_input_stats = artifact_stats([fact_out])
            try:
                shutil.rmtree(fact_out)
            except OSError as e:
                import logging
                logging.getLogger(__name__).warning(
                    "Could not fully remove %s: %s", fact_out, e
                )
            log_write_metric(
                "scratch_cleanup",
                elapsed_seconds=time.perf_counter() - cleanup_started,
                input_stats=cleanup_input_stats,
                output_paths=[fact_out],
            )
        else:
            debug(f"Keeping scratch fact_out folder (packaging.clean_scratch_fact_out=false): {fact_out}")

        if clean:
            _remove_old_outputs(old_outputs)

        elapsed = time.time() - start_ts
        done(f"All pipelines completed in {fmt_sec(elapsed)}.")
        # Last line of the run, so the new dataset is easy to find.
        if final_folder is not None:
            done(f"Output folder: {Path(final_folder).name}")

        return {
            "ok": True,
            "dry_run": False,
            "only": only,
            "final_folder": str(final_folder) if final_folder is not None else None,
            "force_regenerate": sorted(force_regenerate),
            "parquet_dims": str(parquet_dims),
            "fact_out_scratch": str(fact_out),
            "config_yaml_path": cfg.config_yaml_path,
            "model_yaml_path": cfg.model_yaml_path,
            "reset_scratch_fact_out": reset_scratch,
            "clean_scratch_fact_out": clean_scratch,
            "dimensions": dim_summary,
            "elapsed_sec": elapsed,
        }

    except (PipelineError, OSError, KeyError, ValueError, TypeError) as ex:
        fail(str(ex))
        raise


# ----------------------------
# Internals
# ----------------------------

def _normalize_overrides(overrides: PipelineOverrides) -> PipelineOverrides:
    # Normalize format alias
    ff = overrides.file_format
    if ff is not None:
        ff = str(ff).strip().lower()
        if ff == "delta":
            ff = "deltaparquet"
    return PipelineOverrides(**{**overrides.__dict__, "file_format": ff})


def _apply_overrides(cfg, sales_cfg, overrides: PipelineOverrides):
    """
    Apply overrides in a copy-on-write style:
      - cfg and cfg.sales are already deep-copied by caller
      - this function only mutates the copies
    """
    # Sales overrides
    if overrides.file_format:
        sales_cfg.file_format = overrides.file_format

    if overrides.sales_rows is not None:
        sales_cfg.total_rows = int(overrides.sales_rows)

    if overrides.workers is not None:
        sales_cfg.workers = int(overrides.workers)

    if overrides.chunk_size is not None:
        sales_cfg.chunk_size = int(overrides.chunk_size)


    if overrides.row_group_size is not None:
        fmt = str(sales_cfg.file_format or "").lower()
        if fmt not in ("parquet", "deltaparquet"):
            fail("--row-group-size is only valid for parquet or deltaparquet output")
            raise ConfigError("row_group_size only valid for parquet/deltaparquet")
        sales_cfg.row_group_size = int(overrides.row_group_size)

    # Global dates overrides
    _ensure_defaults_dates(cfg)
    if overrides.start_date or overrides.end_date:
        dates = cfg.defaults.dates
        start = _parse_date(overrides.start_date or dates.start, "start")
        end = _parse_date(overrides.end_date or dates.end, "end")
        if start >= end:
            raise ConfigError(f"Start date {start} must be before end date {end}")
        dates.start, dates.end = start.isoformat(), end.isoformat()

    # Dimension size overrides (cfg is already deep-copied, safe to mutate)
    if overrides.customers is not None:
        cfg.customers.total_customers = int(overrides.customers)

    if overrides.stores is not None:
        n = int(overrides.stores)
        cfg.stores.num_stores = n
        cfg.stores.total_stores = n  # back-compat

    if overrides.products is not None:
        cfg.products.num_products = int(overrides.products)

    if overrides.promotions is not None:
        set_campaign_rate_total(cfg.promotions, float(overrides.promotions))
        # Assignment skips the schema limits, so check the scaled rates here.
        rates = cfg.promotions.annual_rates.model_dump()
        too_high = [f"{k}={v:g}" for k, v in rates.items() if not 0 <= v <= 100]
        if too_high:
            raise ConfigError(
                f"--promotions {overrides.promotions:g} is too high: each promotion type "
                f"is limited to 100 per year (got {', '.join(too_high)})"
            )

    if overrides.products_scd2 is not None:
        if cfg.products.scd2 is None:
            from src.engine.config.config_schema import ProductsSCD2Config
            cfg.products.scd2 = ProductsSCD2Config()
        cfg.products.scd2.enabled = bool(overrides.products_scd2)
    if overrides.customers_scd2 is not None:
        if cfg.customers.scd2 is None:
            from src.engine.config.config_schema import CustomersSCD2Config
            cfg.customers.scd2 = CustomersSCD2Config()
        cfg.customers.scd2.enabled = bool(overrides.customers_scd2)

    return cfg, sales_cfg



def _reject_unknown_models_sections(models_raw: Mapping) -> None:
    # "packaging" is added to every loaded file by the config normalizer.
    unknown = [
        k for k in models_raw
        if k not in ("models", "packaging") and not str(k).startswith("_")
    ]
    if unknown:
        raise ConfigError(
            f"Unknown top-level section(s) in models.yaml: {', '.join(map(repr, unknown))}. "
            "Everything belongs under 'models'."
        )


def _check_customer_regions(customers) -> None:
    total = customers.pct_us + customers.pct_eu + customers.pct_india + customers.pct_asia
    if not total > 0:
        raise ConfigError(
            "customers.region_mix must give at least one region a share above 0"
        )


def _list_final_outputs(cfg, keep: Iterable[Path] = ()) -> List[Path]:
    """Entries already in the final output root, before this run adds its own.

    Entries that are, contain or sit inside a *keep* folder are left out: the
    working folders may be configured inside the output root.
    """
    root = Path(unquote(str(cfg.defaults.final_output or "")))  # same path packaging uses
    if not cfg.defaults.final_output or not root.is_dir():
        return []
    keep = [k.resolve() for k in keep]
    return [
        entry for entry in sorted(root.resolve().iterdir())
        if not any(k.is_relative_to(entry) or entry.is_relative_to(k) for k in keep)
    ]


def _remove_old_outputs(paths: List[Path]) -> None:
    """Delete outputs of earlier runs. The run already succeeded, so only warn on errors."""
    if paths:
        info(f"Removing {len(paths)} earlier output(s) (--clean).")
    for path in paths:
        try:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
        except OSError as e:
            warn(f"Could not fully remove {path}: {e}")


def _resolve_required_paths(sales_cfg) -> Tuple[Path, Path]:
    pf = sales_cfg.parquet_folder
    of = sales_cfg.out_folder
    if not pf or not of:
        fail("sales.parquet_folder and sales.out_folder must be set in config")
        raise ConfigError("Missing sales.parquet_folder/out_folder")

    parquet_dims = Path(pf).resolve()
    fact_out = Path(of).resolve()
    return parquet_dims, fact_out


def _resolve_input_path(p: str) -> Path:
    """
    Resolve an input file path robustly:
    - expanduser
    - if absolute or exists relative to CWD, use that
    - else try relative to repo root (one level above /src)
    """
    raw = Path(p).expanduser()

    if raw.is_absolute() and raw.exists():
        return raw.resolve()

    cwd_candidate = (Path.cwd() / raw).resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    # Find repo root by locating ".../src" in this file path and taking its parent
    here = Path(__file__).resolve()
    src_dir = None
    for parent in here.parents:
        if parent.name == "src":
            src_dir = parent
            break
    if src_dir is not None:
        repo_root = src_dir.parent
    elif len(here.parents) > 3:
        repo_root = here.parents[3]
    else:
        repo_root = here.parent

    return (repo_root / raw).resolve()


def _ensure_defaults_dates(cfg) -> None:
    """
    Ensure cfg has canonical defaults.dates for overrides.
    With typed AppConfig, defaults and dates are always initialized.
    """
    # AppConfig always has defaults.dates with GlobalDatesConfig defaults
    # This is a no-op guard for safety
    if cfg.defaults is None:
        from src.engine.config.config_schema import DefaultsConfig
        cfg.defaults = DefaultsConfig()
    if cfg.defaults.dates is None:
        from src.engine.config.config_schema import GlobalDatesConfig
        cfg.defaults.dates = GlobalDatesConfig()
