from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.exceptions import DimensionError
from src.utils.logging_utils import debug, skip, stage
from src.utils.config_helpers import as_dict
from src.utils.config_precedence import resolve_seed
from src.versioning import should_regenerate, save_version

# Category-scope bridge (PromotionKey, CategoryKey) written beside promotions.
PROMOTION_SCOPE_FILE = "promotion_category_scope.parquet"


# ---------------------------------------------------------
#  PARQUET WRITER: FORCE DATE TYPES FOR POWER QUERY
# ---------------------------------------------------------

def _infer_datetime_cols(df: pd.DataFrame) -> List[str]:
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


def _write_parquet_with_date32(
    df: pd.DataFrame,
    out_path: Path,
    *,
    compression: str = "snappy",
    compression_level: Optional[int] = None,
    force_date32: bool = True,
) -> None:
    """Write Parquet with date32 columns. Delegates to the shared utility."""
    from src.utils.output_utils import write_parquet_with_date32 as _shared_writer
    _shared_writer(
        df,
        out_path,
        date_cols=_infer_datetime_cols(df) or None,
        compression=compression,
        compression_level=compression_level,
        force_date32=force_date32,
    )


# ---------------------------------------------------------
#  HELPERS
# ---------------------------------------------------------

def _mmdd(mmdd: str, year: int) -> pd.Timestamp:
    m, d = map(int, mmdd.split("-"))
    return pd.Timestamp(year=year, month=m, day=d)


def _valid_window(s: Optional[pd.Timestamp], e: Optional[pd.Timestamp]) -> bool:
    return s is not None and e is not None and s < e


def _build_year_windows(
    start: pd.Timestamp, end: pd.Timestamp
) -> Tuple[List[int], Dict[int, Tuple[pd.Timestamp, pd.Timestamp]]]:
    start = pd.to_datetime(start).normalize()
    end = pd.to_datetime(end).normalize()
    if end < start:
        raise DimensionError(f"Promotions: end < start ({end.date()} < {start.date()})")

    years = list(range(start.year, end.year + 1))
    windows: Dict[int, Tuple[pd.Timestamp, pd.Timestamp]] = {}
    for y in years:
        ys = max(pd.Timestamp(f"{y}-01-01"), start)
        ye = min(pd.Timestamp(f"{y}-12-31"), end)
        windows[y] = (ys, ye)
    return years, windows


def _clamp_to_year_window(
    dt: pd.Timestamp, year_windows: Dict[int, Tuple[pd.Timestamp, pd.Timestamp]]
) -> Optional[pd.Timestamp]:
    ws_we = year_windows.get(int(dt.year))
    if not ws_we:
        # Year outside the generated range: e.g. a holiday/season that wraps
        # into year+1 (New Year, Winter Event) past the last in-range year.
        # Clamp to the overall [start, end] span instead of dropping the row,
        # so the final year's wrapping promotions survive.
        gstart = min(w[0] for w in year_windows.values())
        gend = max(w[1] for w in year_windows.values())
        if dt < gstart:
            return gstart
        if dt > gend:
            return gend
        return dt
    ws, we = ws_we
    if dt < ws:
        return ws
    if dt > we:
        return we
    return dt


def _normalize_override_dates(promo_cfg: Dict) -> Dict:
    """
    Supports either:
      promotions.override: { dates: {start,end} }
    or:
      promotions.override: { start,end }
    """
    override = promo_cfg.override if hasattr(promo_cfg, "override") else ((promo_cfg or {}).get("override") if isinstance(promo_cfg, dict) else None)
    override = override or {}
    if isinstance(override, Mapping) and isinstance(override.get("dates"), Mapping):
        return override["dates"] or {}
    return override if isinstance(override, Mapping) else {}




def _seasonal_start_date(rng: np.random.Generator, y: int, start_m: int, end_m: int) -> pd.Timestamp:
    # window wraps year
    if start_m <= end_m:
        m = int(rng.integers(start_m, end_m + 1))
        year_for_start = y
    else:
        months = list(range(start_m, 13)) + list(range(1, end_m + 1))
        m = int(rng.choice(months))
        year_for_start = y if m >= start_m else y + 1

    day = int(rng.integers(1, 25))
    return pd.Timestamp(year=year_for_start, month=m, day=day)


def _random_start_date(rng: np.random.Generator, y: int) -> pd.Timestamp:
    m = int(rng.integers(1, 13))
    d = int(rng.integers(1, 25))
    return pd.Timestamp(year=y, month=m, day=d)


# ---------------------------------------------------------
#  PIPELINE ENTRYPOINT
# ---------------------------------------------------------

def run_promotions(cfg: Dict, parquet_folder: Path) -> None:
    out_path = parquet_folder / "promotions.parquet"

    if not isinstance(cfg, Mapping) or not hasattr(cfg, "promotions"):
        raise DimensionError("Missing required config section: 'promotions'")

    promo_cfg = cfg.promotions or {}
    defaults_dates = (
        getattr(cfg.defaults, "dates", None) if hasattr(cfg, "defaults") else None
    ) or (
        getattr(getattr(cfg, "_defaults", None), "dates", None)
    )
    if not defaults_dates or not getattr(defaults_dates, "start", None) or not getattr(defaults_dates, "end", None):
        raise DimensionError("Promotions: missing defaults.dates.start/end (or _defaults.dates.start/end)")

    scope_path = parquet_folder / PROMOTION_SCOPE_FILE

    from src.dimensions.promotions_planned import generate_planned_calendar, load_category_weights

    version_cfg = dict(as_dict(promo_cfg))
    # new_customer_window_months only affects sales-time promo assignment, not
    # the promotions dimension itself, so exclude it: editing it should not
    # force a needless promotions regeneration.
    version_cfg.pop("new_customer_window_months", None)
    version_cfg["global_dates"] = as_dict(defaults_dates) if defaults_dates else {}
    categories = load_category_weights(parquet_folder)
    version_cfg["categories"] = categories["CategoryKey"].astype(int).tolist()
    version_cfg["category_weights"] = [round(float(w), 9) for w in categories["weight_slow"]]

    if not should_regenerate("promotions", version_cfg, out_path) and scope_path.exists():
        skip("Promotions up-to-date")
        return

    override_dates = _normalize_override_dates(promo_cfg)

    if override_dates.get("start") and override_dates.get("end"):
        start = pd.to_datetime(override_dates["start"])
        end = pd.to_datetime(override_dates["end"])
    else:
        start = pd.to_datetime(defaults_dates.start)
        end = pd.to_datetime(defaults_dates.end)

    years, windows = _build_year_windows(start, end)
    seed = resolve_seed(cfg, promo_cfg, fallback=42)

    # Optional parquet settings (safe defaults)
    compression = promo_cfg.parquet_compression
    compression_level = promo_cfg.parquet_compression_level
    force_date32 = bool(promo_cfg.force_date32)

    with stage("Generating Promotions"):
        df, scope_df = generate_planned_calendar(
            years=years,
            year_windows=windows,
            seed=seed,
            planned_cfg=promo_cfg,
            categories=categories,
        )

        # Write with date32 for Power Query
        _write_parquet_with_date32(
            df,
            out_path,
            compression=str(compression),
            compression_level=(int(compression_level) if compression_level is not None else None),
            force_date32=force_date32,
        )
        scope_df.to_parquet(scope_path, index=False, compression=str(compression))

    save_version("promotions", version_cfg, out_path)
    debug(f"Promotions dimension written: {out_path.name}")
