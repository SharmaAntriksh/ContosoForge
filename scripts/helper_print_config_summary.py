"""Print a JSON config summary for run_generator.ps1.

Usage:  python scripts/helper_print_config_summary.py config.yaml

The values come from the generator's own config loader, so the summary shows
what a run will use (scale.* row counts, sales.advanced.* tuning, schema
defaults) rather than reading raw YAML keys that may have moved. CLI flags
passed to run_generator.ps1 are applied after this summary and are not shown.

Exit 2 if the project's dependencies are not importable (caller silently
skips); exit 1 if the config does not validate.
"""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def summarize(cfg) -> dict:
    """The fields run_generator.ps1 prints, from a loaded AppConfig."""
    from src.utils.promotion_rates import campaign_rate_total

    sales = cfg.sales
    try:
        promo_per_year = campaign_rate_total(cfg.promotions)
    except (AttributeError, TypeError, ValueError):
        promo_per_year = None
    return {
        "dates": {"start": str(cfg.defaults.dates.start), "end": str(cfg.defaults.dates.end)},
        "sales": {
            "file_format": sales.file_format,
            "total_rows": sales.total_rows,
            "chunk_size": sales.chunk_size,
            "row_group_size": sales.row_group_size,
            "compression": sales.compression,
            "workers": sales.workers,
            "sales_output": sales.sales_output,
        },
        "output": {"final_output": str(cfg.defaults.final_output)},
        "dimensions": {
            "customers": cfg.customers.total_customers,
            "stores": cfg.stores.num_stores,
            "products": cfg.products.num_products,
        },
        "promotions_per_year": promo_per_year,
    }


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: python helper_print_config_summary.py <config.yaml>", file=sys.stderr)
        return 1
    try:
        from src.engine.config.config import load_config
        from src.exceptions import ConfigError
    except ImportError:
        return 2
    # The loader may print warnings (e.g. retired keys); keep stdout pure JSON.
    with contextlib.redirect_stdout(sys.stderr):
        try:
            cfg = load_config(argv[1])
        except (ConfigError, OSError, ValueError) as exc:
            print(f"Config summary unavailable: {exc}", file=sys.stderr)
            return 1
    print(json.dumps(summarize(cfg), default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
