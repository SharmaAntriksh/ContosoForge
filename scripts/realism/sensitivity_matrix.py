"""Sensitivity matrix: one-axis-at-a-time pipeline runs scored on the realism metrics.

Usage (from the repo root):
    python scripts/realism/sensitivity_matrix.py --results <out.jsonl>
    python scripts/realism/sensitivity_matrix.py --results <out.jsonl> --only "T42 seed 42" "P07 promo-seed 7"
    python scripts/realism/sensitivity_matrix.py --list

Each spec runs in a fresh interpreter in an isolated work directory (default:
<system temp>/contosoforge-realism/matrix), is scored, and is deleted unless
--keep-runs is given. The results file is appended to, and specs already
present in it are skipped, so an interrupted matrix can be resumed.

Groups: P = promotions seed only, S = base seed only, T = both seeds,
V = sales volume, D = date range, C = catalog size, I = inventory grain,
M = both seeds with the modern models (MODERN_OVERRIDES; the modern reference
is M42, the legacy reference T42).
At the checked-in config each run takes roughly 16 seconds plus scoring.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.realism.common import (  # noqa: E402
    append_jsonl, check_work_dir, default_work_root, packaged_run, read_jsonl,
    remove_run_dir, run_isolated,
)
from scripts.realism.metrics import run_metrics  # noqa: E402

END_DATE = "2025-12-31"

# The modern reference: the checked-in config plus the two model switches
# (roadmap Phase 5b). planned_calendar requires an explicit count basis.
MODERN_OVERRIDES = {
    "inventory.model": "demand_driven",
    "promotions.model": "planned_calendar",
    "promotions.planned_calendar.count_basis": "annual",
}


def matrix_specs() -> list[tuple[str, str, dict]]:
    specs: list[tuple[str, str, dict]] = []
    for s in range(1, 13):
        specs.append((f"P{s:02d} promo-seed {s}", "P", {"defaults.seed": 42, "promotions.seed": s}))
    for s in range(1, 13):
        specs.append((f"S{s:02d} base-seed {s}, promo-seed 42", "S", {"defaults.seed": s, "promotions.seed": 42}))
    for s in [*range(1, 13), 42]:
        specs.append((f"T{s:02d} seed {s}", "T", {"defaults.seed": s}))
    specs += [
        ("V1 rows 250K", "V", {"defaults.seed": 42, "scale.sales_rows": 250_000}),
        ("V2 rows 4M", "V", {"defaults.seed": 42, "scale.sales_rows": 4_000_000}),
        ("D1 2023-2025 rows 600K", "D", {"defaults.seed": 42, "defaults.dates.start": "2023-01-01",
                                         "scale.sales_rows": 600_000}),
        ("D2 2024-2025 rows 400K", "D", {"defaults.seed": 42, "defaults.dates.start": "2024-01-01",
                                         "scale.sales_rows": 400_000}),
        ("D3 2024-2025 rows 1M", "D", {"defaults.seed": 42, "defaults.dates.start": "2024-01-01"}),
        ("C1 contoso catalog", "C", {"defaults.seed": 42, "scale.products.catalog": "contoso"}),
        ("C2 all catalog 2,500 products", "C", {"defaults.seed": 42, "scale.products.rows": 2500}),
        ("I1 quarterly inventory grain", "I", {"defaults.seed": 42, "inventory.grain": "quarterly"}),
    ]
    for s in [*range(1, 13), 42]:
        specs.append((f"M{s:02d} modern, seed {s}", "M", {"defaults.seed": s, **MODERN_OVERRIDES}))
    return specs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, help="JSONL file to append results to")
    ap.add_argument("--work-root", type=Path, default=default_work_root())
    ap.add_argument("--only", nargs="*", help="spec names to run (default: all)")
    ap.add_argument("--keep-runs", action="store_true", help="keep each run's work directory")
    ap.add_argument("--list", action="store_true", help="print the spec names and exit")
    args = ap.parse_args(argv)

    specs = matrix_specs()
    if args.list:
        for name, group, ov in specs:
            print(f"{group}  {name}  {ov}")
        return 0
    if args.results is None:
        ap.error("--results is required")
    if args.only:
        unknown = set(args.only) - {n for n, _, _ in specs}
        if unknown:
            ap.error(f"unknown spec names: {sorted(unknown)}")
        specs = [s for s in specs if s[0] in args.only]

    work_root = check_work_dir(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    done = {row["name"] for row in read_jsonl(args.results)}
    for name, group, overrides in specs:
        if name in done:
            print(f"skip {name} (already in results)", flush=True)
            continue
        base = work_root / ("matrix_" + name.split()[0])
        log = work_root / f"{name.split()[0]}.log"
        t0 = time.time()
        rc = run_isolated(base, overrides, log=log)
        row = {"name": name, "group": group, "overrides": overrides, "rc": rc}
        if rc == 0:
            row.update(run_metrics(packaged_run(base), END_DATE))
            log.unlink(missing_ok=True)
        else:
            row["log"] = str(log)
        row["secs"] = round(time.time() - t0, 1)
        append_jsonl(args.results, row)
        print(f"{name}: rc={rc} {row['secs']}s", flush=True)
        if not args.keep_runs:
            remove_run_dir(base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
