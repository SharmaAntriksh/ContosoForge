"""Tier-4/5 expectations for the reference dataset (roadmap Phase 5b).

Usage (from the repo root):
    python scripts/realism/reference_expectations.py write
    python scripts/realism/reference_expectations.py check
    python scripts/realism/reference_expectations.py tier5

* ``write`` builds ``tests/golden/reference.json`` from the sensitivity-matrix
  results: the tier-4 expectations are the scored reference run (T42, the
  checked-in config at seed 42) and the tier-5 distributions summarise seeds
  1-12 (T01-T12).
* ``check`` regenerates the reference in an isolated work directory (default:
  <system temp>/contosoforge-realism/reference) and compares its metrics with
  the expectation file. Exit code 1 on any difference.
* ``tier5`` prints the across-seed acceptance checks (3b and 4b criteria).

Counts must match exactly and ratios to a relative 1e-6, so a tier-4
difference means the reference output itself changed.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.realism.common import (  # noqa: E402
    REPO_ROOT, check_work_dir, default_work_root, packaged_run, read_jsonl, remove_run_dir,
    run_isolated,
)
from scripts.realism.sensitivity_matrix import END_DATE  # noqa: E402

RESULTS = REPO_ROOT / "docs/realism/results/sensitivity_matrix.jsonl"
GOLDEN_DIR = REPO_ROOT / "tests/golden"
SEEDS = tuple(range(1, 13))
REL_TOL = 1e-6
ABS_TOL = 1e-9

# The reference run: spec prefix in the matrix and its overrides.
REFERENCE_PREFIX = "T"
REFERENCE_OVERRIDES: dict = {"defaults.seed": 42}

# Across-seed spreads (seeds 1-12) of the retired legacy inventory and promotion
# models, recorded before they were removed (tag legacy-models-archive, commit
# 0335a17; archived in docs/realism/results/legacy/reference_legacy.json).
# The 3b and 4b acceptance
# criteria are stated against these values.
RETIRED_LEGACY_TIER5: dict[str, dict[str, float]] = {
    "inv_agg_cov_days": {"median": 211.25386, "range": 27.52854},
    "inv_stockout_rate": {"range": 0.009965},
    "discount_rate": {"median": 0.09498, "range": 0.01814},
    "discount_rate_year_range": {"median": 0.04328, "max": 0.0957},
}
_NOT_METRICS = {"name", "group", "overrides", "rc", "secs", "log"}


def golden_path() -> Path:
    return GOLDEN_DIR / "reference.json"


def row_metrics(row: Mapping[str, Any]) -> dict:
    """The scored metrics of a matrix row, plus derived ones."""
    out = {k: v for k, v in row.items() if k not in _NOT_METRICS}
    lo, hi = out.get("discount_rate_min_year"), out.get("discount_rate_max_year")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        out["discount_rate_year_range"] = hi - lo
    return out


def _rows_by_prefix(rows: list[dict], prefix: str) -> dict[int, dict]:
    """Seed -> row for the specs named '<prefix><seed:02d> ...'."""
    out: dict[int, dict] = {}
    for row in rows:
        head = row["name"].split()[0]
        if head[:1] == prefix and head[1:].isdigit():
            out[int(head[1:])] = row
    return out


def summarize(values: list[float]) -> dict:
    return {
        "min": min(values), "median": statistics.median(values), "max": max(values),
        "mean": statistics.fmean(values), "stdev": statistics.stdev(values),
        "range": max(values) - min(values),
    }


def build_expectation(rows: list[dict]) -> dict:
    prefix, overrides = REFERENCE_PREFIX, REFERENCE_OVERRIDES
    by_seed = _rows_by_prefix(rows, prefix)
    missing = [s for s in (*SEEDS, 42) if s not in by_seed]
    if missing:
        raise ValueError(f"no {prefix} rows for seeds {missing} in the results")
    failed = [by_seed[s]["name"] for s in (*SEEDS, 42) if by_seed[s].get("rc") != 0]
    if failed:
        raise ValueError(f"failed runs in the results: {failed}")
    ref = by_seed[42]
    if ref["overrides"] != overrides:
        raise ValueError(f"{ref['name']} overrides {ref['overrides']} != {overrides}")

    seed_metrics = [row_metrics(by_seed[s]) for s in SEEDS]
    numeric = sorted(
        k for k in seed_metrics[0]
        if all(isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool) for m in seed_metrics)
    )
    return {
        "spec": ref["name"],
        "overrides": overrides,
        "end_date": END_DATE,
        "source": RESULTS.relative_to(REPO_ROOT).as_posix(),
        "tolerance": {"rel": REL_TOL, "abs": ABS_TOL, "integers": "exact"},
        "tier4": row_metrics(ref),
        "tier5": {
            "specs": [by_seed[s]["name"] for s in SEEDS],
            "metrics": {k: summarize([float(m[k]) for m in seed_metrics]) for k in numeric},
        },
    }


def compare_metrics(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> list[str]:
    """Differences between two metric dicts (integers and strings exact, floats close)."""
    diffs = []
    for key in sorted(set(expected) | set(actual)):
        if key not in actual:
            diffs.append(f"{key}: missing (expected {expected[key]!r})")
            continue
        if key not in expected:
            diffs.append(f"{key}: unexpected {actual[key]!r}")
            continue
        e, a = expected[key], actual[key]
        if isinstance(e, float) or isinstance(a, float):
            ok = isinstance(a, (int, float)) and math.isclose(e, a, rel_tol=REL_TOL, abs_tol=ABS_TOL)
        else:
            ok = e == a
        if not ok:
            diffs.append(f"{key}: expected {e!r}, got {a!r}")
    return diffs


def load_expectation() -> dict:
    return json.loads(golden_path().read_text(encoding="utf-8"))


def write_expectation(results: Path = RESULTS) -> Path:
    exp = build_expectation(read_jsonl(results))
    path = golden_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(exp, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return path


def tier5_checks(expectation: Mapping[str, Any]) -> list[dict]:
    """The across-seed acceptance criteria of 3b and 4b on recorded distributions.

    Spreads are the range over seeds 1-12, compared with the retired legacy
    models (``RETIRED_LEGACY_TIER5``). The current model holds less stock, so
    coverage is also compared relative to its median. It also gives less discount
    (smaller orders earn few volume discounts), so the discount spread, which must
    not shrink, is compared relative to its median.
    """
    m, lg = expectation["tier5"]["metrics"], RETIRED_LEGACY_TIER5
    cov, stk, disc, yr = "inv_agg_cov_days", "inv_stockout_rate", "discount_rate", "discount_rate_year_range"
    lg_rel = lg[cov]["range"] / lg[cov]["median"]
    lg_disc = lg[disc]["range"] / lg[disc]["median"]
    return [
        {"check": "3b coverage spread (days) no wider than legacy", "value": m[cov]["range"],
         "legacy": lg[cov]["range"], "ok": m[cov]["range"] <= lg[cov]["range"]},
        {"check": "3b coverage spread relative to median no wider than legacy",
         "value": m[cov]["range"] / m[cov]["median"], "legacy": lg_rel,
         "ok": m[cov]["range"] / m[cov]["median"] <= lg_rel},
        {"check": "3b stockout-rate spread no wider than legacy", "value": m[stk]["range"],
         "legacy": lg[stk]["range"], "ok": m[stk]["range"] <= lg[stk]["range"]},
        {"check": "4b discount-rate spread relative to median at least half of legacy",
         "value": m[disc]["range"] / m[disc]["median"], "legacy": lg_disc,
         "ok": m[disc]["range"] / m[disc]["median"] >= 0.5 * lg_disc},
        {"check": "4b median within-run year range below legacy", "value": m[yr]["median"],
         "legacy": lg[yr]["median"], "ok": m[yr]["median"] < lg[yr]["median"]},
        {"check": "4b worst within-run year range below legacy", "value": m[yr]["max"],
         "legacy": lg[yr]["max"], "ok": m[yr]["max"] < lg[yr]["max"]},
    ]


def check_reference(work_root: Path, *, keep: bool = False) -> list[str]:
    """Regenerate the reference in isolation and diff it against its expectation file."""
    from scripts.realism.metrics import run_metrics

    expected = load_expectation()
    base = check_work_dir(work_root) / "reference"
    base.parent.mkdir(parents=True, exist_ok=True)
    log = base.parent / "reference.log"
    rc = run_isolated(base, expected["overrides"], log=log)
    if rc != 0:
        return [f"pipeline failed (rc={rc}); see {log}"]
    try:
        actual = row_metrics(run_metrics(packaged_run(base), expected["end_date"]))
    finally:
        if not keep:
            remove_run_dir(base)
    log.unlink(missing_ok=True)
    return compare_metrics(expected["tier4"], actual)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="build the expectation file from the matrix results")
    w.add_argument("--results", type=Path, default=RESULTS)
    c = sub.add_parser("check", help="regenerate the reference and compare it")
    c.add_argument("--work-root", type=Path, default=default_work_root() / "reference")
    c.add_argument("--keep-run", action="store_true")
    sub.add_parser("tier5", help="print the across-seed acceptance checks")
    args = ap.parse_args(argv)

    if args.cmd == "write":
        print(f"wrote {write_expectation(args.results).relative_to(REPO_ROOT).as_posix()}")
        return 0
    if args.cmd == "tier5":
        checks = tier5_checks(load_expectation())
        for c in checks:
            print(f"{'PASS' if c['ok'] else 'FAIL'}  {c['check']}: {c['value']:.4g} (legacy {c['legacy']:.4g})")
        return 0 if all(c["ok"] for c in checks) else 1
    diffs = check_reference(args.work_root, keep=args.keep_run)
    print(f"reference: {'matches' if not diffs else f'{len(diffs)} difference(s)'}")
    for d in diffs:
        print(f"  {d}")
    return int(bool(diffs))


if __name__ == "__main__":
    raise SystemExit(main())
