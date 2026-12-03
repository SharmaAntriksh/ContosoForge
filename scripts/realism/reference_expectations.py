"""Tier-4/5 expectations for the two reference datasets (roadmap Phase 5b).

Usage (from the repo root):
    python scripts/realism/reference_expectations.py write
    python scripts/realism/reference_expectations.py check --reference both
    python scripts/realism/reference_expectations.py tier5

* ``write`` builds ``tests/golden/reference_legacy.json`` and
  ``tests/golden/reference_modern.json`` from the sensitivity-matrix results:
  the tier-4 expectations are the scored reference run (legacy T42, modern
  M42) and the tier-5 distributions summarise seeds 1-12 (T01-T12, M01-M12).
* ``check`` regenerates a reference in an isolated work directory (default:
  <system temp>/contosoforge-realism/reference) and compares its metrics with
  the expectation file. Exit code 1 on any difference.
* ``tier5`` prints the across-seed acceptance checks (3b and 4b criteria).

The legacy reference is the checked-in config at seed 42; the modern one adds
``MODERN_OVERRIDES``. Counts must match exactly and ratios to a relative 1e-6,
so a tier-4 difference means the reference output itself changed.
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
from scripts.realism.sensitivity_matrix import END_DATE, MODERN_OVERRIDES  # noqa: E402

RESULTS = REPO_ROOT / "docs/realism/results/sensitivity_matrix.jsonl"
GOLDEN_DIR = REPO_ROOT / "tests/golden"
SEEDS = tuple(range(1, 13))
REL_TOL = 1e-6
ABS_TOL = 1e-9

# Reference name -> (spec prefix in the matrix, overrides of the reference run).
REFERENCES: dict[str, tuple[str, dict]] = {
    "legacy": ("T", {"defaults.seed": 42}),
    "modern": ("M", {"defaults.seed": 42, **MODERN_OVERRIDES}),
}
_NOT_METRICS = {"name", "group", "overrides", "rc", "secs", "log"}


def golden_path(reference: str) -> Path:
    return GOLDEN_DIR / f"reference_{reference}.json"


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


def build_expectation(reference: str, rows: list[dict]) -> dict:
    prefix, overrides = REFERENCES[reference]
    by_seed = _rows_by_prefix(rows, prefix)
    missing = [s for s in (*SEEDS, 42) if s not in by_seed]
    if missing:
        raise ValueError(f"{reference}: no {prefix} rows for seeds {missing} in the results")
    failed = [by_seed[s]["name"] for s in (*SEEDS, 42) if by_seed[s].get("rc") != 0]
    if failed:
        raise ValueError(f"{reference}: failed runs in the results: {failed}")
    ref = by_seed[42]
    if ref["overrides"] != overrides:
        raise ValueError(f"{reference}: {ref['name']} overrides {ref['overrides']} != {overrides}")

    seed_metrics = [row_metrics(by_seed[s]) for s in SEEDS]
    numeric = sorted(
        k for k in seed_metrics[0]
        if all(isinstance(m.get(k), (int, float)) and not isinstance(m.get(k), bool) for m in seed_metrics)
    )
    return {
        "reference": reference,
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


def load_expectation(reference: str) -> dict:
    return json.loads(golden_path(reference).read_text(encoding="utf-8"))


def write_expectations(results: Path = RESULTS) -> list[Path]:
    rows = read_jsonl(results)
    written = []
    for reference in REFERENCES:
        exp = build_expectation(reference, rows)
        path = golden_path(reference)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(exp, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        written.append(path)
    return written


def tier5_checks(legacy: Mapping[str, Any], modern: Mapping[str, Any]) -> list[dict]:
    """The across-seed acceptance criteria of 3b and 4b on recorded distributions.

    Spreads are the range over seeds 1-12. Coverage levels differ between the
    models (the modern one holds less stock), so coverage is also compared
    relative to its median.
    """
    lm, mm = legacy["tier5"]["metrics"], modern["tier5"]["metrics"]

    def rel(m: Mapping[str, float]) -> float:
        return m["range"] / m["median"]

    cov, stk, disc, yr = "inv_agg_cov_days", "inv_stockout_rate", "discount_rate", "discount_rate_year_range"
    return [
        {"check": "3b coverage spread (days) no wider than legacy", "modern": mm[cov]["range"],
         "legacy": lm[cov]["range"], "ok": mm[cov]["range"] <= lm[cov]["range"]},
        {"check": "3b coverage spread relative to median no wider than legacy", "modern": rel(mm[cov]),
         "legacy": rel(lm[cov]), "ok": rel(mm[cov]) <= rel(lm[cov])},
        {"check": "3b stockout-rate spread no wider than legacy", "modern": mm[stk]["range"],
         "legacy": lm[stk]["range"], "ok": mm[stk]["range"] <= lm[stk]["range"]},
        {"check": "4b discount-rate spread at least half of legacy", "modern": mm[disc]["range"],
         "legacy": lm[disc]["range"], "ok": mm[disc]["range"] >= 0.5 * lm[disc]["range"]},
        {"check": "4b median within-run year range below legacy", "modern": mm[yr]["median"],
         "legacy": lm[yr]["median"], "ok": mm[yr]["median"] < lm[yr]["median"]},
        {"check": "4b worst within-run year range below legacy", "modern": mm[yr]["max"],
         "legacy": lm[yr]["max"], "ok": mm[yr]["max"] < lm[yr]["max"]},
    ]


def check_reference(reference: str, work_root: Path, *, keep: bool = False) -> list[str]:
    """Regenerate *reference* in isolation and diff it against its expectation file."""
    from scripts.realism.metrics import run_metrics

    expected = load_expectation(reference)
    base = check_work_dir(work_root) / f"reference_{reference}"
    base.parent.mkdir(parents=True, exist_ok=True)
    log = base.parent / f"reference_{reference}.log"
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
    w = sub.add_parser("write", help="build the expectation files from the matrix results")
    w.add_argument("--results", type=Path, default=RESULTS)
    c = sub.add_parser("check", help="regenerate a reference and compare it")
    c.add_argument("--reference", choices=[*REFERENCES, "both"], default="both")
    c.add_argument("--work-root", type=Path, default=default_work_root() / "reference")
    c.add_argument("--keep-run", action="store_true")
    sub.add_parser("tier5", help="print the across-seed acceptance checks")
    args = ap.parse_args(argv)

    if args.cmd == "write":
        for path in write_expectations(args.results):
            print(f"wrote {path.relative_to(REPO_ROOT).as_posix()}")
        return 0
    if args.cmd == "tier5":
        checks = tier5_checks(load_expectation("legacy"), load_expectation("modern"))
        for c in checks:
            print(f"{'PASS' if c['ok'] else 'FAIL'}  {c['check']}: modern {c['modern']:.4g}, legacy {c['legacy']:.4g}")
        return 0 if all(c["ok"] for c in checks) else 1
    refs = list(REFERENCES) if args.reference == "both" else [args.reference]
    status = 0
    for reference in refs:
        diffs = check_reference(reference, args.work_root, keep=args.keep_run)
        print(f"{reference}: {'matches' if not diffs else f'{len(diffs)} difference(s)'}")
        for d in diffs:
            print(f"  {d}")
        status |= bool(diffs)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
