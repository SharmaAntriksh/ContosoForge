"""Evaluate realism results against the provisional tier-3 bands.

Usage (from the repo root):
    python scripts/realism/evaluate_bands.py docs/realism/results/sensitivity_matrix.jsonl
    python scripts/realism/evaluate_bands.py <results.jsonl> --bands docs/realism/bands_provisional.yaml --out verdicts.csv
    python scripts/realism/evaluate_bands.py <results.jsonl> --fail-on-outside

Prints, per band, how many runs fall inside, outside or outside its scope
(n/a), the observed range and the runs outside it. ``--out`` writes one row per
(run, band) verdict. Tier-3 bands are triaged, not enforced, so the exit code
is 0 unless ``--fail-on-outside`` is given.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.realism.common import REPO_ROOT, read_jsonl  # noqa: E402

DEFAULT_BANDS = REPO_ROOT / "docs" / "realism" / "bands_provisional.yaml"
DAYS_PER_YEAR = 365.25
INSIDE, OUTSIDE, NOT_APPLICABLE = "inside", "outside", "n/a"


def load_bands(path: Path = DEFAULT_BANDS) -> dict:
    import yaml

    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    ids = [b["id"] for b in spec["bands"]]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate band ids in {path}")
    for band in spec["bands"]:
        if "min" not in band and "max" not in band:
            raise ValueError(f"Band {band['id']!r} has neither min nor max")
    return spec


def _setting(row: Mapping[str, Any], key: str, defaults: Mapping[str, Any]) -> Any:
    """A run's setting: its override, then a value it carries, then the default."""
    overrides = row.get("overrides") or {}
    if key in overrides:
        return overrides[key]
    if key in row:
        return row[key]
    return defaults[key]


def derived_metrics(row: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict:
    out: dict[str, float] = {}
    if "discount_rate_max_year" in row and "discount_rate_min_year" in row:
        out["discount_rate_year_range"] = row["discount_rate_max_year"] - row["discount_rate_min_year"]
    if "inv_agg_cov_days" in row:
        turnover = float(_setting(row, "target_turnover_median_warehouse", defaults))
        out["coverage_target_ratio"] = row["inv_agg_cov_days"] / (DAYS_PER_YEAR / turnover)
    if "return_unit_rate" in row:
        out["return_rate_deviation"] = abs(row["return_unit_rate"] - float(_setting(row, "returns.return_rate", defaults)))
    return out


def verdict(value: float | None, band: Mapping[str, Any]) -> str:
    if value is None or pd.isna(value):
        return NOT_APPLICABLE
    if "min" in band and value < band["min"]:
        return OUTSIDE
    if "max" in band and value > band["max"]:
        return OUTSIDE
    return INSIDE


def evaluate(rows: list[Mapping[str, Any]], spec: Mapping[str, Any]) -> pd.DataFrame:
    """One row per (run, band): name, band, metric, value, verdict."""
    defaults = spec.get("defaults", {})
    records = []
    for row in rows:
        values = {**row, **derived_metrics(row, defaults)}
        grain = _setting(row, "inventory.grain", defaults)
        for band in spec["bands"]:
            value = values.get(band["metric"])
            in_scope = band.get("grain") in (None, grain)
            records.append({
                "name": row.get("name", ""),
                "band": band["id"],
                "metric": band["metric"],
                "value": float(value) if value is not None else float("nan"),
                "verdict": verdict(value, band) if in_scope else NOT_APPLICABLE,
            })
    return pd.DataFrame.from_records(records, columns=["name", "band", "metric", "value", "verdict"])


def summarize(verdicts: pd.DataFrame, spec: Mapping[str, Any]) -> pd.DataFrame:
    rows = []
    for band in spec["bands"]:
        v = verdicts[verdicts.band == band["id"]]
        scoped = v[v.verdict != NOT_APPLICABLE]
        rows.append({
            "band": band["id"],
            "bounds": f"[{band.get('min', '-inf')}, {band.get('max', 'inf')}]",
            "inside": int((v.verdict == INSIDE).sum()),
            "outside": int((v.verdict == OUTSIDE).sum()),
            "n/a": int((v.verdict == NOT_APPLICABLE).sum()),
            "observed_min": scoped.value.min(),
            "observed_max": scoped.value.max(),
            "outside_runs": ", ".join(scoped.loc[scoped.verdict == OUTSIDE, "name"]),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="JSONL results (sensitivity_matrix.jsonl or similar)")
    ap.add_argument("--bands", type=Path, default=DEFAULT_BANDS)
    ap.add_argument("--out", type=Path, default=None, help="write per-run verdicts as CSV")
    ap.add_argument("--fail-on-outside", action="store_true", help="exit 1 if any in-scope run is outside")
    args = ap.parse_args(argv)

    spec = load_bands(args.bands)
    rows = read_jsonl(args.results)
    if not rows:
        ap.error(f"no results in {args.results}")
    verdicts = evaluate(rows, spec)
    summary = summarize(verdicts, spec)
    with pd.option_context("display.max_colwidth", 80, "display.width", 200):
        print(f"{len(rows)} runs, bands {args.bands} (status: {spec.get('status', '?')})")
        print(summary.drop(columns="outside_runs").to_string(index=False))
        for _, s in summary[summary.outside > 0].iterrows():
            if s.inside == 0:
                print(f"\n{s.band}: every in-scope run is outside")
            elif s.outside > s.inside:
                inside = verdicts[(verdicts.band == s.band) & (verdicts.verdict == INSIDE)].name
                print(f"\n{s.band} outside: all in-scope runs except {', '.join(inside)}")
            else:
                print(f"\n{s.band} outside: {s.outside_runs}")
    if args.out:
        verdicts.to_csv(args.out, index=False, lineterminator="\n")
    return 1 if args.fail_on_outside and (verdicts.verdict == OUTSIDE).any() else 0


if __name__ == "__main__":
    raise SystemExit(main())
