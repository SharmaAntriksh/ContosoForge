"""Promotion counterfactuals: rewrite a run's generated promotions, rerun sales only.

Usage (from the repo root):
    python scripts/realism/promotion_counterfactuals.py --results <out.jsonl>
    python scripts/realism/promotion_counterfactuals.py --results <out.jsonl> --seeds 42 7

For each promotions seed (base seed 42) the tool builds an isolated run, then
for each variant rewrites ``dims/promotions.parquet`` inside that run's work
directory and reruns only the sales stage. No generator code is changed.

Variants:
  control  promotions file rewritten unchanged; must reproduce the normal run
  a        each holiday keeps its first-year DiscountPct in every year
  b        a + each holiday keeps its first-year PromotionCategory (planned calendar)
  c        holiday DiscountPct at its configured range midpoint, category Region (bound)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.realism.common import (  # noqa: E402
    append_jsonl, check_work_dir, default_work_root, packaged_run, remove_run_dir, run_isolated,
)
from scripts.realism.metrics import run_metrics  # noqa: E402
from src.defaults import PROMOTION_HOLIDAYS  # noqa: E402

END_DATE = "2025-12-31"
HOLIDAY_TYPE = "Holiday Discount"
VARIANTS = ("control", "a", "b", "c")
DEFAULT_SEEDS = (42, 1, 2, 3, 4, 5, 6, 7)


def holiday_midpoints() -> dict[str, float]:
    return {name: round((lo + hi) / 2, 2) for name, _s, _e, lo, hi in PROMOTION_HOLIDAYS}


def apply_variant(promotions: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Return a rewritten copy of a generated promotions table."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    p = promotions.copy()
    if variant == "control":
        return p
    hol = p.PromotionType.eq(HOLIDAY_TYPE)
    first = p[hol].sort_values("PromotionYear").groupby("PromotionName").first()
    if variant in ("a", "b"):
        p.loc[hol, "DiscountPct"] = p.loc[hol, "PromotionName"].map(first.DiscountPct)
    if variant == "b":
        p.loc[hol, "PromotionCategory"] = p.loc[hol, "PromotionName"].map(first.PromotionCategory)
    if variant == "c":
        p.loc[hol, "DiscountPct"] = p.loc[hol, "PromotionName"].map(holiday_midpoints())
        p.loc[hol, "PromotionCategory"] = "Region"
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=list(DEFAULT_SEEDS))
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), choices=VARIANTS)
    ap.add_argument("--work-root", type=Path, default=default_work_root())
    args = ap.parse_args(argv)

    work_root = check_work_dir(args.work_root)
    work_root.mkdir(parents=True, exist_ok=True)
    base = work_root / "promotion_counterfactual"
    for seed in args.seeds:
        overrides = {"defaults.seed": 42, "promotions.seed": seed}
        if run_isolated(base, overrides) != 0:
            raise SystemExit(f"base run failed for promotions seed {seed}")
        baseline = run_metrics(packaged_run(base), END_DATE)
        append_jsonl(args.results, {"name": f"PF-base promo-seed {seed}", "variant": "base",
                                    "promo_seed": seed, "rc": 0, **baseline})
        promo_path = base / "dims" / "promotions.parquet"
        original = pd.read_parquet(promo_path)
        for variant in args.variants:
            apply_variant(original, variant).to_parquet(promo_path, index=False)
            rc = run_isolated(base, {}, only="sales")
            row = {"name": f"PF{variant} promo-seed {seed}", "variant": variant, "promo_seed": seed, "rc": rc}
            if rc == 0:
                row.update(run_metrics(packaged_run(base), END_DATE))
            append_jsonl(args.results, row)
            print(f"{row['name']}: rc={rc}", flush=True)
        remove_run_dir(base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
