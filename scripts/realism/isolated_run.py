"""Run the pipeline in an isolated work directory with config overrides.

Usage (from the repo root):
    python scripts/realism/isolated_run.py <work_dir> --set defaults.seed=7 --set scale.sales_rows=250000
    python scripts/realism/isolated_run.py <work_dir> --only sales

A full run recreates <work_dir> (only if it was created by this tooling) and
writes config.yaml, models.yaml, an FX master copy and a private version store
into it. ``--only sales`` reruns the sales stage against the dimensions already
in <work_dir>, e.g. after an experiment rewrote one generated dimension file.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.realism.common import (  # noqa: E402
    REPO_ROOT, check_work_dir, isolated_config, parse_sets, reset_run_dir,
)


def prepare(base: Path, overrides: dict) -> None:
    import yaml

    reset_run_dir(base)
    (base / "versions").mkdir()
    shutil.copyfile(REPO_ROOT / "data/exchange_rates_master/fx_master.parquet", base / "fx_master.parquet")
    cfg = isolated_config(base, overrides)
    (base / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    shutil.copyfile(REPO_ROOT / "models.yaml", base / "models.yaml")
    (base / "overrides.json").write_text(json.dumps(overrides, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work_dir", type=Path)
    ap.add_argument("--overrides", default="{}", help="JSON object of dotted config paths")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE",
                    help="dotted config override, e.g. --set defaults.seed=7 (repeatable)")
    ap.add_argument("--only", choices=["sales"], default=None,
                    help="rerun the sales stage against existing dims in work_dir")
    args = ap.parse_args(argv)

    base = check_work_dir(args.work_dir)
    if args.only is None:
        prepare(base, {**json.loads(args.overrides), **parse_sets(args.set)})
    else:
        if not (base / "config.yaml").exists():
            ap.error(f"{base} has no config.yaml; run without --only first")
        shutil.rmtree(base / "final", ignore_errors=True)

    import src.versioning.version_store as versions
    versions.VERSION_DIR = base / "versions"
    from src.engine.runners.pipeline_runner import run_pipeline
    run_pipeline(config_path=str(base / "config.yaml"), models_config_path=str(base / "models.yaml"),
                 only=args.only, report=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
