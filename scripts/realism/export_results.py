"""Flatten JSONL experiment results to CSV and write a provenance manifest.

Usage (from the repo root):
    python scripts/realism/export_results.py docs/realism/results

For every ``*.jsonl`` in the folder, writes ``<name>.csv`` with one row per run
(``overrides`` serialized as JSON). Writes ``MANIFEST.json`` with the git
commit, whether the working tree had uncommitted changes, the Python and key
package versions, the platform, and the row count of each results file.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.realism.common import REPO_ROOT, read_jsonl  # noqa: E402


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir", type=Path)
    args = ap.parse_args(argv)

    files = {}
    for path in sorted(args.results_dir.glob("*.jsonl")):
        rows = read_jsonl(path)
        frame = pd.DataFrame(rows)
        if "overrides" in frame:
            frame["overrides"] = frame["overrides"].map(lambda o: json.dumps(o, sort_keys=True))
        frame.to_csv(path.with_suffix(".csv"), index=False, lineterminator="\n")
        files[path.name] = len(rows)
    csv_only = [*args.results_dir.glob("inventory_ablation_*.csv"),
                *args.results_dir.glob("inventory_policy_prototype_*.csv"),
                *args.results_dir.glob("promotion_calendar_prototype_*.csv")]
    for path in sorted(csv_only):
        files[path.name] = int(sum(1 for _ in open(path, encoding="utf-8")) - 1)

    import numpy
    import pyarrow

    manifest = {
        "exported_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "working_tree_dirty": bool(_git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": numpy.__version__,
        "pyarrow": pyarrow.__version__,
        "platform": platform.platform(),
        "config": "checked-in config.yaml and models.yaml plus each run's overrides",
        "end_date": "2025-12-31",
        "files": files,
    }
    (args.results_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
