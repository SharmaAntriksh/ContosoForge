"""Promotions dimension fingerprints.

Pins the planned promotion calendar (docs/PROMOTION_MODEL_DESIGN.md). Each cell
runs only the dimension stage of the small ``tests/sales_gen.py`` fixture in
its own directories and fingerprints ``promotions.parquet`` and the
``promotion_category_scope.parquet`` bridge (schema, rows, key-sorted
LF-normalized CSV).

Cells: the fixture (2022-2023, seed 1234) with 1 and 4 workers, a five-year
horizon, and a different ``promotions.seed``. Regenerate an intentionally
changed baseline with ``REGEN_PROMOTIONS_SNAPSHOT=1`` and explain the diff.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")

from tests import sales_gen  # noqa: E402

pytestmark = pytest.mark.tier2_determinism

_SNAPSHOT_FILE = Path(__file__).parent / "_snapshots" / "promotions_fingerprints.json"
_REGEN_ENV = "REGEN_PROMOTIONS_SNAPSHOT"
_NO_DISCOUNT_KEY = 1


def _five_years(cfg):
    cfg["defaults"]["dates"] = {"start": "2021-01-01", "end": "2025-12-31"}


def _promo_seed_7(cfg):
    cfg.setdefault("promotions", {})["seed"] = 7


# (cell, workers, mutate)
_CELLS = [
    ("fixture/w1", 1, None),
    ("fixture/w4", 4, None),
    ("five_years/w1", 1, _five_years),
    ("promo_seed_7/w1", 1, _promo_seed_7),
]


@contextlib.contextmanager
def _isolated_version_dir(path: Path):
    import src.versioning.version_store as vs
    saved = vs.VERSION_DIR
    path.mkdir(parents=True, exist_ok=True)
    vs.VERSION_DIR = path
    try:
        yield
    finally:
        vs.VERSION_DIR = saved


def _fingerprint(df: pd.DataFrame) -> str:
    d = df.sort_values("PromotionKey", kind="stable").reset_index(drop=True)
    payload = {
        "schema": [(str(c), str(d[c].dtype)) for c in d.columns],
        "rows": int(len(d)),
        "csv": d.to_csv(index=False, lineterminator="\n"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


@pytest.fixture(scope="module")
def cells(tmp_path_factory):
    base = tmp_path_factory.mktemp("promotions_snapshot")
    out: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for cell, workers, mutate in _CELLS:
        run = base / cell.replace("/", "__")
        dims = run / "dims"
        dims.mkdir(parents=True)
        cfg = sales_gen.small_config(dims_dir=dims, scratch_dir=run / "s", final_dir=run / "f",
                                     workers=workers, chunk_size=sales_gen.DEFAULT_TOTAL_ROWS)
        if mutate is not None:
            mutate(cfg)
        with _isolated_version_dir(run / "versioning"):
            sales_gen.run_pipeline_stage(run, cfg, only="dimensions")
        out[cell] = (pd.read_parquet(dims / "promotions.parquet"),
                     pd.read_parquet(dims / "promotion_category_scope.parquet"))
    return out


def _cell_fingerprint(pair) -> str:
    promos, scope = pair
    scope = scope.sort_values(list(scope.columns), kind="stable")
    return _fingerprint(promos) + ":" + hashlib.sha256(
        scope.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()[:16]


def test_promotions_invariant_across_worker_count(cells):
    assert _cell_fingerprint(cells["fixture/w1"]) == _cell_fingerprint(cells["fixture/w4"])


@pytest.mark.tier1_integrity
@pytest.mark.parametrize("cell", [c[0] for c in _CELLS])
def test_promotion_identities(cells, cell):
    p, scope = cells[cell]
    assert p.PromotionKey.is_unique
    assert (pd.to_datetime(p.StartDate) <= pd.to_datetime(p.EndDate)).all()
    assert p.DiscountPct.between(0, 1).all()
    assert (p.loc[p.PromotionKey == _NO_DISCOUNT_KEY, "DiscountPct"] == 0).all()
    assert scope.PromotionKey.isin(p.PromotionKey).all()


def test_campaign_counts_are_annual_rates(cells):
    """``annual_rates`` are per year: a five-year run has more non-holiday
    promotions than a two-year run."""
    def non_holiday(df):
        return int((df.PromotionType.ne("Holiday Discount") & df.PromotionKey.ne(_NO_DISCOUNT_KEY)).sum())
    assert non_holiday(cells["five_years/w1"][0]) > non_holiday(cells["fixture/w1"][0])


def test_golden_fingerprint(cells):
    current = {cell: _cell_fingerprint(pair) for cell, pair in cells.items()}
    if os.environ.get(_REGEN_ENV) == "1" or not _SNAPSHOT_FILE.exists():
        _SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
        _SNAPSHOT_FILE.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        pytest.skip(f"Promotions fingerprint baseline written to {_SNAPSHOT_FILE.name} ({len(current)} cells)")
    baseline = json.loads(_SNAPSHOT_FILE.read_text(encoding="utf-8"))
    mismatched = sorted(k for k in current if baseline.get(k) != current[k])
    missing = sorted(k for k in baseline if k not in current)
    assert not mismatched and not missing, (
        f"Promotions changed. Mismatched: {mismatched}; missing: {missing}. If the change is "
        f"intended, explain it and regenerate with {_REGEN_ENV}=1."
    )
