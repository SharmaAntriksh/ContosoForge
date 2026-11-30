"""Legacy InventorySnapshot fingerprints (roadmap Phase 5a).

Pins the current (``legacy``) inventory model before any opt-in model is added,
so the legacy path can be proven byte-identical afterwards. Each cell runs the
real sales stage (which drives inventory) on the small ``tests/sales_gen.py``
fixture against its own copy of a shared dimension set: inventory writes the
volume-based ``ABCClassification`` back into ``product_profile.parquet``, so a
shared copy would leak state between cells.

Cells:

* ``monthly/single_w1`` and ``monthly/single_w4`` -- the single-process path
  (the fixture is far below ``INVENTORY_PARALLEL_THRESHOLD``); worker counts
  differ only for the sales stage that produces the demand.
* ``monthly/parallel_w1`` and ``monthly/parallel_w4`` -- the warehouse-chunked
  parallel path, forced by lowering the threshold. Chunk count is fixed by the
  warehouse count, not by workers, so the two must match.
* ``quarterly/single_w1`` -- quarterly aggregation of the monthly simulation.

Each cell fingerprints the snapshot (schema, rows, key-sorted LF-normalized CSV)
and the ABC write-back. Regenerate an intentionally changed baseline with
``REGEN_INVENTORY_SNAPSHOT=1`` and explain the diff, as for the sales snapshot.

Known legacy limitation, recorded as a strict xfail: the parallel path seeds
each warehouse chunk with ``seed + chunk index``, so its output differs from the
single-process path for the same data (roadmap Phase 3, partition-independent
randomness).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")
pq = pytest.importorskip("pyarrow.parquet")

from tests import sales_gen  # noqa: E402

pytestmark = pytest.mark.tier2_determinism

_SNAPSHOT_FILE = Path(__file__).parent / "_snapshots" / "inventory_snapshot_fingerprints.json"
_REGEN_ENV = "REGEN_INVENTORY_SNAPSHOT"
_MARKER = {"SnapshotDate", "WarehouseKey", "QuantityOnHand", "ReorderFlag"}
_KEYS = ["ProductKey", "WarehouseKey", "SnapshotDate"]
_STORES = 12  # enough physical stores for several warehouses

# (cell, grain, workers, force_parallel)
_CELLS = [
    ("monthly/single_w1", "monthly", 1, False),
    ("monthly/single_w4", "monthly", 4, False),
    ("monthly/parallel_w1", "monthly", 1, True),
    ("monthly/parallel_w4", "monthly", 4, True),
    ("quarterly/single_w1", "quarterly", 1, False),
]
_INVARIANT_PAIRS = [
    ("monthly/single_w1", "monthly/single_w4"),
    ("monthly/parallel_w1", "monthly/parallel_w4"),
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


@contextlib.contextmanager
def _parallel_threshold(value: int | None):
    """Temporarily lower the qualified-pair threshold for the parallel path."""
    import src.facts.inventory.runner as runner
    saved = runner._PARALLEL_THRESHOLD
    if value is not None:
        runner._PARALLEL_THRESHOLD = value
    try:
        yield
    finally:
        runner._PARALLEL_THRESHOLD = saved


def _cfg(*, dims, scratch, final, workers, grain):
    cfg = sales_gen.small_config(dims_dir=dims, scratch_dir=scratch, final_dir=final,
                                 workers=workers, chunk_size=sales_gen.DEFAULT_TOTAL_ROWS)
    cfg["scale"]["stores"] = _STORES
    inv = cfg.setdefault("inventory", {})
    inv["enabled"] = True
    inv["grain"] = grain
    return cfg


def _load_parquet(root: Path, marker: set[str]) -> pd.DataFrame:
    files = []
    for p in Path(root).rglob("*.parquet"):
        try:
            if marker <= set(pq.read_schema(p).names):
                files.append(p)
        except (OSError, ValueError):
            continue
    assert files, f"no parquet with {sorted(marker)} under {root}"
    return pd.concat([pd.read_parquet(f) for f in sorted(files)], ignore_index=True)


def _fingerprint(df: pd.DataFrame, keys: list[str]) -> str:
    d = df.sort_values(keys, kind="stable").reset_index(drop=True)
    payload = {
        "schema": [(str(c), str(d[c].dtype)) for c in d.columns],
        "rows": int(len(d)),
        "csv": d.to_csv(index=False, lineterminator="\n"),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _inventory_frame(final: Path) -> pd.DataFrame:
    inv = _load_parquet(final, _MARKER)
    # Partitioned writers may add Year/Month helper columns; the published
    # contract is the snapshot columns.
    return inv.drop(columns=[c for c in ("Year", "Month") if c in inv.columns])


@pytest.fixture(scope="module")
def cells(tmp_path_factory):
    """``{cell: {"inventory": digest, "abc": digest, "rows": n, "warehouses": n}}``."""
    base = tmp_path_factory.mktemp("inventory_snapshot")
    with _isolated_version_dir(base / "versioning"):
        dims = base / "dims"
        dims.mkdir()
        dimrun = base / "_dimrun"
        dimrun.mkdir()
        sales_gen.run_pipeline_stage(
            dimrun, _cfg(dims=dims, scratch=base / "_ds", final=base / "_df", workers=1, grain="monthly"),
            only="dimensions")

        out: dict[str, dict] = {}
        for cell, grain, workers, force_parallel in _CELLS:
            run = base / cell.replace("/", "__")
            cell_dims = run / "dims"
            shutil.copytree(dims, cell_dims)
            scratch, final = run / "s", run / "f"
            scratch.mkdir(parents=True)
            final.mkdir(parents=True)
            cfg = _cfg(dims=cell_dims, scratch=scratch, final=final, workers=workers, grain=grain)
            with _parallel_threshold(1 if force_parallel else None):
                sales_gen.run_pipeline_stage(run, cfg, only="sales")
            inv = _inventory_frame(final)
            abc = pd.read_parquet(cell_dims / "product_profile.parquet", columns=["ProductKey", "ABCClassification"])
            out[cell] = {
                "inventory": _fingerprint(inv, _KEYS),
                "abc": _fingerprint(abc, ["ProductKey"]),
                "rows": int(len(inv)),
                "warehouses": int(inv.WarehouseKey.nunique()),
                "frame": inv,
            }
    return out


def test_fixture_exercises_both_paths(cells):
    single, parallel = cells["monthly/single_w1"], cells["monthly/parallel_w1"]
    assert single["rows"] > 0 and single["rows"] == parallel["rows"]
    # The parallel path needs at least two warehouses to split into chunks.
    assert single["warehouses"] >= 2


@pytest.mark.parametrize("a,b", _INVARIANT_PAIRS)
def test_inventory_invariant_across_worker_count(cells, a, b):
    assert cells[a]["inventory"] == cells[b]["inventory"], f"InventorySnapshot depends on workers ({a} vs {b})"
    assert cells[a]["abc"] == cells[b]["abc"], f"ABC write-back depends on workers ({a} vs {b})"


@pytest.mark.tier1_integrity
@pytest.mark.parametrize("cell", [c[0] for c in _CELLS])
def test_legacy_snapshot_identities(cells, cell):
    inv = cells[cell]["frame"]
    assert not inv.duplicated(_KEYS).any(), "grain is (ProductKey, WarehouseKey, SnapshotDate)"
    assert (pd.to_datetime(inv.SnapshotDate).dt.day == 1).all(), "SnapshotDate is the period start"
    for col in ("QuantityOnHand", "QuantityOnOrder", "QuantitySold", "QuantityReceived", "ShrinkageQuantity",
                "DaysOutOfStock"):
        assert (inv[col] >= 0).all(), col
    stockout = inv.StockoutFlag.astype(bool)
    assert (stockout == (inv.DaysOutOfStock > 0)).all(), "StockoutFlag iff DaysOutOfStock > 0"
    cap = 90 if cell.startswith("quarterly") else 30
    assert inv.DaysOutOfStock.max() <= cap


@pytest.mark.xfail(strict=True, reason="legacy parallel inventory seeds warehouse chunks with seed + chunk "
                                       "index; partition-independent draws are roadmap Phase 3")
def test_parallel_path_matches_single_process(cells):
    assert cells["monthly/single_w1"]["inventory"] == cells["monthly/parallel_w1"]["inventory"]


def test_golden_fingerprint(cells):
    current = {f"{cell}/{part}": v[part] for cell, v in cells.items() for part in ("inventory", "abc")}
    if os.environ.get(_REGEN_ENV) == "1" or not _SNAPSHOT_FILE.exists():
        _SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
        _SNAPSHOT_FILE.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        pytest.skip(f"Inventory fingerprint baseline written to {_SNAPSHOT_FILE.name} ({len(current)} cells)")
    baseline = json.loads(_SNAPSHOT_FILE.read_text(encoding="utf-8"))
    mismatched = sorted(k for k in current if baseline.get(k) != current[k])
    missing = sorted(k for k in baseline if k not in current)
    assert not mismatched and not missing, (
        f"Legacy InventorySnapshot changed. Mismatched: {mismatched}; missing: {missing}. If the change is "
        f"intended, explain it and regenerate with {_REGEN_ENV}=1."
    )
