"""The parquet merge that runs during the sales worker phase, inside a real run.

``test_streaming_parquet_merge.py`` covers ``StreamingParquetMerge`` alone; here
a small pipeline checks that the sales run hands every table to it, that the
packaged files are byte-identical to the end-of-run merge (with several tables,
returns and sorting on), and that a failing pool leaves no partial merged file
or merge thread behind.
"""
from __future__ import annotations

import threading
from pathlib import Path

import pytest

pytest.importorskip("yaml")
pytest.importorskip("pyarrow.parquet")

from src.facts.sales import output_assembler  # noqa: E402
from src.facts.sales import sales as sales_mod  # noqa: E402
from tests import sales_gen  # noqa: E402

pytestmark = pytest.mark.tier2_determinism

CHUNK_SIZE = 1_000      # 12 chunks
WORKERS = 2


def _config(**kwargs) -> dict:
    cfg = sales_gen.small_config(**kwargs)
    cfg["sales"]["sales_output"] = "both"
    cfg["sales"]["sort_merged_parquet"] = True
    cfg["returns"]["enabled"] = True
    return cfg


@pytest.fixture(scope="module")
def run_sales(tmp_path_factory):
    """Generate dimensions once; return ``run(name) -> (scratch, final)``."""
    base = tmp_path_factory.mktemp("streaming_merge")
    dims_dir = base / "dims"
    dims_dir.mkdir()
    dims_cfg = _config(
        dims_dir=dims_dir, scratch_dir=base / "_dims_scratch",
        final_dir=base / "_dims_final", workers=1, chunk_size=CHUNK_SIZE,
    )
    sales_gen.run_pipeline_stage(base, dims_cfg, only="dimensions")

    def _run(name: str) -> tuple[Path, Path]:
        run_dir = base / name
        scratch, final = run_dir / "scratch", run_dir / "final"
        scratch.mkdir(parents=True, exist_ok=True)
        final.mkdir(parents=True, exist_ok=True)
        cfg = _config(
            dims_dir=dims_dir, scratch_dir=scratch, final_dir=final,
            workers=WORKERS, chunk_size=CHUNK_SIZE,
        )
        sales_gen.run_pipeline_stage(run_dir, cfg, only="sales")
        return scratch, final

    _run.base = base
    return _run


def _fact_files(final: Path) -> dict[str, bytes]:
    files = {
        p.name: p.read_bytes()
        for p in final.rglob("*.parquet")
        if "facts" in p.parts
    }
    assert files, f"no packaged fact files under {final}"
    return files


class _Recording(output_assembler.StreamingParquetMerge):
    """Records which tables were handed over by the streamed merge."""

    taken: list = []

    def take(self, table, chunks, delete_after):
        ok = super().take(table, chunks, delete_after)
        if ok:
            _Recording.taken.append(table)
        return ok


class _Off(output_assembler.StreamingParquetMerge):
    """Never streams, so every table goes to the end-of-run merge."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.abort()


def test_streamed_tables_match_the_end_of_run_merge(run_sales, monkeypatch):
    _Recording.taken = []
    monkeypatch.setattr(sales_mod, "StreamingParquetMerge", _Recording)
    _, streamed_final = run_sales("streamed")
    taken = sorted(_Recording.taken)

    monkeypatch.setattr(sales_mod, "StreamingParquetMerge", _Off)
    _, merged_final = run_sales("end_of_run")

    # Sales, order detail, order header and returns all streamed.
    assert len(taken) == 4, taken
    streamed, merged = _fact_files(streamed_final), _fact_files(merged_final)
    assert sorted(streamed) == sorted(merged)
    for name in streamed:
        assert streamed[name] == merged[name], f"{name} differs from the end-of-run merge"


def test_a_failing_pool_leaves_no_partial_merge(run_sales, monkeypatch):
    real = sales_mod.iter_imap_unordered

    def fail_after_three(**kwargs):
        for n, result in enumerate(real(**kwargs)):
            if n == 3:
                raise RuntimeError("injected worker failure")
            yield result

    monkeypatch.setattr(sales_mod, "iter_imap_unordered", fail_after_three)
    with pytest.raises(RuntimeError, match="injected worker failure"):
        run_sales("failed")

    scratch = run_sales.base / "failed" / "scratch"
    chunks = list(scratch.rglob("*_chunk*.parquet"))
    assert chunks, "the failure came before any chunk was written"
    assert not list(scratch.rglob("*.tmp")), "a partial merged file was left behind"
    assert not [t for t in threading.enumerate() if t.name.startswith("merge-")]
