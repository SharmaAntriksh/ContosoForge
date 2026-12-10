"""The parquet merge that runs while the sales workers run.

``StreamingParquetMerge`` appends each table's chunks in chunk order as
workers finish them. Its merged file must be byte-identical to the end-of-run
merge (``merge_parquet_files``), and it must hand over a file only when it
holds exactly the chunks that merge would read.
"""
from __future__ import annotations

import os
import threading

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from src.facts.sales.chunk_result import ChunkResult  # noqa: E402
from src.facts.sales.output_assembler import StreamingParquetMerge  # noqa: E402
from src.facts.sales.sales_writer import merge_parquet_files  # noqa: E402

TABLE = "Widgets"
OTHER = "Gadgets"
SCHEMA = pa.schema([("a", pa.int64()), ("b", pa.string())])


class _Paths:
    def __init__(self, root):
        self.root = root

    def merged_path(self, table):
        return os.path.join(self.root, f"{table.lower()}.parquet")


def _chunk(tmp_path, table, idx, n=3):
    path = tmp_path / f"{table.lower()}_chunk{idx:04d}.parquet"
    start = idx * 100
    pq.write_table(
        pa.table({"a": list(range(start, start + n)), "b": [f"v{idx}"] * n}, schema=SCHEMA),
        path, row_group_size=2,
    )
    return str(path)


def _chunks(tmp_path, table, count):
    return [_chunk(tmp_path, table, i) for i in range(count)]


def _reference(tmp_path, chunks, table=TABLE):
    out = tmp_path / "reference" / f"{table.lower()}.parquet"
    merge_parquet_files(chunks, str(out), table_name=table, canonical_schema=SCHEMA, log=False)
    return out.read_bytes()


def _stream(tmp_path, tables, total, schemas=None):
    return StreamingParquetMerge(
        tables, _Paths(str(tmp_path / "out")), total, "snappy",
        schemas if schemas is not None else {t: SCHEMA for t in tables},
    )


def test_out_of_order_chunks_give_the_end_of_run_bytes(tmp_path):
    chunks = _chunks(tmp_path, TABLE, 5)
    merge = _stream(tmp_path, [TABLE], 5)
    for idx in (3, 0, 4, 2, 1):
        merge.record(ChunkResult(chunk_idx=idx, outputs={TABLE: chunks[idx]}))
    assert merge.take(TABLE, chunks, delete_after=False)

    merged = tmp_path / "out" / "widgets.parquet"
    assert merged.read_bytes() == _reference(tmp_path, chunks)
    assert not (tmp_path / "out" / "widgets.parquet.tmp").exists()
    assert all(os.path.exists(c) for c in chunks)


def test_delete_after_removes_the_chunks(tmp_path):
    chunks = _chunks(tmp_path, TABLE, 3)
    reference = _reference(tmp_path, chunks)
    merge = _stream(tmp_path, [TABLE], 3)
    for idx, path in enumerate(chunks):
        merge.record(ChunkResult(chunk_idx=idx, outputs={TABLE: path}))
    assert merge.take(TABLE, chunks, delete_after=True)
    assert (tmp_path / "out" / "widgets.parquet").read_bytes() == reference
    assert not any(os.path.exists(c) for c in chunks)


def test_a_table_missing_from_some_chunks(tmp_path):
    # Returns, for one, can be absent from a chunk.
    sales = _chunks(tmp_path, TABLE, 4)
    returns = [_chunk(tmp_path, OTHER, i) for i in (1, 3)]
    merge = _stream(tmp_path, [TABLE, OTHER], 4)
    for idx in (2, 1, 3, 0):
        outputs = {TABLE: sales[idx]}
        if idx in (1, 3):
            outputs[OTHER] = returns[(1, 3).index(idx)]
        merge.record(ChunkResult(chunk_idx=idx, outputs=outputs))
    assert merge.take(TABLE, sales, delete_after=False)
    assert merge.take(OTHER, returns, delete_after=False)
    assert (tmp_path / "out" / "widgets.parquet").read_bytes() == _reference(tmp_path, sales)
    assert (tmp_path / "out" / "gadgets.parquet").read_bytes() == _reference(
        tmp_path, returns, OTHER)


def test_declines_when_the_folder_holds_other_chunks(tmp_path):
    chunks = _chunks(tmp_path, TABLE, 3)
    stray = _chunk(tmp_path, TABLE, 7)
    merge = _stream(tmp_path, [TABLE], 3)
    for idx, path in enumerate(chunks):
        merge.record(ChunkResult(chunk_idx=idx, outputs={TABLE: path}))
    assert not merge.take(TABLE, chunks + [stray], delete_after=True)
    assert not os.listdir(tmp_path / "out")
    assert all(os.path.exists(c) for c in chunks)


def test_declines_when_a_chunk_never_arrived(tmp_path):
    chunks = _chunks(tmp_path, TABLE, 3)
    merge = _stream(tmp_path, [TABLE], 3)
    for idx in (0, 2):
        merge.record(ChunkResult(chunk_idx=idx, outputs={TABLE: chunks[idx]}))
    assert not merge.take(TABLE, [chunks[0], chunks[2]], delete_after=False)
    assert not os.listdir(tmp_path / "out")


def test_declines_after_a_failed_chunk_so_the_normal_merge_reports_it(tmp_path):
    chunks = _chunks(tmp_path, TABLE, 3)
    bad = tmp_path / "widgets_chunk0001.parquet"
    bad.write_bytes(b"not parquet")
    merge = _stream(tmp_path, [TABLE], 3)
    for idx, path in enumerate(chunks):
        merge.record(ChunkResult(chunk_idx=idx, outputs={TABLE: path}))
    assert not merge.take(TABLE, chunks, delete_after=True)
    assert not os.listdir(tmp_path / "out")
    assert all(os.path.exists(c) for c in chunks)


def test_abort_drops_the_partial_file_and_keeps_chunks(tmp_path):
    chunks = _chunks(tmp_path, TABLE, 3)
    merge = _stream(tmp_path, [TABLE], 3)
    merge.record(ChunkResult(chunk_idx=0, outputs={TABLE: chunks[0]}))
    merge.abort()
    # The queued chunk may or may not have been merged before the abort; either
    # way nothing is left in the output folder.
    out = tmp_path / "out"
    assert not out.exists() or not os.listdir(out)
    assert all(os.path.exists(c) for c in chunks)
    assert not merge.take(TABLE, chunks, delete_after=False)


def test_off_without_schemas_or_with_five_digit_chunk_names(tmp_path):
    # Names past chunk9999 no longer sort in chunk order.
    assert not _stream(tmp_path, [TABLE], 3, schemas={}).streams
    assert not _stream(tmp_path, [TABLE], 10_001).streams
    merge = _stream(tmp_path, [TABLE], 10_000)
    assert merge.streams
    merge.abort()


def test_abort_skips_chunks_still_queued(tmp_path, monkeypatch):
    # A stopped run must not wait while queued chunks are merged and thrown away.
    from src.facts.sales.sales_writer import parquet_merge as pm

    chunks = _chunks(tmp_path, TABLE, 6)
    gate, added = threading.Event(), []
    real_add = pm.ParquetChunkMerger.add

    def slow_add(self, path):
        gate.wait(5)
        added.append(path)
        real_add(self, path)

    monkeypatch.setattr(pm.ParquetChunkMerger, "add", slow_add)
    merge = _stream(tmp_path, [TABLE], 6)
    for idx, path in enumerate(chunks):
        merge.record(ChunkResult(chunk_idx=idx, outputs={TABLE: path}))
    stopper = threading.Timer(0.2, gate.set)
    stopper.start()
    merge.abort()
    stopper.join()
    assert len(added) <= 1
    out = tmp_path / "out"
    assert not out.exists() or not os.listdir(out)


class _CloseFails:
    """A writer that closes its file, then raises as a writer broken by a failed write can."""

    def __init__(self, writer):
        self._writer = writer

    def __getattr__(self, name):
        return getattr(self._writer, name)

    def close(self):
        self._writer.close()
        raise pa.ArrowInvalid("writer left unusable by a failed write")


def test_merger_abort_never_raises_and_drops_the_partial_file(tmp_path):
    from src.facts.sales.sales_writer.parquet_merge import ParquetChunkMerger

    chunks = _chunks(tmp_path, TABLE, 2)
    merger = ParquetChunkMerger(tmp_path / "out" / "widgets.parquet", canonical_schema=SCHEMA)
    merger.add(chunks[0])
    merger._writer = _CloseFails(merger._writer)
    merger.abort()
    assert not os.listdir(tmp_path / "out")


def _failing_add(monkeypatch, error, on_call):
    from src.facts.sales.sales_writer import parquet_merge as pm

    real_add, calls = pm.ParquetChunkMerger.add, []

    def add(self, path):
        calls.append(path)
        if len(calls) == on_call:
            raise error
        real_add(self, path)

    monkeypatch.setattr(pm.ParquetChunkMerger, "add", add)


@pytest.mark.parametrize("error", [
    pa.ArrowCapacityError("array too large"),
    pa.ArrowMemoryError("out of memory"),
    pa.ArrowCancelled("cancelled"),
])
def test_any_arrow_error_is_recorded_and_left_to_the_normal_merge(tmp_path, monkeypatch, error):
    # Capacity and cancel errors are not ValueErrors; they must not end the
    # thread unrecorded.
    chunks = _chunks(tmp_path, TABLE, 3)
    _failing_add(monkeypatch, error, on_call=2)
    merge = _stream(tmp_path, [TABLE], 3)
    stream = merge.streams[TABLE]
    for idx, path in enumerate(chunks):
        merge.record(ChunkResult(chunk_idx=idx, outputs={TABLE: path}))
    assert not merge.take(TABLE, chunks, delete_after=True)
    assert stream.error is error
    assert not os.listdir(tmp_path / "out")
    assert all(os.path.exists(c) for c in chunks)


def test_take_falls_back_when_the_broken_writer_cannot_close(tmp_path, monkeypatch):
    from src.facts.sales.sales_writer import parquet_merge as pm

    chunks = _chunks(tmp_path, TABLE, 3)
    real_add = pm.ParquetChunkMerger.add

    def add(self, path):
        if path.endswith("0001.parquet"):
            self._writer = _CloseFails(self._writer)
            raise pa.ArrowInvalid("write failed")
        real_add(self, path)

    monkeypatch.setattr(pm.ParquetChunkMerger, "add", add)
    merge = _stream(tmp_path, [TABLE], 3)
    for idx, path in enumerate(chunks):
        merge.record(ChunkResult(chunk_idx=idx, outputs={TABLE: path}))
    assert not merge.take(TABLE, chunks, delete_after=True)
    assert not os.listdir(tmp_path / "out")
    assert all(os.path.exists(c) for c in chunks)
