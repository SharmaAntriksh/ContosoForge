"""Output assembly for the sales fact.

Merges per-chunk parquet/CSV outputs, writes the final tables (parquet / delta),
and holds the result-shape dataclasses (TableOutputs / SalesRunManifest /
SalesFactResult) plus ChunkResultCollector (the pool-completion collector that
also feeds the optional streamed-fact accumulators).

Self-contained output layer: imports only output_paths, sales_writer, pool,
exceptions, logging, config_helpers, the _CSV_COPY_BUF leaf constant, and stdlib.
_merge_parquet_job stays a top-level function (multiprocessing picklability). The
lazy imports inside _assemble_output / _merge_fact_csv_chunks (write_delta_partitioned,
PoolRunSpec/iter_imap_unordered, tempfile) are kept lazy exactly as before.
"""
from __future__ import annotations

import glob
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.exceptions import PackagingError, SalesError
from src.utils.config_helpers import bool_or as _bool_or
from src.utils.logging_utils import info, work
from src.utils.write_metrics import artifact_stats, log_write_metric

from .chunk_result import ChunkResult
from .format_writer import SalesOutputFormat, manifest_fields_for
from .output_paths import (
    TABLE_SALES,
    TABLE_SALES_ORDER_DETAIL,
    TABLE_SALES_ORDER_HEADER,
    TABLE_SALES_RETURN,
)
from .prep.sales_helpers import _CSV_COPY_BUF
from .sales_writer import merge_parquet_files, optimize_parquet
from .sales_writer.parquet_merge import ParquetChunkMerger, table_merge_settings


@dataclass(frozen=True)
class TableOutputs:
    table: str
    file_format: str
    chunks: list[Any]                 # list[str] for csv/parquet; list[{"part":..,"rows":..}] for delta
    merged_path: Optional[str] = None # parquet only
    delta_table_dir: Optional[str] = None  # delta only
    delta_parts_dir: Optional[str] = None  # delta only
    out_dir: Optional[str] = None     # scratch dir holding this table's chunks


@dataclass(frozen=True)
class SalesRunManifest:
    sales_output: str
    file_format: str
    out_folder: str
    tables: dict[str, TableOutputs]
    # Authoritative OrderNumber-width decision for this run, computed once from
    # the real emitted id ceiling. Threaded to the SQL DDL generator so the
    # CREATE TABLE INT/BIGINT choice matches the parquet dtype exactly.
    order_id_int64: bool = False


@dataclass
class SalesFactResult:
    """Structured return from generate_sales_fact()."""
    chunk_files: List[str]
    manifest: SalesRunManifest
    budget_acc: Any = None
    inventory_acc: Any = None
    wishlists_acc: Any = None
    complaints_acc: Any = None


def build_sales_manifest(
    *,
    tables: list[str],
    output_paths: Any,
    fmt: SalesOutputFormat,
    sales_output: str,
    out_folder: Any,
    created_by_table: Optional[Dict[str, List[Any]]] = None,
    order_id_int64: bool = False,
) -> "SalesRunManifest":
    """Assemble a :class:`SalesRunManifest` from the run's tables.

    Single builder for both the populated manifest (post-assembly, with the
    collector's per-table chunk lists) and the empty early-exit manifest
    (``created_by_table=None`` -> empty chunk lists). Centralizing it keeps the
    per-format manifest-field policy (``manifest_fields_for``) in one place
    instead of duplicated ternaries at each call site.
    """
    per_table: Dict[str, TableOutputs] = {}
    for t in tables:
        mf = manifest_fields_for(fmt, output_paths, t)
        per_table[t] = TableOutputs(
            table=t,
            file_format=fmt.value,
            chunks=list(created_by_table.get(t, [])) if created_by_table is not None else [],
            merged_path=mf.merged_path,
            delta_table_dir=mf.delta_table_dir,
            delta_parts_dir=mf.delta_parts_dir,
            out_dir=mf.out_dir,
        )
    return SalesRunManifest(
        sales_output=sales_output,
        file_format=fmt.value,
        out_folder=str(out_folder),
        tables=per_table,
        order_id_int64=bool(order_id_int64),
    )


class ChunkResultCollector:
    """Collects per-chunk :class:`ChunkResult` results from the worker pool.

    Feeds the streamed micro-aggregates into their registered accumulators and
    records the artifact written for each table (for the run manifest + progress
    logging). Output assembly itself re-globs the scratch dir, so this recording
    does not decide which files ship.
    """

    _TABLE_SHORT = {
        TABLE_SALES: "sales",
        TABLE_SALES_ORDER_DETAIL: "detail",
        TABLE_SALES_ORDER_HEADER: "header",
        TABLE_SALES_RETURN: "return",
    }

    def __init__(
        self,
        tables: list[str],
        budget_acc,
        inventory_acc,
        wishlists_acc,
        complaints_acc,
    ):
        self.tables = tables
        self.budget_acc = budget_acc
        self.inventory_acc = inventory_acc
        self.wishlists_acc = wishlists_acc
        self.complaints_acc = complaints_acc
        self.created_by_table: Dict[str, List[Any]] = {t: [] for t in tables}
        self.created_files: List[str] = []
        self.metric_totals: Dict[str, float] = {}
        # (agg key emitted by the worker, accumulator, its add-method name).
        # Budget uses add_sales(); the streamed facts use add(). Each add() is a
        # no-op on a None/empty payload, so feeding an absent agg is harmless.
        self._accumulators = [
            ("_budget_agg", budget_acc, "add_sales"),
            ("_inventory_agg", inventory_acc, "add"),
            ("_wishlists_agg", wishlists_acc, "add"),
            ("_complaints_agg", complaints_acc, "add"),
        ]

    def record(self, r: ChunkResult, completed_units: int, total_units: int) -> None:
        for name, value in r.metrics.items():
            self.metric_totals[name] = self.metric_totals.get(name, 0.0) + float(value)
        for agg_key, acc, add_name in self._accumulators:
            if acc is not None:
                getattr(acc, add_name)(r.aggs.get(agg_key))

        produced: list[str] = []
        # Tables first (stable, human-ordered), then any stray output keys.
        ordered = [t for t in self.tables if t in r.outputs]
        ordered += [t for t in r.outputs if t not in self.tables]
        for table_name in ordered:
            val = r.outputs[table_name]
            self.created_by_table.setdefault(table_name, []).append(val)
            if isinstance(val, str):
                self.created_files.append(val)
            produced.append(self._TABLE_SHORT.get(table_name, table_name))

        if produced:
            tag = f"chunk{int(r.chunk_idx):04d}"
            work(f"[{completed_units}/{total_units}] {tag} -> " + ", ".join(produced))


class _TableStream:
    """Merges one table's chunks on a background thread, in chunk order."""

    def __init__(self, table: str, merged_path: str, schema, compression: str):
        self.table = table
        self.merged_path = merged_path
        self.schema = schema
        self.compression = compression
        self.next_idx = 0
        self.ready: Dict[int, Optional[str]] = {}
        self.merger: Optional[ParquetChunkMerger] = None
        self.error: Optional[Exception] = None
        self._cancelled = threading.Event()
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, name=f"merge-{table}", daemon=True)
        self._thread.start()

    def chunk_done(self, idx: int, path: Optional[str]) -> None:
        """Record chunk ``idx`` (``None``: no file for this table); queue what is now in order."""
        self.ready[idx] = path
        while self.next_idx in self.ready:
            ready_path = self.ready.pop(self.next_idx)
            self.next_idx += 1
            if ready_path is not None:
                self._queue.put(os.path.abspath(ready_path))

    def _run(self) -> None:
        # Anything else ends the thread; take() then sees missing chunks and
        # leaves the table to the end-of-run merge.
        from pyarrow import ArrowException
        while True:
            path = self._queue.get()
            if path is None:
                return
            if self.error is not None or self._cancelled.is_set():
                continue
            try:
                if self.merger is None:
                    self.merger = ParquetChunkMerger(
                        self.merged_path, compression=self.compression,
                        **table_merge_settings(self.table, self.schema),
                    )
                self.merger.add(path)
            # Reading or writing errors: every Arrow error (capacity, memory and
            # cancel errors are not ValueErrors), and running out of memory. The
            # end-of-run merge reads the same chunks and reports the error.
            except (OSError, ValueError, TypeError, KeyError, IndexError,
                    NotImplementedError, MemoryError, ArrowException, SalesError) as exc:
                self.error = exc

    def stop(self) -> None:
        """Wait for every queued chunk to be merged."""
        self._queue.put(None)
        self._thread.join()

    def abort(self) -> None:
        """Skip the chunks still queued and drop the partial file."""
        self._cancelled.set()
        self.stop()
        if self.merger is not None:
            self.merger.abort()
            self.merger = None


class StreamingParquetMerge:
    """Merges parquet chunks while the workers still run.

    The end-of-run merge reads every chunk after the last worker finishes, while
    the main process sat idle during the worker phase. Here each table gets a
    thread that appends chunks in chunk order as they arrive. That is the
    sorted-name order the end-of-run merge uses, since chunk names carry a
    four-digit index, so it is only used for fewer than 10,000 chunks. At the end
    :meth:`take` hands over a table's merged file only when the chunks it holds
    are exactly the ones the end-of-run merge would read; otherwise that merge
    runs as before.
    """

    def __init__(self, tables, output_paths, total_chunks: int, compression: str, schema_by_table):
        self.streams: Dict[str, _TableStream] = {}
        self.total_chunks = int(total_chunks)
        if self.total_chunks > 10_000 or not schema_by_table:
            return
        for t in tables:
            schema = schema_by_table.get(t)
            if schema is not None:
                self.streams[t] = _TableStream(
                    t, output_paths.merged_path(t), schema, compression)

    def record(self, r: ChunkResult) -> None:
        for t, stream in self.streams.items():
            out = r.outputs.get(t)
            stream.chunk_done(int(r.chunk_idx), out if isinstance(out, str) else None)

    def take(self, table: str, chunks: List[str], delete_after: bool) -> bool:
        """Publish ``table``'s streamed merge if it holds exactly ``chunks``; False to merge normally."""
        stream = self.streams.pop(table, None)
        if stream is None:
            return False
        stream.stop()
        merger = stream.merger
        if (
            stream.error is not None
            or merger is None
            or stream.next_idx != self.total_chunks
            or merger.files != [os.path.abspath(c) for c in sorted(chunks)]
        ):
            if merger is not None:
                merger.abort()
            return False
        merger.finish(delete_after=delete_after, log=False)
        return True

    def abort(self) -> None:
        """Stop every thread and drop the partial files; the chunks stay."""
        for stream in self.streams.values():
            stream.abort()
        self.streams.clear()


def _merge_parquet_job(job: tuple) -> None:
    """Pool task: merge one table's parquet chunks (top-level for spawn pickling)."""
    t, chunks, out, delete_after, compression, canonical_schema = job
    merge_parquet_files(
        chunks, out, delete_after=delete_after,
        compression=compression, table_name=t,
        canonical_schema=canonical_schema, log=False,
    )


def _merge_fact_csv_chunks(
    csv_chunks: list,
    out_dir: Path,
    chunk_prefix: str,
    chunk_size: int,
    delete_chunks: bool,
) -> None:
    """Re-chunk CSV files for a sales fact table to respect chunk_size.

    Output files keep the existing chunk_prefix naming convention
    (e.g. ``sales_chunk0000.csv``, ``returns_chunk0000.csv``).

    Concatenation is done at the **byte** level (raw block copy with inline
    newline counting) rather than the old per-row Python loop, which decoded and
    re-encoded UTF-8 for every one of up to 10⁹ rows on a single GIL-bound core.
    A new output file is started at whole-source-chunk boundaries once the
    current file has reached ``chunk_size`` rows, so each output file holds
    approximately ``chunk_size`` rows (source chunks are never split mid-file).
    Exact per-file row counts are not preserved — no consumer depends on them
    (``BULK INSERT``/``COPY`` ignore per-file row counts, and the SQL generators
    enumerate whatever ``.csv`` files exist) — but the row *data* is identical.

    Files are written in binary mode so LF terminators pass through verbatim
    (no CRLF translation on Windows).

    Writes to a temporary directory first, then moves files into out_dir
    to avoid overwriting source chunks that share the same filename.
    """
    if not csv_chunks:
        return

    metric_started = time.perf_counter()
    input_stats = artifact_stats(csv_chunks)

    with open(csv_chunks[0], "rb") as f:
        header = f.readline()  # raw header bytes, including the line terminator

    # Write to a temp directory so we never clobber source chunks.
    import shutil
    import tempfile
    tmp_dir = Path(tempfile.mkdtemp(dir=out_dir, prefix=".merge_"))

    tmp_files: list[Path] = []
    out_f = None
    rows_in_current = 0
    rows_total = 0
    file_idx = 0

    def _open_next():
        nonlocal out_f, rows_in_current, file_idx
        if out_f is not None:
            out_f.close()
        path = tmp_dir / f"{chunk_prefix}{file_idx:04d}.csv"
        tmp_files.append(path)
        out_f = open(path, "wb")
        out_f.write(header)
        rows_in_current = 0
        file_idx += 1

    try:
        _open_next()
        for chunk_path in csv_chunks:
            # Roll to a fresh output file at the chunk boundary once the current
            # file has met its row target (keeps whole source chunks intact).
            if rows_in_current >= chunk_size:
                _open_next()
            with open(chunk_path, "rb") as in_f:
                in_f.readline()  # skip this chunk's header
                while True:
                    buf = in_f.read(_CSV_COPY_BUF)
                    if not buf:
                        break
                    out_f.write(buf)
                    rows_read = buf.count(b"\n")  # data rows (header skipped)
                    rows_in_current += rows_read
                    rows_total += rows_read
    finally:
        if out_f is not None:
            out_f.close()

    # Move the merged files into out_dir BEFORE deleting any source chunk, so a
    # failed move never destroys data that currently lives only in the temp dir.
    # (The old order deleted every source first, then moved — a move failure lost
    # the whole fact.) os.replace is atomic and overwrites any same-named source
    # chunk, whose rows are already captured in the merge.
    out_names: set[str] = set()
    try:
        for tmp_f in tmp_files:
            dest = out_dir / tmp_f.name
            tmp_f.replace(dest)
            out_names.add(tmp_f.name)
    except OSError as exc:
        # Sources are still intact (deletion happens only after this loop); drop
        # the temp dir and fail loudly rather than ship a half-moved fact.
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise PackagingError(
            f"Failed to move merged CSV chunk into {out_dir}: {exc}"
        ) from exc

    # Delete source chunks NOT already overwritten by a same-named merged file:
    # their rows are in the merged output, so leaving them would duplicate data.
    # This cleanup is unconditional — the re-chunk reuses the chunk filenames, so
    # (unlike the parquet merge, whose merged file has a distinct name) the
    # delete_chunks flag cannot gate it without duplicating rows.
    for f in csv_chunks:
        if f.name in out_names:
            continue
        try:
            f.unlink()
        except OSError:
            pass

    # Temp dir is now empty (all files moved out); remove it.
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    log_write_metric(
        "csv_compaction",
        elapsed_seconds=time.perf_counter() - metric_started,
        output_paths=[out_dir / name for name in sorted(out_names)],
        rows=rows_total,
        codec="csv",
        detail=f"input_chunks={len(csv_chunks)},output_chunks={len(out_names)}",
        input_stats=input_stats,
    )


def _csv_worker_chunks_are_final(table_name: str) -> bool:
    """Whether worker CSV chunks already obey the configured row ceiling."""
    return table_name in {TABLE_SALES, TABLE_SALES_ORDER_DETAIL}


def _assemble_output(
    file_format, tables, output_paths, collector,
    partition_cols, sales_cfg, sales_output, out_folder_p,
    chunk_size, delete_chunks, merge_parquet, compression,
    row_group_size, optimize_after_merge,
    *, order_id_int64=False, schema_by_table=None, streaming_merge=None,
):
    """Post-pool output assembly: delta writes, CSV re-chunking, or parquet merge.

    ``schema_by_table`` maps a logical table name to its authoritative Arrow
    schema. It becomes the Parquet/Delta write contract instead of rebuilding
    a schema from the emitted part files.
    """
    fmt = SalesOutputFormat.parse(file_format)

    def _make_result():
        return SalesFactResult(
            chunk_files=collector.created_files,
            manifest=build_sales_manifest(
                tables=tables,
                output_paths=output_paths,
                fmt=fmt,
                sales_output=sales_output,
                out_folder=out_folder_p,
                created_by_table=collector.created_by_table,
                order_id_int64=order_id_int64,
            ),
            budget_acc=collector.budget_acc,
            inventory_acc=collector.inventory_acc,
            wishlists_acc=collector.wishlists_acc,
            complaints_acc=collector.complaints_acc,
        )

    if fmt.is_delta:
        from .sales_writer import write_delta_partitioned

        missing_parts = []
        wrote = 0

        for t in tables:
            parts_dir = output_paths.delta_parts_dir(t)
            delta_dir = output_paths.delta_table_dir(t)

            part_files = glob.glob(os.path.join(parts_dir, "**", "*.parquet"), recursive=True)
            if not part_files:
                missing_parts.append((t, parts_dir))
                continue

            write_delta_partitioned(
                parts_folder=parts_dir,
                delta_output_folder=delta_dir,
                partition_cols=partition_cols,
                table_name=t,
                sort_small_parts=_bool_or(getattr(sales_cfg, "sort_delta_parts", False), False),
                canonical_schema=(schema_by_table.get(t) if schema_by_table else None),
            )
            wrote += 1

        if wrote == 0:
            msg = " | ".join([f"{t} -> {p}" for t, p in missing_parts]) if missing_parts else "no parts found"
            raise SalesError(f"No delta parts found for any table. {msg}")

        return _make_result()

    if fmt.is_csv:
        for t in tables:
            csv_dir = Path(output_paths.table_out_dir(t))
            spec = output_paths.spec(t)
            csv_chunks = sorted(csv_dir.glob(f"{spec.chunk_prefix}*.csv"))
            if len(csv_chunks) <= 1:
                continue
            if _csv_worker_chunks_are_final(t):
                # These tables have at most ``chunk_size`` rows per worker
                # artifact by construction. Re-chunking them cannot improve
                # the layout; it only rereads and rewrites the complete fact.
                info(
                    f"CSV chunks already target-sized: keeping "
                    f"{len(csv_chunks)} {spec.chunk_prefix} file(s)"
                )
                continue
            _merge_fact_csv_chunks(csv_chunks, csv_dir, spec.chunk_prefix, chunk_size, delete_chunks)

        return _make_result()

    if fmt.is_parquet:
        if merge_parquet:
            merge_jobs = []
            skipped = []
            streamed = []

            for t in tables:
                chunks = sorted(
                    f for f in glob.glob(output_paths.chunk_glob(t, "parquet"))
                    if os.path.isfile(f)
                )
                if not chunks:
                    skipped.append(t)
                    continue
                if streaming_merge is not None and streaming_merge.take(t, chunks, bool(delete_chunks)):
                    streamed.append(t)
                    continue
                merge_jobs.append((t, chunks, output_paths.merged_path(t)))

            short = {
                TABLE_SALES: "sales",
                TABLE_SALES_ORDER_DETAIL: "detail",
                TABLE_SALES_ORDER_HEADER: "header",
                TABLE_SALES_RETURN: "return",
            }
            if streamed:
                info("Merged parquet while workers ran: "
                     + ", ".join(short.get(t, t) for t in streamed))

            if merge_jobs:
                counts = [(short.get(t, t), len(chunks)) for (t, chunks, _out) in merge_jobs]

                if len({c for _, c in counts}) == 1:
                    n = counts[0][1]
                    info(f"Merge parquet: {n} chunks -> " + ", ".join(name for name, _ in counts))
                else:
                    info("Merge parquet: " + ", ".join(f"{name}={n}" for name, n in counts))

                # The per-table merges are independent (disjoint chunk sets),
                # and each is a full re-decode+re-encode pass that holds the GIL
                # in its Python-level row-group loop — so run them across
                # processes when there is more than one table.  For a single
                # table there is nothing to overlap, so merge inline and skip
                # the process-spawn overhead.
                if len(merge_jobs) > 1:
                    from src.utils.pool import iter_imap_unordered, PoolRunSpec
                    n_merge = min(len(merge_jobs), max(1, (os.cpu_count() or 1) - 1))
                    jobs = [
                        (
                            t, chunks, out, bool(delete_chunks), compression,
                            schema_by_table.get(t) if schema_by_table else None,
                        )
                        for (t, chunks, out) in merge_jobs
                    ]
                    # Drain to completion; iter_imap_unordered surfaces any worker
                    # exception and shares the pipeline's Windows CTRL_C spawn guard.
                    for _ in iter_imap_unordered(
                        tasks=jobs, task_fn=_merge_parquet_job,
                        spec=PoolRunSpec(processes=n_merge, label="parquet-merge"),
                    ):
                        pass
                else:
                    t, chunks, out = merge_jobs[0]
                    merge_parquet_files(
                        chunks,
                        out,
                        delete_after=bool(delete_chunks),
                        compression=compression,
                        table_name=t,
                        canonical_schema=(
                            schema_by_table.get(t) if schema_by_table else None
                        ),
                        log=False,
                    )
            elif not streamed:
                info("Merge parquet: none")

            merged_tables = streamed + [t for (t, _chunks, _out) in merge_jobs]
            if optimize_after_merge and merged_tables:
                info("Optimize parquet: sorting merged files...")
                for t in merged_tables:
                    out = output_paths.merged_path(t)
                    result = optimize_parquet(
                        out,
                        table_name=t,
                        compression=compression,
                        row_group_size=row_group_size,
                    )
                    if result:
                        info(f"  Optimized: {os.path.basename(out)}")

        return _make_result()

    raise SalesError(f"Unknown file_format: {file_format}")
