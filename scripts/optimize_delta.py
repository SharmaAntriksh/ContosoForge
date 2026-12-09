"""Compact small Delta Lake files into fewer, larger ones.

Usage:
    python scripts/optimize_delta.py <dataset_folder>
    python scripts/optimize_delta.py generated_datasets/2026-03-29_run
    python scripts/optimize_delta.py <dataset_folder> --compression ZSTD

Scans for all Delta tables in the dataset folder and runs OPTIMIZE
(file compaction) on each. Compaction only merges files within one partition,
so a table that already has one file per partition is left as it is.

Every table is then vacuumed with no retention: files that no current
version uses are deleted at once, which removes the table's earlier versions,
so time travel to them is no longer possible. This includes files kept by an
earlier run with --keep-history. Pass --keep-history to keep them.

--compression applies only to files that are merged; a table with one file
per partition keeps its codec. Running the script again is safe.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

_VALID_COMPRESSIONS = ("UNCOMPRESSED", "SNAPPY", "GZIP", "BROTLI", "LZ4", "ZSTD", "LZ4_RAW")


def _uri_to_path(uri: str) -> Path:
    """Convert a Delta ``file://`` URI to a local Path, cross-platform.

    Windows file URIs look like ``file:///C:/...``; naively stripping
    ``file://`` leaves ``/C:/...``, which Path turns into the invalid
    ``\\C:\\...`` so ``.exists()`` is always False. Strip the leading slash
    before a drive letter; POSIX paths (``/home/...``) are left unchanged.
    """
    if not uri.startswith("file:"):
        return Path(uri)
    path = unquote(urlparse(uri).path)
    if re.match(r"^/[A-Za-z]:", path):
        path = path[1:]
    return Path(path)


def find_delta_tables(root: Path) -> list[Path]:
    """Find directories containing _delta_log/ (Delta Lake tables)."""
    tables = []
    for delta_log in root.rglob("_delta_log"):
        if delta_log.is_dir():
            tables.append(delta_log.parent)
    return sorted(tables)


def optimize_table(
    table_path: Path,
    target_size: int,
    max_tasks: int | None = None,
    compression: str | None = None,
    keep_history: bool = False,
) -> dict:
    """Run OPTIMIZE on a single Delta table. Returns stats.

    Unless history is kept, VACUUM then deletes every file no current version
    uses, also when nothing was merged in this run.
    """
    from deltalake import DeltaTable, WriterProperties

    dt = DeltaTable(str(table_path))

    def _total_size(uris):
        total = 0
        for uri in uris:
            p = _uri_to_path(uri)
            if p.exists():
                total += p.stat().st_size
        return total

    uris_before = dt.file_uris()
    files_before = len(uris_before)
    size_before = _total_size(uris_before)

    writer_props = WriterProperties(compression=compression) if compression else None

    t0 = time.time()
    metrics = dt.optimize.compact(
        target_size=target_size,
        max_concurrent_tasks=max_tasks,
        writer_properties=writer_props,
    )
    compacted = int(metrics.get("numFilesRemoved", 0) or 0) > 0
    files_deleted = 0 if keep_history else remove_history(dt)
    elapsed = time.time() - t0

    dt = DeltaTable(str(table_path))
    uris_after = dt.file_uris()
    files_after = len(uris_after)
    size_after = _total_size(uris_after)

    return {
        "files_before": files_before,
        "files_after": files_after,
        "size_before_mb": size_before / 1024 / 1024,
        "size_after_mb": size_after / 1024 / 1024,
        "elapsed_s": elapsed,
        "compacted": compacted,
        "history_removed": files_deleted > 0,
    }


def remove_history(dt) -> int:
    """Delete the files no current version uses; returns how many were deleted."""
    deleted = dt.vacuum(retention_hours=0, enforce_retention_duration=False, dry_run=False)
    return len(deleted or [])


def main():
    parser = argparse.ArgumentParser(description="Optimize Delta Lake tables")
    parser.add_argument("folder", help="Dataset folder to scan for Delta tables")
    parser.add_argument("--target-size", type=int, default=256,
                        help="Target file size in MB (default: 256)")
    parser.add_argument("--max-tasks", type=int, default=None,
                        help="Max concurrent compaction tasks (default: CPU count)")
    parser.add_argument("--min-files", type=int, default=5,
                        help="Skip tables with this many files or fewer (default: 5)")
    parser.add_argument(
        "--compression", type=str.upper, default=None, metavar="CODEC",
        choices=_VALID_COMPRESSIONS,
        help=f"Recompress the files that are merged (default: keep existing). "
             f"Valid: {', '.join(_VALID_COMPRESSIONS)}",
    )
    parser.add_argument(
        "--keep-history", action="store_true",
        help="Keep the replaced files, so earlier table versions stay readable "
             "(default: delete them)",
    )
    args = parser.parse_args()

    from deltalake import DeltaTable
    from deltalake.exceptions import DeltaError

    root = Path(args.folder)
    if not root.is_dir():
        print(f"Error: {root} is not a directory")
        return 1

    tables = find_delta_tables(root)
    if not tables:
        print(f"No Delta tables found in {root}")
        return 0

    print(f"Dataset: {root.name}")
    print(f"Tables:  {len(tables)}")
    print(f"Options: target_size={args.target_size} MB  min_files={args.min_files}"
          f"{f'  compression={args.compression}' if args.compression else ''}")
    print()

    errors = 0
    skipped = 0
    unchanged = 0
    compacted = 0
    history_removed = 0
    t_start = time.time()

    for table_path in tables:
        rel = table_path.relative_to(root)
        folder = rel.parts[0] if len(rel.parts) > 1 else ""
        name = rel.parts[-1]

        try:
            dt = DeltaTable(str(table_path))
            n_files = len(dt.file_uris())
        except (DeltaError, OSError) as e:
            print(f"  {folder:12s} {name:30s}  Error: {e}")
            errors += 1
            continue

        if n_files <= args.min_files:
            skipped += 1
            # Not worth merging, but still drop files of earlier versions.
            if not args.keep_history:
                try:
                    history_removed += remove_history(dt) > 0
                except (DeltaError, OSError) as e:
                    print(f"  {folder:12s} {name:30s}  Error: {e}")
                    errors += 1
            continue

        try:
            stats = optimize_table(
                table_path, args.target_size * 1024 * 1024, args.max_tasks,
                compression=args.compression,
                keep_history=args.keep_history,
            )
            history_removed += stats["history_removed"]
            if not stats["compacted"]:
                unchanged += 1
                continue
            compacted += 1
            pct = (1 - stats["size_after_mb"] / stats["size_before_mb"]) * 100 if stats["size_before_mb"] > 0 else 0
            print(f"  {folder:12s} {name:30s}"
                  f"  {stats['size_before_mb']:7.1f} MB -> {stats['size_after_mb']:7.1f} MB ({pct:4.1f}% smaller)"
                  f"  {stats['files_before']:>4d} -> {stats['files_after']:<4d} files"
                  f"  {stats['elapsed_s']:.1f}s")
        except Exception as e:
            print(f"  {folder:12s} {name:30s}  Error: {e}")
            errors += 1

    elapsed = time.time() - t_start
    print()
    if skipped:
        print(f"Skipped {skipped} table(s) with {args.min_files} or fewer files")
    if unchanged:
        print(f"Left {unchanged} table(s) as they were: no partition had files to merge")
    if history_removed:
        print(f"Deleted the earlier versions of {history_removed} table(s) "
              "(use --keep-history to keep them)")
    if args.compression and (skipped or unchanged):
        print(f"--compression applies only to merged files: {skipped + unchanged} "
              "table(s) keep their codec")
    if errors:
        print(f"Failed: {errors} table(s)")
    print(f"Total: {compacted} table(s) compacted in {elapsed:.1f}s")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
