"""InventorySnapshot chunk writers.

A pool worker simulates one product partition (see
``demand_driven._demand_driven_worker_task``) and writes it here as CSV parts
or a Parquet staging chunk, so no large data crosses the IPC boundary.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def _cast_snapshot_date(table: pa.Table) -> pa.Table:
    """Cast SnapshotDate to date32 so Power Query reads Date, not DateTime."""
    sd = table.column("SnapshotDate")
    if not pa.types.is_date32(sd.type):
        table = table.set_column(
            table.schema.get_field_index("SnapshotDate"),
            pa.field("SnapshotDate", pa.date32()),
            sd.cast(pa.date32()),
        )
    return table


def _write_snapshot_chunk(
    snapshots: pd.DataFrame,
    output_base: str,
    file_format: str,
    write_chunk_rows: int,
    csv_columns: Sequence[str],
    csv_int_cols: Sequence[str],
) -> Tuple[int, list]:
    """Write one worker's snapshot as CSV parts or a Parquet staging chunk.

    Returns (stockout row count, written files).
    """
    n_rows = len(snapshots)
    stockout_sum = 0
    output_files: list[str] = []

    if n_rows > 0:
        stockout_sum = int(snapshots["StockoutFlag"].sum())

        out_dir = Path(output_base).parent
        out_dir.mkdir(parents=True, exist_ok=True)

        if file_format == "csv":
            csv_df = _prepare_csv(snapshots, csv_columns, csv_int_cols)
            chunk_rows = max(1, int(write_chunk_rows))
            part_count = (n_rows + chunk_rows - 1) // chunk_rows
            for part_idx, start in enumerate(range(0, n_rows, chunk_rows)):
                if part_count == 1:
                    csv_path = Path(output_base + ".csv")
                else:
                    csv_path = Path(f"{output_base}_part{part_idx:05d}.csv")
                # Force LF to match the BULK INSERT ROWTERMINATOR='0x0a'
                # (pandas to_csv defaults to CRLF on Windows).
                csv_df.iloc[start:start + chunk_rows].to_csv(
                    csv_path, index=False, lineterminator="\n"
                )
                output_files.append(str(csv_path))
        else:
            # Parquet is the final/staging representation for Parquet and
            # Delta modes. CSV chunks are already final artifacts, so writing
            # an unused Parquet twin in CSV mode only adds encode + merge I/O.
            pq_path = output_base + ".parquet"
            table = pa.Table.from_pandas(snapshots, preserve_index=False)
            table = _cast_snapshot_date(table)
            pq.write_table(
                table,
                pq_path,
                compression="snappy",
                row_group_size=500_000,
                use_dictionary=True,
            )
            output_files.append(pq_path)

    return stockout_sum, output_files


def _prepare_csv(df: pd.DataFrame, columns: Sequence[str], int_cols: Sequence[str]) -> pd.DataFrame:
    columns = list(columns)
    int_cols = tuple(int_cols)
    out = df.copy()
    for col in columns:
        if col not in out.columns:
            out[col] = None
    out = out[columns]
    for col in int_cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)
    return out
