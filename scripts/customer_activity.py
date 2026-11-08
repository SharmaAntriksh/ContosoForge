"""Create a separate observed customer summary from a packaged dataset."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from src.exceptions import ValidationError
from src.tools.customer_analytics import summarize_customer_activity
from src.utils.output_utils import write_parquet_with_date32


def _source(folder: Path, name: str):
    for candidate in (folder / f"{name}.parquet", folder / name, folder / f"{name}.csv"):
        if candidate.exists():
            return candidate
    return None


def _batches(path: Path):
    if path.is_dir() and (path / "_delta_log").exists():
        from deltalake import DeltaTable
        dataset = DeltaTable(str(path)).to_pyarrow_dataset()
    else:
        csv = path.suffix == ".csv" or (path.is_dir() and any(path.glob("*.csv")))
        if csv:
            files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
            for file in files:
                yield from pd.read_csv(file, chunksize=100_000)
            return
        dataset = ds.dataset(str(path), format="parquet")
    for batch in dataset.scanner(batch_size=100_000).to_batches():
        yield batch.to_pandas()


def packaged_sales(dataset: Path):
    facts = dataset / "facts"
    flat = _source(facts, "sales")
    if flat is None:
        # Sales.merged_file is user-configurable; identify the flat line schema.
        for path in sorted(facts.glob("*.parquet")):
            if {"CustomerKey", "ProductKey", "NetPrice", "Quantity"}.issubset(pq.read_schema(path).names):
                flat = path
                break
    if flat:
        yield from _batches(flat)
        return
    header, detail = _source(facts, "order_header"), _source(facts, "order_detail")
    if not header or not detail:
        raise ValidationError("Dataset requires sales or order_header/order_detail facts")
    headers = pd.concat(_batches(header), ignore_index=True)
    keys = ["OrderNumber", "CustomerKey", "CurrencyKey", "OrderDate"]
    for batch in _batches(detail):
        yield batch.merge(headers[keys], on="OrderNumber", how="left", validate="many_to_one")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--start", required=True, help="Inclusive observation start YYYY-MM-DD")
    parser.add_argument("--as-of", required=True, help="Inclusive snapshot date YYYY-MM-DD")
    parser.add_argument("--output", required=True, type=Path, help="New summary parquet path")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a new path")
    customer_path = _source(args.dataset / "dimensions", "customers")
    if customer_path is None:
        parser.error("Customers dimension not found")
    customers = pd.concat(_batches(customer_path), ignore_index=True)
    summary = summarize_customer_activity(customers, packaged_sales(args.dataset),
                                           window_start=args.start, as_of=args.as_of)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_with_date32(summary, args.output, cast_all_datetime=True)
    print(f"Wrote {len(summary):,} customer/currency summaries to {args.output}")


if __name__ == "__main__":
    main()
