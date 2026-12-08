"""Post-generation data quality report.

Reads the final packaged output folder, checks referential integrity,
distribution sanity, and null/duplicate checks, then writes
an HTML report alongside the data.
"""
from __future__ import annotations

import html
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.defaults import ONLINE_SALES_REP_ROLE
from src.utils.logging_utils import info, stage


# ============================================================================
# Check result model
# ============================================================================

@dataclass
class CheckResult:
    name: str
    passed: bool
    message: str
    details: str = ""
    category: str = "General"


@dataclass
class DistributionSummary:
    column: str
    table: str
    min_val: Any = None
    max_val: Any = None
    mean_val: Any = None
    median_val: Any = None
    std_val: Any = None
    top_values: List[tuple] = field(default_factory=list)


@dataclass
class QualityReport:
    checks: List[CheckResult] = field(default_factory=list)
    distributions: List[DistributionSummary] = field(default_factory=list)
    table_row_counts: Dict[str, int] = field(default_factory=dict)
    elapsed_sec: float = 0.0
    folder_name: str = ""

    @property
    def passed(self) -> int:
        return sum(1 for c in self.checks if c.passed)

    @property
    def failed(self) -> int:
        return sum(1 for c in self.checks if not c.passed)

    @property
    def total(self) -> int:
        return len(self.checks)


# ============================================================================
# File loaders (format-aware) with caching
# ============================================================================

class _TableCache:
    """Caches loaded DataFrames by (path, columns_key) to avoid redundant I/O.

    When columns=None (full read), the result is stored and subsequent
    column-specific requests are sliced from the cached full frame.
    """

    def __init__(self) -> None:
        self._full: Dict[str, pd.DataFrame] = {}      # path -> full DataFrame
        self._partial: Dict[Tuple, pd.DataFrame] = {}  # (path, col_tuple) -> subset
        self._counts: Dict[str, Optional[int]] = {}    # path -> rows

    def row_count(self, path: Path) -> Optional[int]:
        """Rows in a table, or None when unreadable. Counting a CSV reads all of it."""
        key = str(path)
        if key not in self._counts:
            self._counts[key] = _row_count_fast(path)
        return self._counts[key]

    def get(self, path: Path, columns: Optional[List[str]] = None) -> Optional[pd.DataFrame]:
        key = str(path)

        # Already have the full table — slice if needed
        if key in self._full:
            df = self._full[key]
            if columns is None:
                return df
            available = [c for c in columns if c in df.columns]
            return df[available]

        # Check partial cache
        if columns is not None:
            col_key = (key, tuple(sorted(columns)))
            if col_key in self._partial:
                return self._partial[col_key]

            # Reuse a cached wider projection when it contains every requested
            # column.  A projection is not the full table: treating it as one
            # can silently hide columns from later analytical checks.
            requested = set(columns)
            for (partial_path, _), partial_df in self._partial.items():
                if partial_path == key and requested.issubset(partial_df.columns):
                    result = partial_df[columns]
                    self._partial[col_key] = result
                    return result

        # Load from disk
        df = _read_table_uncached(path, columns=columns)
        if df is None:
            return None

        if columns is None:
            self._full[key] = df
        else:
            col_key = (key, tuple(sorted(columns)))
            self._partial[col_key] = df

        return df

    def put_full(self, path: Path, df: pd.DataFrame) -> None:
        """Store a full table (used by row-count collection that reads everything)."""
        self._full[str(path)] = df


def _read_table_uncached(path: Path, columns: Optional[List[str]] = None) -> Optional[pd.DataFrame]:
    """Read a table from parquet, CSV dir, or delta — returns None if missing."""
    if path.is_file() and path.suffix == ".parquet":
        try:
            return pd.read_parquet(path, columns=columns)
        except (OSError, ValueError, KeyError, TypeError):
            return None

    # CSV: could be a single file or a directory of chunks
    if path.is_file() and path.suffix == ".csv":
        try:
            return pd.read_csv(path, usecols=columns)
        except (OSError, ValueError, KeyError, TypeError):
            return None

    if path.is_dir():
        # Delta table?
        if (path / "_delta_log").is_dir():
            from deltalake import DeltaTable
            from deltalake.exceptions import DeltaError
            try:
                dt = DeltaTable(str(path))
                if not columns:
                    return dt.to_pandas()
                published = {f.name for f in dt.schema().fields}
                return dt.to_pandas(columns=[c for c in columns if c in published])
            except (DeltaError, OSError, ValueError, KeyError, TypeError):
                return None

        # CSV chunk directory
        csvs = sorted(path.glob("*.csv"))
        if csvs:
            try:
                frames = [pd.read_csv(f, usecols=columns) for f in csvs]
                return pd.concat(frames, ignore_index=True)
            except (OSError, ValueError, KeyError, TypeError):
                return None

        # Parquet files in directory
        pqs = sorted(path.glob("*.parquet"))
        if pqs:
            try:
                frames = [pd.read_parquet(f, columns=columns) for f in pqs]
                return pd.concat(frames, ignore_index=True)
            except (OSError, ValueError, KeyError, TypeError):
                return None

    return None


def _row_count_fast(path: Path) -> Optional[int]:
    """Get row count without reading data where possible (parquet metadata)."""
    if path.is_file() and path.suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
            meta = pq.read_metadata(str(path))
            return meta.num_rows
        except (OSError, ValueError, KeyError, TypeError):
            pass

    if path.is_dir():
        # Delta table
        if (path / "_delta_log").is_dir():
            from deltalake import DeltaTable
            from deltalake.exceptions import DeltaError
            try:
                return int(DeltaTable(str(path)).to_pyarrow_dataset().count_rows())
            except (DeltaError, OSError, ValueError, KeyError, TypeError):
                return None

        # Directory of parquet files — sum metadata
        pqs = sorted(path.glob("*.parquet"))
        if pqs:
            try:
                import pyarrow.parquet as pq
                return sum(pq.read_metadata(str(f)).num_rows for f in pqs)
            except (OSError, ValueError, KeyError, TypeError):
                pass

        # CSV — count lines (cheaper than full parse)
        csvs = sorted(path.glob("*.csv"))
        if csvs:
            try:
                total = 0
                for f in csvs:
                    # Count newlines via raw binary read (faster than line iteration)
                    with open(f, "rb") as fh:
                        total += sum(chunk.count(b"\n") for chunk in iter(lambda: fh.read(1 << 20), b"")) - 1
                return max(total, 0)
            except (OSError, ValueError, KeyError, TypeError):
                pass

    if path.is_file() and path.suffix == ".csv":
        try:
            with open(path, "rb") as fh:
                return max(sum(chunk.count(b"\n") for chunk in iter(lambda: fh.read(1 << 20), b"")) - 1, 0)
        except (OSError, ValueError, KeyError, TypeError):
            pass

    return None


def _find_table(folder: Path, name: str) -> Optional[Path]:
    """Find a table by name in dims or facts folder."""
    candidates = [
        folder / f"{name}.parquet",
        folder / f"{name}.csv",
        folder / name,  # directory (delta or csv chunks)
    ]
    snake = _to_snake(name)
    if snake != name:
        candidates.extend([
            folder / f"{snake}.parquet",
            folder / f"{snake}.csv",
            folder / snake,
        ])

    for c in candidates:
        if c.exists():
            return c
    return None


def _to_snake(name: str) -> str:
    """PascalCase to snake_case."""
    import re
    s = re.sub(r'(?<!^)(?=[A-Z])', '_', name).lower()
    return s


# ============================================================================
# Check runners
# ============================================================================

def _emit_fk_check(
    report: QualityReport,
    check_name: str,
    src_keys: np.ndarray,
    target_keys: np.ndarray,
    src_name: str,
    fk_col: str,
    target_label: str,
) -> None:
    """Append an FK result: every key in *src_keys* must exist in *target_keys*.

    Shared by the fact→dimension and fact→fact (returns/complaints → header)
    checks so both report orphans identically. numpy ``isin`` is much faster
    than Python set subtraction for large key arrays.
    """
    in_target = np.isin(src_keys, target_keys)
    n_orphans = int((~in_target).sum())
    if n_orphans > 0:
        sample = sorted(src_keys[~in_target][:10].tolist())
        report.checks.append(CheckResult(
            name=check_name,
            passed=False,
            message=f"{n_orphans} orphan key(s) in {src_name}.{fk_col}",
            details=f"Sample orphans: {sample}",
            category="Referential Integrity",
        ))
    else:
        report.checks.append(CheckResult(
            name=check_name,
            passed=True,
            message=f"All {len(src_keys)} keys found in {target_label}",
            category="Referential Integrity",
        ))


def _check_referential_integrity(
    report: QualityReport,
    dims_folder: Path,
    facts_folder: Path,
    cache: _TableCache,
) -> None:
    """Check that all FK values in fact tables exist in dimension tables."""

    # FK relationships: (fact_table, fact_folder, fk_column, dim_table, pk_column)
    fk_checks = [
        # Sales fact → dimensions
        ("sales", "fact", "CustomerKey", "customers", "CustomerKey"),
        ("sales", "fact", "ProductKey", "products", "ProductKey"),
        ("sales", "fact", "StoreKey", "stores", "StoreKey"),
        ("sales", "fact", "PromotionKey", "promotions", "PromotionKey"),
        ("sales", "fact", "CurrencyKey", "currency", "CurrencyKey"),
        ("sales", "fact", "EmployeeKey", "employees", "EmployeeKey"),
        ("sales", "fact", "ChannelKey", "channels", "ChannelKey"),
        ("sales", "fact", "TimeKey", "time", "TimeKey"),
        # The same keys when orders are split into header and detail
        ("order_header", "fact", "CustomerKey", "customers", "CustomerKey"),
        ("order_header", "fact", "StoreKey", "stores", "StoreKey"),
        ("order_header", "fact", "PromotionKey", "promotions", "PromotionKey"),
        ("order_header", "fact", "CurrencyKey", "currency", "CurrencyKey"),
        ("order_header", "fact", "EmployeeKey", "employees", "EmployeeKey"),
        ("order_header", "fact", "ChannelKey", "channels", "ChannelKey"),
        ("order_header", "fact", "TimeKey", "time", "TimeKey"),
        ("order_detail", "fact", "ProductKey", "products", "ProductKey"),
        # Customer facts → dimensions
        ("complaints", "fact", "CustomerKey", "customers", "CustomerKey"),
        ("customer_wishlists", "fact", "CustomerKey", "customers", "CustomerKey"),
        ("customer_wishlists", "fact", "ProductKey", "products", "ProductKey"),
        ("customer_subscriptions", "dim", "CustomerKey", "customers", "CustomerKey"),
        ("customer_subscriptions", "dim", "PlanKey", "plans", "PlanKey"),
        # Sales return → dimensions (snapshot-at-sale keys carried from the sold line)
        ("returns", "fact", "ReturnReasonKey", "return_reason", "ReturnReasonKey"),
        ("returns", "fact", "CustomerKey", "customers", "CustomerKey"),
        ("returns", "fact", "ProductKey", "products", "ProductKey"),
        ("returns", "fact", "StoreKey", "stores", "StoreKey"),
        ("returns", "fact", "EmployeeKey", "employees", "EmployeeKey"),
        # Inventory → dimensions
        ("inventory_snapshot", "fact", "ProductKey", "products", "ProductKey"),
        (
            "inventory_snapshot", "fact", "WarehouseKey",
            "warehouses", "WarehouseKey",
        ),
        # Dimension internal FKs
        ("products", "dim", "SubcategoryKey", "product_subcategory", "SubcategoryKey"),
        ("product_subcategory", "dim", "CategoryKey", "product_category", "CategoryKey"),
        ("product_profile", "dim", "ProductKey", "products", "ProductKey"),
        ("product_profile", "dim", "SupplierKey", "suppliers", "SupplierKey"),
        ("promotion_category_scope", "dim", "PromotionKey", "promotions", "PromotionKey"),
        ("promotion_category_scope", "dim", "CategoryKey", "product_category", "CategoryKey"),
        ("customers", "dim", "GeographyKey", "geography", "GeographyKey"),
        ("stores", "dim", "GeographyKey", "geography", "GeographyKey"),
        ("warehouses", "dim", "GeographyKey", "geography", "GeographyKey"),
        ("stores", "dim", "WarehouseKey", "warehouses", "WarehouseKey"),
        ("stores", "dim", "SuccessorStoreKey", "stores", "StoreKey"),
        (
            "employees", "dim", "ParentEmployeeKey",
            "employees", "EmployeeKey",
        ),
        ("employees", "dim", "HomeStoreKey", "stores", "StoreKey"),
        ("employees", "dim", "GeographyKey", "geography", "GeographyKey"),
        (
            "employee_store_assignments", "dim", "EmployeeKey",
            "employees", "EmployeeKey",
        ),
        (
            "employee_store_assignments", "dim", "StoreKey",
            "stores", "StoreKey",
        ),
    ]

    folder_map = {"fact": facts_folder, "dim": dims_folder}

    # Pre-group FK columns needed per (table, folder_type) so we read once
    source_cols_needed: Dict[tuple, List[str]] = {}
    for src_name, src_type, fk_col, _dim_name, _pk_col in fk_checks:
        key = (src_name, src_type)
        source_cols_needed.setdefault(key, [])
        if fk_col not in source_cols_needed[key]:
            source_cols_needed[key].append(fk_col)

    # --- Fast path: use PyArrow to extract unique FK values directly ---
    # For large tables (10M+ sales, 21M+ inventory), reading via PyArrow
    # and computing unique values in Arrow/numpy is 5-10x faster than
    # loading into pandas, calling .dropna().unique(), and converting to set.
    _use_pyarrow = True
    try:
        import pyarrow.parquet as _pq_ri
        import pyarrow.compute as _pc_ri
    except ImportError:
        _use_pyarrow = False

    def _get_unique_keys_fast(path: Path, column: str) -> Optional[np.ndarray]:
        """Extract unique non-null values from a single column.

        Fast path: for parquet files/dirs, uses PyArrow to read only the
        needed column without full pandas conversion.
        Fallback: for CSV and other formats, uses the shared cache (which
        reads all chunks once and concatenates efficiently).
        """
        if _use_pyarrow and path.is_file() and path.suffix == ".parquet":
            try:
                table = _pq_ri.read_table(str(path), columns=[column])
                arr = table.column(column)
                arr = _pc_ri.drop_null(arr)
                return _pc_ri.unique(arr).to_numpy(zero_copy_only=False)
            except (OSError, ValueError, KeyError, TypeError):
                pass

        if _use_pyarrow and path.is_dir():
            pqs = sorted(path.glob("*.parquet"))
            if pqs:
                try:
                    import pyarrow as _pa_ri
                    arrays = []
                    for p in pqs:
                        t = _pq_ri.read_table(str(p), columns=[column])
                        arrays.append(t.column(column))
                    combined = _pa_ri.concat_arrays([a.combine_chunks() for a in arrays])
                    combined = _pc_ri.drop_null(combined)
                    return _pc_ri.unique(combined).to_numpy(zero_copy_only=False)
                except (OSError, ValueError, KeyError, TypeError):
                    pass

        # Fallback: pandas via cache (handles CSV dirs, delta, single files)
        df = cache.get(path, columns=[column])
        if df is not None and column in df.columns:
            arr = df[column].to_numpy()
            # Use numpy for fast unique (avoids pandas overhead)
            valid = ~pd.isna(arr)
            if valid.all():
                return np.unique(arr)
            return np.unique(arr[valid])
        return None

    # Pre-load source fact tables into cache with ALL needed FK columns at once.
    # This ensures CSV directories are read only once (not per-FK-column).
    # We also include date columns needed by subsequent date-range checks
    # so the single read covers both RI and date checks.
    _extra_cols_by_table = {
        "sales": ["OrderDate", "DueDate", "DeliveryDate",
                   "Quantity", "NetPrice", "DiscountAmount"],
        "inventory_snapshot": ["SnapshotDate"],
    }
    for (src_name, src_type), fk_cols in source_cols_needed.items():
        src_path = _find_table(folder_map[src_type], src_name)
        if src_path is not None:
            # Combine FK cols + date cols for a single read
            all_cols = list(fk_cols) + _extra_cols_by_table.get(src_name, [])
            cache.get(src_path, columns=all_cols)

    # Cache dimension PK unique values (small, reused across multiple FK checks)
    _dim_key_cache: Dict[str, np.ndarray] = {}

    for src_name, src_type, fk_col, dim_name, pk_col in fk_checks:
        src_path = _find_table(folder_map[src_type], src_name)
        if src_path is None:
            continue

        dim_path = _find_table(dims_folder, dim_name)
        if dim_path is None:
            report.checks.append(CheckResult(
                name=f"FK: {src_name}.{fk_col} → {dim_name}.{pk_col}",
                passed=False,
                message=f"Dimension table '{dim_name}' not found",
                category="Referential Integrity",
            ))
            continue

        # Get unique FK values from source (fast path)
        src_keys = _get_unique_keys_fast(src_path, fk_col)
        if src_keys is None or len(src_keys) == 0:
            continue

        # Get unique PK values from dimension (cached)
        _dim_cache_key = f"{dim_name}.{pk_col}"
        if _dim_cache_key in _dim_key_cache:
            dim_keys = _dim_key_cache[_dim_cache_key]
        else:
            dim_keys = _get_unique_keys_fast(dim_path, pk_col)
            if dim_keys is not None:
                _dim_key_cache[_dim_cache_key] = dim_keys

        if dim_keys is None or len(dim_keys) == 0:
            continue

        _emit_fk_check(
            report,
            f"FK: {src_name}.{fk_col} → {dim_name}.{pk_col}",
            src_keys, dim_keys, src_name, fk_col, dim_name,
        )

    # --- Fact-to-fact links: detail / returns / complaints → OrderHeader ---
    # OrderNumber is the order PK in the header; the other three reference it. CHUNK-1's cross-chunk duplicate order numbers would also
    # surface here as orphan references when the join no longer resolves.
    header_path = _find_table(facts_folder, "order_header")
    if header_path is not None:
        header_keys = _get_unique_keys_fast(header_path, "OrderNumber")
        if header_keys is not None and len(header_keys) > 0:
            # (fact_table, fk_column) — OrderNumber nulls are dropped by the
            # unique extractor, so unlinked complaints are correctly ignored.
            fact_link_checks = [
                ("order_detail", "OrderNumber"),
                ("returns", "OrderNumber"),
                ("complaints", "OrderNumber"),
            ]
            for src_name, fk_col in fact_link_checks:
                src_path = _find_table(facts_folder, src_name)
                if src_path is None:
                    continue
                src_keys = _get_unique_keys_fast(src_path, fk_col)
                if src_keys is None or len(src_keys) == 0:
                    continue
                _emit_fk_check(
                    report,
                    f"FK: {src_name}.{fk_col} → order_header.OrderNumber",
                    src_keys, header_keys, src_name, fk_col, "order_header",
                )

    # --- Date-range checks: fact dates must fall within dates dimension ---
    dates_path = _find_table(dims_folder, "dates")
    if dates_path is not None:
        dates_df = cache.get(dates_path, columns=["Date"])
        if dates_df is not None and "Date" in dates_df.columns:
            dim_dates = pd.to_datetime(dates_df["Date"])
            date_min, date_max = dim_dates.min(), dim_dates.max()

            # (fact_table, folder_type, date_column)
            date_checks = [
                ("sales", "fact", "OrderDate"),
                ("sales", "fact", "DueDate"),
                ("sales", "fact", "DeliveryDate"),
                ("order_header", "fact", "OrderDate"),
                ("order_detail", "fact", "DueDate"),
                ("order_detail", "fact", "DeliveryDate"),
                ("returns", "fact", "ReturnDate"),
                ("complaints", "fact", "ComplaintDate"),
                ("complaints", "fact", "ResolutionDate"),
                ("customer_wishlists", "fact", "AddedDate"),
                ("inventory_snapshot", "fact", "SnapshotDate"),
                ("customer_subscriptions", "dim", "PeriodStartDate"),
                ("customer_subscriptions", "dim", "PeriodEndDate"),
            ]

            def _date_min_max_fast(path: Path, col: str):
                """Get min/max of a date column using parquet statistics (zero rows read)."""
                if _use_pyarrow and path.is_file() and path.suffix == ".parquet":
                    try:
                        meta = _pq_ri.read_metadata(str(path))
                        col_idx = None
                        schema = _pq_ri.read_schema(str(path))
                        for i, name in enumerate(schema.names):
                            if name == col:
                                col_idx = i
                                break
                        if col_idx is not None:
                            _dmin, _dmax = None, None
                            for rg in range(meta.num_row_groups):
                                stats = meta.row_group(rg).column(col_idx).statistics
                                if stats is not None and stats.has_min_max:
                                    rg_min, rg_max = stats.min, stats.max
                                    if _dmin is None or rg_min < _dmin:
                                        _dmin = rg_min
                                    if _dmax is None or rg_max > _dmax:
                                        _dmax = rg_max
                            if _dmin is not None:
                                return pd.Timestamp(_dmin), pd.Timestamp(_dmax)
                    except (OSError, ValueError, KeyError, TypeError):
                        pass

                if _use_pyarrow and path.is_dir():
                    pqs = sorted(path.glob("*.parquet"))
                    if pqs:
                        _dmin, _dmax = None, None
                        for p in pqs:
                            result = _date_min_max_fast(p, col)
                            if result:
                                if _dmin is None or result[0] < _dmin:
                                    _dmin = result[0]
                                if _dmax is None or result[1] > _dmax:
                                    _dmax = result[1]
                        if _dmin is not None:
                            return _dmin, _dmax

                # Fallback: read the column
                df = cache.get(path, columns=[col])
                if df is not None and col in df.columns:
                    col_dates = pd.to_datetime(df[col])
                    return col_dates.min(), col_dates.max()
                return None

            for tbl, ftype, col in date_checks:
                tbl_path = _find_table(folder_map[ftype], tbl)
                if tbl_path is None:
                    continue
                result = _date_min_max_fast(tbl_path, col)
                if result is None:
                    continue
                col_min, col_max = result
                if pd.isna(col_min) or pd.isna(col_max):
                    continue  # no dates at all, e.g. no complaint resolved yet
                in_range = col_min >= date_min and col_max <= date_max
                msg = f"{col_min.date()} to {col_max.date()}"
                if not in_range:
                    msg += f" (dates dim: {date_min.date()} to {date_max.date()})"
                report.checks.append(CheckResult(
                    name=f"Date range: {tbl}.{col} ⊆ dates",
                    passed=in_range,
                    message=msg,
                    category="Referential Integrity",
                ))


def _check_nulls_and_duplicates(
    report: QualityReport,
    dims_folder: Path,
    facts_folder: Path,
    cache: _TableCache,
) -> None:
    """Check for null PKs and duplicate PKs in key tables."""

    pk_checks = [
        ("customers", "CustomerKey", dims_folder),
        ("products", "ProductKey", dims_folder),
        ("stores", "StoreKey", dims_folder),
        ("promotions", "PromotionKey", dims_folder),
        ("employees", "EmployeeKey", dims_folder),
        (
            "employee_store_assignments", "AssignmentKey", dims_folder,
        ),
        ("dates", "DateKey", dims_folder),
        ("geography", "GeographyKey", dims_folder),
        ("currency", "CurrencyKey", dims_folder),
        # Fact PK: OrderNumber is the true PK of the order header (when emitted).
        # Cross-chunk duplicate order numbers (CHUNK-1) surface here as duplicate PKs.
        ("order_header", "OrderNumber", facts_folder),
        # Composite fact keys.
        ("sales", ("OrderNumber", "OrderLineNumber"), facts_folder),
        ("order_detail", ("OrderNumber", "OrderLineNumber"), facts_folder),
        ("returns", ("OrderNumber", "OrderLineNumber", "ReturnSequence"), facts_folder),
        ("complaints", "ComplaintKey", facts_folder),
        ("customer_wishlists", "WishlistKey", facts_folder),
    ]

    for table_name, pk, folder in pk_checks:
        path = _find_table(folder, table_name)
        if path is None:
            continue

        key_cols = [pk] if isinstance(pk, str) else list(pk)
        pk_col = "+".join(key_cols)
        df = cache.get(path, columns=key_cols)
        if df is None and table_name == "dates":
            key_cols = ["Date Key"]  # dates.spaced_column_names
            df = cache.get(path, columns=key_cols)
        if not _has_columns(df, key_cols):
            continue

        # Null check
        null_count = int(df[key_cols].isna().any(axis=1).sum())
        report.checks.append(CheckResult(
            name=f"Null PK: {table_name}.{pk_col}",
            passed=null_count == 0,
            message=f"{null_count} null(s)" if null_count > 0 else "No nulls",
            category="Null / Duplicate",
        ))

        # Duplicate check
        dup_count = int(df.duplicated(key_cols).sum())
        report.checks.append(CheckResult(
            name=f"Duplicate PK: {table_name}.{pk_col}",
            passed=dup_count == 0,
            message=f"{dup_count} duplicate(s)" if dup_count > 0 else "No duplicates",
            category="Null / Duplicate",
        ))


# Published by every run, whatever its settings.
_REQUIRED_DIMENSIONS = (
    "channels", "currency", "customers", "dates", "employees", "geography",
    "product_category", "product_subcategory", "products", "promotions", "stores", "time",
)
_REQUIRED_FACTS = {
    "sales": ("sales",),
    "sales_order": ("order_header", "order_detail"),
    "both": ("sales", "order_header", "order_detail"),
}


def _check_tables_present(
    report: QualityReport,
    dims_folder: Path,
    facts_folder: Path,
    cache: _TableCache,
    cfg: Any = None,
) -> None:
    """Fail on missing, empty or unreadable tables.

    Every other check skips a table it cannot read, so without this a dataset
    that lost its Sales table would pass with fewer checks.
    """
    mode = _config_value(cfg, "sales", "sales_output", default=None)
    if mode not in _REQUIRED_FACTS:  # standalone report: judge by what is there
        split = any(_find_table(facts_folder, t) for t in _REQUIRED_FACTS["sales_order"])
        flat = _find_table(facts_folder, "sales") is not None
        mode = "both" if split and flat else "sales_order" if split else "sales"

    problems = []
    for folder, names in ((dims_folder, _REQUIRED_DIMENSIONS), (facts_folder, _REQUIRED_FACTS[mode])):
        for name in names:
            path = _find_table(folder, name)
            if path is None:
                problems.append(f"{name} is missing")
            elif cache.row_count(path) == 0:
                problems.append(f"{name} is empty")
    for folder in (dims_folder, facts_folder):
        for item in sorted(folder.iterdir()) if folder.is_dir() else []:
            is_table = item.is_dir() or item.suffix in (".parquet", ".csv")
            if is_table and cache.row_count(item) is None:
                problems.append(f"{item.name} cannot be read")
    report.checks.append(CheckResult(
        name="Required tables present",
        passed=not problems,
        message="; ".join(problems) or "All required tables are present and readable",
        category="Completeness",
    ))


# ============================================================================
# Analytical integrity checks
# ============================================================================


def _flat_sales_from_orders(
    cache: _TableCache, facts_folder: Path, columns: List[str],
) -> Optional[pd.DataFrame]:
    """The flat Sales columns rebuilt from OrderHeader and OrderDetail."""
    header = _load_available_columns(cache, _find_table(facts_folder, "order_header"), columns)
    detail = _load_available_columns(cache, _find_table(facts_folder, "order_detail"), columns)
    if not _has_columns(header, ["OrderNumber"]) or not _has_columns(detail, ["OrderNumber"]):
        return None
    shared = [c for c in header.columns if c in detail.columns and c != "OrderNumber"]
    return detail.merge(
        header.drop(columns=shared).drop_duplicates("OrderNumber"), on="OrderNumber", how="left")

def _has_columns(df: Optional[pd.DataFrame], columns: Sequence[str]) -> bool:
    """Return whether *df* contains every requested column."""
    return df is not None and all(column in df.columns for column in columns)


def _as_boolean_mask(series: pd.Series) -> pd.Series:
    """Normalize boolean-like CSV/Parquet values to a null-safe bool mask.

    CSV-backed Arrow frames commonly expose flags as ``int64[pyarrow]`` while
    Parquet keeps ``bool[pyarrow]``. Normalizing their string representation
    avoids unsupported mixed Arrow boolean/integer logical operations and also
    handles conventional textual true values.
    """
    normalized = series.astype("string").str.strip().str.lower()
    return normalized.isin({"1", "true", "t", "yes", "y"}).fillna(False)


def _find_check(report: QualityReport, name: str) -> Optional[CheckResult]:
    """Return a named check result (primarily useful to callers and tests)."""
    return next((check for check in report.checks if check.name == name), None)


def _config_value(cfg: Any, *path: str, default: Any = None) -> Any:
    """Read a nested value from Pydantic config models or plain mappings."""
    current = cfg
    for part in path:
        if current is None:
            return default
        if isinstance(current, dict):
            current = current.get(part)
        else:
            current = getattr(current, part, None)
    return default if current is None else current


def _load_available_columns(
    cache: _TableCache,
    path: Optional[Path],
    columns: Sequence[str],
) -> Optional[pd.DataFrame]:
    """Load the requested columns that actually exist in a packaged table.

    Quality reports must tolerate optional facts and schema variants. Reading a
    Parquet file with one missing requested column raises, so inspect its schema
    first and request only the intersection. Other formats fall back to the
    existing loader and may return ``None`` when the schema is incompatible.
    """
    if path is None:
        return None

    available: Optional[set[str]] = None
    try:
        if path.is_file() and path.suffix == ".parquet":
            import pyarrow.parquet as pq
            available = set(pq.read_schema(str(path)).names)
        elif path.is_dir():
            parquet_files = sorted(path.glob("*.parquet"))
            if parquet_files:
                import pyarrow.parquet as pq
                available = set(pq.read_schema(str(parquet_files[0])).names)
            else:
                csv_files = sorted(path.glob("*.csv"))
                if csv_files:
                    available = set(pd.read_csv(csv_files[0], nrows=0).columns)
        elif path.is_file() and path.suffix == ".csv":
            available = set(pd.read_csv(path, nrows=0).columns)
    except (OSError, ValueError, KeyError, TypeError):
        available = None

    requested = list(columns)
    if available is not None:
        requested = [column for column in requested if column in available]
        if not requested:
            return None
    return cache.get(path, columns=requested)


def _check_return_amount_integrity(
    report: QualityReport,
    sales: pd.DataFrame,
    returns: pd.DataFrame,
    *,
    atol: float = 0.005,
) -> None:
    """Check that each return event's per-unit price matches the sold line.

    ``Returns.ReturnNetPrice`` is per unit, like ``Sales.NetPrice``; the return
    amount is ``ReturnQuantity * ReturnNetPrice``.
    """
    sales_cols = ["OrderNumber", "OrderLineNumber", "NetPrice"]
    if "Quantity" in sales.columns:
        sales_cols.append("Quantity")
    return_line_col = (
        "OrderLineNumber" if "OrderLineNumber" in returns.columns else "LineNumber"
    )
    return_cols = [
        "OrderNumber", return_line_col, "ReturnQuantity", "ReturnNetPrice"]
    if not _has_columns(sales, sales_cols) or not _has_columns(returns, return_cols):
        return

    sold = sales[sales_cols].drop_duplicates(
        ["OrderNumber", "OrderLineNumber"], keep="first")
    joined = (
        returns[return_cols].rename(columns={return_line_col: "LineNumber"})
        .merge(
            sold,
            left_on=["OrderNumber", "LineNumber"],
            right_on=["OrderNumber", "OrderLineNumber"],
            how="left",
        )
    )
    orphan_count = int(joined["NetPrice"].isna().sum())
    sold_price = joined["NetPrice"].to_numpy(dtype=np.float64)
    return_price = joined["ReturnNetPrice"].to_numpy(dtype=np.float64)
    qty = joined["ReturnQuantity"].to_numpy(dtype=np.float64)
    mismatch = ~np.isclose(
        np.round(return_price, 2), np.round(sold_price, 2),
        rtol=0.0, atol=atol, equal_nan=False)
    mismatch_count = int(mismatch.sum())
    passed = orphan_count == 0 and mismatch_count == 0
    report.checks.append(CheckResult(
        name="Return amount reconciliation",
        passed=passed,
        message=(
            "All return events carry the sold line's per-unit Sales.NetPrice"
            if passed else
            f"{mismatch_count} price mismatch(es); {orphan_count} orphan line(s)"
        ),
        details=(
            f"Return amount (ReturnQuantity x ReturnNetPrice)="
            f"{np.nansum(qty * return_price):.2f}; "
            f"expected (ReturnQuantity x Sales.NetPrice)="
            f"{np.nansum(qty * sold_price):.2f}"
        ),
        category="Analytical Integrity",
    ))

    if "Quantity" in joined.columns:
        lines = joined.groupby(["OrderNumber", "LineNumber"]).agg(
            returned=("ReturnQuantity", "sum"), sold=("Quantity", "first"))
        over = int((lines["returned"] > pd.to_numeric(lines["sold"])).sum())
        report.checks.append(CheckResult(
            name="Returned quantity within sold quantity",
            passed=over == 0,
            message=(
                "No order line has more units returned than sold"
                if over == 0 else f"{over} order line(s) with more units returned than sold"
            ),
            category="Analytical Integrity",
        ))


def _check_complaint_chronology(
    report: QualityReport,
    sales: pd.DataFrame,
    complaints: pd.DataFrame,
    customers: Optional[pd.DataFrame] = None,
) -> None:
    """Check linked complaint causality, lifecycle, and response arithmetic."""
    required_sales = [
        "OrderNumber", "OrderLineNumber", "OrderDate", "DeliveryDate",
        "CustomerKey",
    ]
    required_complaints = [
        "OrderNumber", "LineNumber", "ComplaintDate", "ComplaintType",
        "CustomerKey",
    ]
    if not _has_columns(sales, required_sales) or not _has_columns(
        complaints, required_complaints):
        return

    linked = complaints.loc[complaints["OrderNumber"].notna(), required_complaints].copy()
    sold = sales[required_sales].drop_duplicates(
        ["OrderNumber", "OrderLineNumber"], keep="first")
    joined = linked.merge(
        sold,
        left_on=["OrderNumber", "LineNumber"],
        right_on=["OrderNumber", "OrderLineNumber"],
        how="left",
        suffixes=("_complaint", "_sale"),
    )
    complaint_dates = pd.to_datetime(joined["ComplaintDate"], errors="coerce")
    order_dates = pd.to_datetime(joined["OrderDate"], errors="coerce")
    delivery_dates = pd.to_datetime(joined["DeliveryDate"], errors="coerce")
    delivery_anchored_types = {
        "Product Defect", "Wrong Item", "Late Delivery",
        "Damaged In Transit", "Missing Parts",
    }
    delivery_anchored = joined["ComplaintType"].isin(delivery_anchored_types)
    anchor_dates = order_dates.where(~delivery_anchored, delivery_dates)
    missing_anchor = int(anchor_dates.isna().sum())
    before_anchor = int((complaint_dates < anchor_dates).fillna(False).sum())
    customer_mismatch = int((
        joined["CustomerKey_complaint"].notna()
        & joined["CustomerKey_sale"].notna()
        & (joined["CustomerKey_complaint"] != joined["CustomerKey_sale"])
    ).sum())
    chronology_passed = (
        missing_anchor == 0
        and before_anchor == 0
        and customer_mismatch == 0
    )
    report.checks.append(CheckResult(
        name="Complaint chronology (linked sale)",
        passed=chronology_passed,
        message=(
            "All linked complaints occur on or after their causal anchor"
            if chronology_passed else
            f"{before_anchor} before causal anchor; {missing_anchor} missing anchor; "
            f"{customer_mismatch} customer mismatch(es)"
        ),
        category="Analytical Integrity",
    ))

    if _has_columns(customers, ["CustomerKey", "CustomerStartDate", "CustomerEndDate"]):
        lifecycle = complaints[["CustomerKey", "ComplaintDate"]].merge(
            customers[["CustomerKey", "CustomerStartDate", "CustomerEndDate"]],
            on="CustomerKey",
            how="left",
        )
        event_date = pd.to_datetime(lifecycle["ComplaintDate"], errors="coerce")
        start_date = pd.to_datetime(lifecycle["CustomerStartDate"], errors="coerce")
        end_date = pd.to_datetime(lifecycle["CustomerEndDate"], errors="coerce")
        outside = (event_date < start_date) | (end_date.notna() & (event_date > end_date))
        outside_count = int(outside.fillna(False).sum())
        report.checks.append(CheckResult(
            name="Complaint within customer lifecycle",
            passed=outside_count == 0,
            message=(
                "All complaints fall within customer lifecycle"
                if outside_count == 0 else f"{outside_count} lifecycle violation(s)"
            ),
            category="Analytical Integrity",
        ))

    if _has_columns(complaints, ["ComplaintDate", "ResolutionDate", "ResponseDays"]):
        resolved = complaints.loc[complaints["ResolutionDate"].notna()].copy()
        if not resolved.empty:
            derived = (
                pd.to_datetime(resolved["ResolutionDate"], errors="coerce")
                - pd.to_datetime(resolved["ComplaintDate"], errors="coerce")
            ).dt.days
            mismatch_count = int((derived != resolved["ResponseDays"]).fillna(True).sum())
            report.checks.append(CheckResult(
                name="Complaint response-day arithmetic",
                passed=mismatch_count == 0,
                message=(
                    "ResolutionDate - ComplaintDate equals ResponseDays"
                    if mismatch_count == 0 else f"{mismatch_count} mismatch(es)"
                ),
                category="Analytical Integrity",
            ))


def _check_subscription_lifecycle(
    report: QualityReport,
    subscriptions: pd.DataFrame,
    customers: pd.DataFrame,
    *,
    global_end: Any = None,
    trial_days: int = 14,
) -> None:
    """Check subscription billing periods against customer/global boundaries."""
    period_start_col = (
        "PeriodStartDate" if "PeriodStartDate" in subscriptions.columns else "PeriodStart"
    )
    period_end_col = (
        "PeriodEndDate" if "PeriodEndDate" in subscriptions.columns else "PeriodEnd"
    )
    sub_cols = ["CustomerKey", period_start_col, period_end_col]
    cust_cols = ["CustomerKey", "CustomerStartDate", "CustomerEndDate"]
    if not _has_columns(subscriptions, sub_cols) or not _has_columns(customers, cust_cols):
        return

    joined = subscriptions.merge(customers[cust_cols], on="CustomerKey", how="left")
    period_start = pd.to_datetime(joined[period_start_col], errors="coerce")
    period_end = pd.to_datetime(joined[period_end_col], errors="coerce")
    customer_start = pd.to_datetime(joined["CustomerStartDate"], errors="coerce")
    customer_end = pd.to_datetime(joined["CustomerEndDate"], errors="coerce")

    invalid_order = period_start.isna() | period_end.isna() | (period_end < period_start)
    before_start = period_start < customer_start
    after_end = customer_end.notna() & (period_end > customer_end)
    lifecycle_failures = int((invalid_order | before_start | after_end).fillna(True).sum())
    report.checks.append(CheckResult(
        name="Subscription period within customer lifecycle",
        passed=lifecycle_failures == 0,
        message=(
            "All billing periods are within customer lifecycle"
            if lifecycle_failures == 0 else f"{lifecycle_failures} violation(s)"
        ),
        details=(
            f"before_start={int(before_start.fillna(False).sum())}; "
            f"after_end={int(after_end.fillna(False).sum())}; "
            f"invalid_period={int(invalid_order.fillna(True).sum())}"
        ),
        category="Analytical Integrity",
    ))

    if global_end is not None:
        end_bound = pd.Timestamp(global_end)
        after_global = int((period_end > end_bound).fillna(False).sum())
        report.checks.append(CheckResult(
            name="Subscription period within global end",
            passed=after_global == 0,
            message=(
                f"All billing periods end by {end_bound.date()}"
                if after_global == 0 else
                f"{after_global} period(s) end after {end_bound.date()}"
            ),
            category="Analytical Integrity",
        ))

    termination_cols = {
        "SubscriptionKey", "TerminationReason", period_start_col, period_end_col,
    }
    if termination_cols.issubset(subscriptions.columns):
        if "IsFirstPeriod" in subscriptions.columns:
            # The start of subscriptions from before the data is not in their rows.
            started = subscriptions.loc[subscriptions["IsFirstPeriod"].astype(bool), "SubscriptionKey"]
            subscriptions = subscriptions[subscriptions["SubscriptionKey"].isin(started)]
        subscription_bounds = subscriptions.groupby(
            "SubscriptionKey", as_index=False,
        ).agg(
            Start=(period_start_col, "min"),
            End=(period_end_col, "max"),
            TerminationReason=("TerminationReason", "last"),
        )
        observed_days = (
            pd.to_datetime(subscription_bounds["End"], errors="coerce")
            - pd.to_datetime(subscription_bounds["Start"], errors="coerce")
        ).dt.days + 1
        premature_nonconversion = (
            subscription_bounds["TerminationReason"].eq("TrialNonConversion")
            & (observed_days < max(1, int(trial_days)))
        )
        premature_count = int(premature_nonconversion.fillna(True).sum())
        report.checks.append(CheckResult(
            name="Subscription trial outcome is observed",
            passed=premature_count == 0,
            message=(
                "All trial non-conversions occur after the full trial window"
                if premature_count == 0 else
                f"{premature_count} right-censored trial(s) labeled non-conversion"
            ),
            category="Analytical Integrity",
        ))


def _rank_correlation(left: pd.Series, right: pd.Series) -> float:
    """Compute Spearman-style rank correlation without a scipy dependency."""
    if len(left) < 2 or left.nunique(dropna=True) < 2 or right.nunique(dropna=True) < 2:
        return float("nan")
    return float(left.rank(method="average").corr(right.rank(method="average")))


def _check_promotion_alignment(
    report: QualityReport,
    sales: pd.DataFrame,
    promotions: pd.DataFrame,
    customers: Optional[pd.DataFrame] = None,
    channels: Optional[pd.DataFrame] = None,
    *,
    min_rank_correlation: float = 0.5,
    new_customer_window_months: Optional[int] = None,
    store_countries: Optional[pd.DataFrame] = None,
) -> None:
    """Check nominal/realized promotion depth and eligibility.

    ``store_countries`` has ``StoreKey, Country``.
    """
    sales_cols = ["PromotionKey", "UnitPrice", "DiscountAmount"]
    promo_cols = ["PromotionKey", "DiscountPct"]
    if not _has_columns(sales, sales_cols) or not _has_columns(promotions, promo_cols):
        return

    audience_col = next(
        (
            column for column in ["SeasonType", "PromotionType", "PromotionName"]
            if column in promotions.columns
        ),
        None,
    )
    promo_extra = [audience_col] if audience_col is not None else []
    promo_extra.extend(
        column for column in ["PromotionCategory", "PromotionCountry", "StartDate", "EndDate"]
        if column in promotions.columns and column not in promo_extra
    )
    merged = sales.merge(
        promotions[promo_cols + promo_extra].drop_duplicates("PromotionKey"),
        on="PromotionKey",
        how="left",
    )
    valid_price = merged["UnitPrice"].to_numpy(dtype=np.float64) > 0.0
    merged["RealizedDiscountPct"] = np.where(
        valid_price,
        merged["DiscountAmount"].to_numpy(dtype=np.float64)
        / merged["UnitPrice"].to_numpy(dtype=np.float64),
        np.nan,
    )
    promoted = merged.loc[merged["DiscountPct"].fillna(0.0) > 0.0]
    grouped = (
        promoted.groupby(["PromotionKey", "DiscountPct"], as_index=False)
        ["RealizedDiscountPct"].mean()
    )
    corr = _rank_correlation(grouped["DiscountPct"], grouped["RealizedDiscountPct"])
    depth_passed = np.isfinite(corr) and corr >= min_rank_correlation
    report.checks.append(CheckResult(
        name="Promotion nominal-to-realized depth",
        passed=bool(depth_passed),
        message=(
            f"Promotion-level rank correlation={corr:.3f}"
            if np.isfinite(corr) else
            "Promotion depth correlation is undefined (insufficient variation)"
        ),
        details=f"Required correlation >= {min_rank_correlation:.3f}",
        category="Analytical Integrity",
    ))

    if _has_columns(sales, ["OrderDate"]) and _has_columns(
        promotions, ["StartDate", "EndDate"]
    ):
        order_date = pd.to_datetime(merged["OrderDate"], errors="coerce")
        start_date = pd.to_datetime(merged["StartDate"], errors="coerce")
        end_date = pd.to_datetime(merged["EndDate"], errors="coerce")
        invalid_date = (
            start_date.isna()
            | end_date.isna()
            | (order_date < start_date)
            | (order_date > end_date)
        )
        invalid_count = int(invalid_date.fillna(True).sum())
        report.checks.append(CheckResult(
            name="Promotion active-date eligibility",
            passed=invalid_count == 0,
            message=(
                "All selected promotions are active on the sale date"
                if invalid_count == 0 else f"{invalid_count} out-of-window sale(s)"
            ),
            category="Analytical Integrity",
        ))

    if (
        channels is not None
        and _has_columns(sales, ["ChannelKey"])
        and _has_columns(promotions, ["PromotionCategory"])
        and _has_columns(channels, ["ChannelKey", "IsPhysical", "IsDigital"])
    ):
        channel_aligned = merged.merge(
            channels[["ChannelKey", "IsPhysical", "IsDigital"]]
            .drop_duplicates("ChannelKey"),
            on="ChannelKey",
            how="left",
        )
        category = channel_aligned["PromotionCategory"].astype("string")
        is_physical = _as_boolean_mask(channel_aligned["IsPhysical"])
        is_digital = _as_boolean_mask(channel_aligned["IsDigital"])
        invalid_channel = (
            (category.eq("Store") & ~is_physical)
            | (category.eq("Online") & ~is_digital)
        )
        invalid_count = int(invalid_channel.sum())
        report.checks.append(CheckResult(
            name="Promotion channel eligibility",
            passed=invalid_count == 0,
            message=(
                "All Store/Online promotions match the sale channel group"
                if invalid_count == 0 else f"{invalid_count} channel mismatch(es)"
            ),
            category="Analytical Integrity",
        ))

    if (
        store_countries is not None
        and _has_columns(sales, ["StoreKey"])
        and _has_columns(promotions, ["PromotionCountry"])
    ):
        store_country = merged["StoreKey"].map(
            store_countries.drop_duplicates("StoreKey").set_index("StoreKey")["Country"])
        limited = merged["PromotionCountry"].notna() & merged["PromotionCountry"].ne("All")
        invalid_count = int((limited & merged["PromotionCountry"].ne(store_country)).sum())
        report.checks.append(CheckResult(
            name="Promotion country eligibility",
            passed=invalid_count == 0,
            message=(
                "All promotions of one country are sold by its stores"
                if invalid_count == 0 else f"{invalid_count} sale(s) in another country"
            ),
            category="Analytical Integrity",
        ))

    if (
        customers is not None
        and audience_col is not None
        and _has_columns(sales, ["CustomerKey"])
        and _has_columns(customers, ["CustomerKey", "LoyaltyTierKey"])
    ):
        audience = merged.merge(
            customers[["CustomerKey", "LoyaltyTierKey"]].drop_duplicates("CustomerKey"),
            on="CustomerKey",
            how="left",
        )
        loyalty_mask = audience[audience_col].astype("string").str.contains(
            "Loyalty Exclusive", case=False, na=False)
        invalid_loyalty = loyalty_mask & (
            audience["LoyaltyTierKey"].isna() | (audience["LoyaltyTierKey"] <= 0)
        )
        invalid_count = int(invalid_loyalty.sum())
        report.checks.append(CheckResult(
            name="Loyalty promotion eligibility",
            passed=invalid_count == 0,
            message=(
                "All Loyalty Exclusive sales have an eligible loyalty tier"
                if invalid_count == 0 else f"{invalid_count} ineligible sale(s)"
            ),
            category="Analytical Integrity",
        ))

    if (
        new_customer_window_months is not None
        and audience_col is not None
        and _has_columns(sales, ["CustomerKey", "OrderDate"])
        and _has_columns(customers, ["CustomerKey", "CustomerStartDate"])
    ):
        audience = merged.merge(
            customers[["CustomerKey", "CustomerStartDate"]].drop_duplicates("CustomerKey"),
            on="CustomerKey",
            how="left",
        )
        new_mask = audience[audience_col].astype("string").str.contains(
            "New Customer", case=False, na=False)
        start = pd.to_datetime(audience["CustomerStartDate"], errors="coerce")
        order = pd.to_datetime(audience["OrderDate"], errors="coerce")
        deadline = start + pd.DateOffset(months=int(new_customer_window_months))
        invalid_new = new_mask & (order > deadline)
        invalid_count = int(invalid_new.fillna(False).sum())
        report.checks.append(CheckResult(
            name="New-customer promotion window",
            passed=invalid_count == 0,
            message=(
                "All New Customer promotions fall within the exact window"
                if invalid_count == 0 else f"{invalid_count} out-of-window sale(s)"
            ),
            category="Analytical Integrity",
        ))


def _check_wishlist_conversion_chronology(
    report: QualityReport,
    sales: pd.DataFrame,
    wishlists: pd.DataFrame,
    *,
    expected_rate: Optional[float] = None,
    tolerance: float = 0.02,
) -> None:
    """Check that wishlist conversion means purchase on/after AddedDate."""
    sales_cols = ["CustomerKey", "ProductKey", "OrderDate"]
    wishlist_cols = ["CustomerKey", "ProductKey", "AddedDate"]
    if not _has_columns(sales, sales_cols) or not _has_columns(wishlists, wishlist_cols):
        return

    # Any purchase on/after AddedDate counts as conversion. The latest purchase
    # is sufficient to answer that question even when the same pair was bought
    # both before and after it was wishlisted.
    latest_purchase = (
        sales[sales_cols]
        .assign(OrderDate=lambda frame: pd.to_datetime(frame["OrderDate"], errors="coerce"))
        .groupby(["CustomerKey", "ProductKey"], as_index=False)["OrderDate"].max()
    )
    joined = wishlists[wishlist_cols].merge(
        latest_purchase,
        on=["CustomerKey", "ProductKey"],
        how="left",
    )
    added = pd.to_datetime(joined["AddedDate"], errors="coerce")
    converted = joined["OrderDate"].notna() & (joined["OrderDate"] >= added)
    dated_rate = float(converted.mean()) if len(joined) else 0.0

    if expected_rate is None:
        passed = True
        message = f"Dated wishlist conversion={dated_rate:.2%}"
        details = "No configured target supplied"
    else:
        delta = abs(dated_rate - float(expected_rate))
        passed = delta <= tolerance
        message = (
            f"Dated conversion={dated_rate:.2%}; target={float(expected_rate):.2%}"
        )
        details = f"Allowed absolute difference <= {tolerance:.2%}"
    report.checks.append(CheckResult(
        name="Wishlist dated conversion",
        passed=passed,
        message=message,
        details=details,
        category="Analytical Integrity",
    ))


def _check_customer_sales_lifecycle(
    report: QualityReport,
    sales: pd.DataFrame,
    customers: pd.DataFrame,
) -> None:
    """Check exact-day customer eligibility for every sales line."""
    sales_cols = ["CustomerKey", "OrderDate"]
    customer_cols = ["CustomerKey", "CustomerStartDate", "CustomerEndDate"]
    if not _has_columns(sales, sales_cols) or not _has_columns(customers, customer_cols):
        return

    joined = sales[sales_cols].merge(customers[customer_cols], on="CustomerKey", how="left")
    order_date = pd.to_datetime(joined["OrderDate"], errors="coerce")
    start_date = pd.to_datetime(joined["CustomerStartDate"], errors="coerce")
    end_date = pd.to_datetime(joined["CustomerEndDate"], errors="coerce")
    missing_customer = int(start_date.isna().sum())
    before = order_date < start_date
    after = end_date.notna() & (order_date > end_date)
    violation_count = int((before | after).fillna(False).sum())
    passed = missing_customer == 0 and violation_count == 0
    report.checks.append(CheckResult(
        name="Sales within customer lifecycle",
        passed=passed,
        message=(
            "All sales fall within exact customer lifecycle"
            if passed else
            f"{violation_count} date violation(s); {missing_customer} missing customer(s)"
        ),
        details=(
            f"before_start={int(before.fillna(False).sum())}; "
            f"after_end={int(after.fillna(False).sum())}"
        ),
        category="Analytical Integrity",
    ))


def _check_quantity_ceiling(
    report: QualityReport,
    sales: pd.DataFrame,
    *,
    customers: Optional[pd.DataFrame] = None,
    max_qty: Optional[int] = None,
    terminal_share_limit: float = 0.20,
    dominance_ratio: float = 1.25,
) -> None:
    """Flag a dominant terminal bucket characteristic of hard clipping.

    The limit applies to people. Companies can buy more at a time, so their lines
    are left out when *customers* says who they are.
    """
    if not _has_columns(sales, ["Quantity"]) or sales.empty:
        return
    if _has_columns(sales, ["CustomerKey"]) and _has_columns(customers, ["CustomerKey", "CustomerType"]):
        is_company = customers["CustomerType"].astype("string").str.casefold() == "organization"
        companies = customers.loc[is_company.fillna(False), "CustomerKey"]
        sales = sales.loc[~sales["CustomerKey"].isin(companies)]
    qty = pd.to_numeric(sales["Quantity"], errors="coerce").dropna()
    if qty.empty:
        return
    terminal = int(max_qty if max_qty is not None else qty.max())
    terminal_share = float((qty == terminal).mean())
    prior_share = float((qty == terminal - 1).mean())
    suspicious = (
        terminal_share > terminal_share_limit
        and terminal_share > prior_share * dominance_ratio
    )
    report.checks.append(CheckResult(
        name="Quantity terminal-bucket concentration",
        passed=not suspicious,
        message=(
            f"Quantity={terminal} share={terminal_share:.2%}; "
            f"quantity={terminal - 1} share={prior_share:.2%}"
        ),
        details=(
            f"Flagged when terminal share > {terminal_share_limit:.2%} and "
            f"> {dominance_ratio:.2f}x the preceding bucket"
        ),
        category="Analytical Integrity",
    ))


def _check_inventory_stockout_semantics(
    report: QualityReport,
    inventory: pd.DataFrame,
) -> None:
    """Require stockout flags and day counts to describe the same event."""
    required = ["StockoutFlag", "DaysOutOfStock"]
    if not _has_columns(inventory, required):
        return
    flag = inventory["StockoutFlag"].fillna(False).astype(bool)
    days = pd.to_numeric(inventory["DaysOutOfStock"], errors="coerce")
    flagged_without_days = flag & (days < 1)
    days_without_flag = ~flag & (days != 0)
    invalid_days = days.isna() | (days < 0)
    violations = flagged_without_days | days_without_flag | invalid_days
    count = int(violations.sum())
    report.checks.append(CheckResult(
        name="Inventory stockout flag/day consistency",
        passed=count == 0,
        message=(
            "StockoutFlag and DaysOutOfStock are semantically consistent"
            if count == 0 else f"{count} contradictory inventory row(s)"
        ),
        details=(
            f"flagged_without_days={int(flagged_without_days.sum())}; "
            f"days_without_flag={int(days_without_flag.sum())}; "
            f"invalid_days={int(invalid_days.sum())}"
        ),
        category="Analytical Integrity",
    ))


def _check_inventory_turnover_alignment(
    report: QualityReport,
    inventory: pd.DataFrame,
    warehouses: pd.DataFrame,
    *,
    min_median_ratio: float = 0.50,
    max_median_ratio: float = 2.00,
    min_warehouse_ratio: float = 0.25,
    max_warehouse_ratio: float = 2.00,
    min_in_band_share: float = 0.80,
) -> None:
    """Require realized warehouse turnover to follow its published target."""
    inventory_required = ["WarehouseKey", "QuantitySold", "QuantityOnHand"]
    warehouse_required = ["WarehouseKey", "TargetInventoryTurnover"]
    if (
        not _has_columns(inventory, inventory_required)
        or not _has_columns(warehouses, warehouse_required)
    ):
        return

    actual = inventory.groupby("WarehouseKey", dropna=False).agg(
        sold=("QuantitySold", "sum"),
        snapshot_qoh=("QuantityOnHand", "sum"),
    )
    actual = actual.loc[actual["snapshot_qoh"].gt(0)].copy()
    actual["ActualTurnover"] = (
        12.0 * actual["sold"] / actual["snapshot_qoh"]
    )
    comparison = warehouses[[
        "WarehouseKey", "TargetInventoryTurnover",
    ]].merge(
        actual[["ActualTurnover"]],
        left_on="WarehouseKey",
        right_index=True,
        how="inner",
    )
    comparison["TargetInventoryTurnover"] = pd.to_numeric(
        comparison["TargetInventoryTurnover"], errors="coerce",
    )
    comparison = comparison.loc[
        comparison["TargetInventoryTurnover"].gt(0)
        & comparison["ActualTurnover"].notna()
    ].copy()
    if comparison.empty:
        return

    comparison["ActualToTargetRatio"] = (
        comparison["ActualTurnover"]
        / comparison["TargetInventoryTurnover"]
    )
    median_ratio = float(comparison["ActualToTargetRatio"].median())
    rank_correlation = (
        float(
            comparison["TargetInventoryTurnover"].rank().corr(
                comparison["ActualTurnover"].rank(),
            )
        )
        if len(comparison) >= 3
        else 1.0
    )
    in_band_share = float(
        comparison["ActualToTargetRatio"].between(
            min_warehouse_ratio, max_warehouse_ratio,
        ).mean()
    )
    passed = (
        min_median_ratio <= median_ratio <= max_median_ratio
        and in_band_share >= min_in_band_share
    )
    report.checks.append(CheckResult(
        name="Inventory turnover target-to-realized alignment",
        passed=passed,
        message=(
            f"Warehouse turnover rank correlation={rank_correlation:.3f}; "
            f"median actual/target={median_ratio:.2f}x; "
            f"in-band warehouses={in_band_share:.1%}"
        ),
        details=(
            f"Required median ratio within [{min_median_ratio:.2f}, "
            f"{max_median_ratio:.2f}] and >= {min_in_band_share:.0%} of "
            f"warehouses within [{min_warehouse_ratio:.2f}, "
            f"{max_warehouse_ratio:.2f}]; rank correlation is diagnostic only; "
            f"actual range={comparison['ActualTurnover'].min():.2f}-"
            f"{comparison['ActualTurnover'].max():.2f}; target range="
            f"{comparison['TargetInventoryTurnover'].min():.2f}-"
            f"{comparison['TargetInventoryTurnover'].max():.2f}"
        ),
        category="Analytical Integrity",
    ))


def _check_employee_assignment_temporal_integrity(
    report: QualityReport,
    assignments: pd.DataFrame,
) -> None:
    """Validate the inclusive, gap-free employee assignment timeline contract."""
    required = [
        "EmployeeKey", "StartDate", "EndDate", "IsCurrentAssignment",
    ]
    if not _has_columns(assignments, required) or assignments.empty:
        return

    timeline = assignments[required].copy()
    timeline["StartDate"] = pd.to_datetime(
        timeline["StartDate"], errors="coerce",
    ).dt.normalize()
    timeline["EndDate"] = pd.to_datetime(
        timeline["EndDate"], errors="coerce",
    ).dt.normalize()

    invalid_dates = (
        timeline["StartDate"].isna()
        | timeline["EndDate"].isna()
        | (timeline["StartDate"] > timeline["EndDate"])
    )
    invalid_count = int(invalid_dates.sum())
    report.checks.append(CheckResult(
        name="Assignment date order",
        passed=invalid_count == 0,
        message=(
            "Every assignment has an inclusive StartDate <= EndDate"
            if invalid_count == 0
            else f"{invalid_count} assignment(s) have missing or reversed dates"
        ),
        category="Analytical Integrity",
    ))

    ordered = timeline.loc[~invalid_dates].sort_values(
        ["EmployeeKey", "StartDate", "EndDate"], kind="stable",
    )
    previous_end = ordered.groupby("EmployeeKey")["EndDate"].shift()
    boundary = previous_end.notna()
    day_delta = (ordered["StartDate"] - previous_end).dt.days
    overlaps = boundary & day_delta.le(0)
    gaps = boundary & day_delta.gt(1)

    overlap_count = int(overlaps.sum())
    overlap_employees = sorted(
        ordered.loc[overlaps, "EmployeeKey"].drop_duplicates().head(10).tolist(),
    )
    report.checks.append(CheckResult(
        name="Assignment segments do not overlap",
        passed=overlap_count == 0,
        message=(
            "No inclusive assignment windows overlap"
            if overlap_count == 0
            else f"{overlap_count} overlapping assignment boundary/boundaries"
        ),
        details=(
            "" if overlap_count == 0
            else f"Sample EmployeeKeys: {overlap_employees}"
        ),
        category="Analytical Integrity",
    ))

    gap_count = int(gaps.sum())
    gap_employees = sorted(
        ordered.loc[gaps, "EmployeeKey"].drop_duplicates().head(10).tolist(),
    )
    report.checks.append(CheckResult(
        name="Assignment segments are contiguous",
        passed=gap_count == 0,
        message=(
            "Consecutive inclusive assignments start on the next day"
            if gap_count == 0
            else f"{gap_count} gap(s) between consecutive assignments"
        ),
        details=(
            "" if gap_count == 0
            else f"Sample EmployeeKeys: {gap_employees}"
        ),
        category="Analytical Integrity",
    ))

    current = timeline["IsCurrentAssignment"].fillna(False).astype(bool)
    current_counts = current.groupby(timeline["EmployeeKey"]).sum()
    invalid_current = current_counts.ne(1)
    invalid_current_count = int(invalid_current.sum())
    invalid_current_employees = sorted(
        current_counts.index[invalid_current].tolist()[:10],
    )
    report.checks.append(CheckResult(
        name="Exactly one current assignment per employee",
        passed=invalid_current_count == 0,
        message=(
            "Every assigned employee has exactly one current segment"
            if invalid_current_count == 0
            else (
                f"{invalid_current_count} employee(s) do not have exactly one "
                "current segment"
            )
        ),
        details=(
            "" if invalid_current_count == 0
            else f"Sample EmployeeKeys: {invalid_current_employees}"
        ),
        category="Analytical Integrity",
    ))


def _check_salesperson_assignment_integrity(
    report: QualityReport,
    sales: pd.DataFrame,
    assignments: pd.DataFrame,
    *,
    chunk_size: int = 1_000_000,
    employees: Optional[pd.DataFrame] = None,
    stores: Optional[pd.DataFrame] = None,
    salesperson_roles: Optional[Sequence[str]] = None,
) -> None:
    """Check inclusive assignment intervals and, when supplied, business eligibility.

    The lookup uses compact integer codes and bounded chunks so the check remains
    practical for the repository's 20M-row benchmark without materializing a
    many-to-many Sales-to-assignment join.
    """
    sales_required = ["EmployeeKey", "StoreKey", "OrderDate"]
    assignment_required = [
        "EmployeeKey", "StoreKey", "StartDate", "EndDate",
    ]
    if sales.empty:
        return
    if (
        not _has_columns(sales, sales_required)
        or not _has_columns(assignments, assignment_required)
    ):
        if salesperson_roles is not None:
            report.checks.append(CheckResult(
                name="Salesperson effective assignment matches sale",
                passed=False,
                message="Cannot verify salesperson eligibility: missing sales or assignment columns",
                category="Analytical Integrity",
            ))
        return

    # The packaged report supplies the business dimensions and configured roles.
    # Direct callers may still use the interval-only check. Never infer historical
    # eligibility from IsActive, IsCurrentAssignment, or AssignmentStatus.
    if salesperson_roles is not None:
        employee_columns = [
            "EmployeeKey", "HireDate", "TerminationDate", "IsSalesperson", "Title",
        ]
        store_columns = [
            "StoreKey", "StoreType", "OpeningDate", "ClosingDate",
            "RenovationStartDate", "RenovationEndDate",
        ]
        if (
            not _has_columns(employees, employee_columns)
            or not _has_columns(stores, store_columns)
            or not _has_columns(assignments, ["RoleAtStore"])
        ):
            report.checks.append(CheckResult(
                name="Salesperson effective assignment matches sale",
                passed=False,
                message="Cannot verify salesperson eligibility: missing role, employment, or store lifecycle columns",
                category="Analytical Integrity",
            ))
            return

        # Clip each segment to its employee's employment and store's operating
        # window, then subtract the half-open renovation interval. This keeps the
        # existing bounded lookup independent of the generator's sampling code.
        eligible = assignments.merge(
            employees[employee_columns].drop_duplicates("EmployeeKey"),
            on="EmployeeKey", how="inner", validate="many_to_one",
        ).merge(
            stores[store_columns].drop_duplicates("StoreKey"),
            on="StoreKey", how="inner", validate="many_to_one",
        )
        eligible = eligible.loc[
            eligible["RoleAtStore"].isin(salesperson_roles)
            & _as_boolean_mask(eligible["IsSalesperson"])
            & eligible["RoleAtStore"].eq(eligible["Title"])
            & eligible["Title"].ne("Store Manager")
            & eligible["RoleAtStore"].eq(ONLINE_SALES_REP_ROLE).eq(eligible["StoreType"].eq("Online"))
        ].copy()
        for column in ["StartDate", "EndDate", *employee_columns[1:3], *store_columns[2:]]:
            eligible[column] = pd.to_datetime(eligible[column], errors="coerce").dt.normalize()
        eligible = eligible.loc[
            eligible["StartDate"].notna() & eligible["EndDate"].notna()
            & eligible["HireDate"].notna() & eligible["OpeningDate"].notna()
        ].copy()
        eligible["StartDate"] = eligible[["StartDate", "HireDate", "OpeningDate"]].max(axis=1)
        eligible["EndDate"] = pd.concat([
            eligible["EndDate"], eligible["TerminationDate"],
            eligible["ClosingDate"] - pd.Timedelta(days=1),
        ], axis=1).min(axis=1)
        renovation = (
            eligible["RenovationStartDate"].notna()
            & eligible["RenovationEndDate"].notna()
            & eligible["RenovationStartDate"].lt(eligible["RenovationEndDate"])
        )
        before = eligible.loc[renovation].copy()
        after = before.copy()
        before["EndDate"] = pd.concat([
            before["EndDate"], before["RenovationStartDate"] - pd.Timedelta(days=1),
        ], axis=1).min(axis=1)
        after["StartDate"] = after[["StartDate", "RenovationEndDate"]].max(axis=1)
        assignments = pd.concat([eligible.loc[~renovation], before, after], ignore_index=True)

    assignment_employee = pd.to_numeric(
        assignments["EmployeeKey"], errors="coerce",
    )
    assignment_store = pd.to_numeric(assignments["StoreKey"], errors="coerce")
    assignment_start = pd.to_datetime(
        assignments["StartDate"], errors="coerce",
    ).dt.normalize()
    assignment_end = pd.to_datetime(
        assignments["EndDate"], errors="coerce",
    ).dt.normalize()
    int32 = np.iinfo(np.int32)
    valid_assignment = (
        assignment_employee.notna()
        & assignment_employee.between(int32.min, int32.max)
        & assignment_store.notna()
        & assignment_store.between(int32.min, int32.max)
        & assignment_start.notna()
        & assignment_end.notna()
        & assignment_start.le(assignment_end)
    )

    valid_rows = assignments.loc[valid_assignment].copy()
    if valid_rows.empty:
        report.checks.append(CheckResult(
            name="Salesperson effective assignment matches sale",
            passed=False,
            message=f"{len(sales)} sale row(s) have no valid assignment lookup",
            category="Analytical Integrity",
        ))
        return

    assignment_employee_np = assignment_employee.loc[valid_assignment].to_numpy(
        dtype=np.int64,
    )
    assignment_store_np = assignment_store.loc[valid_assignment].to_numpy(
        dtype=np.int64,
    )
    assignment_start_day = assignment_start.loc[valid_assignment].to_numpy(
        dtype="datetime64[D]",
    ).astype(np.int64)
    assignment_end_day = assignment_end.loc[valid_assignment].to_numpy(
        dtype="datetime64[D]",
    ).astype(np.int64)

    # pandas' nanosecond datetime range is well within +/-1M epoch days, so this
    # stride preserves lexicographic (EmployeeKey, date) ordering for int32 keys.
    date_stride = np.int64(1_000_000)
    assignment_codes = assignment_employee_np * date_stride + assignment_start_day
    order = np.argsort(assignment_codes, kind="stable")
    assignment_codes = assignment_codes[order]
    assignment_employee_np = assignment_employee_np[order]
    assignment_store_np = assignment_store_np[order]
    assignment_start_day = assignment_start_day[order]
    assignment_end_day = assignment_end_day[order]

    mismatch_count = 0
    mismatch_samples: List[Dict[str, Any]] = []
    chunk_size = max(int(chunk_size), 1)
    for chunk_start in range(0, len(sales), chunk_size):
        chunk = sales.iloc[chunk_start:chunk_start + chunk_size]
        employee = pd.to_numeric(chunk["EmployeeKey"], errors="coerce")
        store = pd.to_numeric(chunk["StoreKey"], errors="coerce")
        order_date = pd.to_datetime(chunk["OrderDate"], errors="coerce").dt.normalize()
        valid_sale = (
            employee.notna()
            & employee.between(int32.min, int32.max)
            & store.notna()
            & store.between(int32.min, int32.max)
            & order_date.notna()
        ).to_numpy()

        employee_np = employee.fillna(0).to_numpy(dtype=np.int64)
        store_np = store.fillna(0).to_numpy(dtype=np.int64)
        order_day = order_date.fillna(pd.Timestamp("1970-01-01")).to_numpy(
            dtype="datetime64[D]",
        ).astype(np.int64)
        sale_codes = employee_np * date_stride + order_day
        positions = np.searchsorted(assignment_codes, sale_codes, side="right") - 1
        has_candidate = positions >= 0
        safe_positions = np.clip(positions, 0, len(assignment_codes) - 1)
        matched = (
            valid_sale
            & has_candidate
            & (assignment_employee_np[safe_positions] == employee_np)
            & (assignment_store_np[safe_positions] == store_np)
            & (assignment_start_day[safe_positions] <= order_day)
            & (assignment_end_day[safe_positions] >= order_day)
        )
        mismatched = ~matched
        mismatch_count += int(mismatched.sum())
        remaining_samples = 10 - len(mismatch_samples)
        if remaining_samples > 0 and mismatched.any():
            mismatch_samples.extend(
                chunk.loc[mismatched, sales_required]
                .head(remaining_samples)
                .to_dict(orient="records")
            )

    report.checks.append(CheckResult(
        name="Salesperson effective assignment matches sale",
        passed=mismatch_count == 0,
        message=(
            f"All {len(sales)} sale rows match "
            + ("eligible role, employment, store operation, and assignment dates"
               if salesperson_roles is not None else "employee, store, and effective date")
            if mismatch_count == 0
            else f"{mismatch_count} sale row(s) do not match an effective assignment"
        ),
        details=(
            "" if mismatch_count == 0
            else f"Sample mismatches: {mismatch_samples}"
        ),
        category="Analytical Integrity",
    ))


def _check_current_headcount_reconciliation(
    report: QualityReport,
    employees: pd.DataFrame,
    assignments: pd.DataFrame,
) -> None:
    """Reconcile dataset-end effective assignments to active store employees."""
    employee_required = ["EmployeeKey", "HomeStoreKey", "IsActive"]
    assignment_required = [
        "EmployeeKey", "StoreKey", "StartDate", "EndDate",
    ]
    if (
        not _has_columns(employees, employee_required)
        or not _has_columns(assignments, assignment_required)
    ):
        return

    assignment_start = pd.to_datetime(
        assignments["StartDate"], errors="coerce",
    ).dt.normalize()
    assignment_end = pd.to_datetime(
        assignments["EndDate"], errors="coerce",
    ).dt.normalize()
    valid_end = assignment_end.dropna()
    if valid_end.empty:
        return
    snapshot_date = valid_end.max()
    effective = assignments.loc[
        assignment_start.le(snapshot_date) & assignment_end.ge(snapshot_date)
    ]

    active_store_employee = (
        employees["IsActive"].fillna(False).astype(bool)
        & employees["HomeStoreKey"].notna()
    )
    expected_keys = set(
        pd.to_numeric(
            employees.loc[active_store_employee, "EmployeeKey"], errors="coerce",
        ).dropna().astype(np.int64).tolist()
    )
    effective_keys = pd.to_numeric(
        effective["EmployeeKey"], errors="coerce",
    ).dropna().astype(np.int64)
    effective_counts = effective_keys.value_counts()
    actual_keys = set(effective_counts.index.tolist())
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    duplicate = sorted(effective_counts.index[effective_counts.gt(1)].tolist())
    label_mismatch_count = 0
    if _has_columns(
        assignments, ["IsCurrentAssignment", "AssignmentStatus"],
    ):
        labeled_active = (
            assignments["IsCurrentAssignment"].fillna(False).astype(bool)
            & assignments["AssignmentStatus"].eq("Active")
        )
        effective_mask = (
            assignment_start.le(snapshot_date) & assignment_end.ge(snapshot_date)
        )
        label_mismatch_count = int((labeled_active ^ effective_mask).sum())
    passed = (
        not missing
        and not unexpected
        and not duplicate
        and label_mismatch_count == 0
    )
    store_count = int(effective["StoreKey"].nunique(dropna=True))

    report.checks.append(CheckResult(
        name="Current assignment headcount reconciles to active employees",
        passed=passed,
        message=(
            f"{len(expected_keys)} active employees across {store_count} stores "
            f"at {snapshot_date.date()}"
            if passed
            else (
                f"{len(missing)} missing active; {len(unexpected)} "
                f"inactive/unexpected; {len(duplicate)} duplicate effective; "
                f"{label_mismatch_count} current/status label mismatch"
            )
        ),
        details=(
            "" if passed
            else (
                f"Missing sample: {missing[:10]}; unexpected sample: "
                f"{unexpected[:10]}; duplicate sample: {duplicate[:10]}; "
                f"current/status label mismatches: {label_mismatch_count}"
            )
        ),
        category="Analytical Integrity",
    ))


def _check_store_organizational_geography(
    report: QualityReport,
    stores: pd.DataFrame,
    geography: pd.DataFrame,
) -> None:
    """Validate the store hierarchy and its structured identities.

    Small countries of a zone share districts and regions, so only the zone is a
    boundary.
    """
    store_columns = [
        "GeographyKey", "StoreZone", "StoreDistrict", "StoreRegion",
        "StoreDistrictId", "StoreRegionId",
    ]
    if not _has_columns(stores, store_columns) or "GeographyKey" not in geography:
        return

    country_column = next(
        (
            column for column in (
                "Country", "CountryRegionName", "RegionCountryName",
            )
            if column in geography.columns
        ),
        None,
    )
    if country_column is None:
        return

    geo = geography[["GeographyKey", country_column]].drop_duplicates(
        "GeographyKey", keep="first",
    ).rename(columns={country_column: "Country"})
    hierarchy = stores[store_columns].merge(
        geo, on="GeographyKey", how="left", validate="many_to_one",
    )

    district_boundary = hierarchy.groupby(
        "StoreDistrictId", dropna=False,
    ).agg(
        Zones=("StoreZone", lambda values: values.nunique(dropna=False)),
        Regions=("StoreRegionId", lambda values: values.nunique(dropna=False)),
    )
    bad_districts = district_boundary[
        district_boundary["Zones"].ne(1)
        | district_boundary["Regions"].ne(1)
    ]
    missing_country = int(hierarchy["Country"].isna().sum())
    district_passed = bad_districts.empty and missing_country == 0
    report.checks.append(CheckResult(
        name="Store district zone and region integrity",
        passed=district_passed,
        message=(
            "Every district belongs to one zone and region"
            if district_passed else
            f"{len(bad_districts)} invalid district(s); "
            f"{missing_country} store(s) without country"
        ),
        details=(
            "" if district_passed else
            f"Sample StoreDistrictIds: {bad_districts.index.tolist()[:10]}"
        ),
        category="Analytical Integrity",
    ))

    region_boundary = hierarchy.groupby(
        "StoreRegionId", dropna=False,
    ).agg(
        Zones=("StoreZone", lambda values: values.nunique(dropna=False)),
    )
    bad_regions = region_boundary[region_boundary["Zones"].ne(1)]
    region_passed = bad_regions.empty and missing_country == 0
    report.checks.append(CheckResult(
        name="Store region zone integrity",
        passed=region_passed,
        message=(
            "Every region belongs to one zone"
            if region_passed else f"{len(bad_regions)} invalid region(s)"
        ),
        details=(
            "" if region_passed else
            f"Sample StoreRegionIds: {bad_regions.index.tolist()[:10]}"
        ),
        category="Analytical Integrity",
    ))

    district_id = pd.to_numeric(hierarchy["StoreDistrictId"], errors="coerce")
    region_id = pd.to_numeric(hierarchy["StoreRegionId"], errors="coerce")
    expected_district = "District " + district_id.astype("Int64").astype("string")
    expected_region = "Region " + region_id.astype("Int64").astype("string")
    identity_invalid = (
        district_id.isna()
        | district_id.le(0)
        | region_id.isna()
        | region_id.le(0)
        | hierarchy["StoreDistrict"].astype("string").ne(expected_district)
        | hierarchy["StoreRegion"].astype("string").ne(expected_region)
    )
    identity_count = int(identity_invalid.fillna(True).sum())
    report.checks.append(CheckResult(
        name="Store hierarchy labels match structured IDs",
        passed=identity_count == 0,
        message=(
            "Display labels are deterministic renderings of positive hierarchy IDs"
            if identity_count == 0 else
            f"{identity_count} store hierarchy identity mismatch(es)"
        ),
        category="Analytical Integrity",
    ))


def _check_employee_organizational_geography(
    report: QualityReport,
    employees: pd.DataFrame,
    stores: pd.DataFrame,
) -> None:
    """Validate employee location nullability, home hierarchy, and parent rollups."""
    employee_columns = [
        "EmployeeKey", "ParentEmployeeKey", "OrgLevel", "OrgUnitType",
        "RegionId", "DistrictId", "HomeStoreKey", "GeographyKey",
    ]
    store_columns = [
        "StoreKey", "GeographyKey", "StoreDistrictId", "StoreRegionId",
    ]
    if not _has_columns(employees, employee_columns) or not _has_columns(
        stores, store_columns,
    ):
        return

    org = employees["OrgUnitType"].astype("string").str.strip()
    corporate = org.eq("Corporate")
    region = org.eq("Region")
    district = org.eq("District")
    store = org.eq("Store")
    location_columns = ["RegionId", "DistrictId", "HomeStoreKey", "GeographyKey"]
    invalid_location = ~(corporate | region | district | store)
    invalid_location |= corporate & employees[location_columns].notna().any(axis=1)
    invalid_location |= region & (
        employees["RegionId"].isna()
        | employees[["DistrictId", "HomeStoreKey", "GeographyKey"]].notna().any(axis=1)
    )
    invalid_location |= district & (
        employees[["RegionId", "DistrictId"]].isna().any(axis=1)
        | employees[["HomeStoreKey", "GeographyKey"]].notna().any(axis=1)
    )
    invalid_location |= store & employees[location_columns].isna().any(axis=1)
    invalid_location_count = int(invalid_location.fillna(True).sum())
    report.checks.append(CheckResult(
        name="Employee organizational location contract",
        passed=invalid_location_count == 0,
        message=(
            "Location keys are present only at their applicable organization level"
            if invalid_location_count == 0 else
            f"{invalid_location_count} employee location/nullability violation(s)"
        ),
        category="Analytical Integrity",
    ))

    home = employees.merge(
        stores[store_columns].drop_duplicates("StoreKey", keep="first"),
        left_on="HomeStoreKey", right_on="StoreKey", how="left",
        suffixes=("_employee", "_store"), validate="many_to_one",
    )

    def _numeric_equal(left: pd.Series, right: pd.Series) -> pd.Series:
        return pd.to_numeric(left, errors="coerce").eq(
            pd.to_numeric(right, errors="coerce"),
        ).fillna(False)

    home_store = home["OrgUnitType"].astype("string").str.strip().eq("Store")
    home_mismatch = home_store & ~(
        _numeric_equal(home["GeographyKey_employee"], home["GeographyKey_store"])
        & _numeric_equal(home["DistrictId"], home["StoreDistrictId"])
        & _numeric_equal(home["RegionId"], home["StoreRegionId"])
    )

    region_ids = set(
        pd.to_numeric(stores["StoreRegionId"], errors="coerce")
        .dropna().astype(np.int64).tolist()
    )
    valid_region_manager = pd.to_numeric(
        employees["RegionId"], errors="coerce",
    ).isin(region_ids)
    management_region_mismatch = region & ~valid_region_manager

    district_rollup = (
        stores[["StoreDistrictId", "StoreRegionId"]]
        .drop_duplicates()
        .drop_duplicates("StoreDistrictId", keep=False)
        .rename(columns={
            "StoreDistrictId": "DistrictId", "StoreRegionId": "ExpectedRegionId",
        })
    )
    district_employee = employees.loc[district, ["EmployeeKey", "DistrictId", "RegionId"]]
    district_employee = district_employee.merge(
        district_rollup, on="DistrictId", how="left", validate="many_to_one",
    )
    district_mismatch_count = int((
        ~_numeric_equal(
            district_employee["RegionId"], district_employee["ExpectedRegionId"],
        )
    ).sum())
    hierarchy_mismatch_count = (
        int(home_mismatch.sum())
        + int(management_region_mismatch.sum())
        + district_mismatch_count
    )
    report.checks.append(CheckResult(
        name="Employee hierarchy keys match store hierarchy",
        passed=hierarchy_mismatch_count == 0,
        message=(
            "Employee home, district, and region identities match Stores"
            if hierarchy_mismatch_count == 0 else
            f"{hierarchy_mismatch_count} employee hierarchy mismatch(es)"
        ),
        details=(
            "" if hierarchy_mismatch_count == 0 else
            f"home={int(home_mismatch.sum())}; "
            f"region={int(management_region_mismatch.sum())}; "
            f"district={district_mismatch_count}"
        ),
        category="Analytical Integrity",
    ))

    parent = employees[[
        "EmployeeKey", "OrgLevel", "RegionId", "DistrictId", "HomeStoreKey",
    ]].rename(columns={
        "EmployeeKey": "ParentEmployeeKey",
        "OrgLevel": "ParentOrgLevel",
        "RegionId": "ParentRegionId",
        "DistrictId": "ParentDistrictId",
        "HomeStoreKey": "ParentHomeStoreKey",
    })
    lineage = employees.merge(
        parent, on="ParentEmployeeKey", how="left", validate="many_to_one",
    )
    level = pd.to_numeric(lineage["OrgLevel"], errors="coerce")
    parent_level = pd.to_numeric(lineage["ParentOrgLevel"], errors="coerce")
    invalid_parent = level.eq(1) & lineage["ParentEmployeeKey"].notna()
    for child_level in (2, 3):
        invalid_parent |= level.eq(child_level) & parent_level.ne(child_level - 1)
    invalid_parent |= level.eq(4) & (
        parent_level.ne(3)
        | ~_numeric_equal(lineage["RegionId"], lineage["ParentRegionId"])
    )
    invalid_parent |= level.eq(5) & (
        parent_level.ne(4)
        | ~_numeric_equal(lineage["RegionId"], lineage["ParentRegionId"])
        | ~_numeric_equal(lineage["DistrictId"], lineage["ParentDistrictId"])
    )
    invalid_parent |= level.eq(6) & (
        parent_level.ne(5)
        | ~_numeric_equal(lineage["HomeStoreKey"], lineage["ParentHomeStoreKey"])
    )
    invalid_parent |= ~level.isin([1, 2, 3, 4, 5, 6])
    invalid_parent_count = int(invalid_parent.fillna(True).sum())
    report.checks.append(CheckResult(
        name="Employee parent hierarchy follows organizational rollups",
        passed=invalid_parent_count == 0,
        message=(
            "Every reporting line follows the corporate, region, district, and store tree"
            if invalid_parent_count == 0 else
            f"{invalid_parent_count} invalid employee reporting line(s)"
        ),
        category="Analytical Integrity",
    ))


def _check_workforce_policy_integrity(
    report: QualityReport,
    employees: pd.DataFrame,
) -> None:
    """Guard the corrected management, department, FTE, and lifecycle policies."""
    required = [
        "Title", "OrgLevel", "EmploymentType", "FTE", "DepartmentName",
        "HireDate", "TerminationDate", "IsActive",
    ]
    if not _has_columns(employees, required):
        return

    level = pd.to_numeric(employees["OrgLevel"], errors="coerce")
    fte = pd.to_numeric(employees["FTE"], errors="coerce")
    management = level.le(5)
    invalid_management = management & (
        employees["EmploymentType"].astype("string").ne("Full-Time")
        | ~np.isclose(fte.fillna(-1.0), 1.0, rtol=0.0, atol=0.001)
    )
    support = employees["Title"].astype("string").eq("Customer Support")
    invalid_support = support & employees["DepartmentName"].astype(
        "string",
    ).ne("Customer Service")
    invalid_fte = fte.isna() | fte.le(0.0) | fte.gt(1.0)
    policy_count = int((invalid_management | invalid_support | invalid_fte).sum())
    report.checks.append(CheckResult(
        name="Employee role, department, and FTE policy",
        passed=policy_count == 0,
        message=(
            "Management is full-time, Customer Support is correctly owned, and FTE is valid"
            if policy_count == 0 else f"{policy_count} workforce policy violation(s)"
        ),
        details=(
            "" if policy_count == 0 else
            f"management={int(invalid_management.sum())}; "
            f"department={int(invalid_support.sum())}; fte={int(invalid_fte.sum())}"
        ),
        category="Analytical Integrity",
    ))

    hire = pd.to_datetime(employees["HireDate"], errors="coerce").dt.normalize()
    termination = pd.to_datetime(
        employees["TerminationDate"], errors="coerce",
    ).dt.normalize()
    active = _as_boolean_mask(employees["IsActive"])
    invalid_lifecycle = (
        hire.isna()
        | (termination.notna() & termination.lt(hire))
        | (active & termination.notna())
        | (~active & termination.isna())
    )
    lifecycle_count = int(invalid_lifecycle.sum())
    report.checks.append(CheckResult(
        name="Employee lifecycle snapshot matches effective dates",
        passed=lifecycle_count == 0,
        message=(
            "IsActive agrees with HireDate and TerminationDate"
            if lifecycle_count == 0 else
            f"{lifecycle_count} employee lifecycle contradiction(s)"
        ),
        category="Analytical Integrity",
    ))


def _check_store_lifecycle_causality(
    report: QualityReport,
    stores: pd.DataFrame,
) -> None:
    """Require store closure narratives to be supported by generated attributes."""
    required = [
        "StoreKey", "Status", "OpeningDate", "ClosingDate", "CloseReason",
        "RevenueClass", "OwnershipType", "SuccessorStoreKey",
        "RenovationStartDate", "RenovationEndDate",
    ]
    if not _has_columns(stores, required):
        return

    status = stores["Status"].astype("string").str.strip().fillna("")
    # CSV round-trips represent the generator's empty open-store reason as NA.
    # Normalize it before boolean composition so nullable-string comparisons do
    # not turn otherwise valid open stores into indeterminate failures.
    reason = stores["CloseReason"].astype("string").str.strip().fillna("")
    opening = pd.to_datetime(stores["OpeningDate"], errors="coerce").dt.normalize()
    closing = pd.to_datetime(stores["ClosingDate"], errors="coerce").dt.normalize()
    renovation_start = pd.to_datetime(
        stores["RenovationStartDate"], errors="coerce",
    ).dt.normalize()
    renovation_end = pd.to_datetime(
        stores["RenovationEndDate"], errors="coerce",
    ).dt.normalize()
    closed = status.eq("Closed")
    renovating = status.eq("Renovating")
    has_reason = reason.notna() & reason.ne("")
    lifecycle_invalid = (
        opening.isna()
        | (closed & (closing.isna() | closing.le(opening) | ~has_reason))
        | (~closed & closing.notna())
        | (renovating & (
            renovation_start.isna()
            | renovation_end.isna()
            | renovation_end.lt(renovation_start)
        ))
    )
    lifecycle_count = int(lifecycle_invalid.fillna(True).sum())
    report.checks.append(CheckResult(
        name="Store lifecycle dates match snapshot status",
        passed=lifecycle_count == 0,
        message=(
            "Store status and lifecycle dates are coherent"
            if lifecycle_count == 0 else f"{lifecycle_count} store lifecycle contradiction(s)"
        ),
        category="Analytical Integrity",
    ))

    low_sales_invalid = reason.eq("Low Sales") & stores["RevenueClass"].astype(
        "string",
    ).ne("C")
    lease_invalid = reason.eq("Lease Ended") & stores["OwnershipType"].astype(
        "string",
    ).ne("Leased")
    successor = pd.to_numeric(stores["SuccessorStoreKey"], errors="coerce")
    store_key = pd.to_numeric(stores["StoreKey"], errors="coerce")
    franchise_invalid = reason.eq("Franchise Ended") & ~stores["OwnershipType"].astype(
        "string",
    ).isin(["Franchise", "Licensed"])
    moved = reason.eq("Moved Location")
    moved_invalid = (moved & (successor.isna() | successor.eq(store_key))) | (
        ~moved & successor.notna()
    )
    # A store that moved is replaced by one of the same type in the same city.
    by_key = stores.assign(_key=store_key).drop_duplicates("_key").set_index("_key")
    for column in ("GeographyKey", "StoreType"):
        if column in stores.columns:
            moved_invalid |= moved & successor.map(by_key[column]).ne(stores[column])
    unsupported_reason = closed & ~reason.isin([
        "Low Sales", "Lease Ended", "Moved Location", "Franchise Ended", "Restructuring",
    ])
    reason_invalid = (
        low_sales_invalid | lease_invalid | franchise_invalid | moved_invalid
        | unsupported_reason
    )
    reason_count = int(reason_invalid.fillna(True).sum())
    report.checks.append(CheckResult(
        name="Store close reasons satisfy causal prerequisites",
        passed=reason_count == 0,
        message=(
            "Every close reason is supported by store lifecycle and business attributes"
            if reason_count == 0 else
            f"{reason_count} unsupported store close narrative(s)"
        ),
        details=(
            "" if reason_count == 0 else
            f"low_sales={int(low_sales_invalid.sum())}; "
            f"lease={int(lease_invalid.sum())}; moved={int(moved_invalid.sum())}; "
            f"franchise={int(franchise_invalid.sum())}; "
            f"unknown={int(unsupported_reason.sum())}"
        ),
        category="Analytical Integrity",
    ))


def _check_analytical_integrity(
    report: QualityReport,
    dims_folder: Path,
    facts_folder: Path,
    cache: _TableCache,
    cfg: Any = None,
    models_cfg: Any = None,
) -> None:
    """Run cross-table semantic checks discovered by analytical review."""
    sales_path = _find_table(facts_folder, "sales")
    customers_path = _find_table(dims_folder, "customers")
    sales_columns = [
        "OrderNumber", "OrderLineNumber", "CustomerKey", "ProductKey",
        "EmployeeKey", "StoreKey",
        "OrderDate", "DeliveryDate", "Quantity", "UnitPrice", "NetPrice",
        "DiscountAmount", "PromotionKey", "ChannelKey",
    ]
    sales = _load_available_columns(cache, sales_path, sales_columns)
    customers = _load_available_columns(cache, customers_path, [
        "CustomerKey", "CustomerStartDate", "CustomerEndDate", "LoyaltyTierKey",
        "CustomerType",
    ])
    employees = _load_available_columns(
        cache,
        _find_table(dims_folder, "employees"),
        [
            "EmployeeKey", "ParentEmployeeKey", "Title", "OrgLevel",
            "OrgUnitType", "RegionId", "DistrictId", "HomeStoreKey",
            "GeographyKey", "HireDate", "TerminationDate", "IsActive",
            "EmploymentType", "FTE", "DepartmentName", "IsSalesperson",
        ],
    )

    stores = _load_available_columns(
        cache,
        _find_table(dims_folder, "stores"),
        [
            "StoreKey", "StoreType", "Status", "GeographyKey", "StoreZone",
            "StoreDistrict", "StoreRegion", "StoreDistrictId",
            "StoreRegionId", "OpeningDate", "ClosingDate", "CloseReason",
            "RevenueClass", "OwnershipType", "SuccessorStoreKey",
            "RenovationStartDate", "RenovationEndDate",
        ],
    )
    geography = _load_available_columns(
        cache,
        _find_table(dims_folder, "geography"),
        [
            "GeographyKey", "Country", "CountryRegionName",
            "RegionCountryName",
        ],
    )
    if stores is not None:
        _check_store_lifecycle_causality(report, stores)
        if geography is not None:
            _check_store_organizational_geography(report, stores, geography)
    if employees is not None:
        _check_workforce_policy_integrity(report, employees)
        if stores is not None:
            _check_employee_organizational_geography(report, employees, stores)

    assignments = _load_available_columns(
        cache,
        _find_table(dims_folder, "employee_store_assignments"),
        [
            "EmployeeKey", "StoreKey", "StartDate", "EndDate",
            "IsCurrentAssignment", "AssignmentStatus", "RoleAtStore",
        ],
    )
    if assignments is not None:
        _check_employee_assignment_temporal_integrity(report, assignments)
        if employees is not None:
            _check_current_headcount_reconciliation(report, employees, assignments)

    inventory = _load_available_columns(
        cache,
        _find_table(facts_folder, "inventory_snapshot"),
        [
            "WarehouseKey", "QuantitySold", "QuantityOnHand",
            "StockoutFlag", "DaysOutOfStock",
        ],
    )
    if inventory is not None:
        _check_inventory_stockout_semantics(report, inventory)
        warehouses = _load_available_columns(
            cache,
            _find_table(dims_folder, "warehouses"),
            ["WarehouseKey", "TargetInventoryTurnover"],
        )
        if warehouses is not None:
            _check_inventory_turnover_alignment(report, inventory, warehouses)

    # Workforce attribution is on OrderHeader in split output. Check both sources
    # when both are published, so a valid flat table cannot hide a broken header.
    header = _load_available_columns(
        cache, _find_table(facts_folder, "order_header"),
        ["EmployeeKey", "StoreKey", "OrderDate"],
    )
    primary_role = _config_value(
        cfg, "employees", "store_assignments", "primary_sales_role",
    )
    roles = [primary_role, ONLINE_SALES_REP_ROLE] if primary_role else []
    if not roles and _has_columns(employees, ["Title", "IsSalesperson"]):
        # Standalone reports may have no cfg. The generated employee flag already
        # records the configured role policy; do not assume the default title.
        roles = employees.loc[_as_boolean_mask(employees["IsSalesperson"]), "Title"].unique().tolist()
    for source, attribution in (("sales", sales), ("order_header", header)):
        if attribution is not None:
            first_check = len(report.checks)
            _check_salesperson_assignment_integrity(
                report, attribution,
                assignments if assignments is not None else pd.DataFrame(), employees=employees,
                stores=stores, salesperson_roles=roles,
            )
            for check in report.checks[first_check:]:
                check.details = f"Source: {source}. {check.details}".strip()

    if sales is None:
        sales = _flat_sales_from_orders(cache, facts_folder, sales_columns)
    if sales is None:
        return

    returns = _load_available_columns(
        cache,
        _find_table(facts_folder, "returns"),
        [
            "OrderNumber", "OrderLineNumber", "LineNumber", "ReturnQuantity",
            "ReturnNetPrice",
        ],
    )
    if returns is not None:
        _check_return_amount_integrity(report, sales, returns)

    complaints = _load_available_columns(
        cache,
        _find_table(facts_folder, "complaints"),
        [
            "OrderNumber", "LineNumber", "CustomerKey", "ComplaintDate",
            "ComplaintType", "ResolutionDate", "ResponseDays",
        ],
    )
    if complaints is not None:
        _check_complaint_chronology(report, sales, complaints, customers)

    subscriptions = _load_available_columns(
        cache,
        _find_table(dims_folder, "customer_subscriptions"),
        [
            "SubscriptionKey", "CustomerKey", "PeriodStartDate", "PeriodEndDate",
            "PeriodStart", "PeriodEnd", "TerminationReason", "IsFirstPeriod",
        ],
    )
    if subscriptions is not None and customers is not None:
        global_end = _config_value(cfg, "defaults", "dates", "end", default=None)
        trial_days = _config_value(
            cfg, "subscriptions", "trial_days", default=14,
        )
        _check_subscription_lifecycle(
            report,
            subscriptions,
            customers,
            global_end=global_end,
            trial_days=int(trial_days if trial_days is not None else 14),
        )

    promotions = _load_available_columns(
        cache,
        _find_table(dims_folder, "promotions"),
        [
            "PromotionKey", "DiscountPct", "SeasonType", "PromotionType",
            "PromotionName", "PromotionCategory", "PromotionCountry", "StartDate", "EndDate",
        ],
    )
    if promotions is not None:
        channels = _load_available_columns(
            cache,
            _find_table(dims_folder, "channels"),
            ["ChannelKey", "IsPhysical", "IsDigital"],
        )
        store_countries = None
        if (
            stores is not None and geography is not None
            and _has_columns(stores, ["StoreKey", "GeographyKey"])
            and _has_columns(geography, ["GeographyKey", "Country"])
        ):
            store_countries = stores[["StoreKey", "GeographyKey"]].merge(
                geography[["GeographyKey", "Country"]].drop_duplicates("GeographyKey"),
                on="GeographyKey", how="left",
            )
        window = _config_value(
            cfg, "promotions", "new_customer_window_months", default=None)
        _check_promotion_alignment(
            report,
            sales,
            promotions,
            customers,
            channels,
            new_customer_window_months=window,
            store_countries=store_countries,
        )

    wishlists = _load_available_columns(
        cache,
        _find_table(facts_folder, "customer_wishlists"),
        ["CustomerKey", "ProductKey", "AddedDate"],
    )
    if wishlists is not None:
        conversion_rate = _config_value(
            cfg, "wishlists", "conversion_rate", default=None)
        _check_wishlist_conversion_chronology(
            report,
            sales,
            wishlists,
            expected_rate=conversion_rate,
        )

    if customers is not None:
        _check_customer_sales_lifecycle(report, sales, customers)
    _check_quantity_ceiling(
        report, sales, customers=customers,
        max_qty=_config_value(models_cfg, "quantity", "max_qty"),
    )


def _check_distributions(
    report: QualityReport,
    dims_folder: Path,
    facts_folder: Path,
    cache: _TableCache,
    cfg: Optional[Dict[str, Any]] = None,
) -> None:
    """Check that key distributions look reasonable."""

    # Sales: load all needed columns in one read
    sales_path = _find_table(facts_folder, "sales")
    if sales_path is None:
        # Split output: one detail row per sold line.
        sales_path = _find_table(facts_folder, "order_detail")
        sales_df = _flat_sales_from_orders(
            cache, facts_folder, ["OrderNumber", "Quantity", "NetPrice", "OrderDate", "DiscountAmount"])
    else:
        sales_df = cache.get(sales_path, columns=["Quantity", "NetPrice", "OrderDate", "DiscountAmount"])
    if sales_path is not None:
        if sales_df is not None and len(sales_df):
            if "Quantity" in sales_df.columns:
                qty = sales_df["Quantity"]
                report.distributions.append(DistributionSummary(
                    column="Quantity", table="Sales",
                    min_val=int(qty.min()), max_val=int(qty.max()),
                    mean_val=round(float(qty.mean()), 2),
                    median_val=round(float(qty.median()), 2),
                    std_val=round(float(qty.std()), 2),
                ))
                # Sanity: avg qty should be reasonable (0.5 - 10)
                avg_qty = float(qty.mean())
                report.checks.append(CheckResult(
                    name="Avg basket size (Quantity)",
                    passed=0.5 <= avg_qty <= 10,
                    message=f"Mean={avg_qty:.2f}",
                    details="Expected between 0.5 and 10 based on typical Poisson config",
                    category="Distribution",
                ))

            if "NetPrice" in sales_df.columns:
                price = sales_df["NetPrice"]
                report.distributions.append(DistributionSummary(
                    column="NetPrice", table="Sales",
                    min_val=round(float(price.min()), 2),
                    max_val=round(float(price.max()), 2),
                    mean_val=round(float(price.mean()), 2),
                    median_val=round(float(price.median()), 2),
                    std_val=round(float(price.std()), 2),
                ))
                # Sanity: no negative net prices
                neg_count = int((price < 0).sum())
                report.checks.append(CheckResult(
                    name="Negative NetPrice",
                    passed=neg_count == 0,
                    message=f"{neg_count} negative price(s)" if neg_count > 0 else "All prices non-negative",
                    category="Distribution",
                ))

            if "DiscountAmount" in sales_df.columns:
                disc = sales_df["DiscountAmount"]
                report.distributions.append(DistributionSummary(
                    column="DiscountAmount", table="Sales",
                    min_val=round(float(disc.min()), 2),
                    max_val=round(float(disc.max()), 2),
                    mean_val=round(float(disc.mean()), 2),
                    median_val=round(float(disc.median()), 2),
                    std_val=round(float(disc.std()), 2),
                ))
                neg_disc = int((disc < 0).sum())
                report.checks.append(CheckResult(
                    name="Negative DiscountAmount",
                    passed=neg_disc == 0,
                    message=f"{neg_disc} negative discount(s)" if neg_disc > 0 else "All discounts non-negative",
                    category="Distribution",
                ))

            if "OrderDate" in sales_df.columns:
                dates = pd.to_datetime(sales_df["OrderDate"])
                report.checks.append(CheckResult(
                    name="Sales date range",
                    passed=True,
                    message=f"{dates.min().date()} to {dates.max().date()}",
                    category="Distribution",
                ))

                # Monthly distribution
                monthly = dates.dt.to_period("M").value_counts().sort_index()
                top_months = [(str(k), int(v)) for k, v in monthly.head(3).items()]
                report.distributions.append(DistributionSummary(
                    column="OrderDate (monthly)", table="Sales",
                    min_val=int(monthly.min()), max_val=int(monthly.max()),
                    mean_val=round(float(monthly.mean()), 0),
                    top_values=top_months,
                ))

    # Returns: check return rate if sales return exists
    returns_path = _find_table(facts_folder, "returns")
    if returns_path is not None and sales_path is not None:
        returns_count = cache.row_count(returns_path)
        sales_count = cache.row_count(sales_path)
        if returns_count is not None and sales_count is not None and sales_count > 0:
            return_rate = returns_count / sales_count
            report.checks.append(CheckResult(
                name="Return rate",
                passed=True,
                message=f"{return_rate:.2%} ({returns_count:,} returns / {sales_count:,} sales)",
                category="Distribution",
            ))

    # Customers per geography
    cust_path = _find_table(dims_folder, "customers")
    if cust_path is not None:
        cust_df = cache.get(cust_path, columns=["GeographyKey"])
        if cust_df is not None and "GeographyKey" in cust_df.columns:
            geo_dist = cust_df["GeographyKey"].value_counts()
            report.distributions.append(DistributionSummary(
                column="GeographyKey", table="Customers",
                min_val=int(geo_dist.min()), max_val=int(geo_dist.max()),
                mean_val=round(float(geo_dist.mean()), 0),
            ))


def _collect_row_counts(
    report: QualityReport,
    dims_folder: Path,
    facts_folder: Path,
    cache: _TableCache,
) -> None:
    """Count rows in all output tables using metadata when possible."""
    for folder, label in [(dims_folder, "dim"), (facts_folder, "fact")]:
        if not folder.exists():
            continue
        for item in sorted(folder.iterdir()):
            count = cache.row_count(item)
            if count is not None:
                name = item.stem if item.is_file() else item.name
                report.table_row_counts[f"{label}/{name}"] = count


# ============================================================================
# HTML renderer
# ============================================================================

def _render_html(report: QualityReport) -> str:
    """Render the report as a standalone HTML page."""

    # --- Checks: group by category, failures first within each group ---
    from collections import OrderedDict
    cats: OrderedDict[str, List[CheckResult]] = OrderedDict()
    for c in report.checks:
        cats.setdefault(c.category, []).append(c)

    check_rows = []
    for cat, checks in cats.items():
        # Sort: failures first, then passes
        checks_sorted = sorted(checks, key=lambda c: (c.passed, c.name))
        cat_pass = sum(1 for c in checks_sorted if c.passed)
        cat_fail = len(checks_sorted) - cat_pass
        # Category header row
        summary_parts = []
        if cat_fail:
            summary_parts.append(f'<span class="cat-fail">{cat_fail} failed</span>')
        if cat_pass:
            summary_parts.append(f'<span class="cat-pass">{cat_pass} passed</span>')
        check_rows.append(
            f'<tr class="cat-header">'
            f'<td colspan="3">{html.escape(cat)}</td>'
            f'<td class="cat-summary">{" &middot; ".join(summary_parts)}</td>'
            f'</tr>'
        )
        for c in checks_sorted:
            status = "PASS" if c.passed else "FAIL"
            css = "pass" if c.passed else "fail"
            detail = f'<div class="detail">{html.escape(c.details)}</div>' if c.details else ""
            check_rows.append(
                f'<tr class="{css}">'
                f'<td><span class="badge badge-{css}">{status}</span></td>'
                f'<td class="check-name">{html.escape(c.name)}</td>'
                f'<td>{html.escape(c.message)}{detail}</td>'
                f'<td></td>'
                f'</tr>'
            )

    dist_rows = []
    for d in report.distributions:
        top = ", ".join(f"{k}: {v}" for k, v in d.top_values) if d.top_values else ""
        dist_rows.append(
            f'<tr>'
            f'<td>{html.escape(d.table)}</td>'
            f'<td>{html.escape(d.column)}</td>'
            f'<td>{d.min_val}</td>'
            f'<td>{d.max_val}</td>'
            f'<td>{d.mean_val}</td>'
            f'<td>{d.median_val if d.median_val is not None else ""}</td>'
            f'<td>{d.std_val if d.std_val is not None else ""}</td>'
            f'<td>{html.escape(top)}</td>'
            f'</tr>'
        )

    # --- Row counts: split dim/fact, descending by count ---
    def _count_rows_html(items: List[tuple]) -> str:
        rows = []
        for name, count in sorted(items, key=lambda x: x[1], reverse=True):
            rows.append(
                f'<tr><td>{html.escape(name)}</td><td class="row-count">{count:,}</td></tr>'
            )
        return "".join(rows)

    dim_counts = [(n.split("/", 1)[1], c) for n, c in report.table_row_counts.items() if n.startswith("dim/")]
    fact_counts = [(n.split("/", 1)[1], c) for n, c in report.table_row_counts.items() if n.startswith("fact/")]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Data Quality Report</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: #f5f5f5; color: #333; padding: 2rem; max-width: 1200px; margin: 0 auto; }}
  h1 {{ margin-bottom: 0.25rem; }}
  .folder-name {{ font-size: 0.85rem; color: #64748b; margin-bottom: 0.5rem;
       font-family: "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace; }}
  .summary {{ font-size: 1.1rem; margin-bottom: 1.5rem; color: #555; }}
  .summary .pass-count {{ color: #16a34a; font-weight: 600; }}
  .summary .fail-count {{ color: #dc2626; font-weight: 600; }}
  h2 {{ margin: 1.5rem 0 0.75rem; border-bottom: 2px solid #ddd; padding-bottom: 0.25rem; }}
  table {{ width: 100%; border-collapse: collapse; margin-bottom: 1.5rem; background: #fff;
           border-radius: 6px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
  th {{ background: #f8f8f8; text-align: left; padding: 0.6rem 0.8rem; font-weight: 600;
       border-bottom: 2px solid #e5e5e5; font-size: 0.85rem; text-transform: uppercase;
       letter-spacing: 0.03em; }}
  td {{ padding: 0.5rem 0.8rem; border-bottom: 1px solid #eee; font-size: 0.9rem; }}
  tr:last-child td {{ border-bottom: none; }}
  /* Check table: category headers */
  tr.cat-header td {{ background: #f0f4f8; font-weight: 700; font-size: 0.85rem;
       padding: 0.6rem 0.8rem; color: #334155; border-bottom: 2px solid #e2e8f0;
       letter-spacing: 0.02em; }}
  .cat-summary {{ text-align: right; font-weight: 400; font-size: 0.8rem; }}
  .cat-pass {{ color: #16a34a; }}
  .cat-fail {{ color: #dc2626; }}
  /* Status badges */
  .badge {{ display: inline-block; padding: 0.15rem 0.55rem; border-radius: 4px;
           font-size: 0.75rem; font-weight: 700; letter-spacing: 0.04em; }}
  .badge-pass {{ background: #dcfce7; color: #15803d; }}
  .badge-fail {{ background: #fee2e2; color: #b91c1c; }}
  .check-name {{ color: #555; }}
  tr.fail {{ background: #fef2f2; }}
  .detail {{ font-size: 0.8rem; color: #888; margin-top: 0.2rem; }}
  /* Row counts */
  .row-count {{ font-variant-numeric: tabular-nums; text-align: right; }}
  h3 {{ margin: 1rem 0 0.5rem; color: #475569; font-size: 0.95rem; }}
  .row-counts-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-bottom: 1.5rem; }}
  .elapsed {{ font-size: 0.85rem; color: #999; margin-top: 1rem; }}
</style>
</head>
<body>
<h1>Data Quality Report</h1>
<div class="folder-name">{html.escape(report.folder_name)}</div>
<div class="summary">
  <span class="pass-count">{report.passed} passed</span> &middot;
  <span class="fail-count">{report.failed} failed</span> &middot;
  {report.total} total checks
</div>

<h2>Checks</h2>
<table>
<thead><tr><th style="width:70px">Status</th><th>Check</th><th>Result</th><th></th></tr></thead>
<tbody>
{"".join(check_rows)}
</tbody>
</table>

<h2>Row Counts</h2>
<div class="row-counts-grid">
<div>
<h3>Dimensions</h3>
<table>
<thead><tr><th>Table</th><th>Rows</th></tr></thead>
<tbody>
{_count_rows_html(dim_counts)}
</tbody>
</table>
</div>
<div>
<h3>Facts</h3>
<table>
<thead><tr><th>Table</th><th>Rows</th></tr></thead>
<tbody>
{_count_rows_html(fact_counts)}
</tbody>
</table>
</div>
</div>

<h2>Distribution Summaries</h2>
<table>
<thead><tr><th>Table</th><th>Column</th><th>Min</th><th>Max</th><th>Mean</th><th>Median</th><th>StdDev</th><th>Top Values</th></tr></thead>
<tbody>
{"".join(dist_rows)}
</tbody>
</table>

<div class="elapsed">Report generated in {report.elapsed_sec:.2f}s</div>
</body>
</html>"""


# ============================================================================
# Public API
# ============================================================================

def generate_quality_report(
    final_folder: Path,
    cfg: Optional[Dict[str, Any]] = None,
    models_cfg: Any = None,
) -> Path:
    """Run all quality checks on the output in *final_folder* and write an HTML report.

    *models_cfg* holds the settings below ``models`` in models.yaml.

    Returns the path to the generated HTML file.
    """
    with stage("Data Quality Report"):
        t0 = time.time()
        report = QualityReport(folder_name=final_folder.name)
        cache = _TableCache()

        dims_folder = final_folder / "dimensions"
        facts_folder = final_folder / "facts"

        if not dims_folder.exists() and not facts_folder.exists():
            info(f"No dimensions/ or facts/ folder found in {final_folder}, skipping report.")
            return final_folder / "data_quality_report.html"

        _check_tables_present(report, dims_folder, facts_folder, cache, cfg)

        info("Running referential integrity checks...")
        _check_referential_integrity(report, dims_folder, facts_folder, cache)

        info("Running null / duplicate checks...")
        _check_nulls_and_duplicates(report, dims_folder, facts_folder, cache)

        info("Checking distributions...")
        _check_distributions(report, dims_folder, facts_folder, cache, cfg)

        info("Running analytical integrity checks...")
        _check_analytical_integrity(
            report, dims_folder, facts_folder, cache, cfg=cfg, models_cfg=models_cfg)

        info("Counting rows...")
        _collect_row_counts(report, dims_folder, facts_folder, cache)

        report.elapsed_sec = time.time() - t0

        out_path = final_folder / "data_quality_report.html"
        out_path.write_text(_render_html(report), encoding="utf-8")
        info(f"Quality report: {report.passed} passed, {report.failed} failed ({report.total} checks)")
        info(f"Report written - {out_path.name}")

        return out_path
