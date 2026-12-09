"""Inventory accumulator (main-process side).

Collects micro-aggregate dicts as they arrive from workers via IPC,
then produces the final consolidated demand DataFrame for the inventory engine.

Memory: every sales chunk covers every month, so each chunk posts up to one
row per (product, location, month). Rows are summed into one merged part as
they arrive, so what is held stays near one row per (product, location,
month) however many chunks a run has.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.facts.shared.base_accumulator import BaseAccumulator, narrow_int


class InventoryAccumulator(BaseAccumulator):
    """
    Accumulator for per-chunk inventory micro-aggregates.

    Usage:
        acc = InventoryAccumulator()
        acc.add(result.get("_inventory_agg"))
        ...
        demand = acc.finalize()
    """

    # Sum the held rows once the rows waiting to be summed reach this many,
    # or as many as are already summed, whichever is more.
    _MERGE_ROWS_AT = 4_000_000

    def __init__(self) -> None:
        super().__init__(validator_key="quantity_sold")
        self._pending_rows = 0
        self._merged_rows = 0

    def add(self, micro: Optional[Dict[str, Any]]) -> None:
        """Hold the keys as int32, the type finalize() gives them anyway."""
        if micro is not None:
            micro = {
                name: (
                    narrow_int(values)
                    if name in ("product_key", "location_key", "store_key")
                    else values
                )
                for name, values in micro.items()
            }
        before = len(self._parts)
        super().add(micro)
        if len(self._parts) == before:
            return
        self._pending_rows += len(micro["quantity_sold"])
        if self._pending_rows >= max(self._MERGE_ROWS_AT, self._merged_rows):
            self._merge_parts()

    def _merge_parts(self) -> None:
        """Sum every held part into one, one row per (product, location, month).

        Sums of whole numbers do not depend on the order they are added in,
        so merging early gives finalize() exactly the totals it would have
        found from the separate parts.
        """
        if len(self._parts) < 2:
            return
        first = self._parts[0]
        loc_key = "location_key" if "location_key" in first else "store_key"
        if any(loc_key not in p or p.get("grain") != first.get("grain") for p in self._parts):
            return  # mixed formats: leave them for finalize() to sort out

        pk = np.concatenate([p["product_key"] for p in self._parts]).astype(np.int32)
        lk = np.concatenate([p[loc_key] for p in self._parts]).astype(np.int32)
        yr = np.concatenate([p["year"] for p in self._parts]).astype(np.int16)
        mo = np.concatenate([p["month"] for p in self._parts]).astype(np.int8)
        qty = np.concatenate([p["quantity_sold"] for p in self._parts]).astype(np.int64)

        order = np.lexsort((mo, yr, lk, pk))
        pk, lk, yr, mo, qty = pk[order], lk[order], yr[order], mo[order], qty[order]
        new_group = np.empty(len(pk), dtype=bool)
        new_group[0] = True
        new_group[1:] = (
            (pk[1:] != pk[:-1]) | (lk[1:] != lk[:-1])
            | (yr[1:] != yr[:-1]) | (mo[1:] != mo[:-1])
        )
        starts = np.flatnonzero(new_group)

        merged: Dict[str, Any] = {
            "product_key": pk[starts],
            loc_key: lk[starts],
            "year": yr[starts],
            "month": mo[starts],
            "quantity_sold": np.add.reduceat(qty, starts),
        }
        if "grain" in first:
            merged["grain"] = first["grain"]
        self._parts = [merged]
        self._merged_rows = len(starts)
        self._pending_rows = 0

    def finalize(self) -> pd.DataFrame:
        """
        Merge all micro-aggregates into a single DataFrame.

        Returns DataFrame with columns:
            ProductKey, (WarehouseKey or StoreKey), Year, Month, QuantitySold

        When workers aggregate at warehouse grain (store→warehouse mapped
        in the worker), the location column is WarehouseKey.  Otherwise
        falls back to StoreKey for backward compatibility.

        Re-aggregates in case chunk boundaries split a month for the same
        (product, location) pair.
        """
        if not self._parts:
            return pd.DataFrame(columns=[
                "ProductKey", "StoreKey", "Year", "Month", "QuantitySold",
            ])

        # Detect grain from first part (new format uses location_key + grain;
        # old format uses store_key without grain)
        grain = self._parts[0].get("grain", "store")
        loc_col = "WarehouseKey" if grain == "warehouse" else "StoreKey"
        loc_key = "location_key" if "location_key" in self._parts[0] else "store_key"

        _pk = np.concatenate([p["product_key"] for p in self._parts]).astype(np.int32)
        _lk = np.concatenate([p[loc_key] for p in self._parts]).astype(np.int32)
        _yr = np.concatenate([p["year"] for p in self._parts]).astype(np.int16)
        _mo = np.concatenate([p["month"] for p in self._parts]).astype(np.int8)
        _qty = np.concatenate([p["quantity_sold"] for p in self._parts]).astype(np.int32)

        df = pd.DataFrame({
            "ProductKey": _pk, loc_col: _lk,
            "Year": _yr, "Month": _mo, "QuantitySold": _qty,
        })

        df = df.groupby(
            ["ProductKey", loc_col, "Year", "Month"],
            as_index=False,
        ).agg({"QuantitySold": "sum"})

        return df
