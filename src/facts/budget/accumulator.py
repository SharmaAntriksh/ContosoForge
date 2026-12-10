"""Budget accumulator (main-process side).

Adds the micro-aggregate dicts arriving from workers into one running total
per country, category, month and channel, then produces the consolidated
actuals DataFrame for the budget engine.

Totals are held as whole cents and whole quantities, so they are exact and the
same whatever order the chunks arrive in, and what is held does not grow with
the number of sales rows.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


class BudgetAccumulator:
    """
    Thread-safe (GIL) accumulator for worker micro-aggregates.

    Usage:
        acc = BudgetAccumulator(country_labels, category_labels)

        # In _record_chunk_result:
        acc.add_sales(result["_budget_agg"])

        # After all chunks:
        actuals = acc.finalize_sales()
    """

    _KEY_COLS = ("country_id", "category_id", "year", "month", "channel_key")
    # Add the pending parts into the totals once this many rows are pending.
    _MERGE_ROWS_AT = 500_000

    def __init__(
        self,
        country_labels: np.ndarray,
        category_labels: np.ndarray,
    ):
        self._country_labels = country_labels
        self._category_labels = category_labels
        self._sales_parts: List[Dict[str, np.ndarray]] = []
        self._pending_rows = 0

    def add_sales(self, micro: Optional[Dict[str, np.ndarray]]) -> None:
        """Take a micro-aggregate from one worker chunk."""
        if micro is None or len(micro.get("sales_cents", [])) == 0:
            return
        part = {name: np.asarray(micro[name]) for name in self._KEY_COLS}
        for name in ("sales_cents", "sales_qty"):
            part[name] = np.rint(np.asarray(micro[name], dtype=np.float64)).astype(np.int64)
        self._sales_parts.append(part)
        self._pending_rows += len(part["sales_cents"])
        held = len(self._sales_parts[0]["sales_cents"]) if len(self._sales_parts) > 1 else 0
        if self._pending_rows >= max(self._MERGE_ROWS_AT, held):
            self._merge()

    def _merge(self) -> Dict[str, np.ndarray]:
        """Add every held part into one total per key, sorted by key."""
        parts = self._sales_parts
        if len(parts) > 1 or self._pending_rows:
            cols = {
                name: np.concatenate([p[name] for p in parts])
                for name in (*self._KEY_COLS, "sales_cents", "sales_qty")
            }
            keys = [cols[name] for name in self._KEY_COLS]
            order = np.lexsort(keys[::-1])
            keys = [k[order] for k in keys]
            new_key = np.zeros(len(order), dtype=bool)
            if len(order):
                new_key[0] = True
            for k in keys:
                new_key[1:] |= k[1:] != k[:-1]
            starts = np.flatnonzero(new_key)
            merged = {name: k[starts] for name, k in zip(self._KEY_COLS, keys)}
            for name in ("sales_cents", "sales_qty"):
                merged[name] = np.add.reduceat(cols[name][order], starts) if len(order) else cols[name]
            self._sales_parts = [merged]
            self._pending_rows = 0
        return self._sales_parts[0]

    # ------------------------------------------------------------------
    # Public finalize methods
    # ------------------------------------------------------------------

    _SALES_OUTPUT_COLS = [
        "Country", "Category", "Year", "Month",
        "ChannelKey", "SalesAmount", "SalesQuantity",
    ]

    def finalize_sales(self) -> pd.DataFrame:
        """Merge all sales micro-aggregates into a monthly-grain DataFrame."""
        parts = self._sales_parts
        if not parts:
            return pd.DataFrame(columns=self._SALES_OUTPUT_COLS)

        totals = self._merge()
        monthly = pd.DataFrame({
            name: totals[name] for name in self._KEY_COLS
        })
        monthly["sales_amount"] = totals["sales_cents"] / 100.0
        monthly["sales_qty"] = totals["sales_qty"].astype(np.float64)

        # Map ids back to labels (with bounds check)
        country_ids = monthly["country_id"].to_numpy()
        category_ids = monthly["category_id"].to_numpy()
        if country_ids.size > 0 and int(country_ids.max()) >= len(self._country_labels):
            raise IndexError(
                f"country_id {int(country_ids.max())} >= country_labels length {len(self._country_labels)}"
            )
        if category_ids.size > 0 and int(category_ids.max()) >= len(self._category_labels):
            raise IndexError(
                f"category_id {int(category_ids.max())} >= category_labels length {len(self._category_labels)}"
            )
        monthly["Country"] = self._country_labels[country_ids]
        monthly["Category"] = self._category_labels[category_ids]
        monthly.rename(columns={
            "year": "Year",
            "month": "Month",
            "channel_key": "ChannelKey",
            "sales_amount": "SalesAmount",
            "sales_qty": "SalesQuantity",
        }, inplace=True)

        return monthly[self._SALES_OUTPUT_COLS]

    @property
    def has_data(self) -> bool:
        return len(self._sales_parts) > 0

    def release(self) -> None:
        """Drop the held parts once finalize_sales() has been used."""
        self._sales_parts = []
        self._pending_rows = 0
