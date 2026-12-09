"""Wishlist accumulator — collects (CustomerKey, ProductKey) purchase pairs
streamed from sales worker chunks."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.facts.shared.base_accumulator import BaseAccumulator, narrow_int, rows_to_keep


class WishlistAccumulator(BaseAccumulator):
    """Collects customer-product purchase pairs across all sales chunks.

    *keep_customers*, a boolean array indexed by CustomerKey, limits what is
    held to the wishlist participants: only their purchases can become
    wishlist items, and holding every pair grows with the sales row count.
    """

    # Reduce the held pairs once the pairs waiting to be reduced reach this
    # many, or as many as are already reduced, whichever is more.
    _MERGE_ROWS_AT = 4_000_000

    def __init__(self, keep_customers: Optional[np.ndarray] = None) -> None:
        super().__init__(validator_key="customer_key")
        self._keep_customers = keep_customers
        self._pending_rows = 0
        self._merged_rows = 0
        self._saw_sales = False

    def add(self, micro: Optional[Dict[str, np.ndarray]]) -> None:
        if micro is None or len(micro.get(self._validator_key, [])) == 0:
            return
        self._saw_sales = True
        keep = rows_to_keep(micro["customer_key"], self._keep_customers)
        part = {}
        for name, values in micro.items():
            if keep is not None:
                values = values[keep]
            if name in ("customer_key", "product_key"):
                values = narrow_int(values)
            part[name] = values
        if len(part["customer_key"]) == 0:
            return
        super().add(part)
        self._pending_rows += len(part["customer_key"])
        if self._pending_rows >= max(self._MERGE_ROWS_AT, self._merged_rows):
            self._merge_parts()

    @property
    def has_data(self) -> bool:
        """True once any sales arrived, even if no participant bought anything:
        wishlists do not need purchases, only the conversions do."""
        return self._saw_sales

    def release(self) -> None:
        super().release()
        self._saw_sales = False

    def _merge_parts(self, *, force: bool = False) -> None:
        """Reduce every held part to one row per pair, keeping the earliest date.

        Every sales chunk covers every month, so a customer who buys the same
        product in many chunks posts the pair many times. The earliest date
        does not depend on the order chunks arrive in, so finalize() returns
        exactly what it would have from the separate parts.
        """
        if len(self._parts) < 2 and not (force and self._parts):
            return
        ck = np.concatenate([p["customer_key"] for p in self._parts])
        pk = np.concatenate([p["product_key"] for p in self._parts])
        ns = np.concatenate([p["first_purchase_ns"] for p in self._parts])
        order = np.lexsort((pk, ck))
        ck, pk, ns = ck[order], pk[order], ns[order]
        new_pair = np.empty(len(ck), dtype=bool)
        new_pair[0] = True
        new_pair[1:] = (ck[1:] != ck[:-1]) | (pk[1:] != pk[:-1])
        starts = np.flatnonzero(new_pair)
        self._parts = [{
            "customer_key": narrow_int(ck[starts]),
            "product_key": narrow_int(pk[starts]),
            "first_purchase_ns": np.minimum.reduceat(ns, starts),
        }]
        self._merged_rows = len(starts)
        self._pending_rows = 0

    def finalize(self) -> pd.DataFrame:
        """Return pairs with their deterministic first purchase date."""
        if not self._parts:
            return pd.DataFrame(
                columns=["CustomerKey", "ProductKey", "FirstPurchaseDate"]
            )

        # The same pair arrives from every chunk in which the customer bought
        # the product; one sort-and-reduce leaves one row per pair, ordered by
        # customer then product, with its earliest date.
        self._merge_parts(force=True)
        merged = self._parts[0]
        return pd.DataFrame({
            "CustomerKey": merged["customer_key"].astype(np.int64),
            "ProductKey": merged["product_key"].astype(np.int64),
            "FirstPurchaseDate": merged["first_purchase_ns"].astype(
                np.int64, copy=False,
            ).astype("datetime64[ns]"),
        })
