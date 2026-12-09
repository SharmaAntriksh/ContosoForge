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

    def __init__(self, keep_customers: Optional[np.ndarray] = None) -> None:
        super().__init__(validator_key="customer_key")
        self._keep_customers = keep_customers

    def add(self, micro: Optional[Dict[str, np.ndarray]]) -> None:
        if micro is None or len(micro.get(self._validator_key, [])) == 0:
            return
        keep = rows_to_keep(micro["customer_key"], self._keep_customers)
        part = {}
        for name, values in micro.items():
            if keep is not None:
                values = values[keep]
            if name in ("customer_key", "product_key"):
                values = narrow_int(values)
            part[name] = values
        super().add(part)

    def finalize(self) -> pd.DataFrame:
        """Return pairs with their deterministic first purchase date."""
        if not self._parts:
            return pd.DataFrame(
                columns=["CustomerKey", "ProductKey", "FirstPurchaseDate"]
            )

        all_ck = np.concatenate([p["customer_key"] for p in self._parts]).astype(np.int64, copy=False)
        all_pk = np.concatenate([p["product_key"] for p in self._parts]).astype(np.int64, copy=False)
        all_purchase_ns = np.concatenate([
            p["first_purchase_ns"] for p in self._parts
        ])

        # Dedup required: same (customer, product) pair can appear in
        # multiple sales chunks when a customer buys the same product
        # in different months.
        df = pd.DataFrame({
            "CustomerKey": all_ck,
            "ProductKey": all_pk,
            "FirstPurchaseNs": all_purchase_ns,
        })
        df = df.groupby(
            ["CustomerKey", "ProductKey"], as_index=False, sort=True,
        )["FirstPurchaseNs"].min()
        df["FirstPurchaseDate"] = df.pop("FirstPurchaseNs").astype(
            "datetime64[ns]"
        )
        return df
