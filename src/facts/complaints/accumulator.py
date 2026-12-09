"""Complaints accumulator — collects (CustomerKey, OrderNumber,
OrderLineNumber) triples streamed from sales worker chunks."""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.facts.shared.base_accumulator import BaseAccumulator, rows_to_keep


class ComplaintsAccumulator(BaseAccumulator):
    """Collects customer-order-line triples across all sales chunks.

    *keep_customers*, a boolean array indexed by CustomerKey, limits the held
    order lines to the customers who could be chosen to complain (see
    ``complainer_keep_mask``); every line would grow with the sales row count.
    The keys of all customers who bought anything are still recorded, because
    the number of complainers is a share of them.
    """

    # Merge the per-chunk customer keys once this many are pending.
    _MERGE_KEYS_AT = 2_000_000

    def __init__(self, keep_customers: Optional[np.ndarray] = None) -> None:
        super().__init__(validator_key="customer_key")
        self._keep_customers = keep_customers
        self._customer_parts: List[np.ndarray] = []
        self._pending_keys = 0

    def add(self, micro: Optional[Dict[str, np.ndarray]]) -> None:
        if micro is None or len(micro.get(self._validator_key, [])) == 0:
            return
        keys = np.unique(np.asarray(micro["customer_key"], dtype=np.int64))
        self._customer_parts.append(keys)
        self._pending_keys += len(keys)
        merged = len(self._customer_parts[0]) if len(self._customer_parts) > 1 else 0
        if self._pending_keys >= max(self._MERGE_KEYS_AT, merged):
            self._customer_parts = [self.customer_keys()]
            self._pending_keys = 0
        keep = rows_to_keep(micro["customer_key"], self._keep_customers)
        if keep is not None:
            if not keep.any():
                return
            micro = {name: values[keep] for name, values in micro.items()}
        super().add(micro)

    @property
    def has_data(self) -> bool:
        return len(self._customer_parts) > 0

    def customer_keys(self) -> np.ndarray:
        """Return the sorted keys of every customer seen in sales."""
        if not self._customer_parts:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate(self._customer_parts))

    def finalize(self, customers: Optional[np.ndarray] = None) -> pd.DataFrame:
        """Return deduplicated (CustomerKey, OrderNumber,
        OrderLineNumber) identities, their order, delivery and due dates,
        and their channel.

        *customers*, when given, limits the result to those CustomerKeys.
        Each chunk is filtered before anything is joined, so only their
        lines are ever copied.
        """
        parts = self._parts
        if customers is not None:
            wanted = np.asarray(customers, dtype=np.int64)
            parts = []
            for part in self._parts:
                keep = np.isin(part["customer_key"], wanted)
                if keep.any():
                    parts.append({
                        name: (values[keep] if isinstance(values, np.ndarray) else values)
                        for name, values in part.items()
                    })
        if not parts:
            return pd.DataFrame(
                columns=[
                    "CustomerKey", "OrderNumber", "OrderLineNumber",
                    "OrderDate", "DeliveryDate", "DueDate", "ChannelKey",
                ]
            )

        all_ck = np.concatenate([p["customer_key"] for p in parts])
        all_so = np.concatenate([p["sales_order_number"] for p in parts])
        all_ln = np.concatenate([p["line_number"] for p in parts])
        all_order_ns = np.concatenate([p["order_date_ns"] for p in parts])
        all_delivery_ns = np.concatenate([p["delivery_date_ns"] for p in parts])
        all_due_ns = np.concatenate([p.get("due_date_ns", p["delivery_date_ns"]) for p in parts])
        all_channel = np.concatenate([
            p.get("channel_key", np.zeros(len(p["customer_key"]), dtype=np.int64))
            for p in parts
        ])

        # Each chunk already deduplicates per-chunk via micro_agg, and
        # OrderNumbers are unique across chunks (chunk_idx × stride),
        # so cross-chunk duplicates cannot occur.  Skip the expensive
        # drop_duplicates on the full concatenated array.
        #
        # Chunks arrive in whatever order the workers finish. Complaints pick
        # a customer's line by its position, so put the lines in key order.
        order = np.lexsort((all_ln, all_so, all_ck))
        return pd.DataFrame({
            "CustomerKey": all_ck[order],
            "OrderNumber": all_so[order],
            "OrderLineNumber": all_ln[order],
            "OrderDate": all_order_ns[order].astype("datetime64[ns]"),
            "DeliveryDate": all_delivery_ns[order].astype("datetime64[ns]"),
            "DueDate": all_due_ns[order].astype("datetime64[ns]"),
            "ChannelKey": all_channel[order],
        })
