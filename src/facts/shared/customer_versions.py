"""Customer versions for facts that are not sales.

With customer history on, one person has several CustomerKeys, one per
version. Sales use the version valid on the order date. Facts that choose
customers themselves (wishlists, complaints) choose the person, identified by
the CustomerKey of the current version, and write the version valid on the
date of each row.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.defaults import NS_PER_DAY

# Days are shifted so that dates from 1900 on stay positive in the sort key.
_DAY_OFFSET = 30_000
_DAYS_PER_PERSON = 200_000


@dataclass(frozen=True)
class CustomerVersions:
    """Lookups between version keys, persons and dates (plain arrays, picklable)."""

    person_of_key: np.ndarray      # CustomerKey -> CustomerKey of the current version
    sort_key: np.ndarray           # person * _DAYS_PER_PERSON + start day, ascending
    version_key: np.ndarray        # CustomerKey of each entry of sort_key

    @property
    def has_history(self) -> bool:
        return len(self.version_key) > int(np.unique(self.person_of_key[self.version_key]).size)

    def for_persons(self, person_keys: np.ndarray) -> "CustomerVersions":
        """The dated versions of *person_keys* only, for ``version_on`` in a
        worker that writes rows of those persons (``to_person`` is not kept)."""
        persons = np.unique(np.asarray(person_keys, dtype=np.int64))
        keep = np.isin(self.sort_key // _DAYS_PER_PERSON, persons)
        return CustomerVersions(
            person_of_key=np.full(1, -1, dtype=np.int64),
            sort_key=self.sort_key[keep],
            version_key=self.version_key[keep],
        )

    def to_person(self, keys: np.ndarray) -> np.ndarray:
        """Return the current CustomerKey of each key; unknown keys stay as they are."""
        keys = np.asarray(keys, dtype=np.int64)
        out = keys.copy()
        known = (keys >= 0) & (keys < len(self.person_of_key))
        mapped = self.person_of_key[keys[known]]
        out[known] = np.where(mapped >= 0, mapped, keys[known])
        return out

    def version_on(self, person_keys: np.ndarray, dates_ns: np.ndarray) -> np.ndarray:
        """Return the CustomerKey version of each person valid on each date.

        A date before the first version gets the first version; a person
        without versions keeps the given key.
        """
        person_keys = np.asarray(person_keys, dtype=np.int64)
        if person_keys.size == 0 or self.sort_key.size == 0:
            return person_keys.copy()
        days = np.asarray(dates_ns, dtype=np.int64) // NS_PER_DAY + _DAY_OFFSET
        days = np.clip(days, 0, _DAYS_PER_PERSON - 1)
        base = person_keys * _DAYS_PER_PERSON
        first = np.searchsorted(self.sort_key, base, side="left")
        idx = np.searchsorted(self.sort_key, base + days, side="right") - 1
        idx = np.maximum(idx, first)
        safe = np.minimum(idx, self.sort_key.size - 1)
        found = (idx < self.sort_key.size) & (self.sort_key[safe] // _DAYS_PER_PERSON == person_keys)
        return np.where(found, self.version_key[safe], person_keys)


def build_customer_versions(customers: pd.DataFrame) -> CustomerVersions:
    """Build the lookups from customer rows (CustomerKey, and optionally
    CustomerID, EffectiveStartDate and IsCurrent)."""
    keys = customers["CustomerKey"].to_numpy(dtype=np.int64)
    if keys.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return CustomerVersions(np.full(1, -1, dtype=np.int64), empty, empty)

    if "CustomerID" in customers.columns:
        ids = customers["CustomerID"].to_numpy(dtype=np.int64)
    else:
        ids = keys
    if "IsCurrent" in customers.columns:
        current = customers["IsCurrent"].astype(bool).to_numpy()
    else:
        current = np.ones(keys.size, dtype=bool)
    if "EffectiveStartDate" in customers.columns:
        start_days = (
            pd.to_datetime(customers["EffectiveStartDate"], errors="coerce")
            .to_numpy(dtype="datetime64[ns]").astype("datetime64[D]").astype(np.int64)
        )
        start_days = np.where(start_days < -_DAY_OFFSET, -_DAY_OFFSET, start_days)
    else:
        start_days = np.zeros(keys.size, dtype=np.int64)

    # The person is the current version; a person without one takes its latest.
    frame = pd.DataFrame({"key": keys, "id": ids, "cur": current, "day": start_days})
    frame = frame.sort_values(["id", "cur", "day", "key"], kind="stable")
    person_by_id = frame.groupby("id", sort=False)["key"].last()
    person = person_by_id.reindex(ids).to_numpy(dtype=np.int64)

    person_of_key = np.full(int(keys.max()) + 1, -1, dtype=np.int64)
    person_of_key[keys] = person

    sort_key = person * _DAYS_PER_PERSON + np.clip(
        start_days + _DAY_OFFSET, 0, _DAYS_PER_PERSON - 1,
    )
    order = np.lexsort((keys, sort_key))
    return CustomerVersions(
        person_of_key=person_of_key,
        sort_key=sort_key[order],
        version_key=keys[order],
    )


def load_customer_versions(parquet_dims: Path) -> Optional[CustomerVersions]:
    """Read customers.parquet and build the lookups, or None without the file."""
    path = Path(parquet_dims) / "customers.parquet"
    if not path.exists():
        path = Path(parquet_dims) / "Customers.parquet"
    if not path.exists():
        return None
    names = set(pq.read_schema(path).names)
    columns = [c for c in ("CustomerKey", "CustomerID", "EffectiveStartDate", "IsCurrent") if c in names]
    return build_customer_versions(pd.read_parquet(path, columns=columns))
