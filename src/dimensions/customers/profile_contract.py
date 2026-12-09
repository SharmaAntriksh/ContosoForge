"""Explicit customer snapshot and effective-dated household contracts."""
from __future__ import annotations

from itertools import count, groupby
from operator import itemgetter

import numpy as np
import pandas as pd
import pyarrow as pa

from src.utils.output_utils import _arrow_types_for_table
from src.defaults import (
    CUSTOMER_INCOME_MIN, CUSTOMER_INCOME_NORM_REF,
    CUSTOMER_SPEND_BUCKET_EDGES, CUSTOMER_SPEND_BUCKET_LABELS,
)
from src.dimensions.customers.helpers import generate_street_lines
from src.dimensions.customers.scd2 import can_have_child, set_income


_ADDRESS = ("GeographyKey", "HomeAddress", "PostalCode", "Latitude", "Longitude")
_TRACKED = (*_ADDRESS, "YearlyIncome", "IncomeGroup", "LoyaltyTierKey", "WorkAddress", "MaritalStatus", "HomeOwnership",
            "NumberOfChildren", "HouseholdKey", "HouseholdRole")
_PARTNER_ROLES = ("Head", "Spouse")
_WORKPLACE_STREAM = 0x3B1D  # keeps these draws apart from others with the same seed


def reconcile_household_history(customers: pd.DataFrame, geography: pd.DataFrame | None = None,
                                seed: int = 0) -> pd.DataFrame:
    """Let the life events of one family member count for the whole family.

    Life events are drawn per person. For families with several customers they
    are replayed here in date order: a child is born to both partners, a move or
    home purchase of a partner moves everyone, and a divorce ends the marriage of
    both. Whoever leaves gets a new HouseholdKey; the others keep theirs. Events
    that no longer fit (a birth after the partner's divorce) are dropped, and a
    new version exists only where something about that person changed.
    ``geography`` tells which moves lead abroad; everyone who moves abroad gets
    a new workplace, drawn from ``seed``.

    History stops at ``CustomerEndDate``: a family member who already left
    still moves with the family, but gets no new version for it, as no fact can
    be dated after that day.
    """
    # Worker parquet uses Arrow date32 (Python dates on pandas read), whereas
    # in-process life events use Timestamps. Normalize before interval sorting.
    customers = customers.copy()
    for column in ("DOB", "CustomerStartDate", "CustomerEndDate", "EffectiveStartDate", "EffectiveEndDate"):
        customers[column] = pd.to_datetime(customers[column])
    sizes = customers.groupby("HouseholdKey")["CustomerID"].nunique()
    changed = customers.loc[customers["VersionNumber"] > 1, "HouseholdKey"].unique()
    affected = [h for h in changed if sizes.loc[h] > 1]
    if not affected:
        return customers
    in_family = customers["HouseholdKey"].isin(affected)
    rows = customers.loc[in_family].sort_values(
        ["HouseholdKey", "CustomerID", "EffectiveStartDate"], kind="stable").to_dict("records")
    new_key = count(int(customers["HouseholdKey"].max()) + 1)
    country = {} if geography is None else dict(zip(geography["GeographyKey"], geography["Country"]))
    rng = np.random.default_rng([int(seed), _WORKPLACE_STREAM])
    records = []
    for _, family in groupby(rows, key=itemgetter("HouseholdKey")):
        records.extend(_replay_family(list(family), new_key, country, rng))
    result = pd.concat([
        customers.loc[~in_family],
        pd.DataFrame(records, columns=customers.columns).astype(customers.dtypes.to_dict()),
    ], ignore_index=True).sort_values(
        ["CustomerID", "EffectiveStartDate"], kind="stable", ignore_index=True)
    result["VersionNumber"] = (result.groupby("CustomerID").cumcount() + 1).astype("int32")
    result["IsCurrent"] = ~result["CustomerID"].duplicated(keep="last")
    result["CustomerKey"] = np.arange(1, len(result) + 1, dtype="int64")
    return result


def _replay_family(rows: list, new_key, country: dict, rng) -> list:
    """Return the version rows of one family after sharing its life events."""
    versions = {person: list(group) for person, group in groupby(rows, key=itemgetter("CustomerID"))}
    state = {person: dict(own[0]) for person, own in versions.items()}
    open_end = {person: own[-1]["EffectiveEndDate"] for person, own in versions.items()}
    events = sorted(
        ((after["EffectiveStartDate"], person, before, after)
         for person, own in versions.items() for before, after in zip(own, own[1:])),
        key=itemgetter(0, 1),
    )
    tracked = [c for c in _TRACKED if c in rows[0]]
    history = {person: [dict(row)] for person, row in state.items()}
    for date, same_day in groupby(events, key=itemgetter(0)):
        for _, person, before, after in same_day:
            lived_in = {p: country.get(row["GeographyKey"]) for p, row in state.items()}
            _apply_to_family(state, person, before, after, date, new_key)
            for mover, row in state.items():
                if "WorkAddress" in row and country.get(row["GeographyKey"]) != lived_in[mover]:
                    row["WorkAddress"] = str(generate_street_lines(rng, 1, "work")[0])
        for person, row in state.items():
            past = history[person]
            if date <= past[0]["EffectiveStartDate"]:
                # Not a customer yet: the event shapes their first version.
                start = past[0]["EffectiveStartDate"]
                history[person] = [dict(row, EffectiveStartDate=start)]
            elif _still_customer(row, date) and any(row[c] != past[-1][c] for c in tracked):
                past.append(dict(row, EffectiveStartDate=date))
    out = []
    for person, own in history.items():
        for version, following in zip(own, own[1:]):
            version["EffectiveEndDate"] = following["EffectiveStartDate"] - pd.Timedelta(days=1)
        own[-1]["EffectiveEndDate"] = open_end[person]
        out.extend(own)
    return out


def _still_customer(row, date) -> bool:
    """True unless the person's CustomerEndDate is before ``date``."""
    end = row.get("CustomerEndDate")
    return end is None or pd.isna(end) or date <= end


def _apply_to_family(state, person, before, after, date, new_key) -> None:
    """Apply one person's event, the change from ``before`` to ``after``."""
    me = state[person]
    at_home = [row for row in state.values() if row["HouseholdKey"] == me["HouseholdKey"]]
    parent = me["HouseholdRole"] in _PARTNER_ROLES
    partner = next((row for row in at_home if row is not me and parent
                    and row["HouseholdRole"] in _PARTNER_ROLES), None)
    new = {c: after[c] for c in _TRACKED if c in after and after[c] != before[c]}
    moved = "GeographyKey" in new or "HomeAddress" in new
    status = new.get("MaritalStatus")
    married = me["MaritalStatus"] == "Married"
    leaves = moved and not parent

    if status == "Divorced":
        if not married:
            return
        me["MaritalStatus"] = "Divorced"
        if partner is not None:
            partner["MaritalStatus"] = "Divorced"
        leaves = True
    elif status == "Married":
        if married:
            return
        me["MaritalStatus"] = "Married"
        leaves = not parent
    elif "NumberOfChildren" in new:
        if not married or not all(_can_have_child(row, date) for row in (me, partner) if row is not None):
            return
        for row in (me, partner):
            if row is not None:
                row["NumberOfChildren"] += 1

    if "LoyaltyTierKey" in new:
        me["LoyaltyTierKey"] = new["LoyaltyTierKey"]
    if "YearlyIncome" in new:
        # The same raise or cut in percent: an earlier one may have been dropped.
        same = me["YearlyIncome"] == before["YearlyIncome"] or not before["YearlyIncome"]
        set_income(me, after["YearlyIncome"] if same
                    else me["YearlyIncome"] * after["YearlyIncome"] / before["YearlyIncome"])
    home = {c: after[c] for c in _ADDRESS if moved and c in after}
    # Whoever leaves gets the new home they drew, whatever the family has now.
    if "HomeOwnership" in new or (leaves and "HomeOwnership" in after):
        home["HomeOwnership"] = after["HomeOwnership"]
    if leaves:
        me.update(home, HouseholdKey=next(new_key), HouseholdRole="Head")
        _choose_head([row for row in at_home if row is not me])
    elif parent:
        for row in at_home:
            row.update(home)


def _can_have_child(row, date) -> bool:
    born = row["DOB"]
    age = date.year - born.year - ((date.month, date.day) < (born.month, born.day))
    return can_have_child(row.get("Gender"), age, row.get("NumberOfChildren", 0))


def _choose_head(members: list) -> None:
    """After a departure, the remaining partner or else the eldest is the head."""
    if not members or any(row["HouseholdRole"] == "Head" for row in members):
        return
    head = min(members, key=lambda row: (row["HouseholdRole"] != "Spouse", row["DOB"], row["CustomerID"]))
    if head["HouseholdRole"] != "Spouse":
        for row in members:
            row["HouseholdRole"] = "Relative"
    head["HouseholdRole"] = "Head"


def snapshot_profiles(customers, profile, organization, geography, as_of):
    """Return end-window snapshots repeated by version key for historical slicing.

    These are explicitly *current* attributes, not reconstructed historical
    profiles. Tracked historical attributes remain on Customers. One profile
    per version key keeps the existing one-to-one SQL/Power BI joins lossless.
    """
    current = customers.loc[customers["IsCurrent"]].set_index("CustomerID")
    geo = geography.set_index("GeographyKey")
    outputs = []
    for table, source in (("CustomerProfile", profile), ("OrganizationProfile", organization)):
        if source.empty:
            # Retain the published types even for all-organization/all-individual
            # populations; null-typed empty columns break downstream model loads.
            empty = pa.table({name: pa.array([], type=dtype)
                              for name, dtype in _arrow_types_for_table(table).items()})
            outputs.append(empty.to_pandas(types_mapper=pd.ArrowDtype))
            continue
        source = source.rename(columns={"CustomerKey": "CustomerID"}).copy()
        source["ProfileAsOfDate"] = pd.Timestamp(as_of)
        if "CurrentCity" in source:
            locations = current.loc[source["CustomerID"], "GeographyKey"].map(geo["City"])
            source["CurrentCity"] = locations.to_numpy()
            source["TimeZone"] = (current.loc[source["CustomerID"], "GeographyKey"].map(geo["Timezone"])
                                  .fillna("UTC").to_numpy() if "Timezone" in geo else "UTC")
            # Household capping and life-event income changes happen after the
            # chunk profile draw. Retain its noise but condition snapshot
            # estimates on the final income, with no feedback into transactions.
            if "_ProfileIncomeNorm" in source:
                income = current.loc[source["CustomerID"], "YearlyIncome"].to_numpy(dtype="float64", na_value=0)
                normalized = np.clip((income - CUSTOMER_INCOME_MIN) /
                                     max(CUSTOMER_INCOME_NORM_REF - CUSTOMER_INCOME_MIN, 1), 0, 1)
                delta = normalized - source["_ProfileIncomeNorm"].to_numpy()
                score = np.clip(source["_SpendScore"].to_numpy() + 0.4 * delta, 0, 1)
                source["EstimatedAnnualSpendBucket"] = CUSTOMER_SPEND_BUCKET_LABELS[
                    np.searchsorted(CUSTOMER_SPEND_BUCKET_EDGES, score)]
                source["EstimatedCustomerValueUSD"] = np.round(np.clip(
                    source["EstimatedCustomerValueUSD"].to_numpy() + 2000 * delta, 50, 100_000), 2)
                source = source.drop(columns=["_ProfileIncomeNorm", "_SpendScore"])
        result = customers[["CustomerKey", "CustomerID"]].merge(source, on="CustomerID", how="inner", validate="many_to_one")
        result = result[["CustomerKey", "CustomerID", "ProfileAsOfDate",
                         *[c for c in source if c not in {"CustomerID", "ProfileAsOfDate"}]]]
        outputs.append(result)
    return tuple(outputs)
