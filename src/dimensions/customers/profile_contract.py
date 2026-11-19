"""Explicit customer snapshot and effective-dated household contracts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa

from src.utils.output_utils import _arrow_types_for_table
from src.defaults import (
    CUSTOMER_INCOME_MIN, CUSTOMER_INCOME_NORM_REF,
    CUSTOMER_SPEND_BUCKET_EDGES, CUSTOMER_SPEND_BUCKET_LABELS,
)


def reconcile_household_history(customers: pd.DataFrame) -> pd.DataFrame:
    """Split peer versions at household events; moves/divorce end co-residence.

    Only families containing versioned individuals need processing. A marriage
    of a dependent starts a separate household (the partner need not be a
    registered customer). Personal history continues after purchase churn.
    """
    # Worker parquet uses Arrow date32 (Python dates on pandas read), whereas
    # in-process life events use Timestamps. Normalize before interval sorting.
    customers = customers.copy()
    for column in ("DOB", "CustomerStartDate", "CustomerEndDate", "EffectiveStartDate", "EffectiveEndDate"):
        customers[column] = pd.to_datetime(customers[column])
    sizes = customers.groupby("HouseholdKey")["CustomerID"].nunique()
    changed = customers.loc[customers["VersionNumber"] > 1, "HouseholdKey"].unique()
    affected = sorted(h for h in changed if sizes.loc[h] > 1)
    if not affected:
        return customers
    next_household = int(customers["HouseholdKey"].max()) + 1
    frames = [customers.loc[~customers["HouseholdKey"].isin(affected)]]
    for _, family in customers.loc[customers["HouseholdKey"].isin(affected)].groupby("HouseholdKey", sort=True):
        family = family.sort_values(["CustomerID", "EffectiveStartDate"], kind="stable")
        initial = family.drop_duplicates("CustomerID").set_index("CustomerID")
        boundaries = sorted(pd.to_datetime(family["EffectiveStartDate"]).unique())
        records = []
        household_ids = {}
        departed = set()
        for i, lo in enumerate(boundaries):
            active = family.loc[(family["EffectiveStartDate"] <= lo) & (family["EffectiveEndDate"] >= lo)]
            segment = []
            for row in active.to_dict("records"):
                row["EffectiveStartDate"] = pd.Timestamp(lo)
                if i + 1 < len(boundaries):
                    row["EffectiveEndDate"] = min(pd.Timestamp(row["EffectiveEndDate"]),
                                                  pd.Timestamp(boundaries[i + 1]) - pd.Timedelta(days=1))
                customer_id = row["CustomerID"]
                original = initial.loc[customer_id]
                address = (row["GeographyKey"], row["HomeAddress"])
                moved = address != (original["GeographyKey"], original["HomeAddress"])
                dependent_status_changed = (
                    original["HouseholdRole"] == "Dependent"
                    and row["MaritalStatus"] != original["MaritalStatus"]
                )
                if moved or row["MaritalStatus"] == "Divorced" or dependent_status_changed:
                    departed.add(customer_id)
                # Returning to the same address or marital status is not a
                # modeled reunion with the original household members.
                signature = (*address, customer_id if customer_id in departed else 0)
                if signature not in household_ids:
                    household_ids[signature] = next_household
                    next_household += 1
                row["HouseholdKey"] = household_ids[signature]
                segment.append(row)
            # Promote a remaining partner/dependent when their head departs.
            groups = {}
            for row in segment:
                groups.setdefault(row["HouseholdKey"], []).append(row)
            for members in groups.values():
                members.sort(key=lambda r: (r["HouseholdRole"] != "Head", r["CustomerID"]))
                head = members[0]
                head["HouseholdRole"] = "Head"
                for member in members[1:]:
                    if member["HouseholdRole"] == "Spouse" and not (
                        member["MaritalStatus"] == head["MaritalStatus"] == "Married"
                    ):
                        member["HouseholdRole"] = "Relative"
            records.extend(segment)
        frames.append(pd.DataFrame(records))
    result = pd.concat(frames, ignore_index=True).sort_values(
        ["CustomerID", "EffectiveStartDate"], kind="stable", ignore_index=True)
    result["VersionNumber"] = (result.groupby("CustomerID").cumcount() + 1).astype("int32")
    result["IsCurrent"] = ~result["CustomerID"].duplicated(keep="last")
    result["CustomerKey"] = np.arange(1, len(result) + 1, dtype="int64")
    return result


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
