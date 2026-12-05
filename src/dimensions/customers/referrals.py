"""Customer-to-customer referral links (Customers.ReferredByCustomerID).

A customer whose profile ReferralSource names a person (Friend, Family or
Colleague) is linked to the registered individual who referred them. The link
holds the referrer's CustomerID, the durable entity key, so it is the same on
every SCD2 version of the referee and never points at a superseded version.

Rules:

- Referrers and referees are individuals. Organizations never have a link.
- The referrer became a customer strictly before the referee and had not
  churned by the referee's start date. Because every link points to an earlier
  start date, the links form a forest: no customer can refer themselves,
  directly or through a chain.
- A Family referral prefers a qualifying member of the referee's household
  (as of the referee's first version).
- Other referrals, and Family referrals with no qualifying household member,
  draw from individuals in the same country, weighted by CustomerBaseWeight,
  so engaged customers refer more people.
- The link is null when no earlier customer qualifies, for example for the
  earliest customers in a country.

The links come from a dedicated random stream on the finished customer frame,
so they do not depend on worker count or partitioning, and adding them leaves
every other generated column unchanged.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.defaults import (
    CUSTOMER_PERSONAL_REFERRAL_SOURCES,
    CUSTOMER_REFERRAL_MAX_REDRAWS,
    CUSTOMER_REFERRAL_STREAM_SALT,
)

REFERRAL_COLUMN = "ReferredByCustomerID"
_INSERT_AFTER = "CustomerAcquisitionChannelKey"


def _entity_frame(customers: pd.DataFrame, profile: pd.DataFrame,
                  geography: pd.DataFrame) -> pd.DataFrame:
    """One row per CustomerID with the attributes referral matching needs."""
    first = (customers.sort_values(["CustomerID", "EffectiveStartDate"], kind="stable")
             .drop_duplicates("CustomerID"))
    country_by_geo = geography.set_index("GeographyKey")["Country"]
    entities = pd.DataFrame({
        "CustomerID": first["CustomerID"].to_numpy(dtype="int64"),
        "IsPerson": (first["CustomerType"] != "Organization").to_numpy(),
        "Start": pd.to_datetime(first["CustomerStartDate"]).to_numpy("datetime64[ns]"),
        "End": pd.to_datetime(first["CustomerEndDate"]).to_numpy("datetime64[ns]"),
        "HouseholdKey": first["HouseholdKey"].to_numpy(dtype="int64"),
        "Weight": np.clip(first["CustomerBaseWeight"].to_numpy(dtype="float64"), 1e-9, None),
        "Country": first["GeographyKey"].map(country_by_geo).fillna("").to_numpy(dtype=object),
    })
    if "ReferralSource" in profile.columns and not profile.empty:
        source = profile.drop_duplicates("CustomerID").set_index("CustomerID")["ReferralSource"]
        entities["Source"] = entities["CustomerID"].map(source).to_numpy(dtype=object)
    else:
        entities["Source"] = None
    return entities


def _active_at(end: np.ndarray, when: np.ndarray) -> np.ndarray:
    """True where a customer with end date *end* had not churned by *when*."""
    return np.isnat(end) | (end >= when)


def _family_links(rng: np.random.Generator, referees: pd.DataFrame,
                  people: pd.DataFrame) -> pd.Series:
    """Pick a qualifying household member for each Family referee."""
    family = referees.loc[referees["Source"] == "Family", ["CustomerID", "Start", "HouseholdKey"]]
    if family.empty:
        return pd.Series(dtype="int64")
    candidates = people[["CustomerID", "Start", "End", "HouseholdKey"]].rename(
        columns={"CustomerID": "CustomerID_r", "Start": "Start_r", "End": "End_r"})
    pairs = family.merge(candidates, on="HouseholdKey")
    qualifies = ((pairs["CustomerID_r"] != pairs["CustomerID"])
                 & (pairs["Start_r"] < pairs["Start"])
                 & _active_at(pairs["End_r"].to_numpy(), pairs["Start"].to_numpy()))
    pairs = pairs.loc[qualifies].sort_values(["CustomerID", "CustomerID_r"], kind="stable")
    if pairs.empty:
        return pd.Series(dtype="int64")
    pairs = pairs.assign(_u=rng.random(len(pairs)))
    chosen = pairs.sort_values(["CustomerID", "_u"], kind="stable").drop_duplicates("CustomerID")
    return pd.Series(chosen["CustomerID_r"].to_numpy(), index=chosen["CustomerID"].to_numpy())


def _country_links(rng: np.random.Generator, referees: pd.DataFrame,
                   people: pd.DataFrame) -> pd.Series:
    """Weighted draw of an earlier, still-active customer in the same country."""
    links = []
    for country in sorted(referees["Country"].unique()):
        pool = people.loc[people["Country"] == country].sort_values(
            ["Start", "CustomerID"], kind="stable")
        sub = referees.loc[referees["Country"] == country]
        pool_start = pool["Start"].to_numpy()
        pool_end = pool["End"].to_numpy()
        pool_ids = pool["CustomerID"].to_numpy()
        cum_weight = np.cumsum(pool["Weight"].to_numpy())
        sub_start = sub["Start"].to_numpy()
        # Number of pool members who started strictly before each referee.
        earlier = np.searchsorted(pool_start, sub_start, side="left")
        result = np.full(len(sub), -1, dtype="int64")
        todo = np.flatnonzero(earlier > 0)
        for _ in range(CUSTOMER_REFERRAL_MAX_REDRAWS):
            if todo.size == 0:
                break
            limit = earlier[todo] - 1
            target = rng.random(todo.size) * cum_weight[limit]
            pick = np.minimum(np.searchsorted(cum_weight, target, side="right"), limit)
            ok = _active_at(pool_end[pick], sub_start[todo])
            result[todo[ok]] = pool_ids[pick[ok]]
            todo = todo[~ok]
        # Rare leftovers kept hitting churned customers. Draw exactly from the
        # earlier customers still active at their start, so a link is null only
        # when no earlier customer in the country qualifies.
        for index in todo:
            limit = int(earlier[index])
            active = np.flatnonzero(_active_at(pool_end[:limit], sub_start[index]))
            if active.size:
                weights = np.diff(np.r_[0.0, cum_weight[:limit]])[active]
                result[index] = pool_ids[active[
                    min(int(np.searchsorted(np.cumsum(weights), rng.random() * weights.sum(),
                                            side="right")), active.size - 1)]]
        found = result >= 0
        links.append(pd.Series(result[found], index=sub["CustomerID"].to_numpy()[found]))
    if not links:
        return pd.Series(dtype="int64")
    return pd.concat(links)


def add_referral_links(customers: pd.DataFrame, profile: pd.DataFrame,
                       geography: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Return *customers* with ReferredByCustomerID after the acquisition channel.

    *profile* is the finished CustomerProfile (it carries CustomerID and the
    ReferralSource the link explains). Organizations and customers without a
    personal referral source get a null link.
    """
    customers = customers.drop(columns=[REFERRAL_COLUMN], errors="ignore")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), CUSTOMER_REFERRAL_STREAM_SALT]))
    entities = _entity_frame(customers, profile, geography)
    people = entities.loc[entities["IsPerson"]]
    referees = people.loc[people["Source"].isin(CUSTOMER_PERSONAL_REFERRAL_SOURCES)]

    family = _family_links(rng, referees, people)
    remaining = referees.loc[~referees["CustomerID"].isin(family.index)]
    links = pd.concat([family, _country_links(rng, remaining, people)])

    values = pd.array(customers["CustomerID"].map(links), dtype="Int64")
    position = (customers.columns.get_loc(_INSERT_AFTER) + 1
                if _INSERT_AFTER in customers.columns else len(customers.columns))
    customers.insert(position, REFERRAL_COLUMN, values)
    return customers
