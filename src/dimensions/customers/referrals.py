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
- A Family referral prefers a qualifying member of the referee's household.
- Other referrals, and Family referrals with no qualifying household member,
  draw from individuals in the same country, weighted by CustomerBaseWeight,
  so engaged customers refer more people.
- Household and country are compared as of the referee's start date. Under SCD2
  a referrer who had already moved away or left the household does not match.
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
_ONE_DAY = np.timedelta64(1, "D")


def _person_versions(customers: pd.DataFrame, profile: pd.DataFrame,
                     geography: pd.DataFrame) -> pd.DataFrame:
    """One row per version of each individual, in (CustomerID, version) order.

    ``Since``..``Until`` (inclusive) are the referee start dates for which the
    version can be the referrer: after the customer's own start date, while the
    version is effective, and before the customer churns. Versions of a customer
    do not overlap, so at most one of them qualifies for any referee.
    """
    # Only the columns used below: selecting rows from the whole frame copies all of it.
    needed = ["CustomerID", "CustomerStartDate", "EffectiveStartDate", "EffectiveEndDate",
              "CustomerEndDate", "HouseholdKey", "CustomerBaseWeight", "GeographyKey"]
    rows = (customers.loc[customers["CustomerType"] != "Organization", needed]
            .sort_values(["CustomerID", "EffectiveStartDate"], kind="stable"))

    def dates(column: str) -> np.ndarray:
        return pd.to_datetime(rows[column]).to_numpy("datetime64[ns]")

    start = dates("CustomerStartDate")
    country_by_geo = geography.set_index("GeographyKey")["Country"]
    versions = pd.DataFrame({
        "CustomerID": rows["CustomerID"].to_numpy(dtype="int64"),
        "Start": start,
        "Since": np.maximum(dates("EffectiveStartDate"), start + _ONE_DAY),
        # fmin ignores NaT, so an open CustomerEndDate leaves the version's end.
        "Until": np.fmin(dates("EffectiveEndDate"), dates("CustomerEndDate")),
        "HouseholdKey": rows["HouseholdKey"].to_numpy(dtype="int64"),
        "Weight": np.clip(rows["CustomerBaseWeight"].to_numpy(dtype="float64"), 1e-9, None),
        "Country": rows["GeographyKey"].map(country_by_geo).fillna("").to_numpy(dtype=object),
    })
    if "ReferralSource" in profile.columns and not profile.empty:
        source = profile.drop_duplicates("CustomerID").set_index("CustomerID")["ReferralSource"]
        versions["Source"] = versions["CustomerID"].map(source).to_numpy(dtype=object)
    else:
        versions["Source"] = None
    return versions


def _family_links(rng: np.random.Generator, referees: pd.DataFrame,
                  versions: pd.DataFrame) -> pd.Series:
    """Pick a qualifying household member for each Family referee."""
    family = referees.loc[referees["Source"] == "Family", ["CustomerID", "Start", "HouseholdKey"]]
    if family.empty:
        return pd.Series(dtype="int64")
    candidates = versions[["CustomerID", "Since", "Until", "HouseholdKey"]].rename(
        columns={"CustomerID": "ReferrerID"})
    pairs = family.merge(candidates, on="HouseholdKey")
    # Since is after the candidate's own start, so a referee never matches itself.
    pairs = pairs.loc[(pairs["Since"] <= pairs["Start"]) & (pairs["Start"] <= pairs["Until"])]
    if pairs.empty:
        return pd.Series(dtype="int64")
    pairs = pairs.sort_values(["CustomerID", "ReferrerID"], kind="stable")
    pairs = pairs.assign(_u=rng.random(len(pairs)))
    chosen = pairs.sort_values(["CustomerID", "_u"], kind="stable").drop_duplicates("CustomerID")
    return pd.Series(chosen["ReferrerID"].to_numpy(), index=chosen["CustomerID"].to_numpy())


def _exact_draws(rng: np.random.Generator, since: np.ndarray, until: np.ndarray,
                 weight: np.ndarray, when: np.ndarray) -> np.ndarray:
    """Weighted draw of a qualifying pool row for each date in *when* (-1 if none).

    *since* must be sorted. Dates are visited in order and the qualifying rows
    are carried forward, so the work is bounded by the number of distinct dates
    rather than the number of draws, and rows that expired are not rescanned.
    """
    picks = np.full(when.size, -1, dtype="int64")
    draws = rng.random(when.size)
    order = np.argsort(when, kind="stable")
    unique_dates, first = np.unique(when[order], return_index=True)
    qualifying = np.empty(0, dtype="int64")
    added = 0
    for date, members in zip(unique_dates, np.split(order, first[1:])):
        reached = int(np.searchsorted(since, date, side="right"))
        qualifying = np.concatenate([qualifying, np.arange(added, reached)])
        qualifying = qualifying[until[qualifying] >= date]
        added = reached
        if qualifying.size:
            cum_weight = np.cumsum(weight[qualifying])
            chosen = np.searchsorted(cum_weight, draws[members] * cum_weight[-1], side="right")
            picks[members] = qualifying[np.minimum(chosen, qualifying.size - 1)]
    return picks


def _country_links(rng: np.random.Generator, referees: pd.DataFrame,
                   versions: pd.DataFrame) -> pd.Series:
    """Weighted draw of an earlier, still-active customer in the same country."""
    links = []
    # Row positions per country, found once instead of comparing every row for
    # each country. Positions keep the frame order, as a boolean filter does.
    pool_rows = versions.groupby("Country", sort=False).indices
    referee_rows = referees.groupby("Country", sort=False).indices
    for country in sorted(referee_rows):
        pool = versions.iloc[pool_rows[country]].sort_values(
            ["Since", "CustomerID"], kind="stable")
        sub = referees.iloc[referee_rows[country]]
        since = pool["Since"].to_numpy()
        until = pool["Until"].to_numpy()
        weight = pool["Weight"].to_numpy()
        cum_weight = np.cumsum(weight)
        when = sub["Start"].to_numpy()
        # Number of pool rows whose window opened by each referee's start.
        opened = np.searchsorted(since, when, side="right")
        picks = np.full(len(sub), -1, dtype="int64")
        todo = np.flatnonzero(opened > 0)
        for _ in range(CUSTOMER_REFERRAL_MAX_REDRAWS):
            if todo.size == 0:
                break
            limit = opened[todo] - 1
            target = rng.random(todo.size) * cum_weight[limit]
            pick = np.minimum(np.searchsorted(cum_weight, target, side="right"), limit)
            ok = until[pick] >= when[todo]
            picks[todo[ok]] = pick[ok]
            todo = todo[~ok]
        # Leftovers kept hitting customers who had churned or moved away. Draw
        # exactly from the rows that qualify, so a link is null only when no
        # earlier customer in the country does.
        if todo.size:
            picks[todo] = _exact_draws(rng, since, until, weight, when[todo])
        found = picks >= 0
        links.append(pd.Series(pool["CustomerID"].to_numpy()[picks[found]],
                               index=sub["CustomerID"].to_numpy()[found]))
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
    versions = _person_versions(customers, profile, geography)
    # A customer's first version holds their household and country when they joined.
    people = versions.drop_duplicates("CustomerID")
    referees = people.loc[people["Source"].isin(CUSTOMER_PERSONAL_REFERRAL_SOURCES)]

    family = _family_links(rng, referees, versions)
    remaining = referees.loc[~referees["CustomerID"].isin(family.index)]
    links = pd.concat([family, _country_links(rng, remaining, versions)])

    values = pd.array(customers["CustomerID"].map(links), dtype="Int64")
    position = (customers.columns.get_loc(_INSERT_AFTER) + 1
                if _INSERT_AFTER in customers.columns else len(customers.columns))
    customers.insert(position, REFERRAL_COLUMN, values)
    return customers
