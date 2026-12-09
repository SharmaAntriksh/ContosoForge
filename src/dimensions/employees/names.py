"""Deterministic employee name assignment.

Stable Gender + First/Last/Middle/EmployeeName per EmployeeKey that fit the
country, drawn from the shared name pools (hash-derived, so the names are
reproducible independent of draw order), and the names of emergency contacts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.defaults import (
    CUSTOMER_SHARED_LAST_NAME_RATE,
    CUSTOMER_SHARED_LAST_NAME_RATE_BY_COUNTRY,
    EMPLOYEE_CONTACT_PARTNER_RATE,
    EMPLOYEE_CONTACT_RELATIVE_SAME_NAME_RATE,
    EMPLOYEE_GENDER_PROBS,
)
from src.exceptions import DimensionError
from src.utils.name_pools import assign_person_names, fit_last_name, hash_u64
from src.utils.config_helpers import region_from_iso_code


# Customers and store managers draw names by key too. Own streams keep employee 5
# from being a namesake of customer 5.
_NAME_SEED_OFFSET = 9_007
_CONTACT_SEED_OFFSET = 9_011
_CONTACT_NAME_DRAWS = 50


def work_geography(
    df: pd.DataFrame,
    stores: pd.DataFrame,
    country_by_geo: dict[int, str] | None,
) -> np.ndarray:
    """GeographyKey of the city where each employee works.

    Store employees work at their store. The others have no GeographyKey of their
    own: they are placed in the main city of the country with the most stores in
    their district, their region or, for the head office, the whole company.
    """
    countries = country_by_geo or {}

    def main_city(geo_keys: pd.Series) -> int:
        counts = geo_keys.astype(np.int64).value_counts()
        by_country: dict[str, int] = {}
        for geo, n in counts.items():
            name = str(countries.get(int(geo), ""))
            by_country[name] = by_country.get(name, 0) + int(n)
        top = min(by_country, key=lambda c: (-by_country[c], c))
        return min(
            (int(g) for g in counts.index if str(countries.get(int(g), "")) == top),
            key=lambda g: (-int(counts[g]), g),
        )

    by_district = {int(k): main_city(g) for k, g in stores.groupby("DistrictId")["GeographyKey"]}
    by_region = {int(k): main_city(g) for k, g in stores.groupby("RegionId")["GeographyKey"]}
    head_office = main_city(stores["GeographyKey"])

    def place(geo, district, region) -> int:
        if pd.notna(geo):
            return int(geo)
        if pd.notna(district):
            return by_district[int(district)]
        return by_region[int(region)] if pd.notna(region) else head_office

    return np.array([
        place(*row) for row in zip(df["GeographyKey"], df["DistrictId"], df["RegionId"])
    ], dtype=np.int64)


def relative_names(
    df: pd.DataFrame,
    rng: np.random.Generator,
    people_pools,
    seed: int,
) -> np.ndarray:
    """Full name of each employee's emergency contact.

    For most married people that is their partner, who shares their last name as
    often as is usual in their country. For the others it is a relative, most of
    whom have the same last name. Nobody's contact has their own full name.
    """
    n = len(df)
    country = df["_Country"].to_numpy(dtype=object)
    own_gender = df["Gender"].astype(str).to_numpy()
    partner = (df["MaritalStatus"].astype(str).to_numpy() == "M") & (
        rng.random(n) < EMPLOYEE_CONTACT_PARTNER_RATE
    )
    other = np.where(own_gender == "Male", "Female", "Male")
    gender = np.where(
        partner, other, np.where(rng.random(n) < 0.5, "Male", "Female"),
    ).astype(object)
    region = df["_NameRegion"].to_numpy(dtype=object)
    keys = df["EmployeeKey"].to_numpy()

    def draw(rows: np.ndarray, attempt: int) -> tuple[np.ndarray, np.ndarray]:
        first, last, _ = assign_person_names(
            keys=keys[rows], region=region[rows], gender=gender[rows], is_org=None,
            pools=people_pools, seed=int(seed) + _CONTACT_SEED_OFFSET + 1_000_003 * attempt,
            country=country[rows],
        )
        return first, last

    first, last = draw(np.arange(n), 0)
    same_name = rng.random(n) < np.where(
        partner,
        [CUSTOMER_SHARED_LAST_NAME_RATE_BY_COUNTRY.get(c, CUSTOMER_SHARED_LAST_NAME_RATE)
         for c in country],
        EMPLOYEE_CONTACT_RELATIVE_SAME_NAME_RATE,
    )
    own_last = df["LastName"].astype(str).to_numpy(dtype=object)
    last = np.array([
        fit_last_name(mine, g) if same else theirs
        for theirs, mine, g, same in zip(last, own_last, gender, same_name)
    ], dtype=object)
    own_first = df["FirstName"].astype(str).to_numpy(dtype=object)
    first = np.array(first, dtype=object)
    for attempt in range(1, _CONTACT_NAME_DRAWS):
        own_name = np.flatnonzero((first == own_first) & (last == own_last))
        if not own_name.size:
            break
        first[own_name] = draw(own_name, attempt)[0]
    return first + " " + last


def _apply_deterministic_names(
    df: pd.DataFrame,
    seed: int,
    *,
    people_pools,
    work_geo: np.ndarray,
    iso_by_geo: dict[int, str] | None = None,
    country_by_geo: dict[int, str] | None = None,
    store_manager_genders: dict[int, str] | None = None,
    default_region: str = "US",
) -> None:
    """
    Stable names per EmployeeKey using shared name pools.

    Assigns deterministic Gender (Male/Female) and first/last/middle names that
    fit the country where the employee works. Also leaves the working columns
    ``_Country`` and ``_NameRegion`` for the HR step.
    """
    if people_pools is None:
        raise DimensionError(
            "people_pools is required for employee name generation. "
            "Ensure name pool CSV files exist under the configured people folder."
        )

    ek = df["EmployeeKey"].astype(np.int32).to_numpy()
    ek_u64 = ek.astype(np.uint64)

    # Deterministic Gender distribution based on hash. Employees are persons:
    # Gender is the readable label Male/Female (no Other, no single-char codes).
    p_female = EMPLOYEE_GENDER_PROBS["female"]
    h = hash_u64(ek_u64, int(seed), 9101)
    u = (h % np.uint64(10_000)).astype(np.float64) / 10_000.0
    gender_label = np.where(u < p_female, "Female", "Male").astype(object)
    if store_manager_genders:
        # Stores picked the manager's name, so the gender behind it comes along.
        for i in np.flatnonzero(df["Title"].astype(str).to_numpy() == "Store Manager"):
            gender_label[i] = store_manager_genders.get(int(df["StoreKey"].iloc[i]), gender_label[i])
    df["Gender"] = gender_label

    country = np.array([str((country_by_geo or {}).get(int(g), "")) for g in work_geo], dtype=object)
    region = np.array([
        region_from_iso_code(iso, default_region) if iso else default_region
        for iso in ((iso_by_geo or {}).get(int(g), "") for g in work_geo)
    ], dtype=object)
    df["_Country"] = country
    df["_NameRegion"] = region

    first, last, mid = assign_person_names(
        keys=ek,
        region=region,
        gender=gender_label,
        is_org=np.zeros(len(df), dtype=bool),
        pools=people_pools,
        seed=int(seed) + _NAME_SEED_OFFSET,
        include_middle=True,
        default_region=default_region,
        country=country,
    )

    df["FirstName"] = pd.Series(first, dtype="object").astype(str)
    df["LastName"] = pd.Series(last, dtype="object").astype(str)
    df["MiddleName"] = pd.Series(mid, dtype="object").astype(str)
    df["EmployeeName"] = df["FirstName"] + " " + df["LastName"]
