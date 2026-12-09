"""SCD Type 2 — Life Event Engine for customer dimension."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import info
from src.utils.config_helpers import region_from_iso_code
from src.defaults import (
    SCD2_END_OF_TIME,
    CUSTOMER_FIRST_CHILD_AGE as FIRST_CHILD_AGE,
    CUSTOMER_YEARS_PER_CHILD as YEARS_PER_CHILD,
    CUSTOMER_INCOME_MAX as INCOME_MAX,
    CUSTOMER_INCOME_ROUND_TO as INCOME_ROUND_TO,
    CUSTOMER_LAST_BIRTH_AGE as LAST_BIRTH_AGE,
    CUSTOMER_LAST_MARRIAGE_AGE as LAST_MARRIAGE_AGE,
    CUSTOMER_LATE_DIVORCE_AGE as LATE_DIVORCE_AGE,
    CUSTOMER_NO_CAREER_OCCUPATIONS as NO_CAREER_OCCUPATIONS,
    CUSTOMER_MAX_CHILDREN as MAX_CHILDREN,
    CUSTOMER_INCOME_GROUP_EDGES as INCOME_GROUP_EDGES,
    CUSTOMER_INCOME_GROUP_LABELS as INCOME_GROUP_LABELS,
    CUSTOMER_CITY_LATLON_JITTER as _CITY_LATLON_JITTER,
)
from src.dimensions.customers.helpers import generate_street_lines, postal_code_for_country


def _income_to_group(income: float) -> str:
    """Map a yearly income value to its income group label."""
    idx = int(np.searchsorted(INCOME_GROUP_EDGES, income))
    return str(INCOME_GROUP_LABELS[min(idx, len(INCOME_GROUP_LABELS) - 1)])


def set_income(state: dict, income: float) -> None:
    """Store a changed income, rounded like the generated ones."""
    income = int(round(min(income, INCOME_MAX) / INCOME_ROUND_TO) * INCOME_ROUND_TO)
    state["YearlyIncome"] = income
    state["IncomeGroup"] = _income_to_group(income)


def children_that_fit(age):
    """Most children for a person (or an array of people) of this age."""
    return np.clip((age - FIRST_CHILD_AGE) // YEARS_PER_CHILD, 0, MAX_CHILDREN)


def can_have_child(gender, age, children: int) -> bool:
    """Whether a person of this gender and age can have another child.

    An ``age`` of None skips the age limits.
    """
    if age is None:
        return children < MAX_CHILDREN
    return children < children_that_fit(age) and age <= LAST_BIRTH_AGE.get(gender, min(LAST_BIRTH_AGE.values()))


def _available_events(state: dict, tier_keys: np.ndarray, age: int | None = None) -> list:
    """Return list of (event_name, weight) tuples based on current state.

    ``age`` is the customer's age on the day of the event; None skips age limits.
    """
    events = []
    ms = state.get("MaritalStatus")
    ho = state.get("HomeOwnership")
    nc = int(state.get("NumberOfChildren") or 0)
    tier = int(state.get("LoyaltyTierKey") or 0)

    dependent = state.get("HouseholdRole") == "Dependent"

    # Career growth — for people in work, below the top income
    if (state.get("_Occupation") not in NO_CAREER_OCCUPATIONS
            and int(state.get("YearlyIncome") or 0) < INCOME_MAX):
        events.append(("career_growth", 0.30))

    # Marriage — if single or divorced
    if ms in ("Single", "Divorced") and (age is None or age <= LAST_MARRIAGE_AGE):
        events.append(("marriage", 0.20))

    # Family growth — if married, of child-bearing age, and room for more children
    if ms == "Married" and can_have_child(state.get("Gender"), age, nc):
        events.append(("family_growth", 0.15))

    # Home purchase — renters and mortgage holders can transition to outright
    # ownership. Grown children do not buy their parents' home.
    if ho in ("Rent", "Mortgage") and not dependent:
        events.append(("home_purchase", 0.10))

    # Relocation — always available
    events.append(("relocation", 0.10))

    # Divorce — if married
    if ms == "Married":
        events.append(("divorce", 0.05 if age is None or age < LATE_DIVORCE_AGE else 0.01))

    # Tier upgrade — if not at max tier
    if len(tier_keys) > 0 and tier < int(tier_keys[-1]):
        events.append(("tier_upgrade", 0.15))

    return events


def _resolve_geo(gk, geo_lookup, _geo_cache: dict = None):
    """Return (country, city, state, region, lat, lon) for a GeographyKey.

    Prefers the pre-built dict cache, then a dict-shaped geo_lookup, then a
    DataFrame-indexed geo_lookup. Returns ("", "Unknown", "Unknown", None, None,
    None) on miss; region is None when the cache predates ISOCode and lat/lon are
    None when it predates coordinates.
    """
    cache = _geo_cache if _geo_cache is not None else (
        geo_lookup if isinstance(geo_lookup, dict) else None
    )
    if cache is not None:
        entry = cache.get(gk)
        if entry is None:
            return ("", "Unknown", "Unknown", None, None, None)
        country, city, st = entry[0], entry[1], entry[2]
        region = entry[3] if len(entry) >= 4 else None
        lat = entry[4] if len(entry) >= 5 else None
        lon = entry[5] if len(entry) >= 6 else None
        return (country, city, st, region, lat, lon)
    # DataFrame fallback (legacy)
    if hasattr(geo_lookup, "index") and gk in geo_lookup.index:
        row = geo_lookup.loc[gk]
        lat = float(row["Latitude"]) if "Latitude" in geo_lookup.columns else None
        lon = float(row["Longitude"]) if "Longitude" in geo_lookup.columns else None
        return (str(row["Country"]), str(row["City"]), str(row["State"]), None, lat, lon)
    return ("", "Unknown", "Unknown", None, None, None)


def _relocate(rng: np.random.Generator, state: dict,
              geo_keys: np.ndarray, geo_lookup, _geo_cache: dict = None,
              region_pools: dict = None) -> None:
    """Change GeographyKey and regenerate address columns to match.

    HomeAddress always changes on relocation.  WorkAddress only changes
    when the customer moves to a different country (cross-country
    relocation implies a job change; within the same country, the old
    workplace is still reachable). Addresses are street-line only — City/State
    come from GeographyKey.

    geo_lookup can be a pd.DataFrame (legacy) or a dict (fast path).
    _geo_cache is an optional pre-built dict
        {GeographyKey: (Country, City, State, region_code, lat, lon)}.
    region_pools is an optional dict
        {region_code: (gk_array, weights_array)} — when present, the new
        GeographyKey is sampled from the customer's current region with
        population weights (matches initial-assignment behavior); else falls
        back to uniform sampling over all geo_keys.
    """
    old_gk = state.get("GeographyKey")
    old_country, _, _, old_region, _, _ = _resolve_geo(old_gk, geo_lookup, _geo_cache)

    if region_pools and old_region in region_pools:
        pool_keys, pool_weights = region_pools[old_region]
        new_gk = int(rng.choice(pool_keys, p=pool_weights))
    else:
        new_gk = int(rng.choice(geo_keys))
    state["GeographyKey"] = new_gk

    new_country, _city, _st, _new_region, new_lat, new_lon = _resolve_geo(
        new_gk, geo_lookup, _geo_cache,
    )
    cross_country = old_country != new_country

    # A new home is never the old one, not even by chance.
    old_home = state.get("HomeAddress")
    while state.get("HomeAddress") == old_home:
        state["HomeAddress"] = str(generate_street_lines(rng, 1, "home")[0])
    if cross_country:
        state["WorkAddress"] = str(generate_street_lines(rng, 1, "work")[0])

    # A grown child who moves out rents a home of their own.
    if state.get("HouseholdRole") == "Dependent":
        state["HouseholdRole"] = "Head"
        state["HomeOwnership"] = "Rent"

    # Lat/Lon: anchor on the new city's real centroid (+ small jitter) when the
    # cache carries coordinates; legacy caches without them leave lat/lon as-is.
    if new_lat is not None and new_lon is not None:
        state["Latitude"] = round(
            float(new_lat + rng.uniform(-_CITY_LATLON_JITTER, _CITY_LATLON_JITTER)), 4
        )
        state["Longitude"] = round(
            float(new_lon + rng.uniform(-_CITY_LATLON_JITTER, _CITY_LATLON_JITTER)), 4
        )

    # Postal code in the new country's real format.
    state["PostalCode"] = postal_code_for_country(rng, new_country)


def _apply_life_event(
    rng: np.random.Generator,
    state: dict,
    event: str,
    geo_keys: np.ndarray,
    tier_keys: np.ndarray,
    geo_lookup,
    *,
    _geo_cache: dict = None,
    region_pools: dict = None,
) -> None:
    """Apply a life event to the customer state dict (mutates in place)."""

    if event == "career_growth":
        set_income(state, int(state.get("YearlyIncome") or 0) * (1 + rng.uniform(0.12, 0.35)))
        # 30% chance of tier upgrade alongside career growth
        if rng.random() < 0.30 and len(tier_keys) > 0:
            current_idx = int(np.searchsorted(tier_keys, state["LoyaltyTierKey"]))
            if current_idx < len(tier_keys) - 1:
                state["LoyaltyTierKey"] = int(tier_keys[current_idx + 1])

    elif event == "marriage":
        state["MaritalStatus"] = "Married"
        # 30% chance of relocation with marriage; a grown child always leaves home
        if rng.random() < 0.30 or state.get("HouseholdRole") == "Dependent":
            _relocate(rng, state, geo_keys, geo_lookup,
                      _geo_cache=_geo_cache, region_pools=region_pools)

    elif event == "family_growth":
        nc = int(state.get("NumberOfChildren") or 0)
        state["NumberOfChildren"] = nc + 1
        # 40% chance of buying home when having kids
        if state.get("HomeOwnership") in ("Rent", "Mortgage") and rng.random() < 0.40:
            state["HomeOwnership"] = "Own"
        # 20% chance of relocation
        if rng.random() < 0.20:
            _relocate(rng, state, geo_keys, geo_lookup,
                      _geo_cache=_geo_cache, region_pools=region_pools)

    elif event == "home_purchase":
        state["HomeOwnership"] = "Own"

    elif event == "relocation":
        _relocate(rng, state, geo_keys, geo_lookup,
                  _geo_cache=_geo_cache, region_pools=region_pools)

    elif event == "divorce":
        state["MaritalStatus"] = "Divorced"
        # 50% chance income decreases
        if rng.random() < 0.50:
            set_income(state, int(state.get("YearlyIncome") or 0) * rng.uniform(0.75, 0.90))
        # The other partner stays in the home; most people who leave one rent
        _relocate(rng, state, geo_keys, geo_lookup,
                  _geo_cache=_geo_cache, region_pools=region_pools)
        if state.get("HomeOwnership") in ("Own", "Mortgage") and rng.random() < 0.70:
            state["HomeOwnership"] = "Rent"

    elif event == "tier_upgrade":
        if len(tier_keys) > 0:
            current_idx = int(np.searchsorted(tier_keys, state["LoyaltyTierKey"]))
            if current_idx < len(tier_keys) - 1:
                state["LoyaltyTierKey"] = int(tier_keys[current_idx + 1])


def _vectorize_iso_to_region(iso_arr: np.ndarray) -> np.ndarray:
    """Map an ISO-code array to region codes, memoizing the per-unique lookup.

    region_from_iso_code is a chained-if over sets — fast per call but called
    Python-side. Memoize across the unique values so a 7K-row geography only
    does ~30 lookups instead of 7K.
    """
    uniq = pd.unique(iso_arr)
    table = {c: region_from_iso_code(c) for c in uniq}
    return np.array([table[c] for c in iso_arr], dtype=object)


def _build_geo_cache(geo_lookup) -> dict:
    """Build {GeographyKey: (Country, City, State, region_code, lat, lon)} cache.

    region_code is derived from ISOCode via region_from_iso_code so the cache
    covers every country in the geography dim; lat/lon are the city centroids
    used by relocation. Falls back to shorter tuples when geo_lookup lacks
    ISOCode / coordinates (legacy callers); _resolve_geo tolerates short tuples.
    """
    if isinstance(geo_lookup, dict):
        return geo_lookup
    if not isinstance(geo_lookup, pd.DataFrame) or geo_lookup.empty:
        return {}

    keys = geo_lookup.index.to_numpy()
    country = geo_lookup["Country"].astype(str).to_numpy()
    city = geo_lookup["City"].astype(str).to_numpy()
    state = geo_lookup["State"].astype(str).to_numpy()
    if "ISOCode" not in geo_lookup.columns:
        return dict(zip(keys, zip(country, city, state)))

    region = _vectorize_iso_to_region(geo_lookup["ISOCode"].astype(str).to_numpy())
    if "Latitude" in geo_lookup.columns and "Longitude" in geo_lookup.columns:
        lat = geo_lookup["Latitude"].to_numpy(dtype="float64")
        lon = geo_lookup["Longitude"].to_numpy(dtype="float64")
        return dict(zip(keys, zip(country, city, state, region, lat, lon)))
    return dict(zip(keys, zip(country, city, state, region)))


def _build_region_pools(geography: pd.DataFrame) -> dict:
    """Build {region_code: (gk_array, normalized_pop_weights)} for relocation.

    Used both for the initial customer→geography assignment and for SCD2
    relocations so the two paths can never drift. Returns an empty dict if
    geography lacks ISOCode (caller should fall back to uniform sampling).
    """
    pools: dict = {}
    if not isinstance(geography, pd.DataFrame) or geography.empty:
        return pools
    if "ISOCode" not in geography.columns or "GeographyKey" not in geography.columns:
        return pools

    gk_arr = geography["GeographyKey"].to_numpy()
    iso_arr = geography["ISOCode"].astype(str).to_numpy()
    if "Population" in geography.columns:
        pop_arr = geography["Population"].to_numpy(dtype=np.float64)
    else:
        pop_arr = np.ones(len(geography), dtype=np.float64)
    pop_arr = np.maximum(pop_arr, 1.0)

    region_arr = _vectorize_iso_to_region(iso_arr)
    for rc in np.unique(region_arr):
        mask = region_arr == rc
        keys = gk_arr[mask]
        weights = pop_arr[mask]
        weights = weights / weights.sum()
        pools[str(rc)] = (keys, weights)
    return pools


def _event_offsets(rng: np.random.Generator, n_events: int, max_offset: int) -> np.ndarray:
    """Strictly-increasing day offsets for a customer's SCD2 life events.

    Offsets are drawn in ``[90, max_offset)``, spaced >= 60 days apart, then
    de-duplicated. The spacing clamp (`min(prev+60, max_offset-1)`) can leave
    consecutive offsets *equal* when the draws cluster near ``max_offset``; equal
    offsets would chain two versions sharing an EffectiveStartDate, producing a
    version row with EffectiveEndDate < EffectiveStartDate (CUST-SCD2-1). Returning
    only strictly-increasing offsets (possibly fewer than ``n_events``) guarantees
    every emitted interval has end >= start.
    """
    offsets = np.sort(rng.integers(90, max_offset, size=n_events))
    for i in range(1, len(offsets)):
        if offsets[i] - offsets[i - 1] < 60:
            offsets[i] = min(offsets[i - 1] + 60, max_offset - 1)
    return np.unique(offsets)


def expand_changed_customers(
    rng: np.random.Generator,
    changed_df: pd.DataFrame,
    max_versions: int,
    geo_keys: np.ndarray,
    tier_keys: np.ndarray,
    end_date: pd.Timestamp,
    geo_lookup,
    region_pools: dict = None,
    data_start: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Expand pre-selected changed customers with SCD2 version rows.

    Unlike generate_scd2_versions, this does NOT perform random selection —
    all rows in changed_df are expanded.  The caller is responsible for
    selecting which customers to change.

    ``data_start`` is the first day of the data. History is recorded from then
    on: customers who joined earlier have no life events before it.

    Life events also stop at ``CustomerEndDate``: a customer who left gets no
    new versions afterwards, since no fact can be dated after that day.

    Returns a DataFrame containing all version rows (including originals).
    """
    _geo_cache = _build_geo_cache(geo_lookup)

    # Pre-allocate with estimated capacity
    new_rows = []
    _est_rows = int(len(changed_df) * 2.5)
    if _est_rows > 0:
        new_rows = [None] * _est_rows
    _row_count = 0

    _col_names = changed_df.columns.tolist()
    _col_arrays = {col: changed_df[col].to_numpy() for col in _col_names}
    _n_changed = len(changed_df)

    _eff_start_raw = _col_arrays.get("EffectiveStartDate")
    if _eff_start_raw is not None:
        _eff_start_ts = pd.to_datetime(pd.Series(_eff_start_raw))
        if data_start is not None:
            _eff_start_ts = _eff_start_ts.clip(lower=pd.Timestamp(data_start))
        _eff_start_days = _eff_start_ts.values.astype("datetime64[D]").astype("int64")
        _eff_start_np = _eff_start_ts.to_numpy()
    else:
        _eff_start_days = None
        _eff_start_np = None
    _end_date_days = np.datetime64(end_date, "D").astype("int64")
    # Last day of each customer's life: CustomerEndDate when set, else the data end.
    _life_end_days = np.full(_n_changed, _end_date_days, dtype="int64")
    if "CustomerEndDate" in _col_arrays:
        _cust_end = pd.to_datetime(pd.Series(_col_arrays["CustomerEndDate"]))
        _has_end = _cust_end.notna().to_numpy()
        _end_days = _cust_end.to_numpy().astype("datetime64[D]").astype("int64")
        _life_end_days[_has_end] = np.minimum(_end_days[_has_end], _end_date_days)
    _birth = pd.DatetimeIndex(pd.to_datetime(_col_arrays["DOB"])) if "DOB" in _col_arrays else None

    for _ri in range(_n_changed):
        row_dict = {col: _col_arrays[col][_ri] for col in _col_names}

        n_events = int(rng.integers(1, max_versions))

        if _eff_start_days is not None:
            total_days = int(_life_end_days[_ri] - _eff_start_days[_ri])
            cust_start = pd.Timestamp(_eff_start_np[_ri])
        else:
            cust_start = pd.Timestamp(row_dict["EffectiveStartDate"])
            total_days = int(_life_end_days[_ri]
                             - np.datetime64(cust_start, "D").astype("int64"))

        if total_days <= 90:
            if _row_count < len(new_rows):
                new_rows[_row_count] = row_dict
            else:
                new_rows.append(row_dict)
            _row_count += 1
            continue

        n_events = min(n_events, (total_days - 90) // 90)
        if n_events <= 0:
            if _row_count < len(new_rows):
                new_rows[_row_count] = row_dict
            else:
                new_rows.append(row_dict)
            _row_count += 1
            continue

        max_offset = max(91, total_days - 90)
        offsets = _event_offsets(rng, n_events, max_offset)
        _offset_td = offsets.astype("timedelta64[D]")
        event_dates = np.datetime64(cust_start, "D") + _offset_td

        current_state = dict(row_dict)
        _one_day = np.timedelta64(1, "D")

        for i in range(len(event_dates)):
            event_date_np = event_dates[i]
            event_date = pd.Timestamp(event_date_np)
            current_state["EffectiveEndDate"] = event_date_np - _one_day
            current_state["IsCurrent"] = False
            if _row_count < len(new_rows):
                new_rows[_row_count] = dict(current_state)
            else:
                new_rows.append(dict(current_state))
            _row_count += 1

            new_state = dict(current_state)
            new_state["VersionNumber"] = np.int32(i + 2)
            new_state["EffectiveStartDate"] = event_date
            new_state["EffectiveEndDate"] = SCD2_END_OF_TIME
            new_state["IsCurrent"] = True

            age = None
            if _birth is not None:
                born = _birth[_ri]
                age = event_date.year - born.year - ((event_date.month, event_date.day) < (born.month, born.day))
            available = _available_events(new_state, tier_keys, age)
            if not available:
                break
            event_names, weights = zip(*available)
            weights_arr = np.asarray(weights, dtype="float64")
            weights_arr = weights_arr / weights_arr.sum()
            chosen = event_names[int(rng.choice(len(event_names), p=weights_arr))]
            _apply_life_event(rng, new_state, chosen, geo_keys, tier_keys,
                              geo_lookup, _geo_cache=_geo_cache,
                              region_pools=region_pools)

            current_state = new_state

        if _row_count < len(new_rows):
            new_rows[_row_count] = dict(current_state)
        else:
            new_rows.append(dict(current_state))
        _row_count += 1

    new_rows = new_rows[:_row_count]
    out = pd.DataFrame(new_rows)
    # Mixing pd.Timestamp (SCD2_END_OF_TIME on current rows) and np.datetime64
    # (event_date_np - 1 day on closed rows) leaves these columns as dtype=object,
    # which pyarrow refuses to write. Normalize to datetime64[ns].
    for _dt_col in ("EffectiveStartDate", "EffectiveEndDate"):
        if _dt_col in out.columns:
            out[_dt_col] = pd.to_datetime(out[_dt_col])
    return out


def generate_scd2_versions(
    rng: np.random.Generator,
    base_df: pd.DataFrame,
    cust_cfg,
    geo_keys: np.ndarray,
    tier_keys: np.ndarray,
    end_date: pd.Timestamp,
    geo_lookup: pd.DataFrame,
    region_pools: dict = None,
    data_start: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """
    Expand customer rows with SCD Type 2 version history.

    Selects a fraction of individual customers (change_rate), then delegates
    to expand_changed_customers() for the per-row life event simulation.
    """
    max_versions = int(getattr(cust_cfg, "max_versions", 4))

    # max_versions <= 1 means "no extra versions": skip expansion entirely (mirrors
    # products/scd2.py). base_df already carries EffectiveStartDate/EffectiveEndDate/
    # IsCurrent as a single current version, so it is returned as-is. Also avoids
    # rng.integers(1, max_versions) raising ValueError when max_versions == 1.
    if max_versions <= 1 or float(getattr(cust_cfg, "change_rate", 0.15)) <= 0:
        return base_df

    change_rate = float(getattr(cust_cfg, "change_rate", 0.15))
    person_mask = base_df["CustomerType"] == "Individual"
    person_ids = base_df.loc[person_mask, "CustomerID"].to_numpy()

    if len(person_ids) == 0:
        return base_df

    n_change = max(1, int(len(person_ids) * change_rate))
    n_change = min(n_change, len(person_ids))
    change_id_set = set(
        rng.choice(person_ids, size=n_change, replace=False).tolist()
    )

    _change_mask = base_df["CustomerID"].isin(change_id_set)
    unchanged_df = base_df[~_change_mask]
    changed_df = base_df[_change_mask]

    expanded_rows_df = expand_changed_customers(
        rng=rng,
        changed_df=changed_df,
        max_versions=max_versions,
        geo_keys=geo_keys,
        tier_keys=tier_keys,
        end_date=end_date,
        geo_lookup=geo_lookup,
        region_pools=region_pools,
        data_start=data_start,
    )

    expanded_df = pd.concat(
        [unchanged_df, expanded_rows_df],
        ignore_index=True,
    )

    expanded_df["CustomerKey"] = np.arange(1, len(expanded_df) + 1, dtype="int64")

    n_total = len(expanded_df)
    n_base = len(base_df)
    n_versions = n_total - n_base
    info(f"SCD2: {n_change} customers expanded, {n_versions} version rows added ({n_total} total)")

    return expanded_df
