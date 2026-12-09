"""Employee-dimension assembly steps: resolve the store hierarchy, build the
org/store/staff/online rows, assign employment type, FTE and hire/termination
dates, then finalize names and integer casts. Each step mutates or returns the
employee frame; the RNG draw order matches the original monolith."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.logging_utils import warn
from src.utils.config_helpers import int_or
from src.defaults import (
    EMPLOYEE_PART_TIME_RATE_BY_ROLE,
    EMPLOYEE_PART_TIME_FTE_VALUES,
    EMPLOYEE_OPENING_TEAM_LEAD_DAYS,
    EMPLOYEE_RETENTION_ROOM,
    EMPLOYEE_TENURE_MAX_YEARS,
    EMPLOYEE_TENURE_MEAN_YEARS,
    ONLINE_SALES_REP_ROLE,
    MID_WINDOW_MANAGER_LEAD_MIN_DAYS,
    MID_WINDOW_MANAGER_LEAD_MAX_DAYS,
    MID_WINDOW_STAFF_RAMP_DAYS,
    STORE_CLOSE_TRANSFER_SHARE_BY_REASON,
    is_online_store_key,
)
from src.dimensions.employees.names import _apply_deterministic_names
from src.dimensions.employees.hr import _assert_identity_keys


_STAFF_TITLES = np.array(
    ["Sales Associate", "Cashier", "Stock Associate", "Customer Support", "Fulfillment Associate"],
    dtype=object,
)
_STAFF_TITLES_P = np.array([0.35, 0.25, 0.20, 0.10, 0.10], dtype=float)

# Validate at import time (per CLAUDE.md gotcha #10)
assert abs(float(_STAFF_TITLES_P.sum()) - 1.0) < 1e-9, (
    f"_STAFF_TITLES_P must sum to 1.0, got {_STAFF_TITLES_P.sum()}"
)


def resolve_store_hierarchy(stores, n_stores):
    # ----- Hierarchy: stores.parquet is the single source of truth -----
    # Prefer the structured StoreDistrictId/StoreRegionId int columns. The
    # display strings ("District 12") are renderings of those ids — reading the
    # ids avoids reverse-parsing a string we ourselves formatted. The regex
    # reparse remains only as a fallback for stores parquet written before the
    # id columns existed.
    has_hierarchy_ids = (
        "StoreDistrictId" in stores.columns and "StoreRegionId" in stores.columns
    )
    has_hierarchy_strings = (
        "StoreDistrict" in stores.columns and "StoreRegion" in stores.columns
    )

    if has_hierarchy_ids:
        district_id = stores["StoreDistrictId"].astype(np.int32).to_numpy()
        region_id = stores["StoreRegionId"].astype(np.int32).to_numpy()
        stores = stores.drop(
            columns=["StoreDistrictId", "StoreRegionId",
                     "StoreDistrict", "StoreRegion", "StoreZone"],
            errors="ignore",
        )
    elif has_hierarchy_strings:
        district_id = (
            stores["StoreDistrict"].astype(str)
            .str.extract(r"(\d+)", expand=False)
            .astype(np.int32)
            .to_numpy()
        )
        region_id = (
            stores["StoreRegion"].astype(str)
            .str.extract(r"(\d+)", expand=False)
            .astype(np.int32)
            .to_numpy()
        )
        stores = stores.drop(
            columns=["StoreDistrict", "StoreRegion", "StoreZone"],
            errors="ignore",
        )
    else:
        # Legacy fallback: compute hierarchy when stores.parquet lacks columns
        warn(
            "stores.parquet missing StoreDistrict/StoreRegion columns; "
            "computing employee hierarchy independently. "
            "This may produce inconsistent hierarchies. "
            "Run --regen-dimensions all to fix."
        )
        sort_cols = []
        has_continent = "Continent" in stores.columns
        if has_continent:
            sort_cols.append("Continent")
        if "Country" in stores.columns:
            sort_cols.append("Country")
        sort_cols.append("StoreKey")
        stores = stores.sort_values(sort_cols).reset_index(drop=True)

        district_size = 10
        districts_per_region = 8

        if has_continent:
            district_id = np.zeros(n_stores, dtype=np.int32)
            next_did = 1
            for _, grp_idx in stores.groupby("Continent", sort=False):
                idx = grp_idx.index.to_numpy()
                n_grp = len(idx)
                local_did = np.arange(n_grp) // district_size
                district_id[idx] = (local_did + next_did).astype(np.int32)
                next_did += int(local_did.max()) + 1
        else:
            district_id = (np.arange(n_stores) // district_size + 1).astype(np.int32)

        region_id = ((district_id - 1) // districts_per_region + 1).astype(np.int32)
        stores = stores.drop(columns=["Continent", "Country"], errors="ignore")

    stores["DistrictId"] = district_id
    stores["RegionId"] = region_id
    return stores, district_id, region_id


def _assign_surrogate_keys(df: pd.DataFrame) -> None:
    """Assign opaque, sequential ``EmployeeKey`` surrogates (1..N in build order)
    and wire ``ParentEmployeeKey`` from the org columns.

    The surrogate is just row position — no tier/home-store meaning is encoded in
    the key. Parents are resolved by natural identity from columns that are built
    before their children: district -> its region (RegionId), store manager /
    online rep -> its district (DistrictId), staff -> its store manager (StoreKey).
    The CEO has no parent. This replaces the old EmployeeKey band arithmetic.
    """
    n = len(df)
    df["EmployeeKey"] = np.arange(1, n + 1, dtype=np.int32)
    if n == 0:
        df["ParentEmployeeKey"] = pd.array([], dtype="Int32")
        return

    org = pd.to_numeric(df["OrgLevel"], errors="coerce").fillna(0).astype(np.int32).to_numpy()
    ek = df["EmployeeKey"].to_numpy()

    def _identity_map(mask, id_col: str) -> dict[int, int]:
        sub = df.loc[mask]
        ids = pd.to_numeric(sub[id_col], errors="coerce").fillna(0).astype(np.int64).to_numpy()
        return {int(i): int(k) for i, k in zip(ids, sub["EmployeeKey"].to_numpy())}

    ceo_key = int(ek[org == 1][0]) if (org == 1).any() else 0
    vp_key = int(ek[org == 2][0]) if (org == 2).any() else 0
    region_key = _identity_map(df["OrgUnitType"] == "Region", "RegionId")
    district_key = _identity_map(df["OrgUnitType"] == "District", "DistrictId")
    store_mgr_key = _identity_map(df["Title"].astype(str) == "Store Manager", "StoreKey")

    rid = pd.to_numeric(df["RegionId"], errors="coerce").fillna(0).astype(np.int64).to_numpy()
    did = pd.to_numeric(df["DistrictId"], errors="coerce").fillna(0).astype(np.int64).to_numpy()
    sk = pd.to_numeric(df["StoreKey"], errors="coerce").fillna(0).astype(np.int64).to_numpy()

    parent = np.zeros(n, dtype=np.int64)
    parent[org == 2] = ceo_key
    parent[org == 3] = vp_key
    m4 = org == 4
    parent[m4] = [region_key.get(int(r), 0) for r in rid[m4]]
    m5 = org == 5
    parent[m5] = [district_key.get(int(d), 0) for d in did[m5]]
    m6 = org == 6
    parent[m6] = [store_mgr_key.get(int(s), 0) for s in sk[m6]]

    parent_series = pd.Series(parent, index=df.index).astype("Int32")
    parent_series[org == 1] = pd.NA
    df["ParentEmployeeKey"] = parent_series


def build_employee_rows(
    stores,
    rng,
    *,
    district_id,
    region_id,
    primary_sales_role,
    min_primary_sales_per_store,
):
    # ---------------------------------------------------------------
    # Build corporate / region / district tiers (small — loop is fine).
    # EmployeeKey/ParentEmployeeKey are opaque surrogates assigned after concat
    # (see _assign_surrogate_keys); tiers carry only their natural org identity
    # (OrgLevel/OrgUnitType/Region/District/Store) here.
    # ---------------------------------------------------------------
    rows: list[dict] = []

    rows.append(dict(
        EmployeeName="",
        Title="Chief Executive Officer",
        OrgLevel=np.int32(1),
        OrgUnitType="Corporate",
        RegionId=pd.NA, DistrictId=pd.NA,
        StoreKey=pd.NA, GeographyKey=pd.NA,
    ))
    rows.append(dict(
        EmployeeName="",
        Title="VP Operations",
        OrgLevel=np.int32(2),
        OrgUnitType="Corporate",
        RegionId=pd.NA, DistrictId=pd.NA,
        StoreKey=pd.NA, GeographyKey=pd.NA,
    ))

    unique_regions = np.unique(region_id)
    for rid in unique_regions:
        rows.append(dict(
            EmployeeName="",
            Title="Regional Manager",
            OrgLevel=np.int32(3),
            OrgUnitType="Region",
            RegionId=np.int32(rid),
            DistrictId=pd.NA,
            StoreKey=pd.NA, GeographyKey=pd.NA,
        ))

    # Build district → region mapping from actual store data
    district_to_region = dict(zip(district_id.tolist(), region_id.tolist()))

    unique_districts = np.unique(district_id)
    for did in unique_districts:
        rid = int(district_to_region[int(did)])
        rows.append(dict(
            EmployeeName="",
            Title="District Manager",
            OrgLevel=np.int32(4),
            OrgUnitType="District",
            RegionId=np.int32(rid),
            DistrictId=np.int32(did),
            StoreKey=pd.NA, GeographyKey=pd.NA,
        ))

    corporate_df = pd.DataFrame(rows)

    # ---------------------------------------------------------------
    # Store managers — vectorized (physical stores only)
    # ---------------------------------------------------------------
    sk_arr = stores["StoreKey"].to_numpy(dtype=np.int32)
    did_arr = stores["DistrictId"].to_numpy(dtype=np.int32)
    rid_arr = stores["RegionId"].to_numpy(dtype=np.int32)
    gk_arr = stores["GeographyKey"].to_numpy(dtype=np.int32)

    _is_online_store = is_online_store_key(sk_arr)
    _is_physical_store = ~_is_online_store

    # Physical store managers only — online stores have no manager
    _phys_idx = np.where(_is_physical_store)[0]
    mgr_df = pd.DataFrame({
        "EmployeeName": "",
        "Title": "Store Manager",
        "OrgLevel": np.int32(5),
        "OrgUnitType": "Store",
        "RegionId": rid_arr[_phys_idx],
        "DistrictId": did_arr[_phys_idx],
        "StoreKey": sk_arr[_phys_idx],
        "GeographyKey": gk_arr[_phys_idx],
    })

    # ---------------------------------------------------------------
    # Staff counts — read directly from Stores.EmployeeCount (single source of truth).
    # Subtract 1 for the store manager (already generated above).
    # Online stores get 0 staff here (their representative is generated separately).
    # ---------------------------------------------------------------
    n_physical = int(_is_physical_store.sum())
    if n_physical == 0:
        staff_counts = np.zeros(0, dtype=np.int64)
    else:
        emp_counts = stores.loc[_is_physical_store, "EmployeeCount"].fillna(0).astype(np.int64).to_numpy()
        # EmployeeCount includes the store manager, so subtract 1 for staff
        staff_counts = np.maximum(0, emp_counts - 1)

        # Last-resort backstop: every physical store must have >= 1 staff slot
        # so that at least one Sales Associate exists (the first k_ps staff are
        # forced to the primary sales role below). A store with only a manager
        # has no salesperson, and Sales emits EmployeeKey=-1 (orphan FK) for it.
        # The store generator floors physical EmployeeCount to
        # MIN_PHYSICAL_EMPLOYEE_COUNT, so this is a no-op for pipeline-generated
        # stores; it only fires when generate_employee_dimension is called on a
        # hand-built / legacy stores frame with EmployeeCount<=1. In that case
        # it prevents the hard -1 FK failure, but the forced extra associate
        # makes the roster exceed Stores.EmployeeCount (a soft count-mismatch
        # the SQL verifier flags) — regenerate stores to resolve it cleanly.
        _understaffed = staff_counts < 1
        if _understaffed.any():
            warn(
                f"{int(_understaffed.sum())} physical store(s) had no staff after "
                "reserving the manager; forcing 1 Sales Associate each to keep "
                "salesperson coverage (prevents EmployeeKey=-1 in Sales). "
                "Regenerate stores so EmployeeCount matches the roster."
            )
            staff_counts = np.maximum(staff_counts, 1)

    # ---------------------------------------------------------------
    # Staff rows — vectorized via np.repeat (physical stores only)
    # ---------------------------------------------------------------
    _phys_sk = sk_arr[_phys_idx]
    _phys_did = did_arr[_phys_idx]
    _phys_rid = rid_arr[_phys_idx]
    _phys_gk = gk_arr[_phys_idx]
    total_staff = int(staff_counts.sum())

    if total_staff > 0:
        store_indices = np.repeat(np.arange(n_physical), staff_counts)
        staff_sk = _phys_sk[store_indices]
        staff_did = _phys_did[store_indices]
        staff_rid = _phys_rid[store_indices]
        staff_gk = _phys_gk[store_indices]

        # Sample titles in bulk, then overwrite first k per store with primary sales role
        all_titles = rng.choice(_STAFF_TITLES, size=total_staff, p=_STAFF_TITLES_P).astype(object)
        ps_role = str(primary_sales_role or "Sales Associate")
        k_ps = max(1, int_or(min_primary_sales_per_store, 1))

        # Mark the first k_ps employees of each store as the primary sales role
        k_per_store = np.minimum(staff_counts, k_ps)
        shortfall_stores = int((staff_counts < k_ps).sum())
        if shortfall_stores > 0:
            warn(
                f"{shortfall_stores} store(s) have fewer staff than "
                f"min_primary_sales_per_store={k_ps}; they will have "
                f"fewer '{ps_role}' employees than requested."
            )
        k_total = int(k_per_store.sum())
        if k_total > 0:
            # Build mask of positions that should be primary sales role
            ps_mask = np.zeros(total_staff, dtype=bool)
            pos = 0
            for i in range(n_physical):
                sc = int(staff_counts[i])
                kk = int(k_per_store[i])
                if kk > 0:
                    ps_mask[pos:pos + kk] = True
                pos += sc
            all_titles[ps_mask] = ps_role

        staff_df = pd.DataFrame({
            "EmployeeName": "",
            "Title": pd.Series(all_titles, dtype="object"),
            "OrgLevel": np.int32(6),
            "OrgUnitType": "Store",
            "RegionId": staff_rid,
            "DistrictId": staff_did,
            "StoreKey": staff_sk,
            "GeographyKey": staff_gk,
        })
    else:
        staff_df = pd.DataFrame(
            columns=corporate_df.columns,
        ).iloc[:0]

    # ---------------------------------------------------------------
    # Online employees — exactly 1 per online store
    # ---------------------------------------------------------------
    _online_idx = np.where(_is_online_store)[0]
    if _online_idx.size > 0:
        _onl_sk = sk_arr[_online_idx]
        online_df = pd.DataFrame({
            "EmployeeName": "",
            "Title": ONLINE_SALES_REP_ROLE,
            "OrgLevel": np.int32(5),
            "OrgUnitType": "Store",
            "RegionId": rid_arr[_online_idx],
            "DistrictId": did_arr[_online_idx],
            "StoreKey": _onl_sk,
            "GeographyKey": gk_arr[_online_idx],
        })
    else:
        online_df = pd.DataFrame(columns=corporate_df.columns).iloc[:0]

    df = pd.concat([corporate_df, mgr_df, staff_df, online_df], ignore_index=True)
    _assign_surrogate_keys(df)
    return df


def assign_employment_dates_status(
    df,
    rng,
    *,
    primary_sales_role,
    global_start,
    global_end,
    store_opening_dates,
    store_closing_dates,
    store_close_reasons=None,
    retention_room=None,
):
    # ------------------------------------------------------------------
    # EmploymentType & FTE — determined at hire based on role
    # ------------------------------------------------------------------
    n_all = len(df)
    titles_np = df["Title"].astype(str).to_numpy()
    pt_prob = np.array(
        [EMPLOYEE_PART_TIME_RATE_BY_ROLE.get(t, 0.0) for t in titles_np],
        dtype=np.float64,
    )
    is_part_time = rng.random(n_all) < pt_prob
    df["EmploymentType"] = np.where(is_part_time, "Part-Time", "Full-Time").astype(object)
    n_pt = int(is_part_time.sum())
    fte = np.ones(n_all, dtype=np.float64)
    if n_pt > 0:
        fte[is_part_time] = rng.choice(EMPLOYEE_PART_TIME_FTE_VALUES, size=n_pt)
    df["FTE"] = fte

    # ------------------------------------------------------------------
    # Dates — hire/termination window assignment
    # ------------------------------------------------------------------
    n = len(df)
    ps_role_str = str(primary_sales_role or "Sales Associate")
    org_level = pd.to_numeric(df["OrgLevel"], errors="coerce").fillna(0).astype(np.int32)

    # Static model: everyone is hired before the data begins. How long before is
    # a draw by org level. A store's people cannot predate the store: whoever
    # would, belongs to the team that started in the days before it opened.
    level = org_level.to_numpy()
    mean_years = np.array([EMPLOYEE_TENURE_MEAN_YEARS.get(int(lv), 3.0) for lv in level])
    tenure_years = np.minimum(
        rng.exponential(1.0, size=n) * mean_years, EMPLOYEE_TENURE_MAX_YEARS,
    )
    start_day = np.datetime64(pd.Timestamp(global_start).normalize(), "D")
    hired = start_day - np.maximum(1, tenure_years * 365.25).astype(np.int64)
    lead_lo, lead_hi = EMPLOYEE_OPENING_TEAM_LEAD_DAYS
    lead = rng.integers(lead_lo, lead_hi + 1, size=n)
    mgr_lead = rng.integers(
        MID_WINDOW_MANAGER_LEAD_MIN_DAYS, MID_WINDOW_MANAGER_LEAD_MAX_DAYS + 1, size=n,
    )
    lead = np.where((df["Title"].astype(str) == "Store Manager").to_numpy(), mgr_lead, lead)
    if store_opening_dates:
        opened = pd.to_datetime(df["StoreKey"].map(
            lambda s: store_opening_dates.get(int(s)) if pd.notna(s) else None
        )).to_numpy("datetime64[D]")
        opening_team = ~np.isnat(opened) & (opened <= start_day) & (hired < opened)
        hired = np.where(opening_team, opened - lead, hired)
    hire_dates = pd.Series(hired.astype("datetime64[ns]"), index=df.index)

    # ------------------------------------------------------------------
    # Mid-window opening ramp — stores that open strictly after global_start
    # (only possible when allow_mid_window_openings shifts nothing) get a roster
    # that ramps up around opening day O instead of pre-existing: the manager
    # arrives a few weeks ahead, the sales role lands on O (keeps salesperson
    # coverage from the store's first month), and other staff trickle in over
    # [O, O + ramp]. The bridge clamps every start up to O, so managers/sales
    # show at O and other staff spread O..O+ramp. Inert (draws no RNG) when no
    # store opens mid-window. This overrides the hire dates drawn above.
    # ------------------------------------------------------------------
    if store_opening_dates:
        open_per_emp = pd.to_datetime(
            df["StoreKey"].map(
                lambda s: store_opening_dates.get(int(s)) if pd.notna(s) else None
            )
        )
        is_mid = (open_per_emp.notna() & (open_per_emp > global_start)).to_numpy()
        if is_mid.any():
            title_np = df["Title"].astype(str).to_numpy()
            open_ns = open_per_emp.to_numpy("datetime64[ns]")
            gend_ns = np.datetime64(pd.Timestamp(global_end).normalize(), "ns")
            one_day = np.timedelta64(1, "D")
            # A store that closes inside the window terminates its staff at
            # ClosingDate-1 (below). Cap ramped hires there so nobody is hired
            # after their store has shut — else HireDate > TerminationDate and
            # the bridge's start<=end filter silently drops them. Sales (@O) and
            # the manager (@O-lead) are always before closing since O < close.
            if store_closing_dates:
                close_ns = pd.to_datetime(
                    df["StoreKey"].map(
                        lambda s: store_closing_dates.get(int(s)) if pd.notna(s) else None
                    )
                ).to_numpy("datetime64[ns]")
            else:
                close_ns = np.full(len(df), np.datetime64("NaT", "ns"))

            # Manager: hired O - Uniform[lead_min, lead_max] days (store setup).
            mgr_mid = is_mid & (title_np == "Store Manager")
            n_mgr_mid = int(mgr_mid.sum())
            if n_mgr_mid > 0:
                lead = rng.integers(
                    MID_WINDOW_MANAGER_LEAD_MIN_DAYS,
                    MID_WINDOW_MANAGER_LEAD_MAX_DAYS + 1,
                    size=n_mgr_mid,
                ).astype("timedelta64[D]")
                hire_dates.iloc[mgr_mid] = open_ns[mgr_mid] - lead

            # Sales role + online rep: present on opening day.
            at_open_mid = is_mid & (
                (title_np == ps_role_str) | (title_np == ONLINE_SALES_REP_ROLE)
            )
            if at_open_mid.any():
                hire_dates.iloc[at_open_mid] = open_ns[at_open_mid]

            # Remaining store staff: trickle in over [O, O + ramp], capped at
            # global_end and (for stores that close in-window) the day before
            # ClosingDate, so a ramped hire never lands after the store shuts.
            ramp_mid = is_mid & ~mgr_mid & ~at_open_mid
            n_ramp = int(ramp_mid.sum())
            if n_ramp > 0:
                offs = rng.integers(
                    0, MID_WINDOW_STAFF_RAMP_DAYS + 1, size=n_ramp,
                ).astype("timedelta64[D]")
                cl = close_ns[ramp_mid]
                cap = np.where(np.isnat(cl), gend_ns, np.minimum(gend_ns, cl - one_day))
                staff_hire = np.minimum(open_ns[ramp_mid] + offs, cap)
                hire_dates.iloc[ramp_mid] = staff_hire

    df["HireDate"] = hire_dates

    # ------------------------------------------------------------------
    # Static model: all employees active for the full window.
    # No random termination. No attrition. Store closures terminate.
    # ------------------------------------------------------------------
    df["TerminationDate"] = pd.NaT
    df["IsActive"] = True
    df["TerminationReason"] = pd.array([pd.NA] * n, dtype="object")

    # Store closures: a reason-specific share remains active for reassignment
    # through the effective-dated bridge; the rest terminate on ClosingDate-1.
    # Selection is exact-count and deterministic on this dimension RNG.
    if store_closing_dates:
        sk_all_np = pd.to_numeric(df["StoreKey"], errors="coerce").fillna(0).astype(np.int32).to_numpy()
        for close_sk, close_date in sorted(
            store_closing_dates.items(), key=lambda kv: (pd.Timestamp(kv[1]), int(kv[0])),
        ):
            close_date = pd.to_datetime(close_date).normalize()
            if close_date < global_start or close_date > global_end:
                continue
            last_day = (close_date - pd.Timedelta(days=1)).normalize()
            mask = sk_all_np == int(close_sk)
            df.loc[mask, "TerminationDate"] = last_day
            df.loc[mask, "IsActive"] = False
            df.loc[mask, "TerminationReason"] = "Store Closure"

            reason = str((store_close_reasons or {}).get(int(close_sk), ""))
            retain_share = float(
                STORE_CLOSE_TRANSFER_SHARE_BY_REASON.get(reason, 0.0)
            )
            # Use index labels rather than mask positions so this remains correct
            # if assembly ever supplies a non-RangeIndex frame.
            store_idx = df.index.to_numpy()[mask]
            # Keep the closure retention target based on the full planned roster,
            # but never move a manager into an already managed destination.
            eligible_idx = df.index.to_numpy()[
                mask & (df["Title"].astype(str).to_numpy() != "Store Manager")
            ]
            n_retain = min(
                len(eligible_idx),
                max(0, int(round(len(store_idx) * retain_share))),
            )
            # The other stores of the country must have a place for them.
            if retention_room is not None:
                n_retain = retention_room.take(int(close_sk), close_date, n_retain)
            if n_retain > 0:
                retained_idx = rng.choice(eligible_idx, size=n_retain, replace=False)
                df.loc[retained_idx, "TerminationDate"] = pd.NaT
                df.loc[retained_idx, "IsActive"] = True
                df.loc[retained_idx, "TerminationReason"] = pd.NA


class RetentionRoom:
    """Places left for people who stay with the company when their store closes.

    They can only move to a store in the same country that is open then and stays
    open. Together these stores take ``EMPLOYEE_RETENTION_ROOM`` of their planned
    staff.
    """

    def __init__(self, stores, country_by_geo, opening_dates, closing_dates):
        physical = stores[~is_online_store_key(stores["StoreKey"])]
        keys = physical["StoreKey"].astype(int).tolist()
        self._country = {
            k: str((country_by_geo or {}).get(int(g), ""))
            for k, g in zip(keys, physical["GeographyKey"])
        }
        counts = pd.to_numeric(physical["EmployeeCount"], errors="coerce").fillna(0)
        self._planned = dict(zip(keys, counts.astype(int).tolist()))
        self._opening = opening_dates or {}
        self._closing = closing_dates or {}
        self._taken: dict[str, int] = {}

    def take(self, store_key: int, close_date: pd.Timestamp, wanted: int) -> int:
        """Reserve up to ``wanted`` places and return how many there are."""
        country = self._country.get(store_key, "")
        planned = sum(
            n for k, n in self._planned.items()
            if k != store_key and self._country[k] == country and k not in self._closing
            and (k not in self._opening or self._opening[k] <= close_date)
        )
        places = int(planned * EMPLOYEE_RETENTION_ROOM)
        taken = self._taken.get(country, 0)
        got = max(0, min(wanted, places - taken))
        self._taken[country] = taken + got
        return got


def finalize_employees(
    df,
    *,
    seed,
    people_pools,
    work_geo,
    iso_by_geo,
    default_region,
    store_manager_names,
    country_by_geo=None,
    store_manager_genders=None,
):
    # Names
    _apply_deterministic_names(
        df,
        seed=int(seed),
        people_pools=people_pools,
        work_geo=work_geo,
        iso_by_geo=iso_by_geo,
        country_by_geo=country_by_geo,
        store_manager_genders=store_manager_genders,
        default_region=default_region,
    )

    # Override Store Manager names to match stores.parquet (single source of truth).
    # store_manager_names maps StoreKey -> (first, last); consume the structured
    # components directly rather than reverse-parsing a concatenated display name.
    if store_manager_names:
        mgr_mask = df["Title"].astype(str) == "Store Manager"
        if mgr_mask.any():
            mgr_sk = df.loc[mgr_mask, "StoreKey"].astype(np.int32)
            first = mgr_sk.map(lambda sk: store_manager_names.get(int(sk), ("", ""))[0])
            last = mgr_sk.map(lambda sk: store_manager_names.get(int(sk), ("", ""))[1])
            valid = (first != "") | (last != "")
            if valid.any():
                vi = first.index[valid]
                vf = first[valid].to_numpy(dtype=object)
                vl = last[valid].to_numpy(dtype=object)
                df.loc[vi, "FirstName"] = vf
                df.loc[vi, "LastName"] = vl
                df.loc[vi, "MiddleName"] = ""

    # EmployeeName is always exactly "FirstName LastName" — derive it once, after
    # every name mutation (deterministic names + the store-manager override), so
    # the display column can never drift from its First/Last components.
    df["EmployeeName"] = (
        df["FirstName"].astype(str).str.strip()
        + " "
        + df["LastName"].astype(str).str.strip()
    ).str.strip()

    # Final integer casts (single consolidated pass). Guard first: a NaN identity
    # key is corruption, not something to silently fillna(0) into a duplicate 0.
    _assert_identity_keys(df)
    df["EmployeeKey"] = pd.to_numeric(df["EmployeeKey"], errors="coerce").fillna(0).astype(np.int32)
    df["ParentEmployeeKey"] = pd.to_numeric(df["ParentEmployeeKey"], errors="coerce").astype("Int32")
    df["OrgLevel"] = pd.to_numeric(df["OrgLevel"], errors="coerce").fillna(0).astype(np.int32)
    # Organizational/location keys are genuinely absent above their applicable
    # grain. Preserve nullable Int32 values rather than publishing synthetic 0
    # members that do not exist in the referenced dimensions.
    for col in ("RegionId", "DistrictId", "StoreKey", "GeographyKey"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int32")
    df.rename(columns={"StoreKey": "HomeStoreKey"}, inplace=True)
