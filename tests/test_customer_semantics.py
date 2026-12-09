"""Regression oracles for customer streams, history and analytical semantics."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pathlib import Path
import re
import sqlite3

from src.engine.config.config_schema import AppConfig
from src.dimensions.customers.generator import generate_synthetic_customers, _generate_parallel
from src.dimensions.customers.worker import customer_chunk_worker
from src.dimensions.customers.households import assign_households
from src.tools.customer_analytics import summarize_customer_activity, aggregate_nps
from src.utils.static_schemas import STATIC_SCHEMAS
from src.dimensions.customers.profile_contract import reconcile_household_history


@pytest.fixture
def customer_inputs(tmp_path):
    geography = pd.DataFrame({
        "GeographyKey": range(1, 9),
        "City": ["New York", "Los Angeles", "Delhi", "Mumbai", "Berlin", "Hamburg", "Tokyo", "Osaka"],
        "State": ["NY", "CA", "Delhi", "Maharashtra", "Berlin", "Hamburg", "Tokyo", "Osaka"],
        "Country": ["United States"] * 2 + ["India"] * 2 + ["Germany"] * 2 + ["Japan"] * 2,
        "ISOCode": ["USD"] * 2 + ["INR"] * 2 + ["EUR"] * 2 + ["JPY"] * 2,
        "Timezone": ["America/New_York", "America/Los_Angeles"] + ["Asia/Kolkata"] * 2 + ["Europe/Berlin"] * 2 + ["Asia/Tokyo"] * 2,
        "Latitude": [40.7, 34.1, 28.6, 19.1, 52.5, 53.6, 35.7, 34.7],
        "Longitude": [-74.0, -118.2, 77.2, 72.9, 13.4, 10.0, 139.7, 135.5],
    })
    geography.to_parquet(tmp_path / "geography.parquet", index=False)
    pd.DataFrame({"LoyaltyTierKey": [1, 2, 3, 4], "LoyaltyTier": ["Bronze", "Silver", "Gold", "Platinum"]}).to_parquet(tmp_path / "loyalty_tiers.parquet", index=False)
    pd.DataFrame({"CustomerAcquisitionChannelKey": [1, 2, 3], "CustomerAcquisitionChannel": ["Online Search", "Referral", "Direct"]}).to_parquet(tmp_path / "customer_acquisition_channels.parquet", index=False)
    cfg = AppConfig.model_validate({
        "defaults": {"seed": 42, "dates": {"start": "2001-01-13", "end": "2025-12-31"}},
        "customers": {"total_customers": 1000, "pct_org": 5, "pct_india": 20, "pct_us": 40, "pct_eu": 30, "pct_asia": 10, "scd2": {"enabled": False}},
        "sales": {"workers": 1},
    })
    return cfg, tmp_path, geography


@pytest.mark.parametrize("seed_source", ["defaults", "section", "override", "random"])
def test_distinct_worker_streams_and_resolved_seed(customer_inputs, seed_source):
    cfg, folder, _ = customer_inputs
    if seed_source == "section":
        cfg.customers.seed = 100
    elif seed_source == "override":
        cfg.customers.override = {"seed": 200}
    elif seed_source == "random":
        cfg.defaults.random = True
    first = None
    for index in [0, 1, 0]:
        customer_chunk_worker((index, 100, 123, 2, cfg.model_dump(), str(folder), str(folder / f"chunk{index}")))
        frame = pd.read_parquet(folder / f"chunk{index}_customers.parquet")
        if index == 0:
            if first is not None:
                pd.testing.assert_frame_equal(first, frame)
            first = frame
        else:
            assert not first[["DOB", "CustomerStartDate", "GeographyKey"]].equals(frame[["DOB", "CustomerStartDate", "GeographyKey"]])
    # A resolved run seed must dominate section/default/random mode inside workers.
    plain = cfg.model_copy(deep=True)
    plain.defaults.random = False
    plain.customers.seed = None
    plain.customers.override = None
    customer_chunk_worker((0, 100, 123, 2, plain.model_dump(), str(folder), str(folder / "plain")))
    pd.testing.assert_frame_equal(first, pd.read_parquet(folder / "plain_customers.parquet"))


@pytest.mark.parametrize("pct", [0, 0.01, 0.35, 1])
def test_household_people_budget(pct):
    n = 1000
    geo = np.arange(n)
    keys, roles = assign_households(np.random.default_rng(4), n, np.zeros(n, dtype=bool), geo,
                                   np.tile(["Male", "Female"], n // 2), np.full(n, 40),
                                   np.full(n, "Married", dtype=object), np.zeros(n), pct)
    counts = pd.Series(keys).value_counts()
    achieved = int(counts[counts > 1].sum())
    assert abs(achieved - round(n * pct)) <= 1
    assert (roles == "Spouse").sum() * 2 == achieved


@pytest.mark.parametrize("n,org", [(0, False), (1, False), (5, True)])
def test_household_tiny_and_organizations(n, org):
    keys, roles = assign_households(np.random.default_rng(0), n, np.full(n, org), np.ones(n),
                                   np.full(n, "Female"), np.full(n, 40),
                                   np.full(n, "Married", dtype=object), np.ones(n), 1)
    assert len(np.unique(keys)) == n
    if org:
        assert all(role is None for role in roles)


@pytest.mark.parametrize("scd", [False, True])
def test_snapshot_history_and_temporal_contracts(customer_inputs, scd):
    cfg, folder, geo = customer_inputs
    cfg.customers.scd2.enabled = scd
    cfg.customers.scd2.change_rate = 1
    customers, profiles, orgs, _ = generate_synthetic_customers(cfg, folder)
    for table, frame in [("CustomerProfile", profiles), ("OrganizationProfile", orgs)]:
        assert list(frame) == [name for name, _ in STATIC_SCHEMAS[table]]
        assert frame.CustomerKey.is_unique
        assert frame.ProfileAsOfDate.eq(pd.Timestamp("2025-12-31")).all()
    people = customers.loc[customers.CustomerType == "Individual"]
    assert set(profiles.CustomerKey) == set(people.CustomerKey)
    assert customers.groupby("CustomerID").IsCurrent.sum().eq(1).all()
    ordered = customers.sort_values(["CustomerID", "EffectiveStartDate"])
    previous_end = ordered.groupby("CustomerID").EffectiveEndDate.shift()
    assert (ordered.loc[previous_end.notna(), "EffectiveStartDate"] == previous_end.dropna() + pd.Timedelta(days=1)).all()
    assert (customers.EffectiveStartDate <= customers.EffectiveEndDate).all()
    # No version begins after the customer left, also not through a family member.
    later = customers.VersionNumber.gt(1) & customers.CustomerEndDate.notna()
    assert (customers.loc[later, "EffectiveStartDate"] <= customers.loc[later, "CustomerEndDate"]).all()
    adults = people.DOB.map(lambda date: date + pd.DateOffset(years=18))
    assert (adults <= people.CustomerStartDate).all()
    current = customers.loc[customers.IsCurrent].set_index("CustomerID")
    expected_geo = profiles.CustomerID.map(current.GeographyKey)
    assert profiles.CurrentCity.eq(expected_geo.map(geo.set_index("GeographyKey").City)).all()
    assert profiles.TimeZone.eq(expected_geo.map(geo.set_index("GeographyKey").Timezone)).all()
    eligible = profiles.merge(current[["CustomerStartDate", "CustomerEndDate"]], on="CustomerID", validate="many_to_one")
    end = eligible.CustomerEndDate.fillna(pd.Timestamp("2025-12-31"))
    for col in ["LastWebVisitDate", "MemberSinceDate"]:
        assert (eligible[col] >= eligible.CustomerStartDate).all()
        assert (eligible[col] <= end).all()
    assert {"Student", "Retired", "Unemployed"}.issubset(set(profiles.Occupation))
    # Evaluate membership on every changed boundary, independently of generator
    # grouping logic. Co-residents must share the complete dwelling address.
    for date in customers.EffectiveStartDate.unique():
        still = customers.CustomerEndDate.isna() | (customers.CustomerEndDate >= date)
        active = customers.loc[(customers.EffectiveStartDate <= date) & (customers.EffectiveEndDate >= date) & still]
        homes = active.groupby("HouseholdKey")
        for col in ["GeographyKey", "HomeAddress", "PostalCode", "Latitude", "Longitude"]:
            assert homes[col].nunique().le(1).all()
        individual = active.loc[active.CustomerType == "Individual"]
        # Other household residents can register later than this member.
        heads = individual.assign(_Head=individual.HouseholdRole.eq("Head")).groupby("HouseholdKey")._Head.sum()
        assert heads.le(1).all()


@pytest.mark.parametrize("scd", [False, True])
def test_referral_links_point_to_earlier_active_individuals(customer_inputs, scd):
    cfg, folder, geo = customer_inputs
    # Two countries in one region, so SCD2 moves can cross a border.
    geo.loc[geo.City == "Hamburg", ["City", "State", "Country"]] = ["Paris", "Paris", "France"]
    geo.to_parquet(folder / "geography.parquet", index=False)
    cfg.customers.total_customers = 3000
    cfg.customers.pct_us, cfg.customers.pct_eu = 10, 60
    cfg.customers.scd2.enabled = scd
    cfg.customers.scd2.change_rate = 1
    customers, profiles, _, _ = generate_synthetic_customers(cfg, folder)
    columns = list(customers)
    assert columns.index("ReferredByCustomerID") == columns.index("CustomerAcquisitionChannelKey") + 1
    assert str(customers.ReferredByCustomerID.dtype) == "Int64"
    # The link is an entity attribute: identical on every version of a customer.
    assert customers.groupby("CustomerID").ReferredByCustomerID.nunique(dropna=False).eq(1).all()

    first = customers.sort_values(["CustomerID", "EffectiveStartDate"]).drop_duplicates("CustomerID")
    entity = first.set_index("CustomerID")
    source = profiles.drop_duplicates("CustomerID").set_index("CustomerID").ReferralSource
    linked = entity.loc[entity.ReferredByCustomerID.notna()]
    referrer = entity.loc[linked.ReferredByCustomerID.astype("int64")]
    assert len(linked) > 0.3 * (entity.CustomerType == "Individual").sum()
    assert (linked.CustomerType == "Individual").all()
    assert (referrer.CustomerType.to_numpy() == "Individual").all()
    assert (referrer.index.to_numpy() != linked.index.to_numpy()).all()
    assert (referrer.CustomerStartDate.to_numpy() < linked.CustomerStartDate.to_numpy()).all()
    still_active = referrer.CustomerEndDate.isna().to_numpy() | (
        referrer.CustomerEndDate.to_numpy() >= linked.CustomerStartDate.to_numpy())
    assert still_active.all()
    assert source.reindex(linked.index).isin(["Friend", "Family", "Colleague"]).all()
    # Country and household are compared as of the referee's start date. The
    # oracle scans every version that qualifies for each personal referral.
    countries = customers.GeographyKey.map(geo.set_index("GeographyKey").Country)
    versions = customers.assign(Country=countries).loc[customers.CustomerType == "Individual"]
    if scd:
        assert versions.groupby("CustomerID").Country.nunique().gt(1).any()
    personal = entity.loc[source.reindex(entity.index).isin(["Friend", "Family", "Colleague"]).to_numpy()]
    home = versions.drop_duplicates("CustomerID").set_index("CustomerID").Country
    household_links = 0
    for customer_id, row in personal.iterrows():
        when = row.CustomerStartDate
        eligible = versions.loc[(versions.CustomerStartDate < when)
                                & (versions.CustomerEndDate.isna() | (versions.CustomerEndDate >= when))
                                & (versions.EffectiveStartDate <= when) & (versions.EffectiveEndDate >= when)]
        members = eligible.loc[eligible.HouseholdKey == row.HouseholdKey]
        if source.loc[customer_id] == "Family" and len(members):
            eligible = members
            household_links += 1
        else:
            eligible = eligible.loc[eligible.Country == home.loc[customer_id]]
        # Null only when nobody qualifies; otherwise the link is one who does.
        if eligible.empty:
            assert pd.isna(row.ReferredByCustomerID), customer_id
        else:
            assert row.ReferredByCustomerID in set(eligible.CustomerID), customer_id
    assert household_links
    # No referral source, or an organization, means no link.
    unlinked = entity.loc[entity.CustomerType.eq("Organization")
                          | source.reindex(entity.index).eq("None").to_numpy()]
    assert unlinked.ReferredByCustomerID.isna().all()


def test_referral_link_found_when_heavy_candidates_have_churned():
    from src.dimensions.customers.referrals import add_referral_links
    # 50 heavily weighted early customers churned before the referee joined; the
    # only qualifying referrer has a tiny weight, so weighted redraws keep
    # missing it and the exact fallback must find it.
    n = 52
    start = pd.to_datetime(["2010-01-01"] * (n - 1) + ["2020-01-01"])
    end = pd.Series([pd.Timestamp("2012-01-01")] * (n - 2) + [pd.NaT, pd.NaT])
    customers = pd.DataFrame({
        "CustomerKey": range(1, n + 1), "CustomerID": range(1, n + 1),
        "EffectiveStartDate": start, "EffectiveEndDate": pd.Timestamp("2099-12-31"),
        "CustomerType": "Individual",
        "CustomerStartDate": start, "CustomerEndDate": end,
        "HouseholdKey": range(1, n + 1), "GeographyKey": 1,
        "CustomerBaseWeight": [1000.0] * (n - 2) + [1e-9, 1.0],
        "CustomerAcquisitionChannelKey": 1,
    })
    profile = pd.DataFrame({"CustomerID": range(1, n + 1),
                            "ReferralSource": ["None"] * (n - 1) + ["Friend"]})
    geography = pd.DataFrame({"GeographyKey": [1], "Country": ["Germany"]})
    for seed in range(5):
        out = add_referral_links(customers, profile, geography, seed)
        assert out.ReferredByCustomerID.iloc[-1] == n - 1
        assert out.ReferredByCustomerID.iloc[:-1].isna().all()


def test_referral_exact_draws_follow_weights_and_validity():
    from src.dimensions.customers.referrals import _exact_draws
    day = pd.date_range("2020-01-01", periods=10).to_numpy()
    since = day[[0, 0, 3, 6]]
    until = day[[1, 9, 4, 9]]
    weight = np.array([1.0, 1.0, 3.0, 1.0])
    # Unsorted dates, each repeated: the qualifying rows differ on every date.
    expected = {8: [1, 3], 1: [0, 1], 4: [1, 2], 5: [1]}
    when = np.tile(day[list(expected)], 5000)
    picks = _exact_draws(np.random.default_rng(1), since, until, weight, when)
    for date, rows in expected.items():
        drawn = picks[when == day[date]]
        share = np.bincount(drawn, minlength=4) / drawn.size
        target = np.zeros(4)
        target[rows] = weight[rows] / weight[rows].sum()
        assert set(drawn) == set(rows)
        np.testing.assert_allclose(share, target, atol=0.03)
    nobody = _exact_draws(np.random.default_rng(1), since[2:], until[2:], weight[2:], day[[5, 0]])
    assert nobody.tolist() == [-1, -1]


def test_referral_links_leave_other_columns_unchanged(customer_inputs):
    from src.dimensions.customers.referrals import add_referral_links
    cfg, folder, geo = customer_inputs
    customers, profiles, _, _ = generate_synthetic_customers(cfg, folder)
    again = add_referral_links(customers, profiles, geo, seed=42)
    pd.testing.assert_frame_equal(again, customers)
    other_seed = add_referral_links(customers, profiles, geo, seed=7)
    pd.testing.assert_frame_equal(other_seed.drop(columns="ReferredByCustomerID"),
                                  customers.drop(columns="ReferredByCustomerID"))
    assert not other_seed.ReferredByCustomerID.equals(customers.ReferredByCustomerID)


def test_observed_activity_independent_oracle():
    customers = pd.DataFrame({"CustomerKey": [1, 2, 3, 4], "CustomerID": [10, 10, 20, 30]})
    sales = pd.DataFrame({"CustomerKey": [1, 1, 2, 2, 3, 3], "CurrencyKey": [1, 1, 1, 2, 1, 1],
                          "OrderNumber": [100, 100, 101, 102, 103, 104],
                          "OrderDate": ["2024-01-01", "2024-01-01", "2024-01-11", "2024-01-12", "2024-01-15", "2025-01-01"],
                          "NetPrice": [10, 5, 20, 100, 30, 999], "Quantity": [2, 3, 1, 1, 2, 99]})
    result = summarize_customer_activity(customers, [sales.iloc[:2], sales.iloc[2:]], window_start="2024-01-01", as_of="2024-01-31")
    row = result.loc[(result.CustomerID == 10) & (result.CurrencyKey == 1)].iloc[0]
    assert row.ObservedRevenue == 55
    assert row.ObservedOrderCount == 2
    assert row.RealizedAverageOrderValue == 27.5
    assert row.RecencyDays == 20
    assert row.PurchaseFrequencyDays == 10
    assert result.ObservedRevenue.sum() == 215  # oracle only; currencies stay separate in the output
    zero = result.loc[result.CustomerID == 30].iloc[0]
    assert zero.ObservedOrderCount == 0 and zero.ObservedRevenue == 0
    assert pd.isna(zero.RecencyDays) and pd.isna(zero.RealizedAverageOrderValue)
    missing = summarize_customer_activity(customers, [sales.drop(columns="OrderNumber")], window_start="2024-01-01", as_of="2024-01-31")
    assert missing.ObservedOrderCount.isna().all()
    assert missing.RealizedAverageOrderValue.isna().all()
    assert not missing.OrderMetricsAvailable.any()


def test_nps_deduplicates_entities_and_excludes_missing():
    profile = pd.DataFrame({"CustomerID": [1, 1, 2, 3, 4, 5], "RecommendationScore": [10, 10, 9, 7, 2, None]})
    assert aggregate_nps(profile) == 25


@pytest.mark.parametrize("population", [199_999, 200_000])
def test_threshold_scheduling_invariance(customer_inputs, population):
    cfg, folder, _ = customer_inputs
    cfg.customers.total_customers = population
    # Real partitioning and spawn workers, not a mocked pool or reduced threshold.
    baseline = generate_synthetic_customers(cfg, folder)
    for workers in (2, 3):
        cfg.sales.workers = workers
        other = generate_synthetic_customers(cfg, folder)
        for first, second in zip(baseline[:3], other[:3]):
            pd.testing.assert_frame_equal(first, second)


@pytest.mark.parametrize("population", [1000, 12_000])
def test_partitioned_scd2_scheduling_invariance(customer_inputs, population):
    cfg, folder, _ = customer_inputs
    cfg.customers.total_customers = population
    if population > 1000:
        # Exceed the real SCD2 multiprocessing threshold of 10K changed entities.
        cfg.defaults.dates.start = "2024-01-01"
    cfg.customers.scd2.enabled = True
    cfg.customers.scd2.change_rate = 1
    baseline = _generate_parallel(cfg, folder, 1)
    other = _generate_parallel(cfg, folder, 2)
    for first, second in zip(baseline[:3], other[:3]):
        pd.testing.assert_frame_equal(first, second)


def test_calendar_age_boundaries_and_leap_day():
    from src.dimensions.customers.helpers import age_years_at
    dates = pd.to_datetime(["2000-02-29", "2000-03-01", "1999-02-28", None])
    np.testing.assert_array_equal(age_years_at(dates, "2025-02-28"), [25, 24, 26, 0])
    np.testing.assert_array_equal(age_years_at(dates, "2024-02-28"), [23, 23, 25, 0])


def test_seed_precedence_at_run_boundary(customer_inputs):
    cfg, folder, _ = customer_inputs
    cfg.customers.total_customers = 80
    cfg.defaults.seed = 73
    inherited = generate_synthetic_customers(cfg, folder)
    cfg.defaults.seed = 99
    cfg.customers.seed = 73
    section = generate_synthetic_customers(cfg, folder)
    cfg.customers.seed = 99
    cfg.customers.override = {"seed": 73}
    overridden = generate_synthetic_customers(cfg, folder)
    for expected, via_section, via_override in zip(inherited[:3], section[:3], overridden[:3]):
        pd.testing.assert_frame_equal(expected, via_section)
        pd.testing.assert_frame_equal(expected, via_override)


@pytest.mark.parametrize("pct_org", [0, 100])
def test_empty_profile_retains_published_types(customer_inputs, pct_org):
    from src.utils.output_utils import write_parquet_with_date32
    import pyarrow.parquet as pq
    cfg, folder, _ = customer_inputs
    cfg.customers.total_customers = 10
    cfg.customers.pct_org = pct_org
    _, person, organization, _ = generate_synthetic_customers(cfg, folder)
    empty = person if pct_org == 100 else organization
    table = "CustomerProfile" if pct_org == 100 else "OrganizationProfile"
    assert empty.empty
    assert list(empty) == [column for column, _ in STATIC_SCHEMAS[table]]
    path = folder / "empty.parquet"
    write_parquet_with_date32(empty, path, cast_all_datetime=True)
    assert all(str(field.type) != "null" for field in pq.read_schema(path))


@pytest.mark.parametrize("rate,versions,short", [(0, 4, False), (1, 1, False), (1, 4, True)])
def test_scd2_no_change_cases(customer_inputs, rate, versions, short):
    cfg, folder, _ = customer_inputs
    cfg.customers.scd2.enabled = True
    cfg.customers.scd2.change_rate = rate
    cfg.customers.scd2.max_versions = versions
    if short:
        cfg.defaults.dates.start = "2025-12-01"
    customers, profiles, _, _ = generate_synthetic_customers(cfg, folder)
    assert len(customers) == cfg.customers.total_customers
    assert customers.IsCurrent.all()
    assert customers.CustomerKey.is_unique
    assert profiles.CustomerKey.is_unique


def test_known_move_of_one_partner_moves_the_household():
    rows = []
    for entity, version, start, end, home in [(10, 1, "2024-01-01", "2024-06-30", "Old home"),
                                            (10, 2, "2024-07-01", "2099-12-31", "New home"),
                                            (20, 1, "2024-01-01", "2099-12-31", "Old home")]:
        rows.append({"CustomerKey": len(rows) + 1, "CustomerID": entity,
                     "VersionNumber": version, "EffectiveStartDate": pd.Timestamp(start),
                     "EffectiveEndDate": pd.Timestamp(end), "IsCurrent": end == "2099-12-31",
                     "HouseholdKey": 1, "HouseholdRole": "Head" if entity == 10 else "Spouse",
                     "GeographyKey": 1 if home == "Old home" else 2, "HomeAddress": home,
                     "MaritalStatus": "Married", "DOB": pd.Timestamp("1980-01-01"),
                     "CustomerStartDate": pd.Timestamp("2024-01-01"), "CustomerEndDate": pd.NaT})
    result = reconcile_household_history(pd.DataFrame(rows))
    partner = result.loc[result.CustomerID == 20].sort_values("EffectiveStartDate")
    assert len(partner) == 2
    assert partner.HouseholdRole.tolist() == ["Spouse", "Spouse"]
    assert partner.HomeAddress.tolist() == ["Old home", "New home"]
    assert partner.GeographyKey.tolist() == [1, 2]
    assert partner.EffectiveStartDate.tolist() == [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-07-01")]
    assert result.HouseholdKey.eq(1).all()
    assert result.CustomerKey.is_unique and result.groupby("CustomerID").IsCurrent.sum().eq(1).all()


@pytest.mark.parametrize("second_home", ["Home", "Away"])
def test_divorce_survives_remarriage_or_return_to_address(second_home):
    start, departure, later = pd.to_datetime(["2024-01-01", "2024-07-01", "2025-01-01"])
    open_end = pd.Timestamp("2099-12-31")
    day = pd.Timedelta(days=1)
    family = pd.DataFrame([
        (10, 1, start, departure - day, "Home", "Married", "Head"),
        (10, 2, departure, later - day, second_home, "Divorced", "Head"),
        (10, 3, later, open_end, "Home", "Married", "Head"),
        (20, 1, start, open_end, "Home", "Married", "Spouse"),
    ], columns=["CustomerID", "VersionNumber", "EffectiveStartDate", "EffectiveEndDate",
                "HomeAddress", "MaritalStatus", "HouseholdRole"])
    family = family.assign(
        HouseholdKey=1, GeographyKey=1, DOB=pd.Timestamp("1980-01-01"),
        CustomerStartDate=start, CustomerEndDate=pd.NaT,
    )

    result = reconcile_household_history(family)
    original = result.loc[result.EffectiveStartDate == start]
    assert original.HouseholdKey.nunique() == 1
    departed = result.loc[(result.CustomerID == 10) & (result.EffectiveStartDate >= departure)]
    assert not departed.HouseholdKey.isin(original.HouseholdKey).any()
    # The partner is divorced too, and stays in the original household.
    stayed = result.loc[(result.CustomerID == 20) & (result.EffectiveStartDate >= departure)]
    assert stayed.MaritalStatus.tolist() == ["Divorced"]
    assert stayed.HomeAddress.tolist() == ["Home"]
    assert stayed.HouseholdKey.isin(original.HouseholdKey).all()
    current = result.loc[result.IsCurrent]
    assert current.HouseholdKey.nunique() == 2
    assert current.HouseholdRole.tolist() == ["Head", "Head"]


@pytest.mark.parametrize("dialect_name", ["sqlserver", "postgres"])
def test_subscription_current_attribute_view_preserves_billing(dialect_name):
    from src.tools.sql.dialect import REGISTRY
    from src.tools.sql.view_sql import _ViewWriter
    dialect = REGISTRY[dialect_name]
    schema = dialect.default_schema
    writer = _ViewWriter(dialect, lambda name: name, lambda name: name, schema)
    rendered = writer.subscriptions_by_current_attributes()
    if dialect_name == "sqlserver":
        body = rendered.split("EXEC('", 1)[1].rsplit("');", 1)[0].replace("''", "'")
        body = body.replace("CREATE OR ALTER VIEW", "CREATE VIEW")
    else:
        body = rendered.split("$sql$", 2)[1].strip().replace("CREATE OR REPLACE VIEW", "CREATE VIEW")
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute(f"ATTACH DATABASE ':memory:' AS {schema}")
        connection.execute(f"CREATE TABLE {schema}.Customers(CustomerKey INT, CustomerID INT, GeographyKey INT, YearlyIncome INT, MaritalStatus TEXT)")
        connection.execute(f"CREATE TABLE {schema}.CustomerSubscriptions(SubscriptionKey INT, CustomerKey INT, PeriodPrice REAL)")
        connection.executemany(f"INSERT INTO {schema}.Customers VALUES (?,?,?,?,?)", [(1, 10, 100, 30000, "Single"), (2, 10, 200, 50000, "Married")])
        connection.executemany(f"INSERT INTO {schema}.CustomerSubscriptions VALUES (?,?,?)", [(8, 2, 10), (8, 2, 20)])
        connection.execute(body)
        result = connection.execute(f"SELECT CustomerID, CurrentGeographyKey, SUM(PeriodPrice), COUNT(*) FROM {schema}.vw_CustomerSubscriptionsByCurrentAttributes GROUP BY CustomerID, CurrentGeographyKey").fetchall()
        assert result == [(10, 200, 30.0, 2)]
    finally:
        connection.close()


def test_profile_schema_and_relationships_match_all_pbip_variants():
    root = Path(__file__).resolve().parents[1] / "samples/powerbi/templates"
    for table in ("CustomerProfile", "OrganizationProfile"):
        files = list(root.rglob(f"{table}.tmdl"))
        assert len(files) == 6
        expected = {name for name, _ in STATIC_SCHEMAS[table]}
        for path in files:
            text = path.read_text(encoding="utf-8")
            assert set(re.findall(r"^\tcolumn ([^\n]+)", text, re.M)) == expected
            assert "summarizeBy: sum" not in text
            assert "ProfileAsOfDate" in text and "snapshot" in text
            relationships = (path.parent.parent / "relationships.tmdl").read_text(encoding="utf-8")
            blocks = relationships.split("\nrelationship ")
            assert any(f"{table}.CustomerKey" in block and "Customer.CustomerKey" in block
                       and "fromCardinality: one" in block and "bothDirections" in block for block in blocks)


def test_customer_referral_column_in_all_pbip_variants():
    root = Path(__file__).resolve().parents[1] / "samples/powerbi/templates"
    files = list(root.rglob("Customer.tmdl"))
    assert len(files) == 6
    for path in files:
        text = path.read_text(encoding="utf-8")
        block = re.search(r"^\tcolumn ReferredByCustomerID\r?\n(.*?)(?=^\tcolumn |^\tpartition )", text, re.M | re.S)
        assert block, path
        assert "dataType: int64" in block.group(1) and "summarizeBy: none" in block.group(1)
        # CSV partitions type columns explicitly; an untyped key loads as text.
        if "FxReadCSVFile" in text:
            assert '{"ReferredByCustomerID", Int64.Type}' in text, path
        relationships = (path.parent.parent / "relationships.tmdl")
        if relationships.exists():
            assert "ReferredByCustomerID" not in relationships.read_text(encoding="utf-8")


def test_return_net_price_is_not_auto_summed_in_pbip_variants():
    # ReturnNetPrice is per unit; the amount is SUMX(ReturnQuantity * ReturnNetPrice).
    root = Path(__file__).resolve().parents[1] / "samples/powerbi/templates"
    files = list(root.rglob("Returns.tmdl"))
    assert len(files) == 6
    for path in files:
        text = path.read_text(encoding="utf-8")
        block = re.search(r"^\tcolumn ReturnNetPrice\r?\n(.*?)(?=^\tcolumn |^\tpartition )", text, re.M | re.S)
        assert block and "summarizeBy: none" in block.group(1), path


@pytest.mark.parametrize("fmt", ["csv", "parquet", "delta"])
@pytest.mark.parametrize("mode", ["sales", "sales_order", "both"])
def test_activity_reader_modes_and_formats(tmp_path, fmt, mode):
    from scripts.customer_activity import packaged_sales
    facts = tmp_path / "facts"
    facts.mkdir()
    flat = pd.DataFrame({"OrderNumber": [1, 1, 2], "CustomerKey": [1, 1, 2], "ProductKey": [5, 6, 7],
                         "CurrencyKey": [1, 1, 1], "OrderDate": ["2024-01-01"] * 3,
                         "NetPrice": [10.0, 5.0, 8.0], "Quantity": [2, 2, 3]})
    def write(name, frame):
        if fmt == "parquet":
            frame.to_parquet(facts / f"{name}.parquet", index=False)
        elif fmt == "csv":
            path = facts / name
            path.mkdir()
            frame.to_csv(path / "chunk.csv", index=False)
        else:
            from deltalake import write_deltalake
            import pyarrow as pa
            write_deltalake(str(facts / name), pa.Table.from_pandas(frame, preserve_index=False))
    if mode != "sales_order":
        write("sales", flat)
    if mode != "sales":
        write("order_header", flat[["OrderNumber", "CustomerKey", "CurrencyKey", "OrderDate"]].drop_duplicates())
        write("order_detail", flat[["OrderNumber", "ProductKey", "NetPrice", "Quantity"]])
    customers = pd.DataFrame({"CustomerKey": [1, 2, 3], "CustomerID": [10, 20, 30]})
    result = summarize_customer_activity(customers, packaged_sales(tmp_path), window_start="2024-01-01", as_of="2024-01-31")
    assert result.ObservedRevenue.tolist() == [30, 24, 0]
    assert result.ObservedOrderCount.tolist() == [1, 1, 0]


@pytest.mark.parametrize("scd2", [False, True])
def test_existing_customers_joined_before_the_data(customer_inputs, scd2):
    cfg, folder, _ = customer_inputs
    cfg.defaults.dates.start = "2021-01-13"
    cfg.customers.lifecycle = {
        "initial_active_customers": 0.4, "initial_spread_months": 24,
        "enable_churn": True, "base_monthly_churn": 0.03, "min_tenure_months": 3}
    cfg.customers.scd2.enabled = scd2
    cfg.customers.scd2.change_rate = 0.8
    customers, *_ = generate_synthetic_customers(cfg, folder)
    first = customers.drop_duplicates("CustomerID")
    begin = pd.Timestamp("2021-01-13")
    existing = first["CustomerStartDate"] < begin
    assert existing.sum() == 400
    assert first["CustomerStartDate"].min() >= pd.Timestamp("2019-01-01")
    ends = first["CustomerEndDate"].dropna()
    assert len(ends) > 100 and (ends >= begin).all()
    later = customers[customers["VersionNumber"] > 1]
    assert (len(later) > 0) == scd2
    assert (later["EffectiveStartDate"] > begin).all()
