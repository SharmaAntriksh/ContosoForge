"""Customers, families and companies whose details agree with each other."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.defaults import CUSTOMER_ORG_EMAIL_PREFIXES as ORG_EMAIL_PREFIXES
from src.defaults import NAME_LANGUAGES_BY_COUNTRY, NAME_LEGAL_FORMS_BY_COUNTRY
from src.dimensions.customers.generator import _generate_parallel, generate_synthetic_customers
from src.dimensions.customers.households import assign_households, share_family_details
from src.dimensions.customers.org_profile import generate_org_profile
from src.dimensions.customers.profile_contract import reconcile_household_history
from src.dimensions.customers.scd2 import _apply_life_event, _available_events
from src.engine.config.config_schema import AppConfig
from src.utils.name_pools import load_names_by_language, load_people_pools, org_domain_label
from src.utils.trend_presets import get_trend_defaults

START, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2025-12-31")
OPEN_END = pd.Timestamp("2099-12-31")
NAMES = "data/name_pools/people/names_by_language.csv"
TRACKED = ["GeographyKey", "HomeAddress", "WorkAddress", "PostalCode", "Latitude", "Longitude",
           "YearlyIncome", "IncomeGroup", "MaritalStatus", "HomeOwnership", "NumberOfChildren",
           "LoyaltyTierKey", "HouseholdKey", "HouseholdRole"]


@pytest.fixture(scope="module", params=["one stream", "merged chunks"])
def data(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("realism")
    places = [("New York", "United States", "USD"), ("Los Angeles", "United States", "USD"),
              ("Berlin", "Germany", "EUR"), ("Madrid", "Spain", "EUR"), ("Warsaw", "Poland", "EUR"),
              ("Tokyo", "Japan", "JPY"), ("Mumbai", "India", "INR")]
    geo = pd.DataFrame(places, columns=["City", "Country", "ISOCode"])
    geo.insert(0, "GeographyKey", range(1, len(geo) + 1))
    geo = geo.assign(State=geo.City, Latitude=10.0, Longitude=20.0, Timezone="UTC")
    geo.to_parquet(folder / "geography.parquet", index=False)
    pd.DataFrame({"LoyaltyTierKey": [1, 2, 3, 4],
                  "LoyaltyTier": ["Bronze", "Silver", "Gold", "Platinum"]}).to_parquet(folder / "loyalty_tiers.parquet")
    pd.DataFrame({"CustomerAcquisitionChannelKey": [1, 2, 3],
                  "CustomerAcquisitionChannel": ["PaidSearch", "Referral", "Organic"]}
                 ).to_parquet(folder / "customer_acquisition_channels.parquet")
    cfg = AppConfig.model_validate({
        "defaults": {"seed": 7, "dates": {"start": str(START.date()), "end": str(END.date())}},
        "customers": {"total_customers": 9000, "pct_org": 8, "pct_india": 10, "pct_us": 35, "pct_eu": 40,
                      "pct_asia": 15, "lifecycle": get_trend_defaults("gradual-growth")["lifecycle"],
                      "scd2": {"enabled": True, "change_rate": 0.7, "max_versions": 5}},
        "sales": {"workers": 1},
    })
    out = (generate_synthetic_customers(cfg, folder) if request.param == "one stream"
           else _generate_parallel(cfg, folder, 1))
    customers = out[0].merge(geo[["GeographyKey", "Country"]], on="GeographyKey")
    customers = customers.sort_values(["CustomerID", "EffectiveStartDate"], ignore_index=True)
    return customers, out[1], out[2]


def _first(customers):
    return customers.drop_duplicates("CustomerID")


def _age(born, when):
    return (when - born).dt.days / 365.25


# ---------------------------------------------------------------- people

def test_names_come_from_the_country(data):
    people = _first(data[0]).query("CustomerType == 'Individual' and HouseholdRole == 'Head'")
    pools = load_names_by_language(NAMES)
    for country in ("Japan", "Poland", "Spain", "Germany"):
        (language,) = NAME_LANGUAGES_BY_COUNTRY[country]
        # The first version can follow a move abroad made before registering.
        here = people.loc[people.Country == country]
        for gender in ("male", "female"):
            mine = here.loc[here.Gender.str.lower() == gender]
            assert mine.FirstName.isin(getattr(pools[language], f"{gender}_first")).mean() > 0.97
            assert mine.LastName.isin(getattr(pools[language], f"{gender}_last")).mean() > 0.97
    polish_women = people.query("Country == 'Poland' and Gender == 'Female'").LastName
    assert polish_women.str.endswith("ska").any()


def test_email_and_full_name_follow_the_final_last_name(data):
    people = data[0].query("CustomerType == 'Individual'")
    assert (people.FullName == people.FirstName + " " + people.LastName).all()
    user = (people.FirstName + "." + people.LastName).str.lower().str.replace("[ \']", "", regex=True)
    expected = user + people.CustomerID.astype(str)
    assert (people.EmailAddress.str.split("@").str[0] == expected).all()


def test_doctors_have_the_education(data):
    customers, profile, _ = data
    people = customers.merge(profile, on="CustomerKey")
    doctors = people.loc[people.Title == "Dr"]
    assert len(doctors) and set(doctors.Education) <= {"PhD", "Masters"}
    assert 0.3 < (people.loc[people.Education == "PhD", "Title"] == "Dr").mean() < 0.6


def test_referral_source_matches_the_channel(data):
    customers, profile, _ = data
    people = customers.merge(profile, on="CustomerKey")
    assert ((people.ReferralSource != "None") == (people.CustomerAcquisitionChannelKey == 2)).all()


def test_preferred_contact_has_consent(data):
    profile = data[1]
    for method, consent in (("Email", "ConsentEmail"), ("SMS", "ConsentSMS"), ("Phone", "ConsentCall")):
        chosen = profile.loc[profile.PreferredContactMethod == method, consent].astype(bool)
        assert len(chosen) and chosen.all()
    silent = profile.loc[~profile[["ConsentEmail", "ConsentSMS", "ConsentCall"]].astype(bool).any(axis=1)]
    assert set(silent.PreferredContactMethod) == {"None", "Mail"}
    assert (profile.PreferredContactMethod == "None").sum() == (silent.PreferredContactMethod == "None").sum()


# -------------------------------------------------------------- families

def _couples(customers):
    first = _first(customers)
    original = first.loc[first.HouseholdRole.isin(["Head", "Spouse"])]
    heads = original.loc[original.HouseholdRole == "Head"].set_index("HouseholdKey")
    spouses = original.loc[original.HouseholdRole == "Spouse"].set_index("HouseholdKey")
    return spouses.join(heads, lsuffix="_s", rsuffix="_h", how="inner")


def test_partner_ages_and_names(data):
    pairs = _couples(data[0])
    assert len(pairs) > 700
    older = _age(pairs.DOB_h, pairs.DOB_s) * np.where(pairs.Gender_h == "Male", 1, -1)
    assert 1.5 < older.median() < 3.5
    assert 3 < older.std() < 5.5
    assert older.abs().max() < 13
    assert (pairs.Gender_s != pairs.Gender_h).all()
    def stem(names):
        return names.str.replace("(sk|ck)[ia]$", r"\1", regex=True)

    shared = (stem(pairs.LastName_s) == stem(pairs.LastName_h)).groupby(pairs.Country_h).mean()
    assert shared["United States"] > 0.75 and shared["Poland"] > 0.6 and shared["Spain"] < 0.2


def test_number_of_children_fits_the_younger_partner(data):
    pairs = _couples(data[0])
    now = data[0].loc[data[0].IsCurrent].set_index("CustomerID").NumberOfChildren
    age = _age(pairs[["DOB_s", "DOB_h"]].max(axis=1), END)
    young = pairs.loc[age < 25]
    assert len(young) > 10 and young.CustomerID_s.map(now).max() <= 2
    assert pairs.NumberOfChildren_s.max() >= 4


def test_children_at_home_count_for_a_young_couple():
    key, role = np.array([1, 1, 1, 2, 2]), np.array(["Head", "Spouse", "Dependent", "Head", "Spouse"], dtype=object)
    children = np.array([4, 0, 0, 4, 1])
    share_family_details(
        np.random.default_rng(1), key, role, np.array(["Male", "Female", "Male", "Male", "Female"], dtype=object),
        np.full(5, "Germany", dtype=object), np.array(list("ABCDE"), dtype=object), children,
        np.full(5, "Rent", dtype=object), np.array([33, 20, 18, 33, 22]))
    assert children.tolist() == [1, 1, 0, 1, 1]


def test_grown_children_fit_their_parents(data):
    customers = data[0]
    first = _first(customers)
    children = first.loc[first.HouseholdRole == "Dependent"].set_index("HouseholdKey")
    assert len(children) > 15
    parents = first.loc[first.HouseholdRole.isin(["Head", "Spouse"])].set_index("HouseholdKey")
    both = children.join(parents, lsuffix="_c", rsuffix="_p", how="inner")
    gap = _age(both.DOB_p, both.DOB_c)
    assert gap.min() >= 18
    assert gap.loc[both.Gender_p == "Female"].between(18, 43.1).all()
    assert 24 < gap.median() < 34
    assert (children.MaritalStatus == "Single").all() and (children.NumberOfChildren == 0).all()


def test_family_agrees_on_every_day(data):
    customers = data[0].query("CustomerType == 'Individual'")
    shared = ["GeographyKey", "HomeAddress", "PostalCode", "Latitude", "Longitude", "HomeOwnership"]
    seen = 0
    for day in pd.date_range(START, END, freq="97D"):
        # Someone who already left gets no new versions, so the family is
        # compared among those who are still customers on that day.
        still = customers.CustomerEndDate.isna() | (customers.CustomerEndDate >= day)
        active = customers.loc[(customers.EffectiveStartDate <= day) & (customers.EffectiveEndDate >= day) & still]
        homes = active.loc[active.HouseholdKey.duplicated(keep=False)]
        assert homes.groupby("HouseholdKey")[shared].nunique().le(1).all(axis=None)
        pairs = (homes.loc[homes.HouseholdRole == "Spouse"].set_index("HouseholdKey")
                 .join(homes.loc[homes.HouseholdRole == "Head"].set_index("HouseholdKey"),
                       lsuffix="_s", rsuffix="_h", how="inner"))
        assert (pairs.MaritalStatus_s == "Married").all() and (pairs.MaritalStatus_h == "Married").all()
        assert (pairs.NumberOfChildren_s == pairs.NumberOfChildren_h).all()
        seen += len(pairs)
    assert seen


def test_country_limits_family_building():
    rng = np.random.default_rng(3)
    n = 6000
    country = np.repeat(["A", "B", "C"], n // 3).astype(object)
    geography = np.repeat([1, 2, 3], n // 3)
    ages = rng.integers(18, 80, n)
    keys, roles = assign_households(
        rng, n, np.zeros(n, dtype=bool), geography.copy(), rng.choice(["Male", "Female"], n).astype(object), ages,
        np.where(rng.random(n) < 0.55, "Married", "Single").astype(object), rng.poisson(1.2, n), 0.35, country)
    people = pd.DataFrame({"key": keys, "role": roles, "country": country, "age": ages})
    assert people.groupby("key").country.nunique().eq(1).all()
    assert abs(people.key.duplicated(keep=False).sum() - n * 0.35) <= 1


# --------------------------------------------------------------- history

def test_every_version_changes_something(data):
    customers = data[0].query("CustomerType == 'Individual'")  # companies have one version
    before = customers.groupby("CustomerID")[TRACKED].shift()
    later = customers.VersionNumber > 1
    assert later.sum() > 5000
    changed = [(customers.loc[later, c] != before.loc[later, c]).astype(bool) for c in TRACKED]
    assert np.logical_or.reduce(changed).all()


def test_moving_abroad_brings_a_new_workplace(data):
    customers = data[0].query("CustomerType == 'Individual'")
    before = customers.groupby("CustomerID")[["Country", "WorkAddress", "HouseholdRole"]].shift()
    abroad = (customers.VersionNumber > 1) & (customers.Country != before.Country)
    assert (abroad & (customers.HouseholdRole == "Spouse")).sum() > 10
    assert (customers.WorkAddress != before.WorkAddress)[abroad].mean() > 0.999


def test_income_falls_only_on_divorce(data):
    customers = data[0].query("CustomerType == 'Individual'")
    before = customers.groupby("CustomerID")[["YearlyIncome", "MaritalStatus"]].shift()
    fell = (customers.YearlyIncome.astype(float) < before.YearlyIncome.astype(float))
    assert fell.sum() > 20
    assert (customers.MaritalStatus[fell] == "Divorced").all() and (before.MaritalStatus[fell] == "Married").all()


def test_life_events_fit_age_and_work(data):
    customers, profile, _ = data
    before = customers.groupby("CustomerID")[["NumberOfChildren", "YearlyIncome", "MaritalStatus"]].shift()
    later = customers.VersionNumber > 1
    age = _age(customers.DOB, customers.EffectiveStartDate)
    birth = later & (customers.NumberOfChildren.astype(float) > before.NumberOfChildren.astype(float))
    assert birth.sum() > 100
    assert (age[birth & (customers.Gender == "Female")] < 45.1).all()
    assert (age[birth & (customers.Gender == "Male")] < 50.1).all()
    married = later & (customers.MaritalStatus == "Married") & (before.MaritalStatus != "Married")
    assert (age[married] < 76.1).all()
    raised = later & (customers.YearlyIncome.astype(float) > before.YearlyIncome.astype(float))
    work = customers.CustomerID.map(profile.drop_duplicates("CustomerID").set_index("CustomerID").Occupation)
    assert raised.sum() > 500 and not work[raised].isin(["Student", "Retired", "Unemployed"]).any()
    divorced = later & (customers.MaritalStatus == "Divorced") & (before.MaritalStatus == "Married")
    # A partner can file for divorce on the very day of a raise.
    assert divorced.sum() > 50 and raised[divorced].mean() < 0.01
    assert (customers.YearlyIncome.dropna() % 1000 == 0).all()


def test_low_income_does_not_rise_on_divorce():
    for seed in range(20):
        state = {"YearlyIncome": 6000, "IncomeGroup": "Low", "MaritalStatus": "Married",
                 "HomeOwnership": "Own", "HomeAddress": "1 Oak St", "GeographyKey": 1}
        _apply_life_event(np.random.default_rng(seed), state, "divorce", np.array([1, 2]), np.array([1]), {})
        assert state["YearlyIncome"] <= 6000 and state["HomeAddress"] != "1 Oak St"


def test_available_events_by_age_work_and_role():
    def names(age=None, **state):
        base = {"MaritalStatus": "Married", "HomeOwnership": "Rent", "NumberOfChildren": 1,
                "LoyaltyTierKey": 1, "Gender": "Female"}
        return {name for name, _ in _available_events({**base, **state}, np.array([1, 2]), age)}
    assert "family_growth" in names(44) and "family_growth" not in names(45)
    assert "family_growth" in names(49, Gender="Male") and "family_growth" not in names(50, Gender="Male")
    assert "family_growth" in names(23) and "family_growth" not in names(22)
    assert "marriage" in names(75, MaritalStatus="Single") and "marriage" not in names(76, MaritalStatus="Single")
    assert "career_growth" in names() and "career_growth" not in names(_Occupation="Retired")
    assert "home_purchase" in names() and "home_purchase" not in names(HouseholdRole="Dependent")


def _family(*versions, geography=None):
    """Rows of (person, role, gender, born, start, changes); later rows copy earlier ones."""
    rows, last = [], {}
    for person, role, gender, born, start, changes in versions:
        row = {**last.get(person, {
            "CustomerID": person, "HouseholdRole": role, "Gender": gender, "DOB": pd.Timestamp(born),
            "CustomerStartDate": pd.Timestamp(start), "CustomerEndDate": pd.NaT, "HouseholdKey": 1,
            "GeographyKey": 1, "HomeAddress": "Home", "HomeOwnership": "Mortgage", "YearlyIncome": 50000,
            "IncomeGroup": "Medium", "WorkAddress": f"Office {person}",
            "MaritalStatus": "Single" if role == "Dependent" else "Married",
            "NumberOfChildren": 0 if role == "Dependent" else 2, "VersionNumber": 0}), **changes}
        row["VersionNumber"] += 1
        row["EffectiveStartDate"] = pd.Timestamp(start)
        row["EffectiveEndDate"] = OPEN_END
        if person in last:
            last[person]["EffectiveEndDate"] = pd.Timestamp(start) - pd.Timedelta(days=1)
        last[person] = row
        rows.append(row)
    return reconcile_household_history(pd.DataFrame(rows), geography, seed=1)


HEAD = (10, "Head", "Male", "1984-05-01", "2020-01-01", {})
WIFE = (20, "Spouse", "Female", "1986-05-01", "2020-01-01", {})
CHILD = (30, "Dependent", "Female", "2005-05-01", "2023-06-01", {})


def _history(result, person, *columns):
    rows = result.loc[result.CustomerID == person].sort_values("EffectiveStartDate")
    return [tuple(row) for row in rows[list(columns)].itertuples(index=False)]


def test_birth_counts_for_both_partners_only():
    result = _family(HEAD, WIFE, CHILD, (10, "", "", "", "2024-01-01", {"NumberOfChildren": 3}))
    assert _history(result, 20, "NumberOfChildren") == [(2,), (3,)]
    assert _history(result, 10, "NumberOfChildren") == [(2,), (3,)]
    # The sister's own row says nothing new, so her history has one version.
    assert _history(result, 30, "NumberOfChildren") == [(0,)]


def test_birth_needs_a_partner_of_the_right_age():
    older_wife = (20, "Spouse", "Female", "1975-05-01", "2020-01-01", {})
    result = _family(HEAD, older_wife, (10, "", "", "", "2024-01-01", {"NumberOfChildren": 3}))
    assert len(result) == 2 and result.NumberOfChildren.eq(2).all()


def test_divorce_splits_the_family_and_later_events_are_checked():
    result = _family(
        HEAD, WIFE, CHILD,
        (10, "", "", "", "2024-01-01", {"MaritalStatus": "Divorced", "HomeAddress": "Flat", "HomeOwnership": "Rent"}),
        (20, "", "", "", "2024-06-01", {"NumberOfChildren": 3}),
        (20, "", "", "", "2025-01-01", {"YearlyIncome": 60000}),
    )
    assert _history(result, 20, "HouseholdKey", "HouseholdRole", "MaritalStatus", "HomeAddress",
                    "NumberOfChildren", "YearlyIncome") == [
        (1, "Spouse", "Married", "Home", 2, 50000), (1, "Head", "Divorced", "Home", 2, 50000),
        (1, "Head", "Divorced", "Home", 2, 60000)]
    assert _history(result, 10, "HouseholdKey", "MaritalStatus", "HomeAddress", "HomeOwnership") == [
        (1, "Married", "Home", "Mortgage"), (2, "Divorced", "Flat", "Rent")]
    assert _history(result, 30, "HouseholdKey", "HouseholdRole") == [(1, "Dependent")]


def test_grown_child_leaves_alone():
    result = _family(HEAD, WIFE, CHILD, (30, "", "", "", "2024-01-01", {"HomeAddress": "Room", "HomeOwnership": "Rent"}))
    assert _history(result, 30, "HouseholdKey", "HouseholdRole", "HomeAddress", "HomeOwnership") == [
        (1, "Dependent", "Home", "Mortgage"), (2, "Head", "Room", "Rent")]
    assert _history(result, 10, "HomeAddress") == _history(result, 20, "HomeAddress") == [("Home",)]


def test_leaving_home_means_the_new_homes_ownership():
    renting = [(*person[:5], {"HomeOwnership": "Rent"}) for person in (HEAD, WIFE, CHILD)]
    bought = (10, "", "", "", "2023-09-01", {"HomeOwnership": "Own"})
    result = _family(*renting, bought, (30, "", "", "", "2024-01-01", {"HomeAddress": "Room"}))
    assert _history(result, 30, "HomeAddress", "HomeOwnership") == [
        ("Home", "Rent"), ("Home", "Own"), ("Room", "Rent")]
    result = _family(*renting, bought, (20, "", "", "", "2024-01-01",
                                        {"MaritalStatus": "Divorced", "HomeAddress": "Flat"}))
    assert _history(result, 20, "HomeOwnership") == [("Rent",), ("Own",), ("Rent",)]
    assert _history(result, 10, "HomeOwnership") == [("Rent",), ("Own",), ("Own",)]


def test_raise_after_a_dropped_divorce_is_a_raise():
    result = _family(
        HEAD, WIFE,
        (20, "", "", "", "2022-01-01", {"MaritalStatus": "Divorced", "HomeAddress": "Flat"}),
        (10, "", "", "", "2023-01-01", {"MaritalStatus": "Divorced", "HomeAddress": "Room", "YearlyIncome": 40000}),
        (10, "", "", "", "2024-01-01", {"YearlyIncome": 46000}),
    )
    assert _history(result, 10, "HomeAddress", "YearlyIncome") == [("Home", 50000), ("Home", 50000), ("Home", 58000)]


def test_everyone_who_moves_abroad_gets_a_workplace_of_their_own():
    places = pd.DataFrame({"GeographyKey": [1, 2, 3], "Country": ["Germany", "Germany", "Spain"]})
    nearby = _family(HEAD, WIFE, (10, "", "", "", "2024-01-01", {"GeographyKey": 2, "HomeAddress": "New"}),
                     geography=places)
    assert nearby.groupby("CustomerID").WorkAddress.nunique().eq(1).all()
    abroad = _family(
        HEAD, WIFE, (10, "", "", "", "2024-01-01", {"GeographyKey": 3, "HomeAddress": "Casa", "WorkAddress": "Oficina"}),
        geography=places)
    now = abroad.loc[abroad.IsCurrent]
    assert now.GeographyKey.eq(3).all() and now.WorkAddress.nunique() == 2
    assert not now.WorkAddress.isin(["Office 10", "Office 20"]).any()


def test_events_before_registration_shape_the_first_version():
    late_wife = (20, "Spouse", "Female", "1986-05-01", "2023-01-01", {})
    result = _family(HEAD, (10, "", "", "", "2021-01-01", {"HomeAddress": "New", "NumberOfChildren": 3}), late_wife)
    assert _history(result, 20, "EffectiveStartDate", "HomeAddress", "NumberOfChildren", "HouseholdRole") == [
        (pd.Timestamp("2023-01-01"), "New", 3, "Spouse")]


# ------------------------------------------------------------- companies

def test_company_details_agree(data):
    customers, _, companies = data
    companies = companies.merge(
        customers[["CustomerKey", "Country", "CompanyName", "CustomerStartDate"]], on="CustomerKey")
    assert (companies.FoundedYear < companies.CustomerStartDate.dt.year).all()
    small = companies.CompanySize.isin(["Startup", "Small", "Medium"])
    at_home = companies.HeadquarterCountry == companies.Country
    assert at_home[small].all() and 0.6 < at_home[~small].mean() < 0.95
    assert (companies.AnnualRevenue / companies.NumberOfEmployees.astype(float)).between(8_000, 1_500_000).all()
    for country, forms in NAME_LEGAL_FORMS_BY_COUNTRY.items():
        here = companies.loc[companies.Country == country, "CompanyName"]
        assert here.str.endswith(tuple(" " + form for form in forms)).all()
    contacts = companies.loc[companies.Country == "Japan", "PrimaryContactName"].str.split(" ").str[-1]
    assert contacts.isin(load_names_by_language(NAMES)["Japanese"].male_last).all()


def test_companies_keep_their_name_and_company_email(data):
    customers = data[0]
    companies = customers.loc[customers.CustomerType == "Organization"]
    assert len(companies) > 100
    assert (companies.FullName == companies.CompanyName).all()
    user, domain = companies.EmailAddress.str.split("@").str[0], companies.EmailAddress.str.split("@").str[1]
    assert user.isin(ORG_EMAIL_PREFIXES).all()
    assert (domain == companies.CompanyName.map(org_domain_label)
            + companies.CustomerID.astype(str) + ".com").all()


def test_only_family_members_count_as_renamed():
    # Row 3 is an organization: its missing last name, NaN after a parquet round
    # trip, never equals itself and must not count as a rename.
    key = np.array([1, 1, 2, 0])
    role = np.array(["Head", "Spouse", "Head", None], dtype=object)
    last = np.array(["Smith", "Jones", "Brown", np.nan], dtype=object)
    renamed = share_family_details(
        np.random.default_rng(1), key, role, np.array(["Male", "Female", "Male", None], dtype=object),
        np.full(4, "Japan", dtype=object), last, np.zeros(4, dtype=np.int64),
        np.array(["Own", "Rent", "Rent", None], dtype=object), np.array([40, 38, 50, 0]))
    assert renamed.tolist() == [False, last[1] != "Jones", False, False]
    assert last[0] == "Smith" and last[2] == "Brown"


def test_company_ratings_point_the_right_way():
    n = 20_000
    rng = np.random.default_rng(5)
    churn = np.where(np.arange(n) % 2, 0.3, 2.2)
    out = generate_org_profile(
        rng, np.arange(1, n + 1), np.ones(n, dtype=bool), np.full(n, "Acme Inc", dtype=object),
        np.full(n, "US", dtype=object), np.full(n, np.datetime64("2021-03-01", "ns")), churn,
        load_people_pools("data/name_pools/people"), END,
        country=np.full(n, "United States", dtype=object), churn_ref=2.28, seed=1)
    revenue = out.groupby("CreditRating").AnnualRevenue.median()
    assert revenue[["AAA", "AA", "A", "BBB", "BB", "B"]].is_monotonic_decreasing
    share = out.CreditRating.value_counts(normalize=True)
    assert share["AAA"] < 0.08 and share["BBB"] > 0.2
    assert out.SatisfactionTier[churn < 1].isin(["Platinum", "Gold"]).mean() > 0.95
    assert out.SatisfactionTier[churn > 1].isin(["Bronze", "Silver"]).mean() > 0.95
