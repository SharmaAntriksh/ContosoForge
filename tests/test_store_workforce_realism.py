"""Are generated stores, warehouses and employees believable together?

Runs the real chain once on the shipped geography, with stores in about 20
countries, and checks what a reader of the data would notice.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.defaults import (
    EMPLOYEE_MAX_AGE,
    EMPLOYEE_PAY_BY_COUNTRY,
    EMPLOYEE_STAFF_HOURLY_BAND_BY_ROLE,
    ONLINE_STORE_KEY_BASE,
    STORE_PHONE_FORMATS,
)
from src.dimensions.employees import run_employee_store_assignments, run_employees
from src.dimensions.employees.assignment_core import staffing_slack
from src.dimensions.geography import run_geography
from src.dimensions.stores import run_stores
from src.dimensions.warehouses.generator import run_warehouses
from src.engine.config.config_schema import AppConfig

CURRENCIES = [
    "USD", "CAD", "EUR", "GBP", "CHF", "SEK", "NOK", "DKK", "PLN", "AUD", "JPY", "CNY", "INR",
]
START, END = pd.Timestamp("2021-01-01"), pd.Timestamp("2025-12-31")


def _build(root: Path, **stores) -> dict[str, pd.DataFrame]:
    import src.versioning.version_store as vs

    cfg = AppConfig.model_validate({
        "defaults": {"seed": 42, "dates": {"start": str(START.date()), "end": str(END.date())}},
        "stores": {
            "num_stores": 200, "online_stores": 5, "use_name_pools": True,
            "closing": {"enabled": True, "close_share": 0.20}, **stores,
        },
        "employees": {"transfers": {"enabled": True, "annual_rate": 0.40}},
        "warehouses": {},
        "geography": {},
        "exchange_rates": {"from_currencies": CURRENCIES, "to_currencies": ["USD"]},
    })
    folder = root / "data"
    folder.mkdir()

    saved, vs.VERSION_DIR = vs.VERSION_DIR, root / "versions"
    vs.VERSION_DIR.mkdir()
    try:
        run_geography(cfg, folder)
        run_stores(cfg, folder)
        run_warehouses(cfg, folder)
        run_employees(cfg, folder)
        run_employee_store_assignments(cfg, folder)
    finally:
        vs.VERSION_DIR = saved

    out = {
        name: pd.read_parquet(folder / f"{name}.parquet")
        for name in ("geography", "stores", "warehouses", "employees", "employee_store_assignments")
    }
    for frame in out.values():
        for column in frame.columns:
            if column.endswith("Date"):
                frame[column] = pd.to_datetime(frame[column])
    place = out["geography"].set_index("GeographyKey")
    for name in ("stores", "employees"):
        out[name]["_Country"] = out[name]["GeographyKey"].map(place["Country"])
    out["stores"]["_City"] = out["stores"]["GeographyKey"].map(place["City"])
    return out


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return _build(tmp_path_factory.mktemp("workforce"))


@pytest.fixture(scope="module")
def openings(tmp_path_factory):
    """Stores also open during the data, so some replace a store that closes."""
    return _build(
        tmp_path_factory.mktemp("openings"), allow_mid_window_openings=True,
        opening={"start": "2016-01-01", "end": "2024-06-30"},
    )


class TestStores:
    def test_names_are_unique(self, data, openings):
        assert data["stores"]["StoreName"].is_unique
        assert openings["stores"]["StoreName"].is_unique

    def test_phone_has_the_code_of_the_country(self, data):
        stores = data["stores"]
        assert stores["_Country"].nunique() > 12
        for country, phones in stores.groupby("_Country")["Phone"]:
            code = STORE_PHONE_FORMATS[country].split()[0]
            assert phones.str.startswith(code + " ").all(), (country, phones.iloc[0])

    def test_renovated_stores_reopen(self, data):
        stores = data["stores"]
        closed = stores["Status"].astype(str) == "Closed"
        assert stores["RenovationStartDate"].notna().any()
        assert not (closed & stores["RenovationStartDate"].notna()).any()
        reopened = (stores["Status"].astype(str) == "Open") & stores["RenovationEndDate"].notna()
        assert not stores.loc[reopened, "StoreDescription"].str.contains("(renovating)", regex=False).any()

    def test_no_close_reason_dominates(self, data):
        closed = data["stores"][data["stores"]["ClosingDate"].notna()]
        share = closed["CloseReason"].value_counts(normalize=True)
        assert len(share) >= 4
        assert share.max() < 0.6

    def test_a_moved_store_reopens_nearby_under_its_own_brand(self, openings):
        stores = openings["stores"].set_index("StoreKey")
        moved = stores[stores["SuccessorStoreKey"].notna()]
        assert len(moved)
        new = stores.loc[moved["SuccessorStoreKey"].astype(int)]
        assert new["_City"].tolist() == moved["_City"].tolist()
        assert new["StoreType"].astype(str).tolist() == moved["StoreType"].astype(str).tolist()
        for (_, old), (_, successor) in zip(moved.iterrows(), new.iterrows()):
            assert old["StoreName"].split(old["_City"])[0] == successor["StoreName"].split(old["_City"])[0]

    def test_no_manager_for_a_single_store(self, data):
        stores = data["stores"]
        assert stores.groupby("StoreDistrictId").size().min() >= 4
        assert stores.groupby("StoreRegionId")["StoreDistrictId"].nunique().min() >= 2


class TestWarehouses:
    def test_country_is_that_of_the_city(self, data):
        warehouses, place = data["warehouses"], data["geography"].set_index("GeographyKey")
        assert warehouses["GeographyKey"].isin(place.index).all()
        local = warehouses[warehouses["Country"] != "Global"]
        assert local["Country"].tolist() == local["GeographyKey"].map(place["Country"]).tolist()

    def test_every_warehouse_serves_several_stores(self, data):
        served = data["stores"]["WarehouseKey"].value_counts()
        assert served.min() >= 3

    def test_capacity_follows_floor_space(self, data):
        ratio = data["warehouses"]["Capacity"] / data["warehouses"]["SquareFootage"]
        assert ratio.max() / ratio.min() < 1.6


class TestEmployees:
    def test_managers_have_the_name_and_gender_of_their_store(self, data):
        employees = data["employees"]
        managers = employees[employees["Title"] == "Store Manager"]
        names = data["stores"].set_index("StoreKey")["StoreManager"]
        assert managers["EmployeeName"].tolist() == managers["HomeStoreKey"].map(names).tolist()

        # Among the staff, most first names belong to one gender.
        staff = employees[employees["OrgLevel"] == 6]
        women = (staff["Gender"] == "Female").groupby(staff["FirstName"]).mean()
        usual = managers["FirstName"].map(women)
        clear = usual.isin([0.0, 1.0])
        assert clear.sum() > 50
        agrees = (usual[clear] == 1.0) == (managers.loc[clear, "Gender"] == "Female")
        assert agrees.mean() > 0.95

    def test_last_names_fit_the_country(self, data):
        staff = data["employees"].dropna(subset=["_Country"])
        names = {c: set(g["LastName"]) for c, g in staff.groupby("_Country")}
        for one, other in (("Japan", "Germany"), ("China", "France"), ("Italy", "Sweden")):
            assert not names[one] & names[other]

    def test_staff_join_at_different_times_and_not_before_the_store(self, data):
        staff = data["employees"].dropna(subset=["HomeStoreKey"])
        opened = staff["HomeStoreKey"].map(data["stores"].set_index("StoreKey")["OpeningDate"])
        assert (staff["HireDate"] >= opened - pd.Timedelta(days=60)).all()
        assert staff["HireDate"].value_counts().max() < 0.02 * len(staff)

    def test_nobody_works_past_retirement_age(self, data):
        employees = data["employees"]
        last_day = employees["TerminationDate"].fillna(END)
        assert ((last_day - employees["BirthDate"]).dt.days / 365.25).max() < EMPLOYEE_MAX_AGE + 1

    def test_pay_depends_on_country_and_role(self, data):
        staff = data["employees"][data["employees"]["OrgLevel"] == 6]
        mean = staff.groupby("_Country")["BaseRate"].mean()
        assert mean["United States"] > 1.5 * mean["Japan"] > 2 * mean["India"]
        local = staff["BaseRate"] / staff["_Country"].map(EMPLOYEE_PAY_BY_COUNTRY)
        for role, rates in local.groupby(staff["Title"]):
            low, high = EMPLOYEE_STAFF_HOURLY_BAND_BY_ROLE[role]
            assert rates.between(low - 0.1, high + 0.1).all(), role
        by_role = local.groupby(staff["Title"]).mean()
        assert by_role["Cashier"] < by_role["Sales Associate"] < by_role["Customer Support"]

    def test_pay_rises_with_years_of_service(self, data):
        cashiers = data["employees"][data["employees"]["Title"] == "Cashier"]
        local = cashiers["BaseRate"] / cashiers["_Country"].map(EMPLOYEE_PAY_BY_COUNTRY)
        years = (END - cashiers["HireDate"]).dt.days
        assert local.rank().corr(years.rank()) > 0.2

    def test_everyone_earns_less_than_their_manager(self, data):
        employees = data["employees"].set_index("EmployeeKey")
        reports = employees.dropna(subset=["ParentEmployeeKey"])
        manager = employees.loc[reports["ParentEmployeeKey"].astype(int), "BaseRate"]
        assert (manager.to_numpy(float) > reports["BaseRate"].to_numpy(float)).all()

    def test_emergency_contacts_are_family(self, data):
        employees = data["employees"]
        contact = employees["EmergencyContactName"]
        assert (contact != employees["FirstName"] + " " + employees["LastName"]).all()
        same = np.array([
            name.endswith(" " + last) for name, last in zip(contact, employees["LastName"])
        ])
        assert 0.4 < same.mean() < 0.95
        assert contact.isin(employees["EmployeeName"]).mean() < 0.10


class TestAssignments:
    @pytest.fixture(params=["data", "openings"])
    def frames(self, request):
        return request.getfixturevalue(request.param)

    def test_nobody_is_moved_to_another_country(self, frames):
        country = frames["stores"].set_index("StoreKey")["_Country"]
        moves = frames["employee_store_assignments"]
        assert (moves["AssignmentSequence"] > 1).sum() > 500
        assert moves["StoreKey"].map(country).groupby(moves["EmployeeKey"]).nunique().max() == 1

    def test_people_dismissed_at_a_closure_worked_there_until_the_end(self, frames):
        employees = frames["employees"].set_index("EmployeeKey")
        dismissed = employees[employees["TerminationReason"] == "Store Closure"]
        moves = frames["employee_store_assignments"]
        last = moves.sort_values("StartDate").groupby("EmployeeKey")["StoreKey"].last()
        assert len(dismissed) > 50
        assert (last[dismissed.index] == dismissed["HomeStoreKey"]).all()

    def test_open_stores_stay_near_their_plan(self, frames):
        stores = frames["stores"]
        stores = stores[
            (stores["StoreKey"] < ONLINE_STORE_KEY_BASE) & (stores["Status"].astype(str) == "Open")
        ]
        moves = frames["employee_store_assignments"]
        final = moves.loc[moves["EndDate"] >= END, "StoreKey"].value_counts()
        people = stores["StoreKey"].map(final).fillna(0)
        # Two more than the slack, for the stores of a country that has no room left.
        slack = stores["EmployeeCount"].map(staffing_slack) + 2
        assert ((people - stores["EmployeeCount"]).abs() <= slack).all()
        by_type = people.groupby(stores["StoreType"].astype(str)).sum() / stores.groupby(
            stores["StoreType"].astype(str)
        )["EmployeeCount"].sum()
        assert by_type.between(0.9, 1.3).all(), by_type.to_dict()

    def test_every_open_store_has_a_salesperson_every_day(self, frames):
        days = pd.date_range(START, END)
        stores = frames["stores"]
        sellers = frames["employee_store_assignments"]
        sellers = sellers[sellers["RoleAtStore"].isin(["Sales Associate", "Online Sales Representative"])]
        by_store = dict(list(sellers.groupby("StoreKey")))
        for store in stores.itertuples():
            is_open = days >= store.OpeningDate
            if pd.notna(store.ClosingDate):
                is_open &= days < store.ClosingDate
            if pd.notna(store.RenovationStartDate):
                is_open &= ~((days >= store.RenovationStartDate) & (days < store.RenovationEndDate))
            covered = np.zeros(len(days), dtype=bool)
            for row in by_store[store.StoreKey].itertuples():
                covered |= (days >= row.StartDate) & (days <= row.EndDate)
            assert (covered | ~is_open).all(), store.StoreKey
