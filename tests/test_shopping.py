"""Where people shop, through which channel, and what they buy.

The first part tests the choices on small hand-made tables. The second part
generates one dataset and checks that the sales look like real shopping.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import src.versioning.version_store as versions
from src.defaults import (
    BASKET_GROUPS,
    SEASONALITY_MONTH_FACTORS,
    SHOPPING_KINDS,
    SUBCATEGORY_SHOPPING,
)
from src.dimensions.stores.geo import _sample_geography_keys
from src.facts.sales.prep.shopping import (
    build_product_shopping,
    build_store_choice,
    build_store_ranges,
)
from src.facts.sales.sales_logic.core.delivery import compute_dates, handed_over_at_once
from src.facts.sales.sales_logic.core.product_choice import (
    SEASON_CODES,
    Buyers,
    ProductTables,
    choose_needs,
    choose_products,
    replacement_due,
    season_factors,
)
from src.facts.sales.sales_logic.core.store_choice import (
    choose_channels,
    choose_stores,
    geography_on_date,
    pick_stacked,
    stacked_cdf,
)
from tests import sales_gen

DAY = int(np.datetime64("2023-03-15", "D").astype(np.int64))


# ---------------------------------------------------------------------------
# Curated tables
# ---------------------------------------------------------------------------
def test_shopping_tables_name_existing_kinds_and_subcategories():
    assert {rule[0] for rule in SUBCATEGORY_SHOPPING.values()} == set(SHOPPING_KINDS)
    for group, members in BASKET_GROUPS.items():
        assert len(members) >= 2 and set(members) <= set(SUBCATEGORY_SHOPPING), group
    assert set(SEASONALITY_MONTH_FACTORS) == set(SEASON_CODES)
    assert all(len(v) == 12 and min(v) > 0 for v in SEASONALITY_MONTH_FACTORS.values())


def test_every_subcategory_of_the_catalog_has_a_shopping_rule():
    path = sales_gen.REPO_ROOT / "data" / "contoso_products" / "product_subcategory.parquet"
    if not path.exists():
        pytest.skip("catalog source not available")
    names = set(pd.read_parquet(path, columns=["Subcategory"])["Subcategory"].str.strip())
    assert names <= set(SUBCATEGORY_SHOPPING), names - set(SUBCATEGORY_SHOPPING)


def test_popular_products_sell_more_and_subcategories_keep_their_share():
    names = {1: "Beverages", 2: "Televisions"}
    subcat = np.repeat([1, 2], 10)
    popularity = np.tile(np.linspace(20, 95, 10), 2)
    shop = build_product_shopping(subcat, None, names, popularity, np.ones(20), np.zeros(20))
    weight = shop.product_base_weight
    assert np.all(np.diff(weight[:10]) > 0)
    assert weight[9] > 20 * weight[0]
    shares = np.bincount(shop.product_subcat_pos, weights=weight)
    np.testing.assert_allclose(shares, [SUBCATEGORY_SHOPPING[n][1] for n in names.values()])


# ---------------------------------------------------------------------------
# Seasons and replacement
# ---------------------------------------------------------------------------
def test_weather_seasons_are_reversed_in_the_south_but_holidays_are_not():
    season = np.array([0, SEASON_CODES["Winter"], SEASON_CODES["Summer"], SEASON_CODES["Holiday"]])
    north, south = season_factors(season, 1, False), season_factors(season, 1, True)
    assert north[0] == south[0] == 1.0
    assert north[1] > 1.2 > 0.8 > south[1]
    assert south[2] > 1.2 > 0.8 > north[2]
    december = season_factors(season, 12, True)
    assert december[3] == season_factors(season, 12, False)[3] > 1.5


def test_large_items_are_due_once_per_cycle_and_not_soon_again():
    customers = np.arange(1, 401)
    cycle = np.array([0, 24])
    due = np.stack([replacement_due(customers, cycle, 600 + m) for m in range(240)])
    assert due[:, :, 0].all()                       # no cycle: any month
    per_customer = due[:, :, 1].sum(axis=0)
    assert per_customer.min() >= 9 and per_customer.max() <= 11
    for c in range(50):
        assert np.diff(np.flatnonzero(due[:, c, 1])).min() >= 12


# ---------------------------------------------------------------------------
# Stores
# ---------------------------------------------------------------------------
def _world():
    """Cities: 1 and 2 in country A, 3 in B, 4 in C without stores. Store 9 is online."""
    geography = pd.DataFrame({
        "GeographyKey": [1, 2, 3, 4],
        "Country": ["A", "A", "B", "C"],
        "Latitude": [50.0, 52.0, -30.0, 48.0],
        "Longitude": [0.0, 3.0, 20.0, 9.0],
    })
    store_geo = {1: 1, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2, 7: 3, 8: 3, 9: 1}
    keys = np.array(sorted(store_geo))
    types = {k: "Supermarket" for k in keys.tolist()} | {9: "Online"}
    weight = np.ones(keys.size)
    weight[-1] = 0.5
    tables = build_store_choice(geography, keys, store_geo, types, weight)
    country = {"A": 0, "B": 1, "C": 2}
    geo_country = np.array([-1, 0, 0, 1, 2])
    dense = lambda value: np.full(10, np.datetime64(value, "D"))  # noqa: E731
    return SimpleNamespace(
        store_keys=keys,
        store_to_country_id=np.array(
            [-1] + [country[geography.Country[store_geo[k] - 1]] for k in keys.tolist()]),
        geo_to_country_id=geo_country,
        store_demand_weight=np.concatenate(([0.0], weight)),
        store_open_day=dense("2000-01-01"), store_close_day=dense("2100-01-01"),
        store_reno_start_day=dense("2100-01-01"), store_reno_end_day=dense("2000-01-01"),
        store_carries_subcat=None, customer_is_organization_by_key=None,
        customer_scd2_active=False, customer_scd2_geography=None,
        **tables,
    )


def _choose(state, customers, days, geo, **kwargs):
    customers = np.asarray(customers)
    days = np.broadcast_to(days, customers.shape)
    geo = np.broadcast_to(geo, customers.shape)
    return choose_stores(state, customers, days, geo, state.store_keys, **kwargs)


def test_people_shop_near_home_and_rarely_abroad():
    state = _world()
    store, abroad = _choose(state, np.arange(1, 20_001), DAY, 1)
    online = store == 9
    assert 0.002 < abroad.mean() < 0.015
    assert set(store[abroad]) <= {7, 8}
    home = store[~abroad & ~online]
    assert set(home) <= {1, 2, 3, 4, 5, 6}
    assert np.isin(home, [1, 2, 3, 4]).mean() > 0.9   # the own city, not the other one


def test_customers_have_a_usual_store():
    state = _world()
    customers = np.repeat(np.arange(1, 301), 60)
    days = DAY + np.tile(np.arange(60), 300)
    store, _ = _choose(state, customers, days, 1)
    visits = pd.crosstab(customers, store)
    top = visits.max(axis=1) / visits.sum(axis=1)
    assert 0.5 < top.mean() < 0.9
    assert visits.idxmax(axis=1).nunique() >= 4       # not the same store for everyone


def test_one_store_per_customer_and_day_whatever_the_order_of_the_rows():
    state = _world()
    customers = np.tile(np.arange(1, 5001), 2)
    store, abroad = _choose(state, customers, DAY, 1)
    assert np.array_equal(store[:5000], store[5000:])
    perm = np.random.default_rng(3).permutation(customers.size)
    again, _ = _choose(state, customers[perm], DAY, 1)
    assert np.array_equal(again, store[perm])


def test_closed_and_renovated_stores_get_no_orders():
    state = _world()
    state.store_close_day[1] = np.datetime64("2023-01-01")
    state.store_reno_start_day[2] = np.datetime64("2023-03-01")
    state.store_reno_end_day[2] = np.datetime64("2023-04-01")
    state.store_open_day[3] = np.datetime64("2023-06-01")
    store, _ = _choose(state, np.arange(1, 5001), DAY, 1)
    assert not np.isin(store, [1, 2, 3]).any()
    reopened = int(np.datetime64("2023-04-01", "D").astype(np.int64))
    store, _ = _choose(state, np.arange(1, 5001), reopened, 1)
    assert (store == 2).any()


def test_country_without_a_store_buys_online():
    state = _world()
    store, abroad = _choose(state, np.arange(1, 2001), DAY, 4)
    assert set(store[~abroad]) == {9}


def test_a_need_leads_to_a_store_that_carries_it():
    state = _world()
    carries = np.ones((10, 2), dtype=bool)
    carries[[1, 2, 3, 5, 6, 7, 8], 1] = False       # only store 4 and the online store
    state.store_carries_subcat = carries
    customers = np.arange(1, 5001)
    store, abroad = _choose(state, customers, DAY, 1, need=np.ones(5000, dtype=np.int64))
    assert set(store[~abroad]) <= {4, 9} and (store == 4).any()


def test_only_an_order_about_a_need_leaves_the_store_of_the_day():
    state = _world()
    carries = np.ones((10, 2), dtype=bool)
    carries[[1, 2, 3, 5, 6, 7, 8], 1] = False
    state.store_carries_subcat = carries
    customers = np.tile(np.arange(1, 5001), 3)
    need = np.concatenate((np.full(10_000, -1), np.ones(5000, dtype=np.int64)))
    store, abroad = _choose(state, customers, DAY, 1, need=need)
    usual, again, needed = store.reshape(3, 5000)
    assert np.array_equal(usual, again)
    home = ~abroad[:5000]
    has_it = carries[usual, 1]
    assert np.array_equal(needed[home & has_it], usual[home & has_it])
    assert set(needed[home & ~has_it]) <= {4, 9}          # another one within reach
    assert np.array_equal(needed[~home], usual[~home])    # one trip, one place


def test_address_on_the_order_date_decides():
    days = np.array(["2020-01-01", "2023-06-01"], dtype="datetime64[D]").astype(np.int64)
    state = SimpleNamespace(
        customer_geo_key=np.array([0, 3, 2]), customer_scd2_active=True,
        customer_scd2_geography=np.array([[1, 3], [2, 2]]),
        customer_scd2_starts=np.array([days, [days[0], np.iinfo(np.int64).max]]),
        cust_key_to_pool_idx=np.array([-1, 0, 1]),
    )
    before, after = DAY, DAY + 200
    assert geography_on_date([1, 1, 2], [before, after, after], state).tolist() == [1, 3, 2]
    state.customer_scd2_active = False
    assert geography_on_date([1, 2], [before, before], state).tolist() == [3, 2]


def test_store_ranges_fit_the_type_of_store():
    names = dict(enumerate(SUBCATEGORY_SHOPPING, start=1))
    n = len(names)
    shop = build_product_shopping(
        np.arange(1, n + 1), None, names, None, np.ones(n), np.zeros(n))
    coverage = {"Online": 1.0, "Hypermarket": 0.85, "Supermarket": 0.5, "Convenience": 0.25}
    types = np.array(["Online", "Hypermarket", "Supermarket", "Convenience", "Convenience"])
    ranges = build_store_ranges(np.arange(1, 6), types, shop, coverage, seed=1)
    kinds = shop.subcat_kind
    assert ranges[1].all()
    for key, share in ((2, 0.85), (3, 0.5), (4, 0.25)):
        assert ranges[key].sum() == round(share * n)
    assert ranges[4][kinds == "staple"].all()
    assert not ranges[4][kinds == "large"].any() and not ranges[3][kinds == "large"].any()
    assert ranges[2][kinds == "large"].any()
    assert not np.array_equal(ranges[4], ranges[5])   # two stores of one type differ


# ---------------------------------------------------------------------------
# Channels
# ---------------------------------------------------------------------------
def _channel_state(access):
    return SimpleNamespace(
        store_channel_keys=[None, np.array([1, 2, 7])],
        channel_prob_by_store=[None, np.array([0.5, 0.3, 0.2])],
        customer_digital_access_by_key=access,
        digital_access_shares=(0.75, 0.5),
    )


def test_channels_follow_the_customers_account_and_app():
    n = 60_000
    access = np.array([0, 1, 3, 3])[np.arange(n) % 4]     # bit 1 account, bit 2 app
    channel = choose_channels(
        _channel_state(access), np.ones(n, int), np.arange(n), np.zeros(n, bool),
        np.random.default_rng(0).random(n))
    assert set(channel[access == 0]) == {1}
    assert set(channel[access == 1]) == {1, 2}
    assert set(channel[access == 3]) == {1, 2, 7}


def test_orders_on_a_trip_are_bought_in_the_store():
    n = 500
    channel = choose_channels(
        _channel_state(np.full(n, 3)), np.ones(n, int), np.arange(n), np.ones(n, bool),
        np.random.default_rng(0).random(n))
    assert set(channel) == {1}


def test_stacked_cdf_draws_each_row_from_its_own_weights():
    weights = np.array([[1.0, 0.0, 3.0], [0.0, 5.0, 0.0]])
    cdf = stacked_cdf(weights)
    u = np.random.default_rng(1).random(40_000)
    first = pick_stacked(cdf, 3, np.zeros(u.size, int), u)
    assert set(first) == {0, 2} and abs((first == 2).mean() - 0.75) < 0.01
    assert set(pick_stacked(cdf, 3, np.ones(u.size, int), u)) == {1}
    assert pick_stacked(cdf, 3, np.array([0, 1]), np.array([1.0, 1.0])).tolist() == [2, 1]


# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------
_SUBCATS = ("Laptops", "Computers Accessories", "Beverages", "T-Shirts & Tops", "Televisions")
_PER_SUBCAT = 30


def _product_state(**changes):
    names = dict(enumerate(_SUBCATS, start=1))
    subcat = np.repeat(np.arange(1, 6), _PER_SUBCAT)
    n = subcat.size
    category = np.array([3, 3, 10, 9, 2])[subcat - 1]
    price = np.tile(np.linspace(1.0, 2.0, _PER_SUBCAT), 5) * np.array([800, 20, 3, 25, 600])[subcat - 1]
    score = np.argsort(np.argsort(price, kind="stable"), kind="stable") / (n - 1) * 2 - 1
    shop = build_product_shopping(subcat, category, names, np.full(n, 50.0), price, score)
    gender = np.zeros(n, dtype=np.int8)
    shirts = np.flatnonzero(subcat == 4)
    gender[shirts] = np.arange(_PER_SUBCAT) % 2 + 1
    state = {name: getattr(shop, name) for name in shop.__dataclass_fields__}
    return SimpleNamespace(**{
        **state, "product_target_gender": gender, "product_channel_eligible": None,
        "store_carries_subcat": None, **changes,
    })


def _buyers(n, lines=1, **changes):
    values = dict(
        customer=np.arange(1, n + 1), store=np.ones(n, int), channel_group=np.zeros(n, int),
        south=np.zeros(n, int), gender=np.zeros(n, int), is_org=np.zeros(n, bool),
        income=np.zeros(n), org_categories=np.zeros(n, np.uint32), lines=np.full(n, lines),
        main=np.ones(n, bool), need=np.full(n, -1),
    )
    return Buyers(**{**values, **changes})


def _tables(state):
    tables = ProductTables(state)
    tables.for_month(0, lambda south: state.product_base_weight)
    return tables


def test_product_weights_are_built_on_first_use_and_kept_for_one_month():
    state = _product_state()
    tables, built = ProductTables(state), []

    def weights_of(month):
        return lambda south: built.append((month, south)) or state.product_base_weight * (month + 1)

    tables.for_month(0, weights_of(0))
    first = tables.context(0, 0, 0)
    tables.context(0, 0, 1)
    tables.for_month(0, weights_of(0))                     # the next chunk, same month
    assert tables.context(0, 0, 0) is first
    assert built == [(0, False)]                           # no southern customer yet
    tables.context(0, 1, 0)
    tables.for_month(1, weights_of(1))
    assert tables.weights == {}
    np.testing.assert_allclose(tables.context(0, 0, 0).mass, 2 * first.mass)
    assert built == [(0, False), (0, True), (1, False)]


def _buy(state, buyers, month=640, order=None, *, basket=0.0, income=0.0, org=0.0):
    order = np.arange(1, buyers.customer.size + 1) if order is None else order
    got = choose_products(
        _tables(state), buyers, order, month, basket=basket, income_strength=income, org_strength=org)
    return got, np.asarray(state.product_subcat_pos)[got]


def test_no_product_twice_in_an_order():
    got, _ = _buy(_product_state(), _buyers(4000, lines=8), basket=0.9)
    per_order = np.sort(got.reshape(4000, 8), axis=1)
    assert (np.diff(per_order, axis=1) > 0).all()


def test_products_do_not_depend_on_the_batch_or_the_order_of_the_rows():
    state = _product_state()
    buyers = _buyers(3000, lines=3)
    numbers = np.arange(1, 3001)
    got = _buy(state, buyers, basket=0.5, income=0.4, order=numbers)[0].reshape(3000, 3)
    perm = np.random.default_rng(0).permutation(3000)
    again = _buy(state, buyers.part(perm), basket=0.5, income=0.4, order=numbers[perm])[0]
    assert np.array_equal(again.reshape(3000, 3), got[perm])


def test_accessories_go_with_the_device():
    state = _product_state()
    need = np.zeros(6000, dtype=np.int64)               # every order starts with a laptop
    second = {}
    for basket in (0.0, 0.8):
        _, subcat = _buy(state, _buyers(6000, lines=2, need=need), basket=basket)
        pairs = subcat.reshape(6000, 2)
        assert (pairs[:, 0] == 0).all() and (pairs[:, 1] != 0).all()
        second[basket] = (pairs[:, 1] == 1).mean()
    assert second[0.8] > 0.8 > 0.5 > second[0.0]


def test_gender_guides_clothes_and_income_the_price():
    state = _product_state()
    only_shirts = np.full(8000, 3)
    women, _ = _buy(state, _buyers(8000, need=only_shirts, gender=np.full(8000, 2)))
    target = state.product_target_gender[women]
    assert 0.75 < (target == 2).mean() < 0.95
    poor, _ = _buy(state, _buyers(8000, need=only_shirts, income=np.full(8000, -1.0)), income=0.8)
    rich, _ = _buy(state, _buyers(8000, need=only_shirts, income=np.full(8000, 1.0)), income=0.8)
    assert state.product_price_rank[rich].mean() > 0.1 > -0.1 > state.product_price_rank[poor].mean()


def test_companies_prefer_the_categories_of_their_industry():
    state = _product_state()
    mask = np.full(8000, 1 << 9, dtype=np.uint32)       # category 10
    buyers = _buyers(8000, is_org=np.ones(8000, bool), org_categories=mask)
    plain, wanted = _buy(state, buyers)[1], _buy(state, buyers, org=1.0)[1]
    assert (wanted == 2).mean() > (plain == 2).mean() + 0.1


def test_everyday_goods_are_bought_again():
    state = _product_state()
    customers = np.repeat(np.arange(1, 501), 10)
    def repeats(subcat):
        got, _ = _buy(state, _buyers(5000, customer=customers, need=np.full(5000, subcat)))
        return 1 - pd.Series(got).groupby(customers).nunique().mean() / 10
    assert repeats(2) > 0.4 > 0.25 > repeats(3)         # drinks against shirts


def test_stores_sell_only_what_they_carry_and_channels_what_they_can():
    carries = np.ones((2, 5), dtype=bool)
    carries[1, [0, 4]] = False
    eligible = np.ones((5 * _PER_SUBCAT, 4), dtype=np.int8)
    eligible[::2, 0] = 0
    state = _product_state(store_carries_subcat=carries, product_channel_eligible=eligible)
    got, subcat = _buy(state, _buyers(5000, lines=4), basket=0.5)
    assert not np.isin(subcat, [0, 4]).any()
    assert (eligible[got, 0] == 1).all()


def test_needs_keep_the_normal_share_and_only_main_orders_have_them():
    state = _product_state(subcat_cycle_months=np.array([4, 0, 0, 0, 0]))
    main = np.arange(40_000) % 2 == 0
    buyers = _buyers(40_000, main=main, customer=np.repeat(np.arange(1, 20_001), 2))
    counts = []
    for month in range(600, 648):
        need = choose_needs(
            _tables(state), buyers, np.arange(1, 40_001) + month * 100_000, month,
            orders_per_customer=2.0, income_strength=0.0)
        assert (need[~main] == -1).all()
        counts.append((need == 0).mean())
    share = SUBCATEGORY_SHOPPING["Laptops"][1] / sum(SUBCATEGORY_SHOPPING[s][1] for s in _SUBCATS)
    assert 0.5 * share < np.mean(counts) <= 1.1 * share


# ---------------------------------------------------------------------------
# A generated dataset
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def data(tmp_path_factory):
    base = tmp_path_factory.mktemp("shopping")
    cfg = sales_gen.small_config(
        dims_dir=base / "dims", scratch_dir=base / "scratch", final_dir=base / "final",
        workers=2, chunk_size=40_000, total_rows=80_000, customers=4_000, seed=77)
    (base / "dims").mkdir()
    cfg["scale"]["stores"] = 60
    cfg["scale"]["products"] = {"catalog": "all", "rows": 2500}
    cfg["customers"]["scd2"]["enabled"] = True
    cfg["returns"]["enabled"] = True
    cfg["complaints"]["enabled"] = True
    source = Path(cfg["exchange_rates"].get(
        "master_file", "data/exchange_rates_master/fx_master.parquet")).resolve()
    if source.exists():
        shutil.copyfile(source, base / "fx_master.parquet")
        cfg["exchange_rates"]["master_file"] = str(base / "fx_master.parquet")
    (base / "versions").mkdir()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(versions, "VERSION_DIR", base / "versions")
        sales_gen.run_pipeline_stage(base, cfg, "dimensions")
        sales_gen.run_pipeline_stage(base, cfg, "sales")

    def dim(name):
        return pd.read_parquet(base / "dims" / f"{name}.parquet")

    def fact(name):
        return pd.read_parquet(next((base / "final").rglob(f"{name}.parquet")))

    sales = fact("sales")
    for column in ("OrderDate", "DueDate", "DeliveryDate"):
        sales[column] = pd.to_datetime(sales[column])
    customers = dim("customers").set_index("CustomerKey")
    stores = dim("stores").set_index("StoreKey")
    geography = dim("geography").set_index("GeographyKey")["Country"]
    products = dim("products").set_index("ProductKey")
    subcats = dim("product_subcategory").set_index("SubcategoryKey")["Subcategory"]
    profile = dim("product_profile").set_index("ProductKey")
    sales["Person"] = sales["CustomerKey"].map(customers["CustomerID"])
    sales["Private"] = sales["CustomerKey"].map(customers["CustomerType"]).eq("Individual")
    sales["Home"] = sales["CustomerKey"].map(customers["GeographyKey"]).map(geography)
    sales["StoreCountry"] = sales["StoreKey"].map(stores["GeographyKey"]).map(geography)
    sales["StoreType"] = sales["StoreKey"].map(stores["StoreType"])
    sales["Subcategory"] = sales["ProductKey"].map(products["SubcategoryKey"]).map(subcats)
    sales["ShippingClass"] = sales["ProductKey"].map(profile["ShippingClass"])
    sales["Season"] = sales["ProductKey"].map(profile["SeasonalityProfile"])
    return SimpleNamespace(
        sales=sales, dim=dim, fact=fact, customers=customers, stores=stores, geography=geography)


def _line_keys(frame, line="OrderLineNumber"):
    return pd.MultiIndex.from_frame(frame[["OrderNumber", line]].astype("int64"))


def test_people_buy_in_the_country_where_they_live_on_that_date(data):
    physical = data.sales[data.sales["StoreType"] != "Online"]
    with_store = set(data.stores.loc[data.stores["StoreType"] != "Online", "GeographyKey"].map(data.geography))
    at_home = physical[physical["Home"].isin(with_store)]
    assert (at_home["Home"] == at_home["StoreCountry"]).mean() > 0.95

    homes = at_home.groupby("Person")["Home"].nunique()
    moved = at_home[at_home["Person"].isin(homes[homes > 1].index)]
    assert len(moved) > 100
    assert (moved["Home"] == moved["StoreCountry"]).mean() > 0.9


def test_nobody_is_in_stores_of_two_countries_on_one_day(data):
    in_store = data.sales[(data.sales["ChannelKey"] == 1) & (data.sales["StoreType"] != "Online")]
    assert in_store.groupby(["Person", "OrderDate"])["StoreCountry"].nunique().max() == 1


def test_orders_respect_accounts_ranges_and_products(data):
    sales = data.sales
    assert not sales.duplicated(["OrderNumber", "ProductKey"]).any()
    n_subcats = sales["Subcategory"].nunique()
    per_store = sales.groupby(["StoreType", "StoreKey"])["Subcategory"].nunique()
    assert per_store["Convenience"].max() <= round(0.25 * n_subcats) + 1
    assert per_store["Supermarket"].max() <= round(0.50 * n_subcats) + 1
    profile = data.dim("customer_profile").set_index("CustomerKey")
    if "HasMobileApp" in profile.columns:
        app = sales[sales["ChannelKey"] == 7]
        assert app["CustomerKey"].map(profile["HasMobileApp"]).astype(bool).all()


def test_quantities_fit_the_product_and_the_buyer(data):
    private = data.sales[data.sales["Private"]]
    units = private.groupby("Subcategory")["Quantity"].mean()
    assert units["Beverages"] > 2.0 and units["T-Shirts & Tops"] < 1.7
    large = private[private["Subcategory"].isin(["Refrigerators", "Televisions", "Washers & Dryers"])]
    assert large["Quantity"].mean() < 1.15 and large["Quantity"].max() <= 3
    months = large.groupby(["Person", "Subcategory", large["OrderDate"].dt.to_period("M")])
    assert months["OrderNumber"].nunique().max() == 1
    company = data.sales[~data.sales["Private"]]
    assert company["Quantity"].mean() > 2 * private["Quantity"].mean()


def test_sales_have_seasons_and_bestsellers(data):
    sales = data.sales
    north = sales[~sales["StoreCountry"].isin(["Australia", "New Zealand", "South Africa", "Brazil"])]
    share = north.groupby(north["OrderDate"].dt.month)["Season"].value_counts(normalize=True).unstack()
    assert share.loc[[12, 1], "Winter"].mean() > 2 * share.loc[[6, 7], "Winter"].mean()
    assert share.loc[[6, 7], "Summer"].mean() > 2 * share.loc[[12, 1], "Summer"].mean()
    lines = sales["ProductKey"].value_counts()
    assert 0.5 < lines.head(500).sum() / len(sales) < 0.85      # the top 20% of 2,500


def test_prices_change_rarely_and_almost_always_upwards(data):
    month = data.sales["OrderDate"].dt.year * 12 + data.sales["OrderDate"].dt.month
    posted = data.sales.groupby(["ProductKey", month])["UnitPrice"]
    assert posted.nunique().max() == 1
    price = posted.first().unstack()
    change = price.diff(axis=1)
    known = change.notna().to_numpy().sum()
    assert 0.02 < (change > 0).to_numpy().sum() / known < 0.15
    assert (change < 0).to_numpy().sum() / known < 0.01


def test_promotions_give_their_exact_percentage_unless_the_cost_limits_it(data):
    sales = data.sales[data.sales["DiscountAmount"] > 0]
    pct = sales["PromotionKey"].map(data.dim("promotions").set_index("PromotionKey")["DiscountPct"])
    exact = (sales["DiscountAmount"] - sales["UnitPrice"] * pct).abs() < 0.0051
    at_cost = (sales["NetPrice"] - sales["UnitCost"] - 0.01).abs() < 0.0051
    assert (exact | at_cost).all() and exact.mean() > 0.6
    assert (data.sales["NetPrice"] > data.sales["UnitCost"]).all()


def test_store_purchases_are_taken_along_except_large_items(data):
    sales = data.sales
    at_counter = sales["ChannelKey"].isin([1, 10])
    large = sales["ShippingClass"].isin(["Freight", "Oversize"])
    download = sales["ShippingClass"] == "Digital"
    at_once = (at_counter & ~large) | download
    assert (sales.loc[at_once, "DeliveryDate"] == sales.loc[at_once, "OrderDate"]).all()
    assert (sales.loc[at_once, "DueDate"] == sales.loc[at_once, "OrderDate"]).all()
    assert (sales.loc[~at_once, "DueDate"] > sales.loc[~at_once, "OrderDate"]).all()
    assert (sales.loc[~at_once, "DeliveryDate"] > sales.loc[~at_once, "OrderDate"]).all()
    late = sales["DeliveryDate"] > sales["DueDate"]
    assert 0.05 < late[~at_once].mean() < 0.11


def test_returns_and_complaints_know_what_was_shipped(data):
    handed_over = _line_keys(data.sales[data.sales["DueDate"] == data.sales["OrderDate"]])
    returns = data.fact("returns")
    transport = returns[returns["ReturnReasonKey"].isin([2, 6])]
    assert len(transport) and not _line_keys(transport).isin(handed_over).any()
    complaints = data.fact("complaints")
    about = complaints[
        complaints["ComplaintType"].isin(["Late Delivery", "Damaged In Transit"])
        & complaints["OrderNumber"].notna()]
    assert len(about) and not _line_keys(about, "LineNumber").isin(handed_over).any()


# ---------------------------------------------------------------------------
# Delivery and store placement
# ---------------------------------------------------------------------------

def test_what_is_handed_over_at_once():
    channel = np.array([1, 10, 1, 2, 2, 2])
    kind = np.array([0, 0, 1, 0, 1, 2])  # normal, normal, large, normal, large, download
    np.testing.assert_array_equal(
        handed_over_at_once(channel, kind), [True, True, False, False, False, True],
    )
    np.testing.assert_array_equal(
        handed_over_at_once(channel, None), [True, True, True, False, False, False],
    )


def test_due_and_delivered_on_the_order_date_only_when_handed_over():
    n = 4_000
    handed_over = np.arange(n) % 2 == 0
    channel = np.where(np.arange(n) % 4 < 2, 1, 2)
    days = np.zeros(3, dtype=np.int64)
    days[2] = 1
    order_date = np.full(n, np.datetime64("2024-03-01", "D"))
    out = compute_dates(
        n, np.ones(n), np.arange(1, n + 1), order_date,
        channel_keys=channel, channel_fulfillment_days=days,
        line_numbers=np.ones(n, dtype=np.int64),
        fulfillment_cfg={"enabled": True, "p_early": 0.3, "p_delayed": 0.3},
        handed_over=handed_over,
    )
    np.testing.assert_array_equal(out["due_date"] == order_date, handed_over)
    np.testing.assert_array_equal(out["delivery_date"] == order_date, handed_over)
    assert (out["delivery_status"][handed_over] == "On Time").all()
    assert (out["delivery_status"][~handed_over] == "Delayed").mean() == pytest.approx(0.3, abs=0.04)
    home_delivery = (out["due_date"] - order_date).astype(int)[~handed_over & (channel == 1)]
    assert home_delivery.min() >= 3 and home_delivery.max() <= 7


def test_stores_stand_where_the_customers_live():
    keys = np.arange(1, 7)
    iso = {1: "USD", 2: "USD", 3: "EUR", 4: "EUR", 5: "INR", 6: "INR"}
    population = {1: 3_000_000, 2: 1_000_000, 3: 100, 4: 100, 5: 20_000_000, 6: 20_000_000}
    got = _sample_geography_keys(
        rng=np.random.default_rng(1), geo_keys=keys, n=80, iso_by_geo=iso, pop_by_geo=population,
        customer_shares={"US": 50.0, "EU": 40.0, "IN": 10.0, "AS": 0.0},
    )
    count = np.bincount(got, minlength=7)[1:]
    # Each city gets its exact share, rounded up or down.
    assert (np.abs(count - np.array([30, 10, 16, 16, 4, 4])) <= 1).all()
