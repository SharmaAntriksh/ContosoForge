"""The Numba kernels of product choice give exactly the NumPy values."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.facts.sales.sales_logic.core import _product_kernels as kernels
from src.facts.sales.sales_logic.core import product_choice as pc

pytestmark = pytest.mark.skipif(not kernels.AVAILABLE, reason="Numba is not installed")

_CYCLE = np.array([0, 12, 0, 24, 36, 1, 2, 48, 0, 96, 60, 7], dtype=np.int64)


def _customers(rng, n=3000):
    """Ordinary keys plus large and negative ones and the edges."""
    keys = np.concatenate([
        rng.integers(1, 2_000_000, n),
        rng.integers(0, 2**62, 500),
        rng.integers(-(2**62), 0, 100),
        [0, 1, -1, 2**31 - 1, 2**31, -(2**31), 2**63 - 1, -(2**63)],
    ])
    return keys.astype(np.int64)


def test_taste_matches_numpy():
    rng = np.random.default_rng(7)
    customer = _customers(rng)
    k = 85
    weight = rng.random((customer.size, k))
    expected = weight * pc._taste(customer, k)
    got = weight.copy()
    kernels.taste_into(got, customer, pc._TASTE_SALT, pc._TASTE_FACTORS)
    assert np.array_equal(got.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("month", [-601, -13, -1, 0, 1, 11, 600, 659, 1000])
def test_due_matches_numpy(monkeypatch, month):
    customer = _customers(np.random.default_rng(abs(month)))
    monkeypatch.setattr(pc, "_USE_KERNELS", False)
    expected = pc.replacement_due(customer, _CYCLE, month)
    monkeypatch.setattr(pc, "_USE_KERNELS", True)
    got = pc.replacement_due(customer, _CYCLE, month)
    assert got.dtype == np.bool_
    assert np.array_equal(got, expected)


def test_apply_taste_matches_numpy(monkeypatch):
    rng = np.random.default_rng(3)
    customer = rng.integers(1, 1_000_000, 3000).astype(np.int32)  # CustomerKey is int32
    weight = rng.random((customer.size, 20))
    monkeypatch.setattr(pc, "_USE_KERNELS", False)
    expected = weight.copy()
    pc._apply_taste(expected, customer)
    monkeypatch.setattr(pc, "_USE_KERNELS", True)
    got = weight.copy()
    pc._apply_taste(got, customer)
    assert np.array_equal(got.view(np.uint64), expected.view(np.uint64))


def test_no_subcategory_has_a_cycle(monkeypatch):
    customer = np.arange(10, dtype=np.int64)
    cycle = np.zeros(4, dtype=np.int64)
    got = pc.replacement_due(customer, cycle, 600)
    assert got.shape == (10, 4) and got.all()


def _weights(rng, n=4000, k=85):
    """Weights with zeros, tiny and huge values, as the scaled demand has."""
    w = rng.random((n, k)) * rng.choice([1.0, 1e-6, 1e-12, 1e6], size=(n, k))
    w[rng.random((n, k)) < 0.2] = 0.0
    w[np.arange(n), rng.integers(0, k, n)] += 1e-3   # every row has some weight
    return w


@pytest.mark.parametrize("use_rows", [False, True])
def test_pick_rows_matches_numpy(monkeypatch, use_rows):
    rng = np.random.default_rng(11)
    weight = _weights(rng)
    rows = rng.choice(weight.shape[0], 2500, replace=False) if use_rows else None
    u = rng.random(2500 if use_rows else weight.shape[0])
    u[:5] = [0.0, 1.0, 1.0 - 1e-9, 1.0 - 1e-12, 0.5]
    monkeypatch.setattr(pc, "_USE_KERNELS", False)
    expected = pc._pick_rows(weight, u, rows=rows)
    monkeypatch.setattr(pc, "_USE_KERNELS", True)
    assert np.array_equal(pc._pick_rows(weight, u, rows=rows), expected)


@pytest.mark.parametrize("use_kernels", [False, True])
def test_pick_rows_needs_weight(monkeypatch, use_kernels):
    monkeypatch.setattr(pc, "_USE_KERNELS", use_kernels)
    weight = np.ones((3, 4))
    weight[1] = 0.0
    with pytest.raises(pc.SalesError):
        pc._pick_rows(weight, np.full(3, 0.5))
    weight[1, 0] = np.nan
    with pytest.raises(pc.SalesError):
        pc._pick_rows(weight, np.full(3, 0.5))


def test_scaling_matches_numpy():
    rng = np.random.default_rng(5)
    weight = _weights(rng, n=3000, k=40)
    rows = np.sort(rng.choice(3000, 1800, replace=False))
    keep = rng.random((rows.size, 40)) < 0.7
    expected = weight.copy()
    expected[rows] *= np.where(keep, 1.0, 1e-6)
    got = weight.copy()
    kernels.scale_rows_where_false(got, rows, keep, 1e-6)
    assert np.array_equal(got.view(np.uint64), expected.view(np.uint64))

    carries = rng.random((50, 40)) < 0.8
    store = rng.integers(0, 50, 3000)
    expected = weight * np.where(carries[store], 1.0, 1e-12)
    got = weight.copy()
    kernels.scale_not_carried(got, carries, store, 1e-12)
    assert np.array_equal(got.view(np.uint64), expected.view(np.uint64))


def test_demand_matches_numpy():
    rng = np.random.default_rng(9)
    n, k = 3000, 85
    mass = rng.random((6, k))
    row_of = rng.integers(0, 6, n)
    customer = _customers(rng, n)[:n]
    expected = mass[row_of] * pc._taste(customer, k)
    got = np.empty((n, k))
    kernels.demand_into(got, mass, row_of, customer, pc._TASTE_SALT, pc._TASTE_FACTORS)
    assert np.array_equal(got.view(np.uint64), expected.view(np.uint64))


def test_rows_are_checked_before_the_kernels(monkeypatch):
    monkeypatch.setattr(pc, "_USE_KERNELS", True)
    weight = np.ones((4, 3))
    with pytest.raises(pc.SalesError):
        pc._pick_rows(weight, np.full(2, 0.5), rows=np.array([0, 4]))
    with pytest.raises(pc.SalesError):
        pc._pick_rows(weight, np.full(3, 0.5), rows=np.array([0, 1]))
    assert np.array_equal(pc._valid_rows(np.array([-1, 0, -4]), 4, "row"), [3, 0, 0])
    with pytest.raises(pc.SalesError):
        pc._valid_rows(np.array([-5]), 4, "row")
    assert pc._valid_rows(np.empty(0, dtype=np.int64), 0, "row").size == 0


def _run_python(code, extra_path=None):
    env = dict(os.environ)
    if extra_path is not None:
        env["PYTHONPATH"] = str(extra_path)
    root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=True,
    ).stdout.strip()


def test_numba_loads_only_when_products_are_picked():
    out = _run_python(
        "import sys\n"
        "from src.facts.sales.sales_logic.core import product_choice as pc\n"
        "before = 'numba' in sys.modules\n"
        "pc._kernels()\n"
        "print(before, 'numba' in sys.modules)"
    )
    assert out == "False True"


def test_numpy_code_is_used_when_numba_fails_to_load(tmp_path):
    (tmp_path / "numba.py").write_text("raise OSError('compiler library missing')\n")
    out = _run_python(
        "from src.facts.sales.sales_logic.core import product_choice as pc\n"
        "print(pc._kernels())",
        extra_path=tmp_path,
    )
    assert out == "None"


def _fake_numba(folder):
    """A numba that imports but, like one with no folder to cache in, fails at ``njit``."""
    package = folder / "numba"
    (package / "core").mkdir(parents=True)
    (package / "__init__.py").write_text(
        "def njit(*args, **kwargs):\n"
        "    raise RuntimeError('cannot cache function: no locator available')\n")
    (package / "core" / "__init__.py").write_text("")
    (package / "core" / "errors.py").write_text("class NumbaError(Exception):\n    pass\n")
    return folder


def test_numpy_code_is_used_when_kernels_cannot_be_cached(tmp_path):
    out = _run_python(
        "from src.facts.sales.sales_logic.core import product_choice as pc\n"
        "print(pc._kernels(), pc._USE_KERNELS)",
        extra_path=_fake_numba(tmp_path),
    )
    *logged, last = out.splitlines()
    assert last == "None False"
    assert any("using NumPy" in line and "no locator" in line for line in logged)


@pytest.mark.parametrize("name", ["taste_into", "demand_into", "due_matrix", "scale_rows_where_false",
                                  "scale_not_carried", "pick_rows", "pick_in_groups"])
def test_kernel_that_does_not_compile_falls_back_to_numpy(monkeypatch, name):
    from numba.core.errors import TypingError

    def broken(*args):
        raise TypingError("cannot compile")

    customer = _customers(np.random.default_rng(2))
    monkeypatch.setattr(pc, "_USE_KERNELS", False)
    expected = pc.replacement_due(customer, _CYCLE, 600)
    warned = []
    monkeypatch.setattr(pc, "warn", warned.append)
    monkeypatch.setattr(kernels, name, broken)
    monkeypatch.setattr(pc, "_USE_KERNELS", None)
    assert np.array_equal(pc.replacement_due(customer, _CYCLE, 600), expected)
    assert pc._USE_KERNELS is False and len(warned) == 1


def test_test_call_compiles_what_workers_pass(monkeypatch):
    # Workers read the store assortment from shared memory, read-only, which
    # Numba compiles as its own type: the first chunk must find it compiled.
    monkeypatch.setattr(pc, "_USE_KERNELS", None)
    pc._kernels()
    compiled = len(kernels.scale_not_carried.signatures)
    carries = np.ones((4, 3), dtype=bool)
    carries.flags.writeable = False
    weight = np.ones((2, 3))
    store = pc._valid_rows(np.array([1, 3]), carries.shape[0], "StoreKey")
    kernels.scale_not_carried(weight, np.asarray(carries), store, pc._NOT_CARRIED)
    kernels.scale_not_carried(weight, carries.copy(), store, pc._NOT_CARRIED)
    assert len(kernels.scale_not_carried.signatures) == compiled


def test_kernels_that_compile_are_used_and_data_errors_still_raise(monkeypatch):
    monkeypatch.setattr(pc, "_USE_KERNELS", None)
    assert pc._kernels() is kernels and pc._USE_KERNELS is True
    with pytest.raises(pc.SalesError):
        pc._pick_rows(np.zeros((1, 3)), np.array([0.5]))
    with pytest.raises(pc.SalesError, match="outside"):
        pc._pick_rows(np.ones((1, 3)), np.array([0.5]), rows=np.array([1]))


@pytest.mark.parametrize("seed", range(4))
def test_pick_in_groups_matches_numpy(seed):
    rng = np.random.default_rng(seed)
    n_products, k = 3_000, 60
    pos = rng.integers(0, k, n_products)
    pos[pos == 7] = 8                                # subcategory 7 has no products
    rows = np.argsort(pos, kind="stable")
    offsets = np.concatenate(([0], np.cumsum(np.bincount(pos, minlength=k)))).astype(np.int64)
    weights = [rng.random(n_products) * (rng.random(n_products) > 0.2) for _ in range(5)]
    picks = [pc._GroupedPick(rows, offsets, w) for w in weights]
    n = 20_000
    context = rng.integers(0, 5, n)
    group = rng.integers(0, k, n)
    group[group == 7] = 9
    u = rng.random(n)
    u[:50] = [0.0, 1.0 - 1e-9, 1.0, np.nextafter(1.0, 0.0), 0.5] * 10
    expected = np.empty(n, dtype=np.int64)
    for c, pick in enumerate(picks):
        at = context == c
        expected[at] = pick(group[at], u[at])
    got = np.empty(n, dtype=np.int64)
    kernels.pick_in_groups(
        np.stack([p.cum for p in picks]), offsets, rows, context.astype(np.int64), group, u, got,
    )
    assert np.array_equal(got, expected)


class _Tables:
    """Just what ``_product_in`` reads from ``ProductTables``."""

    def __init__(self, rng, n_products=800, k=20):
        pos = rng.integers(0, k, n_products)
        self.n_subcats = k
        self.rows = np.argsort(pos, kind="stable")
        self.offsets = np.concatenate(
            ([0], np.cumsum(np.bincount(pos, minlength=k)))).astype(np.int64)
        self.picks = {
            c: pc._GroupedPick(self.rows, self.offsets, rng.random(n_products)) for c in range(12)
        }

    def context(self, channel, south, gender):
        return self.picks[channel * 6 + south * 3 + gender]


@pytest.mark.parametrize("bad", [None, -1, -20])
def test_product_in_matches_numpy(monkeypatch, bad):
    # Negative subcategories never occur, but the NumPy indexing of them stays.
    rng = np.random.default_rng(5)
    tables = _Tables(rng)
    n = 4000
    context = rng.integers(0, 12, n)
    subcat = rng.integers(0, tables.n_subcats, n)
    if bad is not None:
        subcat[::50] = bad
    u = rng.random(n)
    monkeypatch.setattr(pc, "_USE_KERNELS", False)
    expected = pc._product_in(tables, context, subcat, u)
    monkeypatch.setattr(pc, "_USE_KERNELS", True)
    assert np.array_equal(pc._product_in(tables, context, subcat, u), expected)


def test_product_in_refuses_a_subcategory_past_the_end(monkeypatch):
    tables = _Tables(np.random.default_rng(6))
    subcat = np.array([0, tables.n_subcats])
    for use in (False, True):
        monkeypatch.setattr(pc, "_USE_KERNELS", use)
        with pytest.raises(IndexError):
            pc._product_in(tables, np.zeros(2, dtype=np.int64), subcat, np.full(2, 0.5))
