"""The Numba household matching gives exactly the NumPy pairs."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src.dimensions.customers import _household_kernels as kernels
from src.dimensions.customers import households as hh

needs_numba = pytest.mark.skipif(not kernels.AVAILABLE, reason="Numba is not installed")


def _both(monkeypatch, fn):
    """``fn()`` with the NumPy code, then with the kernel at any size."""
    monkeypatch.setattr(hh, "_KERNEL_MIN_ROWS", 0)
    out = []
    for use in (False, True):
        monkeypatch.setattr(hh, "_USE_KERNELS", use)
        out.append(fn())
    return out


@needs_numba
@pytest.mark.parametrize("seed", range(40))
def test_match_by_age_matches_numpy(monkeypatch, seed):
    r = np.random.default_rng(seed)
    n_seekers, n_pool = (int(x) for x in r.choice([0, 1, 3, 50, 3000], size=2))
    groups = int(r.choice([1, 2, 7, 60]))
    # 400 runs past the age span, so keys of one group reach into the next.
    top_age = int(r.choice([5, 90, 400]))
    seeker_group, pool_group = r.integers(0, groups, n_seekers), r.integers(0, groups, n_pool)
    wanted, pool_age = r.integers(-60, top_age, n_seekers), r.integers(0, top_age, n_pool)
    seeker_value, pool_value = r.integers(0, 100, n_seekers), r.integers(0, 100, n_pool)
    gap = int(r.integers(0, 30))  # small gaps refuse many pairs; both sides stay open
    steps = hh._age_steps(int(r.choice([0, 3, 25])))

    def run():
        return hh._match_by_age(
            np.arange(n_seekers), wanted, seeker_group, np.arange(n_pool), pool_age, pool_group,
            steps, lambda i, j: np.abs(seeker_value[i] - pool_value[j]) <= gap,
        )

    numpy_pairs, kernel_pairs = _both(monkeypatch, run)
    for got, expected in zip(kernel_pairs, numpy_pairs):
        assert got.dtype == expected.dtype
        assert np.array_equal(got, expected)


@needs_numba
@pytest.mark.parametrize("seed", range(6))
def test_households_match_numpy(monkeypatch, seed):
    r = np.random.default_rng(seed)
    n = int(r.choice([500, 20_000]))
    inputs = dict(
        N=n, is_org=r.random(n) < 0.05, geography_key=r.integers(1, 50, n),
        gender=r.choice(np.array(["Male", "Female"], dtype=object), n),
        ages_years=r.integers(18, 90, n).astype(float),
        marital_status=r.choice(np.array(["Married", "Single", "Divorced"], dtype=object), n,
                                p=[0.5, 0.4, 0.1]),
        children_raw=r.integers(0, 5, n), household_pct=float(r.choice([0.02, 0.35, 0.9])),
        country=r.choice(np.array(["US", "DE", "IN", "BR"], dtype=object), n),
    )

    def run():
        args = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in inputs.items()}
        key, role = hh.assign_households(rng=np.random.default_rng(seed + 9), **args)
        return key, role, args["geography_key"], args["marital_status"]

    numpy_result, kernel_result = _both(monkeypatch, run)
    for got, expected in zip(kernel_result, numpy_result):
        assert np.array_equal(got, expected)


def test_small_inputs_keep_numpy(monkeypatch):
    monkeypatch.setattr(hh, "_USE_KERNELS", None)
    seekers = np.arange(10)
    hh._match_by_age(seekers, seekers + 30, seekers % 2, seekers, seekers + 30, seekers % 2,
                     hh._age_steps(2), lambda i, j: np.ones(len(i), dtype=bool))
    assert hh._USE_KERNELS is None  # never asked for the kernels


@pytest.mark.parametrize("dtype", [np.float64, np.int32, np.uint16])
def test_ages_other_than_int64_keep_numpy(monkeypatch, dtype):
    # NumPy adds the keys up in their own type; the kernel works in int64, so
    # it could differ where a narrower type overflows.
    monkeypatch.setattr(hh, "_KERNEL_MIN_ROWS", 0)
    monkeypatch.setattr(hh, "_kernels", lambda: pytest.fail("kernel used for non-int64 ages"))
    ages = np.arange(6, dtype=dtype)
    hh._match_by_age(np.arange(6), ages, np.zeros(6, int), np.arange(6), ages, np.zeros(6, int),
                     hh._age_steps(1), lambda i, j: np.ones(len(i), dtype=bool))


def _run_python(code, extra_path=None):
    env = dict(os.environ)
    if extra_path is not None:
        env["PYTHONPATH"] = str(extra_path)
    root = Path(__file__).resolve().parents[1]
    return subprocess.run(
        [sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=True,
    ).stdout.strip()


def test_numba_loads_only_when_households_need_it():
    out = _run_python(
        "import sys\n"
        "from src.dimensions.customers import households as hh\n"
        "before = 'numba' in sys.modules\n"
        "hh._kernels()\n"
        "print(before, 'numba' in sys.modules)"
    )
    assert out == ("False True" if kernels.AVAILABLE else "False False")


def test_numpy_code_is_used_when_numba_fails_to_load(tmp_path):
    (tmp_path / "numba.py").write_text("raise OSError('compiler library missing')\n")
    out = _run_python(
        "from src.dimensions.customers import households as hh\n"
        "print(hh._kernels())",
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
        "from src.dimensions.customers import households as hh\n"
        "print(hh._kernels(), hh._USE_KERNELS)",
        extra_path=_fake_numba(tmp_path),
    )
    *logged, last = out.splitlines()
    assert last == "None False"
    assert any("using NumPy" in line and "no locator" in line for line in logged)


@needs_numba
def test_kernel_that_does_not_compile_falls_back_to_numpy(monkeypatch):
    from numba.core.errors import TypingError

    def broken(*args):
        raise TypingError("cannot compile")

    seekers = np.arange(200)
    ages = (seekers * 7) % 60

    def run():
        return hh._match_by_age(seekers, ages, seekers % 3, seekers, ages[::-1].copy(), seekers % 3,
                                hh._age_steps(3), lambda i, j: np.ones(len(i), dtype=bool))

    monkeypatch.setattr(hh, "_USE_KERNELS", False)
    expected = run()
    warned = []
    monkeypatch.setattr(hh, "warn", warned.append)
    monkeypatch.setattr(kernels, "pair_step", broken)
    monkeypatch.setattr(hh, "_KERNEL_MIN_ROWS", 0)
    monkeypatch.setattr(hh, "_USE_KERNELS", None)
    got = run()
    assert hh._USE_KERNELS is False and len(warned) == 1
    for a, b in zip(got, expected):
        assert np.array_equal(a, b)


@needs_numba
def test_kernel_that_compiles_is_used(monkeypatch):
    monkeypatch.setattr(hh, "_USE_KERNELS", None)
    assert hh._kernels() is kernels and hh._USE_KERNELS is True
