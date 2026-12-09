"""Exchange rates: downloads, offline runs, estimates, pegs and bad quotes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.dimensions.exchange_rates import exchange_rates as rates_module
from src.dimensions.exchange_rates.helpers import resolve_fx_end
from src.engine.config.config_schema import AppConfig
from src.exceptions import DimensionError
from src.integrations import fx_yahoo
from src.versioning import version_store
from tests import sales_gen

MASTER = sales_gen.REPO_ROOT / "data/exchange_rates_master/fx_master.parquet"


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """``rates(start, end, currencies)`` on a copy of the saved rates, without a network."""
    def fail(currency, start, end):
        raise DimensionError("no network")

    monkeypatch.setattr(fx_yahoo, "download_history", fail)
    path = tmp_path / "fx.parquet"
    path.write_bytes(MASTER.read_bytes())

    def rates(start, end, currencies):
        df = fx_yahoo.build_or_update_fx(start, end, path, currencies=currencies, seed=42)
        return df.pivot(index="Date", columns="ToCurrency", values="Rate")
    return rates


def test_offline_run_estimates_newer_rates(offline):
    out = offline("2026-01-01", "2035-12-31", ["EUR", "DKK", "GBP"])
    assert out.notna().all().all() and (out > 0).all().all()
    assert (out["DKK"] / out["EUR"]).between(7.3, 7.6).all(), "the krone follows the euro"


def test_estimates_do_not_depend_on_the_window(offline):
    long = offline("2021-01-01", "2035-12-31", ["GBP"])
    short = offline("2030-01-01", "2032-12-31", ["GBP"])
    assert np.allclose(short, long.loc[short.index])


def test_offline_run_still_needs_some_history(offline):
    with pytest.raises(DimensionError):
        offline("2024-01-01", "2024-12-31", ["XYZ"])


def test_bad_quotes_are_dropped_and_real_moves_kept():
    days = pd.date_range("2021-01-01", periods=8)
    quotes = pd.DataFrame({"Date": days, "Rate": [8.5, 8.53, 7.65, 8.55, 8.5, 9.6, 9.7, 9.65]})
    assert fx_yahoo._drop_bad_quotes(quotes)["Rate"].tolist() == [8.5, 8.53, 8.55, 8.5, 9.6, 9.7, 9.65]


def test_saved_rates_move_and_have_no_bad_quotes():
    master = pd.read_parquet(MASTER)
    # The real and the rand have official one-day spikes in the crises of 2001-2008.
    for cur, g in master[~master["ToCurrency"].isin(["BRL", "ZAR"])].groupby("ToCurrency"):
        g = g[g["Date"].dt.weekday < 5]
        assert len(fx_yahoo._drop_bad_quotes(g[["Date", "Rate"]])) == len(g), cur
    early = master[master["Date"].dt.year == 2001].groupby("ToCurrency")["Rate"].nunique()
    assert early[["EUR", "GBP", "JPY", "AUD", "CAD"]].min() > 150


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------

@pytest.fixture
def yahoo(tmp_path, monkeypatch):
    """Saved rates of 1.0 to five days ago, and a Yahoo whose answers a test sets."""
    today = pd.Timestamp.now().normalize()

    class Yahoo:
        path = tmp_path / "fx.parquet"
        last = today - pd.Timedelta(days=5)
        end = today
        broken: set = set()
        newest: dict = {}  # currency -> rates of the newest days
        asked: list = []

        def save(self, *currencies):
            days = pd.date_range(end=self.last, periods=400)
            pd.concat([
                pd.DataFrame({"Date": days, "Rate": 1.0, "FromCurrency": "USD", "ToCurrency": c})
                for c in currencies
            ]).to_parquet(self.path, index=False)

        def saved(self, currency):
            df = pd.read_parquet(self.path)
            return df[df["ToCurrency"] == currency].set_index("Date")["Rate"].sort_index()

        def download(self, currency, start, end):
            self.asked.append(currency)
            if currency in self.broken:
                raise DimensionError(f"No FX data found for {currency}")
            days = pd.date_range(start - pd.Timedelta(days=3), min(end + pd.Timedelta(days=2), self.end))
            rates = pd.Series(1.01, index=days)
            newest = self.newest.get(currency, [])
            if newest:
                rates.iloc[-len(newest):] = newest
            return pd.DataFrame({"Date": days, "Rate": rates.to_numpy()})

    y = Yahoo()
    y.broken, y.newest, y.asked = set(), {}, []
    monkeypatch.setattr(fx_yahoo, "download_history", y.download)
    return y


def test_one_missing_currency_does_not_stop_the_others(yahoo):
    yahoo.save("AUD", "CAD", "EUR")
    yahoo.broken = {"AUD"}
    out = fx_yahoo.build_or_update_fx(yahoo.last, yahoo.end, yahoo.path, currencies=["AUD", "CAD", "EUR"])
    assert yahoo.asked == ["AUD", "CAD", "EUR"]
    assert out.attrs["not_updated"] == ["AUD"]
    assert yahoo.saved("AUD").index[-1] == yahoo.last
    assert yahoo.saved("EUR").index[-1] == yahoo.end


def test_offline_run_stops_trying(yahoo):
    currencies = ["AUD", "CAD", "CHF", "EUR", "GBP"]
    yahoo.save(*currencies)
    yahoo.broken = set(currencies)
    out = fx_yahoo.build_or_update_fx(yahoo.last, yahoo.end, yahoo.path, currencies=currencies)
    assert yahoo.asked == currencies[:3]
    assert out.attrs["not_updated"] == currencies


def test_refresh_keeps_what_was_downloaded(yahoo):
    yahoo.save("AUD", "CAD", "EUR")
    yahoo.broken = {"CAD"}
    fx_yahoo.refresh_fx_master(yahoo.path)
    assert yahoo.saved("AUD").index[-1] == yahoo.saved("EUR").index[-1] == yahoo.end
    assert yahoo.saved("CAD").index[-1] == yahoo.last

    yahoo.broken = {"AUD", "CAD", "EUR"}
    with pytest.raises(DimensionError, match="CAD"):
        fx_yahoo.refresh_fx_master(yahoo.path)


def test_newest_quote_waits_for_confirmation(yahoo):
    """A jump on the newest day is saved only when the next day agrees."""
    yahoo.save("EUR", "NOK")
    today = yahoo.end
    yahoo.newest = {"EUR": [1.2], "NOK": [1.2]}
    out = fx_yahoo.build_or_update_fx(yahoo.last, today, yahoo.path, currencies=["EUR", "NOK"])
    assert out.attrs["not_updated"] == ["EUR", "NOK"]
    assert yahoo.saved("NOK").index[-1] == today - pd.Timedelta(days=1)

    # A day later the euro is back, and the krone stayed at its new rate.
    yahoo.end = today + pd.Timedelta(days=1)
    yahoo.newest = {"EUR": [1.2, 1.01], "NOK": [1.2, 1.21]}
    for cur, expected in (("EUR", [1.01, 1.01]), ("NOK", [1.2, 1.21])):
        new = fx_yahoo._download_days(cur, today, yahoo.end, saved=yahoo.saved(cur).iloc[-1])
        assert new["Rate"].tolist() == expected


def test_run_after_an_offline_run_downloads_the_rates(yahoo, tmp_path, monkeypatch):
    monkeypatch.setattr(version_store, "VERSION_DIR", tmp_path / "versions")
    yahoo.save("EUR")
    dims = tmp_path / "dims"
    dims.mkdir()
    pd.DataFrame({"CurrencyKey": [1, 2], "CurrencyCode": ["USD", "EUR"]}).to_parquet(dims / "currency.parquet")
    cfg = AppConfig(
        defaults={"dates": {"start": str(yahoo.last.date()), "end": str(yahoo.end.date())}},
        exchange_rates={"from_currencies": ["USD"], "to_currencies": ["EUR"], "master_file": str(yahoo.path)},
    )

    def euro_today():
        rates_module.run_exchange_rates(cfg, dims)
        df = pd.read_parquet(dims / "exchange_rates.parquet")
        df = df[(df["ToCurrency"] == "EUR") & (pd.to_datetime(df["Date"]) == yahoo.end)]
        return df["Rate"].item()

    yahoo.broken = {"EUR"}
    assert euro_today() != 1.01
    yahoo.broken = set()
    assert euro_today() == 1.01
    asked = len(yahoo.asked)
    assert euro_today() == 1.01 and len(yahoo.asked) == asked, "complete rates are reused"


@pytest.mark.parametrize("end, buffer_years, expected", [
    ("2025-12-31", 1, "2026-04-30"),
    ("2025-06-30", 1, "2025-10-31"),  # 120 days later is 28 October
    ("2023-12-31", 0, "2024-04-29"),  # where the Dates table ends
])
def test_rates_run_to_the_end_of_a_month(end, buffer_years, expected):
    cfg = AppConfig(dates={"buffer_years": buffer_years, "post_sale_tail_days": 120})
    assert str(resolve_fx_end(cfg, pd.Timestamp(end).date())) == expected
