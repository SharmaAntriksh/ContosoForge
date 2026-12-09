import hashlib

import numpy as np
import pandas as pd
from pathlib import Path
from datetime import timedelta

from src.utils.logging_utils import info, warn
from src.exceptions import DimensionError
from src.defaults import CURRENCY_BASE, CURRENCY_DEFAULT_LIST, CURRENCY_PEGS


# ---------------------------------------------------------
# Future-rate projection tuning
# ---------------------------------------------------------
# Each currency's future path is a seeded random walk whose average trend is the
# currency's own long-run drift (shrunk toward neutral and capped) and whose
# day-to-day jitter is that currency's own historical volatility. This keeps
# trends diverging per currency without letting any estimate run away.
_FX_HISTORY_WINDOW_YEARS = 10   # trailing history used for trend and volatility
_FX_DRIFT_SHRINK = 0.6          # trust 60% of the measured long-run trend
_FX_DRIFT_CAP = 0.06            # hard speed limit: +/-6%/yr on the trend
_FX_VOL_FLOOR = 2e-4            # min daily jitter (avoid dead-flat paths)
_FX_VOL_CAP = 0.04             # max daily jitter (avoid absurd swings)
_FX_MIN_HISTORY = 250           # rows needed to estimate drift from history
# A quote this far (log) from both neighbours, while the neighbours agree, is a
# data error: Yahoo publishes such quotes a few times per currency.
_FX_BAD_QUOTE = 0.06
# Failed downloads in a row after which the other currencies are not tried. One
# failure can be a currency Yahoo has no data for; several mean no connection.
_FX_MAX_FAILURES = 3


def _currency_seed(base_seed: int, cur: str) -> int:
    """Stable per-currency seed so each currency gets an independent but
    fully reproducible future path."""
    h = hashlib.sha256(f"{int(base_seed)}:{cur}".encode()).hexdigest()
    return int(h[:16], 16)


def _recent_history(hist: pd.DataFrame) -> pd.DataFrame:
    """The trailing window of *hist* the projection learns from."""
    cutoff = hist["Date"].max() - pd.DateOffset(years=_FX_HISTORY_WINDOW_YEARS)
    recent = hist[hist["Date"] >= cutoff]
    return recent if len(recent) >= _FX_MIN_HISTORY else hist


def _estimate_daily_vol(rates: pd.Series) -> float:
    """Per-currency daily volatility from historical day-to-day moves.

    The master is dense (weekends/holidays carried forward), which injects
    no-change days; those are dropped so the estimate reflects real trading-day
    moves, then clamped to a sane band.
    """
    vals = rates.to_numpy(dtype="float64")
    if vals.size < 2:
        return _FX_VOL_FLOOR
    logret = np.log(np.clip(vals[1:], 1e-12, None) / np.clip(vals[:-1], 1e-12, None))
    logret = logret[np.isfinite(logret)]
    moves = logret[logret != 0.0]
    if moves.size < 30:
        return _FX_VOL_FLOOR
    return float(np.clip(moves.std(), _FX_VOL_FLOOR, _FX_VOL_CAP))


def _estimate_annual_drift(dates: pd.Series, rates: pd.Series, *, fallback: float) -> float:
    """Long-run annual trend from a straight-line fit through the (log) history.

    A line fit over a long window is far steadier than comparing two endpoints
    (which flips sign depending on the start day). The slope is shrunk toward
    no-trend and capped so a noisy or extreme estimate cannot produce runaway
    future rates. Currencies with too little history fall back to *fallback*.
    """
    if len(rates) < _FX_MIN_HISTORY:
        return float(np.clip(fallback, -_FX_DRIFT_CAP, _FX_DRIFT_CAP))

    d = dates.to_numpy()
    t_years = (d - d[0]) / np.timedelta64(1, "D") / 365.25
    y = np.log(np.clip(rates.to_numpy(dtype="float64"), 1e-12, None))
    slope = np.polyfit(t_years, y, 1)[0]          # change in log(rate) per year
    annual = float(np.expm1(slope)) * _FX_DRIFT_SHRINK
    return float(np.clip(annual, -_FX_DRIFT_CAP, _FX_DRIFT_CAP))


def _project_future_rates(future_dates, anchor_rate, mu_annual, sigma_d, rng):
    """Seeded random walk for future dates.

    Continuous with history (the first projected day is one step past the
    anchor), jitters by *sigma_d* on trading days, and stays flat on weekends to
    mirror real FX. The whole week's drift is spread across the ~5 trading days
    so the path's average trend is *mu_annual* (zeroing weekend drift outright
    would undershoot it by ~5/7). Always positive.
    """
    mu_d = np.log1p(mu_annual) / 365.25
    weekday = future_dates.dt.weekday.to_numpy() < 5
    n = len(future_dates)
    z = rng.standard_normal(n)
    # 5 trading days carry 7 days' worth of drift; weekends contribute nothing.
    mu_trading = mu_d * 7.0 / 5.0
    incr = np.where(weekday, (mu_trading - 0.5 * sigma_d ** 2) + sigma_d * z, 0.0)
    return anchor_rate * np.exp(np.cumsum(incr))


class _RatePaths:
    """Daily rates per currency: the real history, then an estimated path.

    Paths always start the day after the last real rate, so a date's estimate
    does not depend on the requested window.
    """

    def __init__(self, master: pd.DataFrame, end: pd.Timestamp, annual_drift: float, seed: int):
        self._history = {
            cur: grp[["Date", "Rate"]].sort_values("Date").reset_index(drop=True)
            for cur, grp in master.groupby("ToCurrency")
        }
        self._end = end
        self._annual_drift = annual_drift
        self._seed = seed
        self._paths: dict[str, pd.Series] = {}

    def get(self, cur: str) -> "pd.Series | None":
        """Rates indexed by day, or None when *cur* has no history."""
        hist = self._history.get(cur)
        if hist is None:
            return None
        if cur not in self._paths:
            real = hist.set_index("Date")["Rate"]
            last = real.index[-1]
            days = pd.date_range(real.index[0], max(last, self._end), freq="D")
            path = real.reindex(days).ffill()
            future = days[days > last]
            if len(future):
                path.loc[future] = self._estimate(cur, hist, future)
            self._paths[cur] = path
        return self._paths[cur]

    def _estimate(self, cur: str, hist: pd.DataFrame, future: pd.DatetimeIndex) -> np.ndarray:
        last, rate = hist["Date"].iloc[-1], float(hist["Rate"].iloc[-1])
        peg = CURRENCY_PEGS.get(cur)
        if peg == CURRENCY_BASE:
            return np.full(len(future), rate)
        anchor = self.get(peg) if peg else None
        if anchor is not None and anchor.index[0] <= last:
            return rate * anchor.loc[future].to_numpy() / float(anchor.loc[last])
        recent = _recent_history(hist)
        return _project_future_rates(
            pd.Series(future), rate,
            _estimate_annual_drift(recent["Date"], recent["Rate"], fallback=self._annual_drift),
            _estimate_daily_vol(recent["Rate"]),
            np.random.default_rng(_currency_seed(self._seed, cur)),
        )


# ---------------------------------------------------------
# Download single currency history (USD -> CUR)
# ---------------------------------------------------------
def _drop_bad_quotes(data: pd.DataFrame) -> pd.DataFrame:
    """Remove single quotes that jump away and straight back."""
    data = data.dropna(subset=["Rate"]).sort_values("Date").reset_index(drop=True)
    if len(data) < 3:
        return data
    y = np.log(data["Rate"].to_numpy(dtype="float64"))
    before, after = y[1:-1] - y[:-2], y[1:-1] - y[2:]
    size = np.minimum(np.abs(before), np.abs(after))
    bad = np.zeros(len(y), dtype=bool)
    bad[1:-1] = (size > _FX_BAD_QUOTE) & (before * after > 0) & (np.abs(y[2:] - y[:-2]) < size / 2)
    return data[~bad].reset_index(drop=True)


def download_history(currency, start_date, end_date):
    """
    Download historical FX data and return rates as:
      Rate = units of `currency` per 1 USD  (USD -> currency)

    Strategy:
    - Prefer Yahoo ticker: USD{CUR}=X  (usually already USD -> CUR)
    - Fallback to: {CUR}USD=X and invert
    """
    # Imported lazily: yfinance (and its transitive deps) is heavy, and importing it
    # at module scope pulled it into every spawned sales worker via the dimensions
    # import chain. Workers never download FX, so defer the cost to actual use.
    import yfinance as yf
    from yfinance.exceptions import YFException

    # Normalize input dates to Timestamps (safe for yfinance + pd.date_range)
    start_ts = pd.to_datetime(start_date).normalize()
    end_ts = pd.to_datetime(end_date).normalize()

    if currency == CURRENCY_BASE:
        dates = pd.date_range(start=start_ts, end=end_ts, freq="D")
        return pd.DataFrame({"Date": dates, "Rate": 1.0})

    # Primary: USD -> CUR
    primary = f"{CURRENCY_BASE}{currency}=X"
    fallback = f"{currency}{CURRENCY_BASE}=X"  # may represent USD per 1 CUR, invert to get CUR per 1 USD

    def _download(ticker: str) -> pd.DataFrame:
        try:
            return yf.download(
                ticker,
                start=start_ts - timedelta(days=3),
                end=end_ts + timedelta(days=3),
                auto_adjust=False,
                progress=False,
            )
        # Connection errors of requests and curl are OSErrors.
        except (YFException, OSError) as exc:
            raise DimensionError(f"FX download failed for {currency}: {exc}") from exc

    invert = False
    data = _download(primary)

    if data.empty:
        data = _download(fallback)
        invert = True

    if data.empty:
        raise DimensionError(f"No FX data found for {currency} (tried {primary} and {fallback})")

    # Flatten MultiIndex columns if present
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = [
            "_".join([str(c) for c in col if c]).strip()
            for col in data.columns.values
        ]

    # Pick a Close-like column
    rate_col = None
    for col in data.columns:
        if str(col).lower().startswith("close"):
            rate_col = col
            break

    if rate_col is None:
        raise DimensionError(f"No 'Close' column found for {currency}. Found: {list(data.columns)}")

    data = data[[rate_col]].rename(columns={rate_col: "Rate"}).reset_index()

    # Ensure Date is datetime64[ns]
    if "Date" in data.columns:
        data["Date"] = pd.to_datetime(data["Date"])
    else:
        # yfinance sometimes returns index under different name, but Date is typical
        data = data.rename(columns={data.columns[0]: "Date"})
        data["Date"] = pd.to_datetime(data["Date"])

    if (data["Rate"] <= 0).any():
        raise DimensionError(f"Non-positive FX rates downloaded for {currency}.")
    # Invert if fallback ticker used (to get USD -> CUR)
    if invert:
        data["Rate"] = 1.0 / data["Rate"]

    return data[["Date", "Rate"]]


# ---------------------------------------------------------
# Fill missing days safely
# ---------------------------------------------------------
def fill_missing_days(df, start_date, end_date):
    """
    Reindex *df* to every calendar day in ``[start_date, end_date]``, filling
    weekends/holidays by forward fill (then backfill leading gaps).

    ``df`` may (and from ``download_history`` does) contain a few buffer days of
    real data just outside the window; those are used as fill sources so a window
    that itself contains no trading day (e.g. a single weekend) still fills from
    the adjacent Friday. Only when there is no real rate anywhere in or around the
    window do we raise — refusing to emit a misleading 1.0 (par) rate.
    """
    start_ts = pd.to_datetime(start_date).normalize()
    end_ts = pd.to_datetime(end_date).normalize()

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
    df = df.drop_duplicates(subset="Date", keep="last").set_index("Date").sort_index()

    window = pd.date_range(start=start_ts, end=end_ts, freq="D")

    # Fill across the union of real observations (incl. out-of-window buffer days)
    # and the window itself, so in-window weekend/holiday dates ffill/bfill from
    # the nearest real trading day even when the window has no trading day of its own.
    all_dates = df.index.union(pd.DatetimeIndex(window))
    rates = df["Rate"].reindex(all_dates).ffill().bfill()
    window_rates = rates.reindex(pd.DatetimeIndex(window)).to_numpy()

    if np.isnan(window_rates).any():
        # No real rate anywhere in or adjacent to this window (df empty/all-NaN).
        # A 1.0 fallback would silently corrupt the series with a fake 1:1 USD
        # parity, so fail instead.
        raise DimensionError(
            f"fill_missing_days: no usable rate data in or around window "
            f"{start_ts.date()} -> {end_ts.date()}. "
            "Refusing to fall back to a 1.0 par rate."
        )

    return pd.DataFrame({"Date": window, "Rate": window_rates})


def _download_days(currency, start, end, saved=None):
    """Download rates for every day from *start* to *end*, without bad quotes.

    *saved* is the last saved rate, of the day before *start*. The first new quotes
    are compared with it, and days before the first quote repeat it. A newest quote
    that jumps too far is left out, with the days after it: the next download
    confirms or drops it. The result can therefore end before *end*.
    """
    quotes = download_history(currency, start, end)
    quotes["Date"] = pd.to_datetime(quotes["Date"]).dt.normalize()
    if saved is not None:
        last_saved = pd.DataFrame({"Date": [start - pd.Timedelta(days=1)], "Rate": [float(saved)]})
        quotes = pd.concat([last_saved, quotes[quotes["Date"] >= start]], ignore_index=True)
    quotes = _drop_bad_quotes(quotes)
    if len(quotes) > 1 and abs(np.log(quotes["Rate"].iloc[-1] / quotes["Rate"].iloc[-2])) > _FX_BAD_QUOTE:
        newest = quotes["Date"].iloc[-1]
        quotes = quotes.iloc[:-1]
        if newest <= end:
            warn(
                f"The {currency} rate of {newest.date()} differs too much from the one before. "
                "It is left out until a newer rate confirms it."
            )
            end = newest - pd.Timedelta(days=1)
    if end < start:
        return pd.DataFrame({"Date": pd.DatetimeIndex([]), "Rate": pd.Series([], dtype="float64")})
    return fill_missing_days(quotes, start, end)


def _last_rate(rates: pd.DataFrame) -> float:
    return float(rates.loc[rates["Date"].idxmax(), "Rate"])


# ---------------------------------------------------------
# Refresh master FX store to today
# ---------------------------------------------------------
def refresh_fx_master(out_path):
    """
    Top up the master FX file to today's date.

    Reads whatever currencies are already stored in the master and downloads
    only the gap from each currency's last recorded date to today.  No config
    or date-range arguments needed — the master is self-describing.

    Intended to be run on-demand (e.g. via --refresh-fx-master CLI flag) so
    the bundled file stays current without triggering a full pipeline run.
    A currency that cannot be downloaded keeps its saved rates; the others are
    still saved. Raises when every download fails.
    """
    out_path = Path(out_path)
    if not out_path.exists():
        raise FileNotFoundError(f"FX master file not found: {out_path}")

    master = pd.read_parquet(out_path)
    if master.empty:
        raise ValueError("FX master file is empty — nothing to refresh.")

    master["Date"] = pd.to_datetime(master["Date"]).dt.normalize()
    today = pd.Timestamp.now().normalize()

    currencies_in_master = master["ToCurrency"].unique().tolist()
    updates = []
    failed = []
    failures_in_a_row = 0
    download_error = None

    for cur in currencies_in_master:
        df_cur = master[master["ToCurrency"] == cur]
        last_date = pd.to_datetime(df_cur["Date"].max()).normalize()

        if last_date >= today:
            info(f"FX for {cur} already up to date ({last_date.date()}); skipping.")
            continue

        if failures_in_a_row >= _FX_MAX_FAILURES:
            failed.append(cur)
            continue

        gap_start = last_date + pd.Timedelta(days=1)
        info(f"Refreshing FX for {cur}: {gap_start.date()} -> {today.date()}")
        try:
            df_gap = _download_days(cur, gap_start, today, saved=_last_rate(df_cur))
        except DimensionError as exc:
            download_error = exc
            failures_in_a_row += 1
            failed.append(cur)
            continue
        failures_in_a_row = 0
        if df_gap.empty:
            continue
        df_gap["FromCurrency"] = CURRENCY_BASE
        df_gap["ToCurrency"] = cur
        updates.append(df_gap)

    if failed:
        message = f"No newer exchange rates for {', '.join(failed)} ({download_error})."
        if not updates:
            raise DimensionError(message)
        warn(f"{message} Their saved rates are unchanged.")
    if not updates:
        info("FX master already up to date - nothing downloaded.")
        return master

    updates_df = pd.concat(updates, ignore_index=True)
    master_updated = pd.concat([master, updates_df], ignore_index=True)
    master_updated["Date"] = pd.to_datetime(master_updated["Date"]).dt.normalize()
    master_updated = (
        master_updated
        .drop_duplicates(subset=["Date", "FromCurrency", "ToCurrency"], keep="last")
        .sort_values(["Date", "FromCurrency", "ToCurrency"])
        .reset_index(drop=True)
    )

    master_updated.to_parquet(out_path, index=False)
    info(f"FX master refreshed -> {out_path.name}  ({len(master_updated)} rows)")
    return master_updated


# ---------------------------------------------------------
# Build or update master FX store
# ---------------------------------------------------------
def build_or_update_fx(start_date, end_date, out_path, currencies=None, annual_drift=0.02, seed=42):
    """
    Build or update a master FX file covering the date range.

    Stored invariant:
      FromCurrency = USD
      ToCurrency   = CUR
      Rate         = CUR per 1 USD (USD -> CUR)

    Date is kept as datetime64[ns] throughout.

    For dates beyond the last real data point (future dates, or recent ones when
    the download fails), each currency is projected as a seeded random walk: its
    average trend is its own long-run drift (estimated from history, shrunk and
    capped), its day-to-day jitter is its own historical volatility, and weekends
    stay flat. Pegged currencies (``CURRENCY_PEGS``) follow their anchor. *seed*
    makes the paths reproducible; *annual_drift* is the fallback trend for
    currencies with too little history to estimate one. Projected values are NOT
    written back to the master file.

    ``attrs["not_updated"]`` of the result lists the currencies with estimates for
    days that already have a real rate, which a later run can download.
    """
    if annual_drift <= -1.0:
        raise ValueError(
            f"annual_drift must be > -1.0 (got {annual_drift}); "
            "values <= -1 produce zero or negative projected rates."
        )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    curr_list = currencies if currencies is not None else CURRENCY_DEFAULT_LIST

    start_ts = pd.to_datetime(start_date).normalize()
    end_ts = pd.to_datetime(end_date).normalize()

    # Load existing master file (keep datetime64)
    if out_path.exists():
        master = pd.read_parquet(out_path)
        if not master.empty:
            master["Date"] = pd.to_datetime(master["Date"]).dt.normalize()
    else:
        master = pd.DataFrame(columns=["Date", "FromCurrency", "ToCurrency", "Rate"])

    today = pd.Timestamp.now().normalize()
    updates = []
    cached_currencies = []
    not_updated: dict[str, pd.Timestamp] = {}
    unconfirmed = []
    failures_in_a_row = 0
    download_error = None

    for cur in curr_list:
        if master.empty:
            cur_existing_start = None
            cur_existing_end = None
        else:
            df_cur = master[master["ToCurrency"] == cur]
            if df_cur.empty:
                cur_existing_start = None
                cur_existing_end = None
            else:
                cur_existing_start = pd.to_datetime(df_cur["Date"].min()).normalize()
                cur_existing_end = pd.to_datetime(df_cur["Date"].max()).normalize()

        # Determine which gaps need downloading (only fetch what isn't already in the master)
        gaps = []
        if cur_existing_start is None:
            # No existing data — download the full requested range (capped at today for real rates)
            gaps.append((start_ts, min(end_ts, today)))
        else:
            if start_ts < cur_existing_start:
                gaps.append((start_ts, cur_existing_start - pd.Timedelta(days=1)))
            if end_ts > cur_existing_end:
                gaps.append((cur_existing_end + pd.Timedelta(days=1), min(end_ts, today)))

        if not gaps:
            cached_currencies.append(cur)
        else:
            for gap_start, gap_end in gaps:
                if gap_start > gap_end:
                    continue
                # Newer rates can be estimated from the saved ones, so a run also
                # works offline.
                can_estimate = cur_existing_end is not None and gap_start > cur_existing_end
                if can_estimate and failures_in_a_row >= _FX_MAX_FAILURES:
                    not_updated[cur] = cur_existing_end
                    continue
                info(f"Downloading FX for {cur}: {gap_start.date()} -> {gap_end.date()}")
                try:
                    df_gap = _download_days(
                        cur, gap_start, gap_end, saved=_last_rate(df_cur) if can_estimate else None)
                except DimensionError as exc:
                    if not can_estimate:
                        raise
                    download_error = exc
                    failures_in_a_row += 1
                    not_updated[cur] = cur_existing_end
                    continue
                failures_in_a_row = 0
                if df_gap.empty or df_gap["Date"].iloc[-1] < gap_end:
                    unconfirmed.append(cur)
                if df_gap.empty:
                    continue
                df_gap["FromCurrency"] = CURRENCY_BASE
                df_gap["ToCurrency"] = cur
                updates.append(df_gap)

    if not_updated:
        warn(
            f"Newer exchange rates could not be downloaded ({download_error}). "
            f"Rates after {min(not_updated.values()).date()} are estimated for: "
            f"{', '.join(not_updated)}."
        )
    if cached_currencies:
        info(f"FX cached (already covered): {', '.join(cached_currencies)}")

    # Merge any new downloads into master and persist (only real data goes into the file)
    if updates:
        updates_df = pd.concat(updates, ignore_index=True)
        master_updated = pd.concat([master, updates_df], ignore_index=True) if not master.empty else updates_df
        master_updated["Date"] = pd.to_datetime(master_updated["Date"]).dt.normalize()
        master_updated = (
            master_updated
            .drop_duplicates(subset=["Date", "FromCurrency", "ToCurrency"], keep="last")
            .sort_values(["Date", "FromCurrency", "ToCurrency"])
            .reset_index(drop=True)
        )
        master_updated.to_parquet(out_path, index=False)
    else:
        master_updated = master.copy()

    # Real rates where the master has them (gaps filled forward), estimates after.
    # Estimates are NOT written back to the master.
    full_range = pd.date_range(start=start_ts, end=end_ts, freq="D")
    paths = _RatePaths(master_updated, end_ts, annual_drift, seed)
    parts = []
    for cur in curr_list:
        path = paths.get(cur)
        if path is None:
            continue
        parts.append(pd.DataFrame({
            "Date": full_range,
            "FromCurrency": CURRENCY_BASE,
            "ToCurrency": cur,
            "Rate": path.reindex(full_range).bfill().to_numpy(),
        }))

    result = pd.concat(parts, ignore_index=True) if parts else master_updated
    result.attrs["not_updated"] = [*not_updated, *unconfirmed]
    return result
