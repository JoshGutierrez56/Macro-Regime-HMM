"""Explicit synthetic fixtures or current-vintage public-data downloads.

Network/schema failures raise; historical and synthetic data are never mixed.
Current-vintage FRED/French/Yahoo downloads are NOT point-in-time backtest data.
Unemployment is delayed one observation month but subsequent revisions remain.
Caches retain source, retrieval timestamp and content checksum; use refresh to
replace a snapshot. Access to a public endpoint does not grant redistribution.
"""
from __future__ import annotations
import hashlib
import io
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd
import requests

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
FRENCH_ROOT = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
HEADERS = {"User-Agent": "macro-regime-hmm research; local public-data snapshot"}
FRED_SERIES = {"yield_curve": "T10Y2Y", "hy_spread": "BAMLH0A0HYM2",
               "vix": "VIXCLS", "unemp": "UNRATE", "nber_rec": "USREC"}


def _snapshot(path, payload=None, source=None):
    metadata_path = path.with_suffix(path.suffix + ".json")
    if payload is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"source": source, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "sha256": hashlib.sha256(payload).hexdigest(), "vintage": "current at retrieval"}
        # Sidecar last: interrupted writes fail checksum validation on next read.
        path.write_bytes(payload)
        metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return payload, meta
    if not metadata_path.exists():
        raise ValueError(f"Unverifiable cache {path}; rerun with --refresh")
    payload = path.read_bytes()
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    if hashlib.sha256(payload).hexdigest() != meta.get("sha256"):
        raise ValueError(f"Cache checksum mismatch: {path}; rerun with --refresh")
    return payload, meta


def _download(url, path, refresh=False):
    if path.exists() and not refresh:
        return _snapshot(path)
    response = requests.get(url, headers=HEADERS, timeout=45)
    response.raise_for_status()
    return _snapshot(path, response.content, url)


def _fetch_fred(series_id, cache_dir, refresh=False):
    payload, meta = _download(FRED_URL.format(series_id), cache_dir / f"{series_id}.csv", refresh)
    raw = pd.read_csv(io.BytesIO(payload), index_col=0, parse_dates=True)
    if list(raw.columns) != [series_id] or not isinstance(raw.index, pd.DatetimeIndex):
        raise ValueError(f"Unexpected FRED schema for {series_id}")
    series = pd.to_numeric(raw[series_id].replace(".", np.nan), errors="raise").dropna()
    if series.empty or not series.index.is_unique or not series.index.is_monotonic_increasing:
        raise ValueError(f"Invalid FRED dates for {series_id}")
    if not np.isfinite(series).all():
        raise ValueError(f"Non-finite FRED observations for {series_id}")
    series.attrs["provenance"] = meta
    return series


def _fetch_spy(start, end, cache_dir, refresh=False):
    key = hashlib.sha256(f"{start}|{end}".encode()).hexdigest()[:12]
    path = cache_dir / f"spy_{key}.csv"
    if path.exists() and not refresh:
        payload, meta = _snapshot(path)
        prices = pd.read_csv(io.BytesIO(payload), index_col=0, parse_dates=True)
    else:
        import yfinance as yf
        raw = yf.download("SPY", start=start, end=end, auto_adjust=True, progress=False)
        if raw.empty:
            raise ValueError("Yahoo returned no SPY data; no synthetic fallback")
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            if close.shape[1] != 1:
                raise ValueError("Unexpected multi-ticker SPY response")
            close = close.iloc[:, 0]
        prices = close.rename("Close").to_frame()
        prices.index = pd.DatetimeIndex(prices.index).tz_localize(None)
        _, meta = _snapshot(path, prices.to_csv().encode(), "Yahoo/yfinance SPY adjusted Close")
    if (prices.empty or list(prices.columns) != ["Close"]
            or not np.isfinite(prices.values).all() or (prices.values <= 0).any()
            or not prices.index.is_unique or not prices.index.is_monotonic_increasing):
        raise ValueError("Invalid SPY price snapshot")
    prices.attrs["provenance"] = meta
    return prices


def build_feature_panel(start="2000-01-01", end=None, cache_dir="data/cache", offline=False,
                        refresh=False):
    if offline:
        return _synthetic_features(start, end)
    cache = Path(cache_dir)
    raw = {name: _fetch_fred(sid, cache, refresh) for name, sid in FRED_SERIES.items()}
    # Include a warm-up buffer, then use only completed calendar months.
    first = pd.Timestamp(start).to_period("M").to_timestamp()
    last_complete = pd.Timestamp.now().to_period("M").to_timestamp() - pd.offsets.MonthBegin(1)
    last = min(pd.Timestamp(end).to_period("M").to_timestamp(), last_complete) if end else last_complete
    spy = _fetch_spy(str((first - pd.offsets.MonthBegin(3)).date()),
                     str((last + pd.offsets.MonthBegin(1)).date()), cache, refresh)
    daily = spy["Close"].pct_change(fill_method=None)
    df = pd.DataFrame({
        "yield_curve": raw["yield_curve"].resample("MS").last(),
        "hy_spread": raw["hy_spread"].resample("MS").last(),
        "vix": raw["vix"].resample("MS").mean(),
        "unemp_change": raw["unemp"].resample("MS").last().diff().shift(1),
        "equity_ret": (1 + daily).resample("MS").prod(min_count=1) - 1,
        "equity_rvol": (daily.rolling(21).std() * np.sqrt(252)).resample("MS").mean(),
        "nber_rec": raw["nber_rec"].resample("MS").max(),
    }).reindex(pd.date_range(first, last, freq="MS"))
    features = df.drop(columns="nber_rec")
    if df.empty or not np.isfinite(features.to_numpy()).all():
        raise ValueError("Incomplete real-data panel; choose a supported date range or fix sources")
    df.attrs["provenance"] = {"mode": "current-vintage historical",
        "point_in_time": False, "unemployment_observation_lag_months": 1,
        "sources": {**{k: v.attrs["provenance"] for k, v in raw.items()},
                    "SPY": spy.attrs["provenance"]}}
    return df


def _parse_french_zip(payload, expected_columns):
    """Extract only YYYYMM records; exclude prose and annual tables."""
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith('.csv')]
        if len(names) != 1:
            raise ValueError("Expected one CSV in French archive")
        lines = archive.read(names[0]).decode("utf-8-sig").splitlines()
    indices = [i for i, line in enumerate(lines) if re.match(r"^\s*\d{6}\s*,", line)]
    monthly = [lines[i].strip() for i in indices]
    if indices:
        header = next((line for line in reversed(lines[:indices[0]]) if line.strip()), "")
        names = [name.strip().casefold() for name in header.split(",")[1:]]
        if names != [name.casefold() for name in expected_columns]:
            raise ValueError("Unexpected French factor header/order")
    if not monthly:
        raise ValueError("French response contains no monthly observations")
    frame = pd.read_csv(io.StringIO("\n".join(monthly)), header=None)
    if frame.shape[1] != len(expected_columns) + 1:
        raise ValueError("Unexpected French factor column count")
    frame.columns = ["Date", *expected_columns]
    frame["Date"] = pd.to_datetime(frame["Date"].astype(str), format="%Y%m")
    frame = frame.set_index("Date").apply(pd.to_numeric, errors="raise")
    frame = frame.mask(frame.isin([-99.99, -999])) / 100
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Invalid French monthly dates")
    return frame


def get_ff_factor_returns(start="2000-01-01", cache_dir="data/cache", offline=False,
                          end=None, refresh=False):
    # Offline is checked BEFORE cache: never contaminate a synthetic run.
    if offline:
        return _synthetic_factor_returns(start, end)
    cache = Path(cache_dir)
    specifications = [
        ("F-F_Research_Data_5_Factors_2x3_CSV.zip", ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]),
        ("F-F_Momentum_Factor_CSV.zip", ["MOM"]),
    ]
    frames, provenance = [], []
    for filename, columns in specifications:
        payload, meta = _download(FRENCH_ROOT + filename, cache / filename, refresh)
        frames.append(_parse_french_zip(payload, columns))
        provenance.append(meta)
    frame = pd.concat(frames, axis=1).loc[start:end]
    if frame.empty or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Missing French factor observations in requested window")
    frame.attrs["provenance"] = {"mode": "current-vintage historical", "sources": provenance,
                                  "point_in_time": False}
    return frame


def _synthetic_features(start: str, end: Optional[str]) -> pd.DataFrame:
    """Generate synthetic macro panel with realistic regime structure."""
    rng   = np.random.default_rng(42)
    dates = pd.date_range(start=start, end=end or "2024-12-01", freq="MS")
    n     = len(dates)

    # Three-state Markov regime process
    # State 0 = Expansion, 1 = Slowdown, 2 = Crisis
    trans = np.array([
        [0.92, 0.07, 0.01],   # Expansion → stay 92%, slow 7%, crisis 1%
        [0.15, 0.75, 0.10],   # Slowdown  → expand 15%, stay 75%, crisis 10%
        [0.30, 0.40, 0.30],   # Crisis    → expand 30%, slow 40%, stay 30%
    ])
    state = 0
    states = []
    for _ in range(n):
        states.append(state)
        state = rng.choice(3, p=trans[state])
    states = np.array(states)

    # Feature means and stds by regime
    means = {
        "yield_curve":  [1.5,  0.1,  -0.5],   # expansion/slow/crisis
        "hy_spread":    [3.5,  5.5,  10.0],
        "vix":          [14.0, 22.0,  35.0],
        "unemp_change": [-0.02, 0.05, 0.25],
        "equity_ret":   [0.012, -0.003, -0.04],
        "equity_rvol":  [0.12,  0.20,   0.40],
    }
    stds = {
        "yield_curve":  [0.5,  0.4, 0.5],
        "hy_spread":    [0.8,  1.5, 2.5],
        "vix":          [3.0,  5.0, 8.0],
        "unemp_change": [0.05, 0.08, 0.15],
        "equity_ret":   [0.04,  0.05, 0.07],
        "equity_rvol":  [0.03,  0.05, 0.10],
    }

    data = {}
    for feat in means:
        vals = np.array([
            rng.normal(means[feat][s], stds[feat][s])
            for s in states
        ])
        data[feat] = vals

    df = pd.DataFrame(data, index=dates)
    df["nber_rec"] = (states >= 2).astype(int)   # crisis = recession
    df["true_regime"] = states                    # ground truth for evaluation
    df.attrs["provenance"] = {"mode": "synthetic", "seed": 42,
                               "labels": "generated hidden-state proxy, not NBER"}
    return df



def _synthetic_factor_returns(start: str, end: Optional[str] = None) -> pd.DataFrame:
    rng   = np.random.default_rng(7)
    dates = pd.date_range(start=start, end=end or "2024-12-01", freq="MS")
    n     = len(dates)
    df    = pd.DataFrame({
        "Mkt-RF": rng.normal(0.008, 0.045, n),
        "SMB":    rng.normal(0.001, 0.030, n),
        "HML":    rng.normal(0.002, 0.030, n),
        "RMW":    rng.normal(0.003, 0.022, n),
        "CMA":    rng.normal(0.001, 0.020, n),
        "MOM":    rng.normal(0.006, 0.040, n),
        "RF":     np.full(n, 0.0035),
    }, index=dates)
    df.attrs["provenance"] = {"mode": "synthetic", "seed": 7,
                               "relationship": "independent of generated macro states"}
    return df
