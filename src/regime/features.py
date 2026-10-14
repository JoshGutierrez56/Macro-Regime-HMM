"""Descriptive full-sample decoding and separately fitted chronological filtering.

Month t uses parameters/scaling fitted strictly before t, plus features through t.
It is a month-end classification, not a forecast of that month's return.
Current-vintage macro data are not a historical point-in-time information set.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from regime.hmm import GaussianHMM

logger = logging.getLogger(__name__)

FEATURE_COLS = ["yield_curve", "hy_spread", "vix",
                "unemp_change", "equity_ret", "equity_rvol"]
REGIME_NAMES = {0: "High slope", 1: "Middle slope", 2: "Low slope"}
REGIME_COLORS = {"High slope": "#276749", "Middle slope": "#a6761d", "Low slope": "#c1121f"}


def regime_names(n_states):
    if n_states == 2:
        return {0: "High slope", 1: "Low slope"}
    return {k: REGIME_NAMES.get(k, f"State {k}") for k in range(n_states)}


def validate_monthly_index(index):
    if not isinstance(index, pd.DatetimeIndex) or index.tz is not None:
        raise ValueError("Expected timezone-naive monthly DatetimeIndex")
    if not index.is_unique or not index.is_monotonic_increasing or len(index) == 0:
        raise ValueError("Dates must be nonempty, unique and increasing")
    periods = index.to_period("M")
    if not periods.is_unique:
        raise ValueError("At most one observation per calendar month")
    if not index.equals(periods.to_timestamp()):
        raise ValueError("Monthly observations must use month-start labels")



def standardise(
    panel:       pd.DataFrame,
    feature_cols: List[str] = FEATURE_COLS,
    expanding:   bool = False,
) -> pd.DataFrame:
    """
    Z-score each feature. If expanding=True, use expanding window statistics
    (appropriate for walk-forward to avoid look-ahead bias).
    """
    result = panel.copy()
    for col in feature_cols:
        if col not in panel.columns:
            continue
        s = panel[col]
        if expanding:
            mu   = s.expanding(min_periods=12).mean()
            std  = s.expanding(min_periods=12).std(ddof=1).replace(0, 1).fillna(1)
            result[col] = (s - mu) / std
        else:
            mu, std = s.mean(), s.std(ddof=1)
            result[col] = (s - mu) / (std if std > 1e-10 else 1.0)
    return result


def fit_hmm_on_panel(
    panel:         pd.DataFrame,
    n_states:      int = 3,
    feature_cols:  List[str] = FEATURE_COLS,
    reg_covar:     float = 1e-3,
) -> Tuple[GaussianHMM, np.ndarray]:
    """
    Fit HMM on the full panel. Returns fitted model and state sequence.
    """
    feat_panel = standardise(panel, feature_cols, expanding=False)
    X = feat_panel[feature_cols].dropna().values

    hmm = GaussianHMM(n_states=n_states, reg_covar=reg_covar, random_state=42)
    result = hmm.fit(X)
    return hmm, result.state_sequence


def walk_forward_regimes(
    panel: pd.DataFrame, n_states: int = 3, train_size: int = 60,
    feature_cols: List[str] = FEATURE_COLS, reg_covar: float = 1e-3,
    refit_every: int = 12, n_iter: int = 200,
) -> pd.Series:
    """Expanding training window with frozen train-only scaling per refit.

    Each output is the filtered state at that month's END. A backtest must
    shift it at least one full calendar month. No short-sample/full-fit or
    failed-model/default-regime fallbacks are permitted.
    """
    validate_monthly_index(panel.index)
    if not isinstance(train_size, int) or train_size < max(2, n_states):
        raise ValueError("train_size must be an integer >= max(2, n_states)")
    if not isinstance(refit_every, int) or refit_every < 1:
        raise ValueError("refit_every must be positive")
    values = panel.loc[:, feature_cols].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("All walk-forward features must be finite; missing months are not dropped")
    if len(panel) <= train_size:
        raise ValueError("Insufficient history for a genuine walk-forward observation")
    if not panel.index.equals(pd.date_range(panel.index[0], panel.index[-1], freq="MS")):
        raise ValueError("Missing calendar months in the feature panel")
    predicted = pd.Series(np.nan, index=panel.index, name="regime")
    refits = []
    for t in range(train_size, len(panel)):
        if (t - train_size) % refit_every == 0:
            train = values[:t]
            mean, scale = train.mean(axis=0), train.std(axis=0, ddof=1)
            scale = np.where(scale > 1e-10, scale, 1.0)
            model = GaussianHMM(n_states=n_states, n_iter=n_iter,
                                reg_covar=reg_covar, random_state=42)
            result = model.fit((train - mean) / scale)
            refits.append({"prediction_month": str(panel.index[t].date()),
                           "train_end": str(panel.index[t-1].date()),
                           "train_rows": t, "converged": result.converged,
                           "stop_reason": result.stop_reason})
        # Reprocess the prefix under the current model to retain transition history.
        probabilities = model.filter_proba((values[:t+1] - mean) / scale)[-1]
        predicted.iloc[t] = int(probabilities.argmax())
    predicted.attrs["refits"] = refits
    predicted.attrs["timing"] = "month-end classification; use no earlier than next month"
    return predicted


def regime_statistics(
    regime_series:  pd.Series,
    panel:          pd.DataFrame,
    factor_returns: pd.DataFrame,
    n_states:       int = 3,
) -> pd.DataFrame:
    """
    Compute regime-conditional summary statistics.

    Returns
    -------
    pd.DataFrame  — rows = (regime, metric), cols = features + factors
    """
    macro_cols  = [c for c in FEATURE_COLS if c in panel.columns]
    factor_cols = [c for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]
                   if c in factor_returns.columns]

    rows = []
    common_idx = regime_series.dropna().index

    for k in range(n_states):
        name = regime_names(n_states).get(k, f"State {k}")
        mask = (regime_series.reindex(common_idx) == k)
        n_months = int(mask.sum())

        for col in macro_cols:
            if col not in panel.columns:
                continue
            s = panel[col].reindex(common_idx)[mask]
            rows.append({"regime": name, "variable": col, "type": "macro",
                         "mean": s.mean(), "std": s.std(), "n_months": n_months})

        for col in factor_cols:
            if col not in factor_returns.columns:
                continue
            s = factor_returns[col].reindex(common_idx)[mask].dropna()
            if len(s) < 3:
                continue
            ann = 12
            mu  = s.mean() * ann
            sig = s.std(ddof=1) * np.sqrt(ann)
            rows.append({"regime": name, "variable": col, "type": "factor",
                         "mean": mu, "std": sig,
                         "sharpe": mu / sig if sig > 0 else np.nan,
                         "n_months": n_months})

    return pd.DataFrame(rows)


def regime_factor_table(
    regime_series:  pd.Series,
    factor_returns: pd.DataFrame,
    n_states:       int = 3,
    annualise:      bool = True,
) -> pd.DataFrame:
    """
    Compact pivot table: factor × regime → annualised mean return.
    Descriptive association only; not a predictive performance estimate.
    """
    factor_cols = [c for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]
                   if c in factor_returns.columns]
    scale = 12 if annualise else 1
    common = regime_series.dropna().index.intersection(factor_returns.index)
    regimes = regime_series.reindex(common)
    factors = factor_returns.reindex(common)

    rows = {}
    for col in factor_cols:
        row = {}
        for k in range(n_states):
            name = regime_names(n_states).get(k, f"State {k}")
            mask = regimes == k
            s    = factors[col][mask].dropna()
            row[name] = s.mean() * scale if len(s) > 3 else np.nan
        row["All"] = factors[col].dropna().mean() * scale
        rows[col]  = row

    return pd.DataFrame(rows).T
