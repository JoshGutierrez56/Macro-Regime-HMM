"""Lagged factor-exposure proxy, not an implementable asset portfolio.

Weights are chosen from a fixed illustrative policy, not fitted for performance.
Signals observed at the end of month t first affect month t+1. Costs are a
sensitivity on absolute target-exposure changes (entry included), not a model
of factor constituent trading, borrow, financing, or drifted asset holdings.
"""
from __future__ import annotations
from typing import Dict
import numpy as np
import pandas as pd
from regime.features import validate_monthly_index

REGIME_WEIGHTS: Dict[int, Dict[str, float]] = {
    0: {
        "Mkt-RF": 1.0,
        "MOM":    1.5,
        "RMW":    0.5,
        "HML":    0.5,
        "SMB":    0.5,
        "CMA":    0.3,
    },
    1: {
        "Mkt-RF": 0.7,
        "MOM":    0.2,
        "RMW":    1.5,
        "HML":    1.2,
        "SMB":    0.3,
        "CMA":    1.0,
    },
    2: {
        "Mkt-RF": 0.3,
        "MOM":    0.1,
        "RMW":    2.0,
        "HML":    0.5,
        "SMB":    0.3,
        "CMA":    0.8,
    },
}


def run_backtest(regime_series: pd.Series, factor_returns: pd.DataFrame,
                 tc_bps: float = 5.0, n_states: int = 3) -> Dict:
    """Apply prior-calendar-month states to a common, complete return sample.

    Factor returns are excess/long-short return proxies. RF is not added or
    subtracted again. Compounded indices/CAGR are descriptive excess proxies.
    """
    validate_monthly_index(regime_series.index)
    validate_monthly_index(factor_returns.index)
    if n_states not in (2, 3):
        raise ValueError("Illustrative allocation policy supports 2 or 3 states")
    if not np.isfinite(tc_bps) or tc_bps < 0:
        raise ValueError("tc_bps must be finite and nonnegative")
    observed = regime_series.dropna()
    if not observed.isin(range(n_states)).all():
        raise ValueError("Unexpected regime label")
    factors = [c for c in ("Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM")
               if c in factor_returns]
    if not factors:
        raise ValueError("No recognized factor returns")
    # Shift across the full calendar, never across a dropped/missing row.
    end = min(factor_returns.index[-1], regime_series.index[-1] + pd.offsets.MonthBegin(1))
    calendar = pd.date_range(min(regime_series.index[0], factor_returns.index[0]), end, freq="MS")
    lagged = regime_series.reindex(calendar).shift(1)
    eligible = lagged.notna() & calendar.isin(factor_returns.index)
    if not eligible.any():
        raise ValueError("No overlapping lagged observations")
    dates = calendar[np.flatnonzero(eligible)[0]:]
    regimes = lagged.reindex(dates)
    returns = factor_returns.reindex(dates)[factors]
    if regimes.isna().any() or not np.isfinite(returns.to_numpy(dtype=float)).all():
        raise ValueError("Missing signals or returns inside the evaluation period")
    weights = []
    for state in regimes.astype(int):
        policy_state = 2 if n_states == 2 and state == 1 else state
        raw = np.array([REGIME_WEIGHTS[policy_state][f] for f in factors])
        weights.append(raw / raw.sum())
    weights = pd.DataFrame(weights, index=dates, columns=factors)
    benchmark_weights = pd.DataFrame(1 / len(factors), index=dates, columns=factors)
    # Full absolute purchases + sales; zero initial exposure. No free entry.
    turnover = weights.sub(weights.shift(1).fillna(0)).abs().sum(axis=1)
    benchmark_turnover = benchmark_weights.sub(benchmark_weights.shift(1).fillna(0)).abs().sum(axis=1)
    costs = turnover * tc_bps / 10_000
    benchmark_costs = benchmark_turnover * tc_bps / 10_000
    gross = (weights * returns).sum(axis=1)
    benchmark_gross = (benchmark_weights * returns).sum(axis=1)
    net = (gross - costs).rename("regime_strategy")
    benchmark = (benchmark_gross - benchmark_costs).rename("equal_weight")
    return {"returns": net, "benchmark": benchmark,
            "metrics": _compute_metrics(net, benchmark),
            "regime_series": regimes.astype(int), "weights": weights,
            "gross_returns": gross, "costs": costs, "turnover": turnover,
            "benchmark_costs": benchmark_costs}


def _compute_metrics(port: pd.Series, bench: pd.Series) -> Dict:
    """Arithmetic mean/vol Sharpe; drawdown includes the initial index of 1."""
    if not port.index.equals(bench.index) or len(port) == 0:
        raise ValueError("Metrics require aligned, nonempty series")
    if not np.isfinite(np.r_[port.values, bench.values]).all():
        raise ValueError("Returns must be finite")
    if (port <= -1).any() or (bench <= -1).any():
        raise ValueError("Compounded proxy is undefined for returns <= -100%")
    def stats(r):
        cagr = float(np.exp(np.log1p(r).sum() * 12 / len(r)) - 1)
        vol = float(r.std(ddof=1) * np.sqrt(12)) if len(r) > 1 else np.nan
        nav = (1 + r).cumprod()
        mdd = float((nav / nav.cummax().clip(lower=1) - 1).min())
        return {"CAGR": cagr, "Vol": vol,
                "Sharpe": float(r.mean() * 12 / vol) if vol > 0 else np.nan,
                "MaxDD": mdd, "Calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
                "HitRate": float((r > 0).mean())}
    active = port - bench
    te = float(active.std(ddof=1) * np.sqrt(12)) if len(active) > 1 else np.nan
    active_ann = float(active.mean() * 12)
    return {"Strategy": stats(port), "Benchmark": stats(bench),
            "Active": {"Active Return": active_ann, "Tracking Error": te,
                       "Info Ratio": active_ann / te if te > 0 else np.nan}}


def regime_eval(predicted: pd.Series, recession_labels: pd.Series,
                crisis_state: int = 2) -> Dict:
    """Descriptive label agreement; labels may be synthetic or revised ex-post.

    The lowest-slope state is a heuristic, not a proven recession classifier.
    Undefined precision/recall are NaN, never invented zeros.
    """
    validate_monthly_index(predicted.index)
    validate_monthly_index(recession_labels.index)
    common = predicted.dropna().index.intersection(recession_labels.dropna().index)
    if not len(common):
        raise ValueError("No overlapping nonmissing evaluation labels")
    truth = recession_labels.reindex(common)
    if not truth.isin([0, 1]).all():
        raise ValueError("Recession labels must be binary")
    pred = predicted.reindex(common).eq(crisis_state)
    truth = truth.eq(1)
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum()); tn = int((~pred & ~truth).sum())
    return {"Accuracy": (tp + tn) / len(common),
            "Precision": tp / (tp + fp) if tp + fp else np.nan,
            "Recall": tp / (tp + fn) if tp + fn else np.nan,
            "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan,
            "N Months": len(common), "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "N Recession Months": int(truth.sum()), "N Predicted Crisis": int(pred.sum())}
