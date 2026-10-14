"""Seven source-labeled diagnostics, retaining the original chart vocabulary.

Full-sample descriptive figures are kept separate from chronological filtering
and the lagged factor-exposure proxy. Every saved image identifies its data mode.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from regime.features import FEATURE_COLS, REGIME_COLORS, regime_names

FEATURE_LABELS = {"yield_curve": "10Y minus 2Y Treasury yield (pp)",
    "hy_spread": "High-yield option-adjusted spread (pp)", "vix": "VIX",
    "unemp_change": "Unemployment change (pp; lagged in real-data mode)",
    "equity_ret": "Monthly equity return", "equity_rvol": "Trailing realized volatility (annualized)"}
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "figure.dpi": 130})


def _shade(ax, series, names):
    for k, name in names.items():
        selected = series.eq(k)
        # Extend each block through the full observation month.
        start = None
        for date, active in selected.items():
            if active and start is None:
                start = date
            if start is not None and not active:
                ax.axvspan(start, date, color=REGIME_COLORS[name], alpha=.1)
                start = None
        if start is not None:
            ax.axvspan(start, series.index[-1] + pd.offsets.MonthBegin(1),
                       color=REGIME_COLORS[name], alpha=.1)


def save_all(panel, hmm_result, regime_series, factor_table, bt, out_dir, wf_regimes=None):
    out = Path(out_dir) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    names = regime_names(hmm_result.n_states)
    colors = [REGIME_COLORS[n] for n in names.values()]
    mode = panel.attrs.get("provenance", {}).get("mode", "unspecified data")
    label_kind = "Synthetic hidden-state label" if mode == "synthetic" else "Ex-post NBER label"
    footer = ("SYNTHETIC DATA - pipeline demonstration, not market evidence" if mode == "synthetic"
              else "CURRENT-VINTAGE DATA - revised history, not point-in-time validation")
    def save(fig, filename):
        fig.text(.5, .01, footer, ha="center", fontsize=9, color="#555555")
        fig.tight_layout(rect=(0, .045, 1, .98))
        fig.savefig(out / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
    def dates(ax):
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.grid(axis="y", alpha=.2)

    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
    for ax, col in zip(axes.flat, FEATURE_COLS):
        _shade(ax, regime_series, names)
        ax.plot(panel.index, panel[col], color="#333333", lw=1)
        ax.set_title(FEATURE_LABELS[col], fontsize=10)
        dates(ax)
    fig.suptitle("1. Full-sample macro states - retrospective description, not forecasts")
    save(fig, "fig1_regime_overlay.png")

    matrix = hmm_result.params.A
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if value > .6 else "black", fontsize=13)
    ax.set(xticks=range(len(names)), yticks=range(len(names)),
           xticklabels=list(names.values()), yticklabels=list(names.values()),
           xlabel="Next state", ylabel="Current state",
           title="2. Full-sample transition probabilities")
    fig.colorbar(im, ax=ax, label="Probability", fraction=.046)
    save(fig, "fig2_transition_matrix.png")

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(factor_table)); width = .8 / len(names)
    for k, name in names.items():
        ax.bar(x + (k - (len(names)-1)/2)*width, factor_table[name] * 100,
               width*.9, label=name, color=colors[k], alpha=.85)
    ax.axhline(0, color="black", lw=.7)
    ax.set(xticks=x, xticklabels=factor_table.index, ylabel="Arithmetic annualized mean (%)",
           title="3. Factor returns by full-sample state - descriptive association")
    ax.legend(frameon=False); ax.grid(axis="y", alpha=.2)
    save(fig, "fig3_factor_returns_by_regime.png")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, col in zip(axes.flat, FEATURE_COLS):
        values = [panel.loc[regime_series.index[regime_series.eq(k)], col].to_numpy() for k in names]
        boxes = ax.boxplot(values, tick_labels=list(names.values()), patch_artist=True,
                           medianprops={"color": "black"})
        for patch, color in zip(boxes["boxes"], colors):
            patch.set_facecolor(color); patch.set_alpha(.7)
        ax.set_title(FEATURE_LABELS[col], fontsize=10); ax.grid(axis="y", alpha=.2)
    fig.suptitle("4. Full-sample feature distributions - labels ordered by yield-curve mean")
    save(fig, "fig4_feature_boxplots.png")

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.stackplot(regime_series.index, hmm_result.state_probs.T,
                 labels=list(names.values()), colors=colors, alpha=.85)
    ax.set(ylim=(0, 1), ylabel="Smoothed probability", title="5. Full-sample smoothing uses future observations")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1))
    ax.legend(frameon=False, loc="upper left"); dates(ax)
    save(fig, "fig5_regime_probs.png")

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for series, color, label in [(bt["returns"], "#172a46", "Lagged state policy"),
                                  (bt["benchmark"], "#777777", "Equal factor exposure")]:
        nav = (1 + series).cumprod()
        axes[0].plot(nav.index, nav, label=label, color=color, lw=2)
        drawdown = nav / nav.cummax().clip(lower=1) - 1
        axes[1].plot(nav.index, drawdown * 100, label=label, color=color, lw=1.5)
    _shade(axes[0], bt["regime_series"], names)
    axes[0].set(ylabel="Compounded excess-return index", title="6. Prior-month state, next-month factor returns - net of exposure-change costs")
    axes[1].set(ylabel="Drawdown from initial/peak index (%)")
    for ax in axes:
        ax.legend(frameon=False); dates(ax)
    save(fig, "fig6_backtest.png")

    if "nber_rec" in panel and wf_regimes is not None:
        common = wf_regimes.dropna().index.intersection(panel["nber_rec"].dropna().index)
        if len(common):
            fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
            lower = wf_regimes.reindex(common).eq(hmm_result.n_states-1).astype(float)
            truth = panel["nber_rec"].reindex(common)
            axes[0].fill_between(common, 0, truth, alpha=.4, color="#777777", label=label_kind)
            axes[0].step(common, lower, color="#c1121f", label="Filtered low-slope state", where="mid")
            axes[0].set(yticks=[0, 1], title="7. Walk-forward state agreement - not a recession forecast")
            for k, name in names.items():
                axes[1].plot(common, wf_regimes.reindex(common).eq(k).rolling(3).mean(),
                             label=name, color=colors[k])
            axes[1].set(ylabel="Three-month state frequency", ylim=(0, 1))
            for ax in axes:
                ax.legend(frameon=False); dates(ax)
            save(fig, "fig7_nber_vs_hmm.png")
