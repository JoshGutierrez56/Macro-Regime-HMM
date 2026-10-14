#!/usr/bin/env python3
"""Auditable Gaussian HMM diagnostics and a lagged factor-exposure proxy.

Use --offline for a fully synthetic demonstration. Online mode raises on data
failures; its current-vintage sources do not establish point-in-time validity.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import logging
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from regime.data import build_feature_panel, get_ff_factor_returns
from regime.features import fit_hmm_on_panel, walk_forward_regimes, regime_factor_table, regime_names
from regime.backtest import run_backtest, regime_eval
from regime.charts import save_all


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def main(args):
    out = Path(args.output)
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    panel = build_feature_panel(args.start, args.end, offline=args.offline,
                                cache_dir=args.cache_dir, refresh=args.refresh)
    factors = get_ff_factor_returns(args.start, offline=args.offline, end=args.end,
                                    cache_dir=args.cache_dir, refresh=args.refresh)
    # Deliberately separate retrospective display from chronological evaluation.
    model, states = fit_hmm_on_panel(panel, n_states=args.states)
    full = pd.Series(states, index=panel.index, name="full_sample_state")
    filtered = walk_forward_regimes(panel, n_states=args.states, train_size=args.train_size,
                                    refit_every=args.refit_every)
    table = regime_factor_table(full, factors, n_states=args.states)
    backtest = run_backtest(filtered, factors, tc_bps=args.tc_bps, n_states=args.states)
    evaluation = regime_eval(filtered, panel["nber_rec"], crisis_state=args.states-1)
    save_all(panel, model.result, full, table, backtest, out, wf_regimes=filtered)
    full.to_csv(tables / "full_sample_states.csv")
    filtered.to_csv(tables / "walk_forward_states.csv")
    table.to_csv(tables / "descriptive_factor_means.csv")
    names = regime_names(args.states)
    pd.DataFrame(model.result.params.A, index=list(names.values()), columns=list(names.values())).to_csv(tables / "transition_matrix.csv")
    backtest["weights"].to_csv(tables / "lagged_factor_exposures.csv")
    pd.DataFrame({"net_proxy": backtest["returns"], "equal_weight_proxy": backtest["benchmark"],
                  "gross_proxy": backtest["gross_returns"], "exposure_cost": backtest["costs"],
                  "absolute_target_change": backtest["turnover"],
                  "benchmark_cost": backtest["benchmark_costs"]}).to_csv(tables / "proxy_returns.csv")
    def git(*options):
        result = subprocess.run(["git", *options], cwd=ROOT, capture_output=True, text=True)
        return result.stdout.strip() if result.returncode == 0 else None
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "commit": git("rev-parse", "HEAD"), "working_tree_dirty": bool(git("status", "--porcelain")),
        "arguments": vars(args), "python": platform.python_version(),
        "dependencies": {p: importlib.metadata.version(p) for p in ["numpy", "pandas", "scipy", "matplotlib", "requests", "yfinance"]},
        "feature_source": panel.attrs["provenance"], "factor_source": factors.attrs["provenance"],
        "feature_csv_sha256": hashlib.sha256(panel.to_csv().encode()).hexdigest(),
        "factor_csv_sha256": hashlib.sha256(factors.to_csv().encode()).hexdigest(),
        "observations": {"features": len(panel), "filtered": int(filtered.notna().sum()),
                         "proxy_returns": len(backtest["returns"])},
        "refits": filtered.attrs["refits"],
        "metrics": backtest["metrics"], "label_agreement": evaluation,
        "label_source": "synthetic hidden states, not NBER" if args.offline else "revised ex-post NBER dates",
        "limitations": ["States are ordered by fitted yield-curve mean, not recession probabilities",
            "Full-sample diagnostics use future observations and never supply proxy allocations",
            "Filtered month t first changes factor exposures in calendar month t+1",
            "Factor excess-return index is not a tradable, self-financing portfolio",
            "Costs cover target-exposure changes only, not factor constituent trading or financing",
            "No untouched prospective or independently reviewed investment validation"],
        "artifacts": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for directory in [out / "figures", tables] for p in sorted(directory.glob("*")) if p.is_file()},
    }
    (out / "manifest.json").write_text(json.dumps(_json_safe(manifest), indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(_json_safe({"mode": panel.attrs["provenance"]["mode"],
          "observations": manifest["observations"], "metrics": backtest["metrics"],
          "manifest": str(out / "manifest.json")}), indent=2, allow_nan=False))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=int, choices=[2, 3], default=3)
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--train-size", type=int, default=60)
    parser.add_argument("--refit-every", type=int, default=12)
    parser.add_argument("--tc-bps", type=float, default=5., help="Bps per unit absolute exposure change; entry included")
    parser.add_argument("--offline", action="store_true", help="Explicit synthetic-only mode")
    parser.add_argument("--refresh", action="store_true", help="Replace current-vintage local source snapshots")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--output", default="outputs")
    main(parser.parse_args())
