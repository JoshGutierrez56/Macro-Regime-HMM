# Verified results

Reproduce the committed evidence with:

```bash
python run_regime.py --offline --start 2000-01-01 --end 2024-01-01
```

Recorded synthetic-data strategy result:

- CAGR: 0.86%
- Annualized volatility: 5.75%
- Sharpe ratio: 0.150
- Maximum drawdown: -17.39%

Recorded recession-state classification result:

- Accuracy: 97.2%
- Precision: 76.9%
- Recall: 76.9%
- F1: 0.769

Artifacts:

- `synthetic_strategy_metrics.csv` - regime-allocation backtest metrics
- `synthetic_regime_classification.csv` - state-classification metrics
- `synthetic_transition_matrix.csv` - fitted transition probabilities
- `synthetic_regime_backtest.png` - strategy and benchmark view
- `synthetic_regime_classification.png` - synthetic recession labels versus fitted states

Both market features and recession labels are generated offline. The classification score and strategy performance are software evidence, not an empirical macro-timing claim.
