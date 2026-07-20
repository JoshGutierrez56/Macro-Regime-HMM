# Macro Regime HMM

A hidden-Markov-model research pipeline for classifying growth, inflation, and market regimes and evaluating a lagged regime-allocation signal.

## Verified result

The deterministic offline run produces a complete evidence bundle in [`results/`](results/README.md).

Strategy metrics on synthetic features:

- CAGR: 0.86%
- Annualized volatility: 5.75%
- Sharpe: 0.150
- Maximum drawdown: -17.39%

State classification against synthetic recession labels:

- Accuracy: 97.2%
- Precision: 76.9%
- Recall: 76.9%
- F1: 0.769

Both inputs and labels are generated, so the figures verify the pipeline rather than historical macro-timing skill.

## Reproduce

```bash
python -m pip install -r requirements.txt
python run_regime.py --offline --start 2000-01-01 --end 2024-01-01
python -m pytest -q
```

The live-data mode downloads public market and macro series. Results can differ as observations are revised.

## Pipeline

1. Build standardized macro and market features.
2. Fit and label HMM states.
3. Estimate transition probabilities and smoothed regime probabilities.
4. Generate a lagged allocation rule.
5. Compare inferred crisis states with recession labels.
6. Save tables and seven diagnostic figures.

Working files are written to `outputs/`; reviewed evidence is committed in [`results/`](results/README.md).

Python 3.10+ is recommended. This project is educational research, not investment advice.
