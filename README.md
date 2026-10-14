# Macro Regime HMM

[![Numerical and chronology checks](https://github.com/JoshGutierrez56/Macro-Regime-HMM/actions/workflows/validation.yml/badge.svg)](https://github.com/JoshGutierrez56/Macro-Regime-HMM/actions/workflows/validation.yml)

**An inspectable Gaussian hidden Markov model: separate retrospective explanation from decisions that could have been made sequentially.**

The project implements Baum-Welch estimation, forward filtering, forward-backward smoothing and Viterbi decoding in NumPy/SciPy. Six monthly features describe yield-curve slope, credit spread, VIX, unemployment change, equity returns and trailing realized volatility. An illustrative factor-exposure policy tests the mechanics of applying a state one calendar month later.

**Start here:** [model](src/regime/hmm.py) | [chronological filtering](src/regime/features.py) | [lagged proxy](src/regime/backtest.py) | [independent checks](tests/test_numerics_and_timing.py) | [repair record](docs/METHODOLOGY.md)

## The distinction that matters

| Output | What it knows | Appropriate interpretation |
|---|---|---|
| Full-sample Viterbi states and smoothed probabilities | The entire input sequence, including later observations | Retrospective diagnostics only |
| Walk-forward filtered state at month t | Parameters and scaling fitted before t; observations through t | Month-end classification, not a forecast of month t's return |
| Lagged factor-exposure proxy | The prior calendar month's filtered state | A simplified allocation experiment, not an executable asset portfolio |

States are ordered by their fitted **yield-curve mean**: high, middle and low slope (two-state runs omit the middle). These names are not evidence that a state identifies expansions or recessions. Ex-post recession-label agreement is reported separately; synthetic labels are never described as actual NBER observations.

## Run the reproducible demonstration

Use **Python 3.11**, create/activate a virtual environment, and run from the repository root:

```bash
git clone https://github.com/JoshGutierrez56/Macro-Regime-HMM.git
cd Macro-Regime-HMM
python -m pip install --require-hashes -r requirements-lock.txt
python -m pytest tests -q
python -X utf8 run_regime.py --offline --start 2000-01-01 --end 2007-12-01
```

This mode is **entirely synthetic**: 96 feature months, 60 initial training months, 36 filtered states and 35 next-month proxy returns. The feature generator and factor generator use separate seeded processes; no regime-dependent factor premium is implied. Both two- and three-state workflows are exercised in Linux and Windows CI. Use `--states 2` to compare model complexity, not to select whichever result looks best.

The run writes seven labeled figures, CSVs and an `outputs/manifest.json` with inputs' checksums, dependency versions, code revision, refit dates/convergence, source mode, metrics and artifact hashes. The Actions run retains its synthetic outputs for inspection. Generated outputs and data caches are not committed.

[`requirements-lock.txt`](requirements-lock.txt) records exact versions and hashes; [`requirements.txt`](requirements.txt) records broader ranges. To update deliberately: `uv pip compile requirements.txt --python-version 3.11 --universal --generate-hashes --output-file requirements-lock.txt`, then rerun the tests and both CLI modes.

## Current-vintage historical mode

Omit `--offline` to request FRED, Yahoo adjusted SPY prices and the Kenneth French five-factor **plus separate momentum** files. Public endpoints require no API keys here; availability is not guaranteed. Download/schema/coverage errors stop the run; there is **no synthetic fallback**. Checksummed local snapshots retain source and retrieval time. `--refresh` replaces them; offline mode never reads them.

This is not a point-in-time dataset. Unemployment changes are delayed one observation month, but revised values, publication timing of other series, adjusted-price revisions and ex-post recession dates remain limitations. The online path has parser/failure fixtures, not a claim of validated market performance. Review source terms before redistribution.

## What the checks establish

- Forward likelihood, backward state occupancy, pairwise transitions and Viterbi paths match exhaustive enumeration of all 16 paths in a two-state/four-observation fixture.
- Filtering matches independent prefix enumeration; future feature perturbations do not alter earlier walk-forward outputs.
- Training/scaling end strictly before each classified month. Missing calendar months fail explicitly; short samples never fall back to full-sample fitting.
- A hand-calculated three-month fixture checks the one-month lag, entry costs, purchases **and** sales, two-state mapping and identical benchmark dates.
- Arithmetic mean/volatility Sharpe and drawdown from initial index 1 are checked directly.
- Failed downloads, corrupted snapshots, missing returns and model failures do not become plausible-looking synthetic or default-state results.

These are mechanics and reproducibility checks. They do not establish predictive usefulness, alpha, production reliability or independent human review.

## Allocation and estimation boundaries

The fixed policy combines factor excess/long-short returns; it is **not** a fully funded portfolio of tradable assets. Its compounded index/CAGR is a descriptive excess-return proxy. RF is not added or subtracted again. Costs are basis points per unit of absolute target-exposure change, including entry, charged symmetrically to strategy and benchmark; they exclude factor constituent turnover, drifted holdings, borrow, financing, spread calibration and taxes. There is no terminal liquidation charge.

Gaussian emissions, a fixed number of states and one initialization per fit are modeling choices. Covariance eigenvalues have a floor; a decreasing update is rejected and never labeled convergence. Nonconvergence is visible in the manifest. Economic labels and manually specified policy weights require separate validation.

## Provenance and references

The source is directly browsable under `src/` and `tests/`. [`macro_regime_hmm.zip`](macro_regime_hmm.zip) is an unchanged **legacy snapshot** that predates the repairs; do not extract it over this implementation. [Archive checksum](docs/ARCHIVE_PROVENANCE.json).

No standalone license file was present in the original repository; this update does not create a new license grant.

Conceptual references: Rabiner (1989), *A Tutorial on Hidden Markov Models*; Hamilton (1989), *A New Approach to the Economic Analysis of Nonstationary Time Series*; Bishop (2006), *Pattern Recognition and Machine Learning*, chapter 13. No affiliation with or replication of a named investment firm's proprietary process is claimed.
