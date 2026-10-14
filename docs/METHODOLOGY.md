# Timing, accounting and repair record

## October 14, 2026 revision

The legacy ZIP remains byte-for-byte intact. Root source is now the maintained implementation. Earlier example statistics are not carried forward because the calculation changed.

1. **Chronology:** replace same-month state/return pairing with prior-calendar-month state application. Calendar gaps fail rather than compressing time.
2. **State inference:** replace isolated one-row Viterbi predictions (which reset the initial state) with filtering of the full observed prefix under the current fitted model.
3. **Scaling:** estimate one scaler on the training window and freeze it until the next refit. Parameters and scaler exclude the classified month.
4. **Failures:** remove full-sample short-history fallback, default expansion labels, silent failed Gaussian emissions and mixed synthetic/historical download fallbacks.
5. **Numerics:** validate finite arrays; handle constant-data initialization; floor covariance eigenvalues once; expose stop reason; reject a likelihood-decreasing candidate rather than accepting it as convergence.
6. **Economics:** explicitly label a factor-exposure proxy. Count full absolute target changes (entry included) instead of halving purchases/sales at a one-way cost rate. Charge benchmark entry consistently.
7. **Metrics:** use annual arithmetic mean divided by annual volatility for Sharpe. Include the initial index of 1 in drawdown. Preserve full precision in tables/manifests; undefined ratios serialize as null.
8. **Sources:** parse only monthly French records, validate factor headers and add the separately downloaded momentum series. Use actual data errors instead of synthetic replacement. Check offline mode before any cache access.
9. **Communication:** replace unverified recession semantics and firm-specific claims with yield-curve-ordered states. Full-sample charts are descriptive, not walk-forward evidence. Every chart identifies synthetic or current-vintage data.

## Decision timeline

At each scheduled refit before observation t: fit scaler and HMM on observations 0 through t-1. After observing month t's feature row: filter the prefix 0 through t under those fixed parameters. That state's fixed illustrative target can first earn month t+1's factor return. The online unemployment-change feature uses the previous observation month, but no claim is made that all source revisions and publication times have been reconstructed.

## Cost convention

For target factor exposures w_t, exposure-change cost = tc_bps / 10000 * sum(abs(w_t - w_(t-1))), with initial exposure zero. Net proxy return = dot(w_t, factor_return_t) - cost. The static equal-exposure comparator pays the same entry convention. This is an additive sensitivity model, not self-financing share/cash accounting. Terminal liquidation is not assumed.

## Validation boundary

Synthetic end-to-end execution validates the software path, not financial efficacy. Independent arithmetic/enumeration means separately derived calculations inside the test suite, not an external analyst's review. Current-vintage historical ingestion needs separate real-data coverage and vintage validation before any investment inference.
