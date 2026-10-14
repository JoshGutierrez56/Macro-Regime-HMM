"""Independent finite-path calculations, chronology and hand accounting fixtures."""
import itertools
import io
import zipfile
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from regime.hmm import GaussianHMM, HMMParams
from regime.features import walk_forward_regimes, regime_names, FEATURE_COLS
from regime.backtest import run_backtest, _compute_metrics, regime_eval
from regime.data import _parse_french_zip, get_ff_factor_returns, build_feature_panel, _snapshot


def fixture():
    params = HMMParams(np.array([.65, .35]), np.array([[.8, .2], [.3, .7]]),
                       np.array([[-.5], [1.2]]), np.array([[[.7]], [[1.1]]]))
    return params, np.array([[-.2], [.9], [1.5], [-1.]])


def enumerate_paths(params, x):
    paths = np.array(list(itertools.product(range(2), repeat=len(x))))
    masses = []
    for path in paths:
        mass = params.pi[path[0]]
        for t, state in enumerate(path):
            if t:
                mass *= params.A[path[t-1], state]
            mass *= norm.pdf(x[t, 0], params.mu[state, 0], np.sqrt(params.sigma[state, 0, 0]))
        masses.append(mass)
    return paths, np.array(masses)


def test_forward_backward_matches_all_sixteen_paths():
    params, x = fixture(); model = GaussianHMM(n_states=2)
    paths, masses = enumerate_paths(params, x)
    gamma, xi, likelihood = model._e_step(x, params)
    assert likelihood == pytest.approx(np.log(masses.sum()), abs=1e-12)
    for t in range(len(x)):
        for k in range(2):
            assert gamma[t, k] == pytest.approx(masses[paths[:, t] == k].sum()/masses.sum(), abs=1e-12)
    for t in range(len(x)-1):
        for k in range(2):
            for j in range(2):
                expected = masses[(paths[:, t] == k) & (paths[:, t+1] == j)].sum()/masses.sum()
                assert xi[t, k, j] == pytest.approx(expected, abs=1e-12)
    np.testing.assert_array_equal(model.viterbi(x, params), paths[masses.argmax()])


def test_filtered_probabilities_match_prefix_enumeration():
    params, x = fixture(); model = GaussianHMM(n_states=2)
    model._fitted_params = params; model.result = object()
    filtered = model.filter_proba(x)
    for t in range(len(x)):
        paths, mass = enumerate_paths(params, x[:t+1])
        for k in range(2):
            assert filtered[t, k] == pytest.approx(mass[paths[:, -1] == k].sum()/mass.sum(), abs=1e-12)
    changed = x.copy(); changed[-1] = 20
    np.testing.assert_allclose(model.filter_proba(changed)[:-1], filtered[:-1])
    assert not np.allclose(model.predict_proba(x)[:-1], filtered[:-1])


@pytest.mark.parametrize("x", [np.ones(4), np.ones((0,2)), np.ones((2,0)), [[np.nan],[1]], [[np.inf],[1]]])
def test_invalid_training_input_fails(x):
    with pytest.raises(ValueError): GaussianHMM(n_states=2).fit(x)


@pytest.mark.parametrize("kwargs", [{"n_states": 0}, {"n_iter": 0}, {"reg_covar": 0}, {"tol": -1}])
def test_invalid_configuration_fails(kwargs):
    with pytest.raises(ValueError): GaussianHMM(**kwargs)


def test_constant_input_is_finite_and_repeat_fit_reproducible():
    model = GaussianHMM(n_states=2, n_iter=10)
    x = np.ones((20, 2))
    first = model.fit(x)
    assert np.isfinite(model.score(x))
    probabilities = model.filter_proba(x)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    second = model.fit(x)
    np.testing.assert_allclose(first.params.mu, second.params.mu)
    assert model.score(x) == pytest.approx(second.log_likelihoods[-1])


def test_decreasing_update_is_rejected_not_called_convergence(monkeypatch):
    model = GaussianHMM(n_states=2)
    original = model._m_step
    def bad_update(*args):
        candidate = original(*args); candidate.mu += 1e5
        return candidate
    monkeypatch.setattr(model, "_m_step", bad_update)
    result = model.fit(np.random.default_rng(1).normal(size=(30,2)))
    assert not result.converged
    assert result.stop_reason == "decreasing_update_rejected"
    assert len(result.log_likelihoods) == 1
    assert model.score(np.random.default_rng(1).normal(size=(30,2))) == pytest.approx(result.log_likelihoods[-1])


def small_panel():
    return build_feature_panel("2000-01-01", "2003-12-01", offline=True)


def test_walk_forward_is_invariant_to_future_perturbation():
    panel = small_panel()
    first = walk_forward_regimes(panel, train_size=24, refit_every=6, n_iter=30)
    altered = panel.copy(); altered.loc[altered.index[36]:, FEATURE_COLS] += 1000
    second = walk_forward_regimes(altered, train_size=24, refit_every=6, n_iter=30)
    pd.testing.assert_series_equal(first.iloc[:36], second.iloc[:36])
    assert first.iloc[:24].isna().all()
    assert first.iloc[24:].notna().all()
    assert all(r["train_end"] < r["prediction_month"] for r in first.attrs["refits"])


def test_walk_forward_does_not_fallback_on_short_data():
    with pytest.raises(ValueError, match="Insufficient"):
        walk_forward_regimes(small_panel(), train_size=60)


@pytest.mark.parametrize("defect", ["missing_month", "nan", "unsorted"])
def test_walk_forward_rejects_incomplete_calendar(defect):
    panel = small_panel()
    if defect == "missing_month": panel = panel.drop(panel.index[30])
    if defect == "nan": panel.iloc[30, 0] = np.nan
    if defect == "unsorted": panel = panel.iloc[::-1]
    with pytest.raises(ValueError): walk_forward_regimes(panel, train_size=24)


def test_walk_forward_model_failure_propagates(monkeypatch):
    def fail(*args): raise ArithmeticError("injected fit failure")
    monkeypatch.setattr(GaussianHMM, "fit", fail)
    with pytest.raises(ArithmeticError, match="injected"):
        walk_forward_regimes(small_panel(), train_size=24)


def accounting_fixture():
    dates = pd.date_range("2020-01-01", periods=4, freq="MS")
    states = pd.Series([0, 2, 1, 0], index=dates)
    returns = pd.DataFrame({"Mkt-RF": [.9, .1, -.1, .05], "MOM": [-.9, .2, .3, -.02]}, index=dates)
    return states, returns


def test_lag_costs_and_common_benchmark_match_hand_calculation():
    states, returns = accounting_fixture()
    bt = run_backtest(states, returns, tc_bps=10)
    # January state0 allocates 1/(1+1.5)=.4 to market in February.
    # March state2 is .3/(.3+.1)=.75 market, not March's state1.
    expected_weights = np.array([[.4,.6], [.75,.25], [7/9,2/9]])
    turnover = np.array([1., .7, 2*(7/9-.75)])
    expected = np.array([.16, 0., (7/9)*.05+(2/9)*(-.02)]) - turnover*.001
    np.testing.assert_allclose(bt["weights"], expected_weights)
    np.testing.assert_allclose(bt["returns"], expected, atol=1e-12)
    np.testing.assert_allclose(bt["benchmark"], [.149, .1, .015], atol=1e-12)
    changed = states.copy(); changed.iloc[-1] = 2
    pd.testing.assert_series_equal(run_backtest(changed, returns)["returns"], run_backtest(states, returns)["returns"])
    assert bt["returns"].index[0] == pd.Timestamp("2020-02-01")


@pytest.mark.parametrize("defect", ["signal_gap", "return_gap", "nan_return", "fractional_state"])
def test_backtest_rejects_gaps_and_invalid_states(defect):
    states, returns = accounting_fixture()
    if defect == "signal_gap": states = states.drop(states.index[1])
    if defect == "return_gap": returns = returns.drop(returns.index[2])
    if defect == "nan_return": returns.iloc[2,0] = np.nan
    if defect == "fractional_state":
        states = states.astype(float); states.iloc[1] = 1.5
    with pytest.raises(ValueError): run_backtest(states, returns)


def test_two_state_low_slope_uses_defensive_policy_and_correct_labels():
    states, returns = accounting_fixture(); states[:] = 1
    bt = run_backtest(states, returns, n_states=2, tc_bps=0)
    np.testing.assert_allclose(bt["weights"], np.tile([.75,.25], (3,1)))
    assert regime_names(2) == {0: "High slope", 1: "Low slope"}
    truth = pd.Series(1, index=states.index)
    assert regime_eval(states, truth, crisis_state=1)["Recall"] == 1


def test_metrics_include_initial_loss_and_arithmetic_sharpe():
    r = pd.Series([-.1, .2])
    result = _compute_metrics(r, r)["Strategy"]
    assert result["MaxDD"] == pytest.approx(-.1)
    assert result["CAGR"] == pytest.approx(1.08**6-1)
    assert result["Sharpe"] == pytest.approx(.05 * 12 / (np.std([-.1,.2], ddof=1)*np.sqrt(12)))


def test_undefined_label_precision_not_fabricated():
    dates = pd.date_range("2020-01-01", periods=3, freq="MS")
    result = regime_eval(pd.Series(0, index=dates), pd.Series(0, index=dates))
    assert np.isnan(result["Precision"]) and np.isnan(result["Recall"])
    assert result["Accuracy"] == 1


def zipped_csv(text):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive: archive.writestr("factor.csv", text)
    return buffer.getvalue()


def test_french_parser_excludes_headers_and_annual_rows():
    data = zipped_csv("Generated report\n,Mkt-RF,RF\n202001,1.25,0.1\n202002,-2.0,0.2\n\nAnnual\n2020,99,99\n")
    actual = _parse_french_zip(data, ["Mkt-RF", "RF"])
    np.testing.assert_allclose(actual.values, [[.0125,.001],[-.02,.002]])
    assert actual.index.equals(pd.date_range("2020-01-01", periods=2, freq="MS"))


def test_offline_ignores_cache_and_respects_end(tmp_path):
    (tmp_path/"ff_factors.parquet").write_bytes(b"not real data")
    factors = get_ff_factor_returns("2020-01-01", str(tmp_path), offline=True, end="2020-04-01")
    assert len(factors) == 4 and factors.attrs["provenance"]["mode"] == "synthetic"


def test_network_failure_never_returns_synthetic(monkeypatch, tmp_path):
    def fail(*args, **kwargs): raise ConnectionError("injected network outage")
    monkeypatch.setattr("regime.data.requests.get", fail)
    with pytest.raises(ConnectionError): get_ff_factor_returns(cache_dir=str(tmp_path))
    with pytest.raises(ConnectionError): build_feature_panel(cache_dir=str(tmp_path))


def test_snapshot_tampering_is_detected(tmp_path):
    path = tmp_path/"snapshot.csv"
    _snapshot(path, b"a,b\n1,2", "test fixture")
    assert _snapshot(path)[0] == b"a,b\n1,2"
    path.write_bytes(b"a,b\n1,3")
    with pytest.raises(ValueError, match="checksum"):
        _snapshot(path)
