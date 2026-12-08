import numpy as np
import pandas as pd
import pytest

from adsales import (FORMULAS, BoxCoxOLS, OLSModel, allocation_curve, assumption_tests,
                     backward_eliminate, bootstrap_allocation, error_metrics, fit_formula,
                     influence_table, marginal_effect, optimal_allocation, paired_loss_difference,
                     repeated_kfold, simulate_media_data, summarize_cv, vif_table, TRUE_PARAMS)


@pytest.fixture(scope="module")
def df():
    return simulate_media_data()


def test_simulation_is_reproducible_and_well_formed(df):
    again = simulate_media_data()
    pd.testing.assert_frame_equal(df, again)
    assert df.shape == (200, 5)
    assert list(df.columns) == ["market_id", "tv", "radio", "newspaper", "sales"]
    assert (df[["tv", "radio", "newspaper", "sales"]] > 0).all().all() or df["radio"].min() >= 0
    assert df["sales"].min() >= 1.0


def test_interaction_model_recovers_planted_truth(df):
    res = fit_formula(df, FORMULAS["M5 TV x radio"])
    for name, truth in [("tv", TRUE_PARAMS["tv"]), ("radio", TRUE_PARAMS["radio"]),
                        ("tv:radio", TRUE_PARAMS["tv_radio"])]:
        assert abs(res.params[name] - truth) < 3.5 * res.bse[name], name
    assert res.pvalues["tv:radio"] < 1e-6


def test_synergy_is_found_across_seeds():
    for seed in range(5):
        res = fit_formula(simulate_media_data(seed=100 + seed), FORMULAS["M5 TV x radio"])
        assert res.params["tv:radio"] > 0 and res.pvalues["tv:radio"] < 0.01


def test_newspaper_looks_related_alone_but_not_after_controlling_radio(df):
    alone = fit_formula(df, "sales ~ newspaper")
    full = fit_formula(df, FORMULAS["M3 additive, 3 channels"])
    assert alone.pvalues["newspaper"] < 0.01          # spurious, through correlation with radio
    assert full.pvalues["newspaper"] > 0.05           # gone once TV and radio are in


def test_backward_elimination_ends_at_true_structure(df):
    terms, path = backward_eliminate(df, ["tv", "radio", "newspaper", "tv:radio",
                                          "tv:newspaper", "radio:newspaper"])
    assert set(terms) == {"tv", "radio", "tv:radio"}
    assert path["action"].iloc[-1] == "stop"


def test_backward_elimination_respects_marginality():
    rng = np.random.default_rng(0)
    x, z = rng.normal(size=400), rng.normal(size=400)
    d = pd.DataFrame({"x": x, "z": z, "sales": 2.0 * x * z + rng.normal(0, 0.3, 400)})
    terms, _ = backward_eliminate(d, ["x", "z", "x:z"])
    # main effects are insignificant but must be kept while their interaction is in the model
    assert set(terms) == {"x", "z", "x:z"}


def test_error_metrics_known_values():
    m = error_metrics([10, 20, 30], [11, 18, 30])
    assert m["MAE"] == pytest.approx(1.0)
    assert m["RMSE"] == pytest.approx(np.sqrt((1 + 4 + 0) / 3))
    assert m["MAPE_%"] == pytest.approx(np.mean([0.1, 0.1, 0.0]) * 100)


def test_boxcox_model_predicts_on_original_scale(df):
    m = BoxCoxOLS("tv + radio + tv:radio").fit(df)
    pred = m.predict(df)
    assert pred.shape == (len(df),) and np.all(pred > 0)
    assert np.corrcoef(pred, df["sales"])[0, 1] > 0.9
    assert m.lmbda < 1.0   # right-skewed response -> compressive transform


def test_influence_table_flags_planted_shocks(df):
    res = fit_formula(df, FORMULAS["M5 TV x radio"])
    tab = influence_table(res)
    top = set(tab["cooks_d"].nlargest(5).index)
    assert {113, 138} & top
    assert tab.loc[[113, 138], "outlier"].any()


def test_vif_falls_after_centering(df):
    raw = df.assign(tvr=df.tv * df.radio)
    cen = df.assign(tv=df.tv - df.tv.mean(), radio=df.radio - df.radio.mean())
    cen["tvr"] = cen.tv * cen.radio
    cols = ["tv", "radio", "tvr"]
    assert vif_table(cen, cols)["VIF"].max() < vif_table(raw, cols)["VIF"].max()


def test_assumption_tests_detect_missing_interaction(df):
    additive = assumption_tests(fit_formula(df, FORMULAS["M4 additive, TV + radio"]))
    correct = assumption_tests(fit_formula(df, FORMULAS["M5 TV x radio"]))
    assert additive.loc["RESET (functional form)", "p_value"] < 0.001
    assert correct.loc["RESET (functional form)", "p_value"] > 0.05


def test_marginal_effect_matches_analytic_derivative(df):
    res = fit_formula(df, FORMULAS["M5 TV x radio"])
    grid = pd.DataFrame({"tv": [100.0, 100.0], "radio": [10.0, 40.0]})
    eff = marginal_effect(res, grid, "tv")
    expected = res.params["tv"] + res.params["tv:radio"] * grid["radio"]
    np.testing.assert_allclose(eff["effect"], expected, rtol=1e-6)
    assert (eff["ci_low"] < eff["effect"]).all() and (eff["effect"] < eff["ci_high"]).all()
    assert eff["effect"].iloc[1] > eff["effect"].iloc[0]   # synergy: TV works harder with more radio


def test_allocation_respects_bounds_and_budget(df):
    res = fit_formula(df, FORMULAS["M5 TV x radio"])
    bounds = {"tv": (df.tv.min(), df.tv.max()), "radio": (df.radio.min(), df.radio.max())}
    curve = allocation_curve(res, 170, bounds, {"newspaper": 0})
    assert np.allclose(curve["tv"] + curve["radio"], 170)
    assert curve["radio"].max() <= bounds["radio"][1] + 1e-9 and curve["tv"].min() >= bounds["tv"][0] - 1e-9
    best = optimal_allocation(res, 170, bounds, {"newspaper": 0})
    assert bool(best["at_bound"]) and best["radio"] == pytest.approx(bounds["radio"][1], abs=0.5)
    with pytest.raises(ValueError):
        allocation_curve(res, 1000, bounds)


def test_interior_optimum_for_small_budget(df):
    res = fit_formula(df, FORMULAS["M5 TV x radio"])
    bounds = {"tv": (df.tv.min(), df.tv.max()), "radio": (df.radio.min(), df.radio.max())}
    best = optimal_allocation(res, 80, bounds, {"newspaper": 0})
    assert not bool(best["at_bound"])


def test_bootstrap_allocation_is_reproducible(df):
    bounds = {"tv": (df.tv.min(), df.tv.max()), "radio": (df.radio.min(), df.radio.max())}
    kw = dict(formula=FORMULAS["M5 TV x radio"], total=170, bounds=bounds, baseline_tv_share=0.86,
              fixed={"newspaper": 0}, n_boot=15, seed=3)
    a, b = bootstrap_allocation(df, **kw), bootstrap_allocation(df, **kw)
    pd.testing.assert_frame_equal(a, b)
    assert (a["gain_vs_baseline"] > 0).all()


def test_cv_prefers_interaction_and_paired_difference_is_negative(df):
    models = {"additive": lambda: OLSModel(FORMULAS["M4 additive, TV + radio"]),
              "interaction": lambda: OLSModel(FORMULAS["M5 TV x radio"])}
    metrics, sq = repeated_kfold(df, models, k=5, repeats=3, seed=1)
    summary = summarize_cv(metrics)
    assert summary.index[0] == "interaction"
    diff = paired_loss_difference(sq, "interaction", "additive", n_boot=500)
    assert diff["ci_high"] < 0
    m2, _ = repeated_kfold(df, models, k=5, repeats=3, seed=1)
    pd.testing.assert_frame_equal(metrics, m2)
