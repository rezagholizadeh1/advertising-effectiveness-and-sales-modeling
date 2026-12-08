"""Turning a fitted model into marketing answers: marginal returns and budget allocation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import build_design_matrices
from scipy import stats


def _design(result, df: pd.DataFrame) -> np.ndarray:
    data = result.model.data
    info = getattr(data, "design_info", None) or getattr(data, "model_spec", None)
    if info is not None and hasattr(info, "linear_constraint"):  # patsy DesignInfo
        return np.asarray(build_design_matrices([info], df, return_type="dataframe")[0])
    if info is not None and hasattr(info, "get_model_matrix"):  # formulaic ModelSpec
        return np.asarray(info.get_model_matrix(df))
    raise ValueError("Marginal effects need a model fitted from a formula.")


def marginal_effect(result, grid: pd.DataFrame, var: str, step: float = 1.0,
                    alpha: float = 0.05) -> pd.DataFrame:
    """Marginal effect of ``var`` (extra sales per extra unit of spend) at each row of ``grid``.

    Uses a central finite difference of the *fitted formula*, so it is correct for interactions
    and polynomial terms alike. Standard errors come from the coefficient covariance matrix
    (delta method, exact here because the model is linear in its parameters).
    """
    hi, lo = grid.copy(), grid.copy()
    hi[var] = hi[var] + step / 2
    lo[var] = lo[var] - step / 2
    dX = (_design(result, hi) - _design(result, lo)) / step
    beta = result.params.to_numpy()
    cov = result.cov_params().to_numpy()
    eff = dX @ beta
    se = np.sqrt(np.einsum("ij,jk,ik->i", dX, cov, dX))
    tcrit = stats.t.ppf(1 - alpha / 2, result.df_resid)
    out = grid.copy()
    out["effect"], out["se"] = eff, se
    out["ci_low"], out["ci_high"] = eff - tcrit * se, eff + tcrit * se
    return out


def allocation_curve(result, total: float, bounds: dict, fixed: dict | None = None,
                     step: float = 0.5) -> pd.DataFrame:
    """Predicted sales for every split of ``total`` between TV and radio within ``bounds``.

    ``bounds`` gives the (min, max) spend allowed per channel, normally the *observed range*:
    outside it the model is extrapolating and cannot be trusted. ``fixed`` sets any other
    predictors (e.g. newspaper) to constant values.
    """
    fixed = fixed or {}
    tv_lo = max(bounds["tv"][0], total - bounds["radio"][1])
    tv_hi = min(bounds["tv"][1], total - bounds["radio"][0])
    if tv_lo > tv_hi:
        raise ValueError("Budget cannot be split inside the given bounds.")
    tv = np.arange(tv_lo, tv_hi + 1e-9, step)
    grid = pd.DataFrame({"tv": tv, "radio": total - tv, **{k: v for k, v in fixed.items()}})
    grid["pred_sales"] = np.asarray(result.predict(grid))
    grid["tv_share"] = grid["tv"] / total
    return grid


def optimal_allocation(result, total: float, bounds: dict, fixed: dict | None = None) -> pd.Series:
    """Best split on the grid and whether it sits on a bound (i.e. is constrained by the data range)."""
    g = allocation_curve(result, total, bounds, fixed)
    best = g.loc[g["pred_sales"].idxmax()]
    at_bound = bool(np.isclose(best["radio"], bounds["radio"][1]) or np.isclose(best["radio"], bounds["radio"][0])
                    or np.isclose(best["tv"], bounds["tv"][1]) or np.isclose(best["tv"], bounds["tv"][0]))
    return pd.concat([best, pd.Series({"at_bound": at_bound})])


def bootstrap_allocation(df: pd.DataFrame, formula: str, total: float, bounds: dict,
                         baseline_tv_share: float, fixed: dict | None = None,
                         n_boot: int = 500, seed: int = 0) -> pd.DataFrame:
    """Re-estimate the model on bootstrap resamples and re-optimise each time.

    Returns, per resample, the optimal TV share, the predicted sales at the optimum and the
    predicted gain over a baseline allocation (the same budget split at ``baseline_tv_share``).
    The spread shows how much the recommendation depends on sampling noise.
    """
    rng = np.random.default_rng(seed)
    base_tv = float(np.clip(total * baseline_tv_share, max(bounds["tv"][0], total - bounds["radio"][1]),
                            min(bounds["tv"][1], total - bounds["radio"][0])))
    rows = []
    for _ in range(n_boot):
        res = smf.ols(formula, df.sample(len(df), replace=True,
                                         random_state=int(rng.integers(1e9)))).fit()
        g = allocation_curve(res, total, bounds, fixed)
        best = g.loc[g["pred_sales"].idxmax()]
        base = float(np.asarray(res.predict(pd.DataFrame({"tv": [base_tv], "radio": [total - base_tv],
                                                          **{k: [v] for k, v in (fixed or {}).items()}})))[0])
        rows.append({"opt_tv_share": best["tv_share"], "opt_sales": best["pred_sales"],
                     "gain_vs_baseline": best["pred_sales"] - base,
                     "on_bound": bool(np.isclose(best["radio"], bounds["radio"][1]))})
    return pd.DataFrame(rows)
