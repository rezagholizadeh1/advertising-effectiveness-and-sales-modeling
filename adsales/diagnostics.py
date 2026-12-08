"""Regression diagnostics: assumptions, influence and collinearity."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor


def assumption_tests(result) -> pd.DataFrame:
    """Formal checks that complement the residual plots.

    * Shapiro-Wilk: normality of residuals (matters for small-sample intervals only).
    * Breusch-Pagan: constant error variance (a small p-value suggests heteroscedasticity).
    * RESET: is the functional form adequate? (a small p-value suggests missing curvature
      or interactions).
    Formal tests are sensitive to sample size; read them together with the plots.
    """
    resid = np.asarray(result.resid)
    sw = stats.shapiro(resid)
    bp = het_breuschpagan(resid, result.model.exog)
    rs = linear_reset(result, power=2, use_f=True)
    return pd.DataFrame(
        [("Shapiro-Wilk (normal residuals)", sw.statistic, sw.pvalue),
         ("Breusch-Pagan (constant variance)", bp[2], bp[3]),
         ("RESET (functional form)", float(rs.statistic), float(rs.pvalue))],
        columns=["test", "statistic", "p_value"]).set_index("test")


def influence_table(result, names: pd.Series | None = None) -> pd.DataFrame:
    """Leverage, studentised residual, Cook's distance and DFFITS for every observation."""
    infl = result.get_influence()
    n, p = int(result.nobs), int(result.df_model) + 1
    out = pd.DataFrame({
        "leverage": infl.hat_matrix_diag,
        "student_resid": infl.resid_studentized_external,
        "cooks_d": infl.cooks_distance[0],
        "dffits": infl.dffits[0],
    }, index=result.resid.index)
    out["high_leverage"] = out["leverage"] > 2 * p / n
    out["outlier"] = out["student_resid"].abs() > 3
    out["influential"] = out["cooks_d"] > 4 / n
    if names is not None:
        out.insert(0, "id", names.loc[out.index].to_numpy())
    return out


def vif_table(df: pd.DataFrame, cols: list[str], center: bool = False) -> pd.DataFrame:
    """Variance inflation factors for the given columns (with a constant in the design)."""
    X = df[cols].astype(float).copy()
    if center:
        X = X - X.mean()
    X = X.assign(const=1.0)
    vifs = [variance_inflation_factor(X.to_numpy(), i) for i in range(len(cols))]
    return pd.DataFrame({"VIF": vifs}, index=cols)
