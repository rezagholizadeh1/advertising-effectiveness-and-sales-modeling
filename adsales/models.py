"""Model specifications and fitting helpers.

All models share a tiny interface (``fit(df) -> self``, ``predict(df) -> ndarray``) so they
can be compared with the same cross-validation code, whether or not the response is
transformed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

RESPONSE = "sales"

# A ladder of increasingly flexible specifications.
FORMULAS = {
    "M1 TV only": "sales ~ tv",
    "M2 TV quadratic": "sales ~ tv + I(tv**2)",
    "M3 additive, 3 channels": "sales ~ tv + radio + newspaper",
    "M4 additive, TV + radio": "sales ~ tv + radio",
    "M5 TV x radio": "sales ~ tv + radio + tv:radio",
    "M6 all two-way interactions": "sales ~ (tv + radio + newspaper)**2",
}


class OLSModel:
    """OLS from a patsy formula; optionally with heteroscedasticity-robust (HC3) errors."""

    def __init__(self, formula: str, cov_type: str = "nonrobust"):
        self.formula = formula
        self.cov_type = cov_type
        self.result = None

    def fit(self, df: pd.DataFrame) -> "OLSModel":
        self.result = smf.ols(self.formula, df).fit(cov_type=self.cov_type)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.result.predict(df))


class BoxCoxOLS:
    """OLS on a Box-Cox transformed response, with predictions mapped back to the original scale.

    The transformation parameter is estimated by maximum likelihood on the *training* data only,
    so a cross-validated comparison is fair. The back-transformed prediction is the conditional
    *median* of sales, not the mean; for mild transformations the difference is small.
    """

    def __init__(self, rhs: str):
        self.rhs = rhs
        self.lmbda = None
        self.result = None

    def fit(self, df: pd.DataFrame) -> "BoxCoxOLS":
        y = df[RESPONSE].to_numpy()
        self.lmbda = float(stats.boxcox_normmax(y, method="mle"))
        d = df.copy()
        d["_y"] = stats.boxcox(y, self.lmbda)
        self.result = smf.ols(f"_y ~ {self.rhs}", d).fit()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        z = np.asarray(self.result.predict(df))
        if abs(self.lmbda) < 1e-8:
            return np.exp(z)
        return np.clip(self.lmbda * z + 1.0, 1e-9, None) ** (1.0 / self.lmbda)


def fit_formula(df: pd.DataFrame, formula: str, cov_type: str = "nonrobust"):
    """Fit one OLS model and return the statsmodels result."""
    return smf.ols(formula, df).fit(cov_type=cov_type)


def compare_in_sample(df: pd.DataFrame, formulas: dict | None = None) -> pd.DataFrame:
    """In-sample fit table. In-sample R^2 always rises with complexity; use AIC/BIC and CV instead."""
    formulas = formulas or FORMULAS
    rows = []
    for name, f in formulas.items():
        r = fit_formula(df, f)
        rows.append({"model": name, "k_params": int(r.df_model) + 1, "R2": r.rsquared,
                     "adj_R2": r.rsquared_adj, "AIC": r.aic, "BIC": r.bic,
                     "resid_SE": np.sqrt(r.scale)})
    return pd.DataFrame(rows).set_index("model")


def _is_proper_subset(a: str, b: str) -> bool:
    sa, sb = set(a.split(":")), set(b.split(":"))
    return sa < sb


def backward_eliminate(df: pd.DataFrame, terms: list[str], response: str = RESPONSE,
                       alpha: float = 0.05) -> tuple[list[str], pd.DataFrame]:
    """Backward elimination that respects *marginality*.

    A main effect is never removed while an interaction that contains it is still in the model,
    because the coefficient of a main effect is not interpretable without it. At every step the
    removable term with the largest p-value is dropped, until all remaining terms are below
    ``alpha``. Returns the final terms and the elimination path.

    Caveat: stepwise selection uses the data twice, so the p-values of the final model are
    optimistic. The notebook therefore judges the final model on held-out data.
    """
    current = list(terms)
    path = []
    while True:
        res = smf.ols(f"{response} ~ " + " + ".join(current), df).fit()
        pv = {frozenset(k.split(":")): v for k, v in res.pvalues.items() if k != "Intercept"}
        removable = [t for t in current
                     if not any(_is_proper_subset(t, u) for u in current if u != t)]
        worst = max(removable, key=lambda t: pv[frozenset(t.split(":"))])
        p_worst = pv[frozenset(worst.split(":"))]
        path.append({"terms": " + ".join(current), "adj_R2": res.rsquared_adj, "AIC": res.aic,
                     "BIC": res.bic, "weakest_term": worst, "its_p": p_worst,
                     "action": "drop" if p_worst > alpha else "stop"})
        if p_worst > alpha and len(current) > 1:
            current.remove(worst)
        else:
            break
    return current, pd.DataFrame(path)
