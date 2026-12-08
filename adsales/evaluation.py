"""Out-of-sample evaluation: holdout metrics, repeated cross-validation, paired comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

RESPONSE = "sales"


def error_metrics(y, yhat) -> dict:
    """MAE, RMSE, MAPE (%), and out-of-sample R^2 (1 - SSE / SST around the test mean)."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    err = y - yhat
    return {"MAE": float(np.mean(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "MAPE_%": float(np.mean(np.abs(err) / y) * 100),
            "R2_oos": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2))}


def holdout(df: pd.DataFrame, models: dict, test_size: float = 0.2, seed: int = 123):
    """One train/test split. Returns a metrics table and the test frame with predictions."""
    train, test = train_test_split(df, test_size=test_size, random_state=seed)
    test = test.copy()
    rows = {}
    for name, factory in models.items():
        m = factory().fit(train)
        test[f"pred: {name}"] = m.predict(test)
        rows[name] = error_metrics(test[RESPONSE], test[f"pred: {name}"])
    return pd.DataFrame(rows).T, test


def repeated_kfold(df: pd.DataFrame, models: dict, k: int = 5, repeats: int = 20, seed: int = 0):
    """Repeated k-fold CV with pooled out-of-fold predictions per repeat.

    Returns
    -------
    metrics : long table (model, repeat, MAE, RMSE, MAPE_%)
    oof_sqerr : observation x model matrix of squared out-of-fold errors averaged over repeats,
        used for paired comparisons between models.
    """
    y = df[RESPONSE].to_numpy()
    rows = []
    sq = {name: np.zeros(len(df)) for name in models}
    for r in range(repeats):
        kf = KFold(k, shuffle=True, random_state=seed + r)
        oof = {name: np.zeros(len(df)) for name in models}
        for tr, te in kf.split(df):
            for name, factory in models.items():
                oof[name][te] = factory().fit(df.iloc[tr]).predict(df.iloc[te])
        for name in models:
            met = error_metrics(y, oof[name])
            rows.append({"model": name, "repeat": r, **{m: met[m] for m in ("MAE", "RMSE", "MAPE_%")}})
            sq[name] += (y - oof[name]) ** 2 / repeats
    return pd.DataFrame(rows), pd.DataFrame(sq, index=df.index)


def summarize_cv(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean and between-repeat SD of each metric. The SD reflects split randomness only."""
    g = metrics.groupby("model")[["MAE", "RMSE", "MAPE_%"]]
    out = g.mean().join(g.std().add_suffix("_sd"))
    return out.sort_values("RMSE")


def paired_loss_difference(oof_sqerr: pd.DataFrame, a: str, b: str, n_boot: int = 4000,
                           seed: int = 0) -> dict:
    """Mean difference in squared error (a minus b) with a bootstrap CI over observations.

    A negative value with a CI below zero means model ``a`` predicts better than ``b``.
    The comparison is paired (same observations), which is far more sensitive than comparing
    two averages.
    """
    d = (oof_sqerr[a] - oof_sqerr[b]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(d, len(d)).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"a": a, "b": b, "mean_diff_sq_err": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi)}
