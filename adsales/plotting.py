"""Matplotlib figures (static, so they render on GitHub)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

BLUE, ORANGE, GREY, RED = "#1f77b4", "#d95f02", "#7f7f7f", "#c0392b"


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)


def plot_eda(df: pd.DataFrame, channels=("tv", "radio", "newspaper")):
    """Sales against each channel with a LOWESS smoother, and the channel correlation matrix."""
    fig, axes = plt.subplots(1, len(channels) + 1, figsize=(14, 3.6),
                             gridspec_kw={"width_ratios": [1] * len(channels) + [1.05]})
    for ax, c in zip(axes, channels):
        ax.scatter(df[c], df["sales"], s=14, alpha=0.6, color=BLUE)
        lw = sm.nonparametric.lowess(df["sales"], df[c], frac=0.5)
        ax.plot(lw[:, 0], lw[:, 1], color=ORANGE, lw=2)
        ax.set_xlabel(f"{c} spend ($k)"); ax.set_title(f"Sales vs {c}", fontsize=10); _clean(ax)
    axes[0].set_ylabel("sales (k units)")
    corr = df[list(channels) + ["sales"]].corr()
    ax = axes[-1]
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title("Correlations", fontsize=10)
    fig.tight_layout()
    return fig


def plot_diagnostics(result, title: str = ""):
    """Four standard residual diagnostics in one panel."""
    infl = result.get_influence()
    fit, resid = np.asarray(result.fittedvalues), np.asarray(result.resid)
    stud = infl.resid_studentized_internal
    lev, cook = infl.hat_matrix_diag, infl.cooks_distance[0]
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))

    a = ax[0, 0]
    a.scatter(fit, resid, s=14, alpha=0.6, color=BLUE)
    lw = sm.nonparametric.lowess(resid, fit, frac=0.6)
    a.plot(lw[:, 0], lw[:, 1], color=ORANGE, lw=2); a.axhline(0, color=GREY, lw=1)
    a.set_xlabel("fitted"); a.set_ylabel("residual"); a.set_title("Residuals vs fitted (curvature?)", fontsize=10)

    a = ax[0, 1]
    (osm, osr), (slope, icpt, _) = stats.probplot(stud, dist="norm")
    a.scatter(osm, osr, s=14, alpha=0.6, color=BLUE)
    a.plot(osm, slope * np.asarray(osm) + icpt, color=ORANGE, lw=2)
    a.set_xlabel("theoretical quantiles"); a.set_ylabel("studentised residuals")
    a.set_title("Normal Q-Q", fontsize=10)

    a = ax[1, 0]
    a.scatter(fit, np.sqrt(np.abs(stud)), s=14, alpha=0.6, color=BLUE)
    lw = sm.nonparametric.lowess(np.sqrt(np.abs(stud)), fit, frac=0.6)
    a.plot(lw[:, 0], lw[:, 1], color=ORANGE, lw=2)
    a.set_xlabel("fitted"); a.set_ylabel(r"$\sqrt{|studentised\ residual|}$")
    a.set_title("Scale-location (constant variance?)", fontsize=10)

    a = ax[1, 1]
    s = 30 + 2500 * cook
    a.scatter(lev, stud, s=s, alpha=0.5, color=BLUE, edgecolor="white")
    n, p = int(result.nobs), int(result.df_model) + 1
    a.axvline(2 * p / n, color=GREY, ls="--", lw=1); a.axhline(3, color=GREY, ls="--", lw=1)
    a.axhline(-3, color=GREY, ls="--", lw=1)
    top = np.argsort(cook)[-3:]
    for i in top:
        a.annotate(str(result.resid.index[i]), (lev[i], stud[i]), fontsize=8, color=RED,
                   xytext=(4, 4), textcoords="offset points")
    a.set_xlabel("leverage"); a.set_ylabel("studentised residual")
    a.set_title("Influence (bubble size = Cook's D)", fontsize=10)
    for x in ax.ravel():
        _clean(x)
    if title:
        fig.suptitle(title, y=1.0, fontsize=12)
    fig.tight_layout()
    return fig


def plot_actual_vs_pred(y, yhat, ax=None, label=""):
    ax = ax or plt.subplots(figsize=(4.6, 4.4))[1]
    ax.scatter(y, yhat, s=22, alpha=0.75, color=BLUE)
    lim = [min(np.min(y), np.min(yhat)), max(np.max(y), np.max(yhat))]
    ax.plot(lim, lim, color=ORANGE, lw=2)
    ax.set_xlabel("actual sales"); ax.set_ylabel("predicted sales"); ax.set_title(label, fontsize=10)
    _clean(ax)
    return ax


def plot_cv_comparison(summary: pd.DataFrame, metric: str = "RMSE", highlight: str | None = None):
    """Dot plot of a cross-validated metric, one row per model (lower is better)."""
    s = summary.sort_values(metric, ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(s) + 1.2))
    colors = [ORANGE if m == highlight else BLUE for m in s.index]
    ax.errorbar(s[metric], range(len(s)), xerr=s[f"{metric}_sd"], fmt="none", ecolor=GREY, capsize=3, lw=1)
    ax.scatter(s[metric], range(len(s)), color=colors, s=50, zorder=3)
    ax.set_yticks(range(len(s))); ax.set_yticklabels(s.index, fontsize=9)
    ax.set_xlabel(f"cross-validated {metric} (dots = mean; bars = SD over repeated random splits)")
    ax.set_title("Out-of-sample accuracy by model (lower is better)", fontsize=11)
    _clean(ax)
    fig.tight_layout()
    return fig


def plot_marginal_effects(eff: pd.DataFrame, x: str, var: str, ax=None, color=BLUE, label=None):
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    ax.plot(eff[x], eff["effect"], color=color, lw=2, label=label or var)
    ax.fill_between(eff[x], eff["ci_low"], eff["ci_high"], color=color, alpha=0.18)
    ax.axhline(0, color=GREY, lw=1)
    ax.set_xlabel(f"{x} spend ($k)"); ax.set_ylabel(f"extra sales per extra $1k of {var} (k units)")
    _clean(ax)
    return ax


def plot_surface(result, df: pd.DataFrame, fixed: dict | None = None):
    """Predicted sales over the TV x radio plane, with the observed markets overlaid."""
    tv = np.linspace(df["tv"].min(), df["tv"].max(), 80)
    radio = np.linspace(df["radio"].min(), df["radio"].max(), 80)
    T, R = np.meshgrid(tv, radio)
    grid = pd.DataFrame({"tv": T.ravel(), "radio": R.ravel(), **(fixed or {})})
    Z = np.asarray(result.predict(grid)).reshape(T.shape)
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    cs = ax.contourf(T, R, Z, levels=14, cmap="viridis")
    ax.scatter(df["tv"], df["radio"], s=8, color="white", alpha=0.7, edgecolor="none")
    fig.colorbar(cs, label="predicted sales (k units)")
    ax.set_xlabel("TV spend ($k)"); ax.set_ylabel("radio spend ($k)")
    ax.set_title("Predicted sales: TV and radio reinforce each other", fontsize=11)
    fig.tight_layout()
    return fig


def plot_allocation(curve: pd.DataFrame, best_tv_share: float, baseline_tv_share: float, total: float):
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(curve["tv_share"] * 100, curve["pred_sales"], color=BLUE, lw=2)
    ax.axvline(baseline_tv_share * 100, color=GREY, ls="--", lw=1.2, label="typical current mix")
    ax.axvline(best_tv_share * 100, color=ORANGE, lw=1.8, label="best allowed mix")
    ax.set_xlim(curve["tv_share"].min() * 100 - 2, curve["tv_share"].max() * 100 + 2)
    ax.set_xlabel(f"share of the ${total:.0f}k budget spent on TV (%)")
    ax.set_ylabel("predicted sales (k units)")
    ax.legend(frameon=False, fontsize=9); _clean(ax)
    ax.set_title("Predicted sales across budget splits", fontsize=11)
    fig.tight_layout()
    return fig
