"""Synthetic advertising data with a known data-generating process.

The structure mimics a classic media-mix dataset: 200 markets, spend on three
channels (in thousands of dollars) and sales (in thousands of units).

Planted truth (used by the tests to check that the pipeline recovers it):

* TV and radio both raise sales, and they reinforce each other
  (a positive TV x radio interaction, i.e. synergy).
* Newspaper has *no* effect on sales, but its spend is correlated with radio spend,
  so a naive model is tempted to credit it.
* Noise grows with the expected sales level (heteroscedasticity).
* A few markets are hit by a sales shock (think stock-outs) that no spend variable explains.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRUE_PARAMS = {
    "intercept": 6.8,
    "tv": 0.019,
    "radio": 0.030,
    "tv_radio": 0.0011,
    "newspaper": 0.0,
}


def expected_sales(tv, radio, params: dict = TRUE_PARAMS):
    """Noise-free sales implied by the planted process (newspaper has no effect)."""
    return (params["intercept"] + params["tv"] * tv + params["radio"] * radio
            + params["tv_radio"] * tv * radio)


def simulate_media_data(n: int = 200, seed: int = 11, n_shocks: int = 2) -> pd.DataFrame:
    """Simulate one sample of markets.

    Parameters
    ----------
    n : number of markets
    seed : random seed (the shipped CSV uses the default)
    n_shocks : number of high-spend markets whose sales are depressed by a shock
    """
    rng = np.random.default_rng(seed)
    tv = rng.uniform(1, 300, n).round(1)
    radio = rng.uniform(0, 50, n).round(1)
    newspaper = np.clip(0.45 * radio + rng.gamma(1.5, 12.0, n), 0.3, 115).round(1)

    mu = expected_sales(tv, radio)
    sd = 0.22 * np.sqrt(mu)
    sales = mu + rng.normal(0, sd)

    if n_shocks:
        high_tv = np.argsort(tv)[-n // 4:]
        hit = rng.choice(high_tv, size=n_shocks, replace=False)
        sales[hit] -= rng.uniform(4.5, 6.0, n_shocks)

    sales = np.clip(sales, 1.0, None).round(1)
    return pd.DataFrame({"market_id": np.arange(1, n + 1), "tv": tv, "radio": radio,
                         "newspaper": newspaper, "sales": sales})
