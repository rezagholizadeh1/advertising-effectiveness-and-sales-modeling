# Advertising Effectiveness and Sales Modeling

[![tests](https://github.com/rezagholizadeh1/advertising-effectiveness-and-sales-modeling/actions/workflows/ci.yml/badge.svg)](https://github.com/rezagholizadeh1/advertising-effectiveness-and-sales-modeling/actions)

A regression workflow that carries a media-mix question all the way from **model building and diagnostics** to a **budget recommendation with uncertainty**: which advertising channels move sales, do they work together, and how should a fixed budget be split?

![Predicted sales over TV and radio spend](figures/response_surface.png)

## Why this matters

Marketing budgets are decided on the strength of regression output, yet applied work often stops at "the coefficients are significant". This project shows the steps in between that make the answer trustworthy: checking assumptions, spotting confounded channels, judging models on data they have not seen, and stating what the data cannot say.

## What is in here

| Component | Description |
|---|---|
| `adsales/models.py` | Model ladder, OLS and Box-Cox wrappers with a common interface, backward elimination that respects marginality |
| `adsales/diagnostics.py` | Assumption tests (normality, constant variance, functional form), influence measures, VIF |
| `adsales/evaluation.py` | Holdout metrics, repeated k-fold cross-validation, paired bootstrap comparison of models |
| `adsales/marketing.py` | Marginal returns with confidence intervals, budget-allocation curve, bootstrap of the optimal split |
| `adsales/plotting.py` | Diagnostic panels, response surface, marginal-effect and allocation plots |
| `adsales/simulate.py` | Generator for the synthetic data, with a known planted structure |
| `notebooks/01_advertising_sales_modeling.ipynb` | End-to-end walkthrough, with outputs |
| `tests/` | 16 unit tests (parameter recovery, marginality, influence flags, marginal effects, allocation bounds, reproducibility) |
| `data/media_sales_sample.csv` | **Synthetic** data for 200 markets (see `data/README.md`) |

## Method in brief

1. **Explore.** Sales against each channel, correlations among channels.
2. **Build a model ladder.** TV only, TV with curvature, three channels additive, TV and radio additive, TV x radio, all two-way interactions.
3. **Diagnose.** Residual plots plus Shapiro-Wilk, Breusch-Pagan and RESET tests; VIF before and after centering; Cook's distance and leverage; robust (HC3) errors.
4. **Select and validate.** Backward elimination, then repeated 5-fold cross-validation and a paired bootstrap comparison of models.
5. **Interpret for marketing.** Marginal return per extra $1k by channel and spend level, a response surface, and a budget-allocation recommendation inside the observed spend range, with bootstrap intervals.

## Results on the synthetic sample

*Illustrative only: the data are simulated, so these numbers describe the method, not a market.*

* **Confounded channel.** Newspaper looks related to sales on its own (p < 0.001) because its spend is correlated with radio spend; once TV and radio are in the model it is clearly not (p = 0.46).
* **Interaction, not curvature.** The additive model fails the functional-form (RESET) test and shows curved residuals; adding a TV x radio term fixes both and cuts the residual standard error from about 1.7 to 1.0. The estimates recover the planted coefficients within sampling error.

![Diagnostics for the interaction model](figures/diagnostics_interaction.png)

* **Out-of-sample accuracy.** In repeated 5-fold cross-validation the interaction model has an RMSE of 1.02 (thousand units) against 1.76 for the additive model. The paired bootstrap interval for the difference in squared error excludes zero (-2.7 to -1.5). A model with all two-way interactions is not meaningfully better (interval includes zero), so the simpler model is preferred.

![Cross-validated model comparison](figures/cv_model_comparison.png)

* **Transforming the response did not help.** A Box-Cox transformation (lambda about -0.35) raised cross-validated error and complicates interpretation. Robust standard errors address the mild heteroscedasticity more simply.
* **Influential markets.** The two markets with the largest Cook's distance are the planted shocks; dropping them barely changes the coefficients, so conclusions do not depend on them.
* **Marginal returns.** At average spend, the next $1k adds about 43 units on TV (95% CI 41 to 44) and about 184 on radio (174 to 194), and each channel is worth more when the other is high.

![Marginal effects](figures/marginal_effects.png)

* **Budget split.** For the average total budget, the model recommends shifting spend from TV toward radio, for a predicted gain of about 2.9 thousand units (bootstrap 95% interval 2.7 to 3.2). The optimum sits at the **edge of the observed radio range** in every resample: the data support the direction and the size of the shift up to what was observed, and say nothing about going further, which calls for a controlled test.

![Budget allocation](figures/budget_allocation.png)

## Workflow pitfalls this project avoids

* **Comparing R-squared across different responses.** A model of a transformed outcome cannot be compared with one of the raw outcome on R-squared. Here all models are compared on the original scale using held-out error.
* **Dropping a main effect but keeping its interaction.** Elimination here respects marginality.
* **Deleting points after looking at the diagnostics.** Influential observations are flagged, and conclusions are checked with and without them rather than quietly removing them.
* **Trusting stepwise p-values.** They are optimistic because the same data choose and test the model, so cross-validation is the deciding evidence.
* **Recommending beyond the data.** Allocation is constrained to the observed spend range and the boundary result is reported as such.

## Quick start

```bash
git clone https://github.com/rezagholizadeh1/advertising-effectiveness-and-sales-modeling.git
cd advertising-effectiveness-and-sales-modeling
pip install -r requirements.txt
jupyter lab notebooks/01_advertising_sales_modeling.ipynb
pytest            # run the tests
```

### Use it on your own data

Provide a CSV with columns `tv`, `radio`, `newspaper` and `sales` (rename yours, or edit the formulas in `adsales/models.py`):

```python
import pandas as pd
from adsales import FORMULAS, fit_formula, assumption_tests, marginal_effect

df = pd.read_csv("my_media_data.csv")
res = fit_formula(df, FORMULAS["M5 TV x radio"], cov_type="HC3")
print(res.summary())
print(assumption_tests(res))
at = pd.DataFrame({"tv": [df.tv.mean()], "radio": [df.radio.mean()]})
print(marginal_effect(res, at, "radio"))
```

## Limitations

* **Association, not causation.** In real data, managers set spend in anticipation of demand, so spend and sales can be linked for reasons other than advertising. Geo experiments, holdouts or instruments are needed for causal claims.
* **No carry-over or saturation.** The model is cross-sectional; advertising adstock and diminishing returns need time-series structure.
* **The sample data are synthetic.** Recovering a planted structure shows the workflow works, not that real markets behave this way.
* **One response, linear in parameters.** The interaction form is a simple way to capture synergy; richer response curves may fit real data better.

## References

* Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
* Cook, R. D. (1977). Detection of influential observation in linear regression. *Technometrics*, 19(1), 15-18.
* Box, G. E. P., & Cox, D. R. (1964). An analysis of transformations. *Journal of the Royal Statistical Society B*, 26(2), 211-252.
* Long, J. S., & Ervin, L. H. (2000). Using heteroscedasticity consistent standard errors in the linear regression model. *The American Statistician*, 54(3), 217-224.

## License

MIT. See `LICENSE`.
