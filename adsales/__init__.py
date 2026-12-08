"""Advertising effectiveness and sales modelling: diagnostics, model comparison, marketing answers."""
from .simulate import simulate_media_data, expected_sales, TRUE_PARAMS
from .models import (FORMULAS, OLSModel, BoxCoxOLS, fit_formula, compare_in_sample, backward_eliminate)
from .diagnostics import assumption_tests, influence_table, vif_table
from .evaluation import (error_metrics, holdout, repeated_kfold, summarize_cv, paired_loss_difference)
from .marketing import (marginal_effect, allocation_curve, optimal_allocation, bootstrap_allocation)
from . import plotting

__all__ = [n for n in dir() if not n.startswith("_")]
