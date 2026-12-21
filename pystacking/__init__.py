"""Six ensemble regression weight estimators."""
from .ensemble import StackingRegressor
from .weights import METHODS, estimate_weights, quadratic

__all__ = ["StackingRegressor", "METHODS", "estimate_weights", "quadratic"]
