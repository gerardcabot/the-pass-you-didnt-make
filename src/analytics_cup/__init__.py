"""The Pass You Didn't Make: public API (analytics_cup.evaluate, analytics_cup.animate, analytics_cup.dimensions).

Names are resolved on first use, so `from analytics_cup import params` keeps working without a data configuration.
"""
from importlib import import_module
from typing import Any

_EXPORTS = {"evaluate_pass": "evaluate", "evaluate_possession": "evaluate", "plot_pass": "evaluate",
            "animate_pass": "animate", "animation_plan": "animate",
            "review_pass": "review", "sample_review_cases": "review",
            "BASE_COLUMNS": "evaluate", "PASS_COLUMNS": "evaluate", "OPTION_COLUMNS": "evaluate",
            "DIMENSIONS": "dimensions", "Dimension": "dimensions",
            "register_dimension": "dimensions", "dimension_table": "dimensions",
            "priority_compliance": "dimensions"}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module 'analytics_cup' has no attribute {name!r}")
    return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
