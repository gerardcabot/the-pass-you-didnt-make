"""The Pass You Didn't Make: public API (analytics_cup.evaluate, analytics_cup.animate, analytics_cup.dimensions,
analytics_cup.coach).

Names are resolved on first use, so `from analytics_cup import params` keeps working without a data configuration.
"""
from importlib import import_module
from typing import Any

_EXPORTS = {"evaluate_pass": "evaluate", "evaluate_possession": "evaluate", "plot_pass": "evaluate",
            "option_table": "evaluate", "check_labels": "coach", "CoachLabelWarning": "coach",
            "label_view": "labelling", "label_plan": "labelling", "export_blind_labelling": "labelling",
            "read_blind_labels": "labelling",
            "animate_pass": "animate", "animation_plan": "animate",
            "review_pass": "review", "sample_review_cases": "review",
            "BASE_COLUMNS": "evaluate", "PASS_COLUMNS": "evaluate", "OPTION_COLUMNS": "evaluate",
            "DIMENSIONS": "dimensions", "Dimension": "dimensions",
            "register_dimension": "dimensions", "dimension_table": "dimensions",
            "priority_compliance": "dimensions",
            "CoachModel": "coach", "fit_coach_model": "coach", "declare_coach_model": "coach",
            "coach_choice": "coach", "simulate_coach_labels": "coach", "label_power": "coach",
            "labels_needed": "coach"}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module 'analytics_cup' has no attribute {name!r}")
    return getattr(import_module(f".{_EXPORTS[name]}", __name__), name)
