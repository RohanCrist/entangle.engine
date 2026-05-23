"""Constraint encoding helpers for portfolio QUBOs."""

from typing import Dict, List, Optional
import numpy as np

from .qubo_formulation import mean_variance_qubo
from ....core.exceptions import InvalidParameterError


def calibrate_penalties(covariance: np.ndarray,
                        base_scale: float = 10.0) -> Dict[str, float]:
    """
    Heuristic penalty calibration based on covariance magnitude.
    Stronger covariance -> larger penalties to enforce feasibility.

    Returns:
        dict of penalty strengths
    """
    scale = max(1.0, float(np.linalg.norm(covariance, ord=2)))
    return {
        'penalty_budget': base_scale * scale,
        'penalty_card': base_scale * 0.5 * scale,
        'penalty_sector': base_scale * 0.5 * scale
    }


def build_qubo_with_constraints(expected_returns: np.ndarray,
                                covariance: np.ndarray,
                                risk_aversion: float = 1.0,
                                budget: Optional[int] = None,
                                cardinality: Optional[int] = None,
                                sector_map: Optional[List[int]] = None,
                                sector_caps: Optional[Dict[int, int]] = None) -> Dict[str, any]:
    """
    Build a QUBO spec with recommended penalty calibration.
    """
    penalties = calibrate_penalties(covariance)
    spec = mean_variance_qubo(
        expected_returns, covariance, risk_aversion,
        budget=budget,
        cardinality=cardinality,
        sector_map=sector_map,
        sector_caps=sector_caps,
        **penalties
    )
    return {'spec': spec, 'penalties': penalties}
