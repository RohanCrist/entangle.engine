"""QUBO formulations for portfolio optimization with constraints."""

from typing import Dict, List, Optional, Tuple
import numpy as np

from ..interfaces.cost_encoder import CostFunctionSpec
from ....core.exceptions import InvalidParameterError


def mean_variance_qubo(expected_returns: np.ndarray,
                       covariance: np.ndarray,
                       risk_aversion: float = 1.0,
                       budget: Optional[int] = None,
                       cardinality: Optional[int] = None,
                       sector_map: Optional[List[int]] = None,
                       sector_caps: Optional[Dict[int, int]] = None,
                       penalty_budget: float = 10.0,
                       penalty_card: float = 10.0,
                       penalty_sector: float = 10.0) -> CostFunctionSpec:
    """
    Build QUBO for binary selection portfolio:
        minimize  -mu^T x + lambda x^T Sigma x
    with penalties:
        (sum x - budget)^2, (sum x - k)^2, sector caps.

    Args:
        expected_returns: (n,) vector
        covariance: (n,n) matrix
        risk_aversion: lambda
        budget: exact number of selected assets (if not None)
        cardinality: alternative count constraint (if not None)
        sector_map: sector id per asset
        sector_caps: cap (max count) per sector
        penalties: strengths

    Returns:
        CostFunctionSpec for QUBO
    """
    n = len(expected_returns)
    if covariance.shape != (n, n):
        raise InvalidParameterError("Covariance shape mismatch.")
    coeffs: Dict[str, float] = {}

    # Linear: -mu_i
    for i in range(n):
        coeffs[f'x{i}'] = coeffs.get(f'x{i}', 0.0) - float(expected_returns[i])

    # Quadratic: lambda * Sigma (symmetric -> off-diagonals doubled for QUBO representation in our encoder)
    for i in range(n):
        for j in range(i, n):
            if i == j:
                coeffs[f'x{i}'] = coeffs.get(f'x{i}', 0.0) + risk_aversion * float(covariance[i, i])
            else:
                coeffs[f'x{i}_x{j}'] = coeffs.get(f'x{i}_x{j}', 0.0) + 2.0 * risk_aversion * float(covariance[i, j])

    # Budget penalty: (sum x - B)^2 = sum x + 2 sum_{i<j} x_i x_j - 2B sum x + B^2
    if budget is not None:
        # Linear term contribution: (1 - 2B) per x_i
        for i in range(n):
            coeffs[f'x{i}'] = coeffs.get(f'x{i}', 0.0) + penalty_budget * (1.0 - 2.0 * budget)
        # Quadratic cross terms
        for i in range(n):
            for j in range(i + 1, n):
                coeffs[f'x{i}_x{j}'] = coeffs.get(f'x{i}_x{j}', 0.0) + 2.0 * penalty_budget
        # Constant offset ignored here; encoder supports classical offset field after encoding

    # Cardinality constraint (alternative to budget)
    if cardinality is not None:
        for i in range(n):
            coeffs[f'x{i}'] = coeffs.get(f'x{i}', 0.0) + penalty_card * (1.0 - 2.0 * cardinality)
        for i in range(n):
            for j in range(i + 1, n):
                coeffs[f'x{i}_x{j}'] = coeffs.get(f'x{i}_x{j}', 0.0) + 2.0 * penalty_card

    # Sector caps: for sector s with cap C_s, add penalty on (sum_{i in s} x_i - C_s)^2 if desired
    if sector_map is not None and sector_caps is not None:
        sector_to_assets: Dict[int, List[int]] = {}
        for idx, s in enumerate(sector_map):
            sector_to_assets.setdefault(s, []).append(idx)
        for s, assets in sector_to_assets.items():
            cap = sector_caps.get(s, None)
            if cap is None:
                continue
            # Linear
            for i in assets:
                coeffs[f'x{i}'] = coeffs.get(f'x{i}', 0.0) + penalty_sector * (1.0 - 2.0 * cap)
            # Cross
            for ii in range(len(assets)):
                for jj in range(ii + 1, len(assets)):
                    i, j = assets[ii], assets[jj]
                    coeffs[f'x{i}_x{j}'] = coeffs.get(f'x{i}_x{j}', 0.0) + 2.0 * penalty_sector

    return CostFunctionSpec(
        function_type='qubo',
        coefficients=coeffs,
        constraints=None,
        num_variables=n,
        encoding_method='penalty',
        penalty_strength=max(penalty_budget, penalty_card, penalty_sector)
    )
