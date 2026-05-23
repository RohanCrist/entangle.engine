"""Financial uncertainty models built on quantum encodings."""

from typing import List, Tuple, Optional, Dict
import numpy as np
from dataclasses import dataclass

from ..interfaces.uncertainty_model import (
    UncertaintyDistribution,
    AmplitudeEncodingModel,
    AngleEncodingModel,
    MultiVariateUncertaintyModel,
    UncertaintyModelResult
)
from ....core.types import Returns
from ....core.exceptions import InvalidParameterError


@dataclass
class FinancialUncertaintySpec:
    """High-level spec for constructing uncertainty distributions for finance."""
    distribution_type: str         # 'normal', 'log_normal', 'empirical'
    bounds: Tuple[float, float]
    params: Dict[str, float]       # mean/std or mu/sigma, etc.
    num_qubits: int
    discretization: str = 'linear'


def build_return_uncertainty_from_data(returns: Returns,
                                       asset: str,
                                       num_qubits: int,
                                       method: str = 'normal') -> UncertaintyDistribution:
    """Construct UncertaintyDistribution for asset returns using historical data."""
    if asset not in returns.columns:
        raise InvalidParameterError(f"Asset {asset} not found in returns.")
    series = returns[asset].dropna()
    if series.empty:
        raise InvalidParameterError("No data for returns.")

    if method == 'normal':
        mean, std = float(series.mean()), float(series.std(ddof=1))
        lower, upper = mean - 4 * std, mean + 4 * std
        return UncertaintyDistribution(
            distribution_type='normal',
            parameters={'mean': mean, 'std': max(std, 1e-8)},
            bounds=(lower, upper),
            num_qubits=num_qubits,
            discretization_method='linear'
        )
    elif method == 'empirical':
        # Use range from data
        lower, upper = float(series.min()), float(series.max())
        width = upper - lower
        if width <= 0:
            width = max(abs(lower), abs(upper), 1e-3)
            lower, upper = -width, width
        # Pass raw probabilities via params; encoding layer will histogram
        return UncertaintyDistribution(
            distribution_type='normal',  # fallback for amplitude encoder
            parameters={'mean': float(series.mean()), 'std': float(series.std(ddof=1))},
            bounds=(lower, upper),
            num_qubits=num_qubits,
            discretization_method='linear'
        )
    else:
        raise InvalidParameterError("Unsupported method; use 'normal' or 'empirical'.")


def encode_univariate_uncertainty(spec: FinancialUncertaintySpec,
                                  encoding: str = 'amplitude') -> UncertaintyModelResult:
    """Encode a univariate uncertainty distribution with chosen encoding."""
    dist = UncertaintyDistribution(
        distribution_type=spec.distribution_type,
        parameters=spec.params,
        bounds=spec.bounds,
        num_qubits=spec.num_qubits,
        discretization_method=spec.discretization
    )
    if encoding == 'amplitude':
        model = AmplitudeEncodingModel(spec.num_qubits)
    elif encoding == 'angle':
        model = AngleEncodingModel(spec.num_qubits)
    else:
        raise InvalidParameterError("Unknown encoding type.")
    return model.encode_distribution(dist)


def encode_multivariate_uncertainty(specs: List[FinancialUncertaintySpec],
                                    correlation: Optional[np.ndarray] = None,
                                    method: str = 'product') -> UncertaintyModelResult:
    """Encode multivariate uncertainties with optional correlation via copula-style product."""
    models = []
    distributions = []
    for s in specs:
        distributions.append(UncertaintyDistribution(
            distribution_type=s.distribution_type,
            parameters=s.params,
            bounds=s.bounds,
            num_qubits=s.num_qubits,
            discretization_method=s.discretization
        ))
        models.append(AmplitudeEncodingModel(s.num_qubits))

    mv = MultiVariateUncertaintyModel(models, correlation_model=('copula' if correlation is not None else 'product'))
    return mv.encode_joint_distribution(distributions, correlation_matrix=correlation)
