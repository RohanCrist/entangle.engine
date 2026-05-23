"""Quantum Monte Carlo estimators: expected payoffs and tail functionals."""

from typing import Callable, Tuple
import numpy as np
from qiskit import QuantumCircuit

from ..interfaces.uncertainty_model import UncertaintyDistribution, AmplitudeEncodingModel
from ..qiskit.circuits.state_preparation import DistributionStatePreparation
from ....core.exceptions import InvalidParameterError


class QuantumMonteCarlo:
    """
    Simple quantum Monte Carlo wrapper:
    - prepares uncertainty register via amplitude encoding
    - applies payoff via linear mapping
    - returns classical estimator proxy (users can plug AE to estimate amplitudes)
    """

    def __init__(self, num_qubits: int):
        self.num_qubits = num_qubits

    def expected_value(self,
                       distribution: UncertaintyDistribution,
                       payoff: Callable[[np.ndarray], np.ndarray]) -> float:
        """
        Compute classical expected value given discretization (quantum-preparable state).
        This is a proxy for quantum amplitude estimation routine.

        Args:
            distribution: Uncertainty spec
            payoff: Vectorized payoff on values array

        Returns:
            E[payoff(X)]
        """
        model = AmplitudeEncodingModel(distribution.num_qubits)
        enc = model.encode_distribution(distribution)
        vals, probs = enc.values, enc.probabilities
        pay = payoff(vals)
        return float(np.sum(pay * probs))

    def expected_shortfall(self,
                           distribution: UncertaintyDistribution,
                           alpha: float = 0.95) -> float:
        """Compute Expected Shortfall classically on discretized grid as proxy."""
        model = AmplitudeEncodingModel(distribution.num_qubits)
        enc = model.encode_distribution(distribution)
        vals, probs = enc.values, enc.probabilities
        order = np.argsort(vals)
        sv, sp = vals[order], probs[order]
        cum = np.cumsum(sp)
        q_mask = cum <= (1 - alpha) + 1e-12
        if not q_mask.any():
            return float(-sv[0])
        tail_w = sp[q_mask] / max(sp[q_mask].sum(), 1e-12)
        return float(-np.sum(sv[q_mask] * tail_w))
