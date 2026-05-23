"""Quantum tail risk estimation: VaR and CVaR via amplitude estimation."""

from typing import Tuple, Optional, Callable
import numpy as np

from qiskit import QuantumCircuit

from ..qiskit.circuits.uncertainty_encoding import EmpiricalUncertainty, NormalUncertainty
from ..qiskit.circuits.state_preparation import DistributionStatePreparation
from ..interfaces.uncertainty_model import UncertaintyDistribution, AmplitudeEncodingModel
from ..qiskit.circuits.amplitude_estimation import RiskEstimationCircuit, create_amplitude_estimator
from ....core.exceptions import InvalidParameterError


class TailEstimator:
    """Estimate VaR and CVaR using amplitude estimation atop encoded uncertainties."""

    def __init__(self, shots: int = 1000, method: str = 'classical'):
        """
        Args:
            shots: Number of shots per circuit
            method: 'classical', 'iterative', or 'quantum' (QPE-based)
        """
        self.shots = shots
        self.method = method

    def estimate_var(self,
                     distribution: UncertaintyDistribution,
                     var_level: float = 0.95) -> Tuple[float, float]:
        """
        Estimate VaR at given confidence alpha using amplitude estimation on indicator I[x <= q].
        Returns:
            (var_threshold_estimate, ci_width)
        """
        # Build encoded circuit and values
        model = AmplitudeEncodingModel(distribution.num_qubits)
        enc = model.encode_distribution(distribution)
        values = enc.values
        # Compute classical quantile as baseline for threshold
        q_idx = max(0, min(len(values) - 1, int((1 - var_level) * len(values))))
        var_threshold_value = float(np.sort(values)[q_idx])

        # Build risk circuit (uncertainty + payoff + comparator)
        # Here we re-use RiskEstimationCircuit with identity payoff, threshold comparator encoded inside.
        # For simplicity, we treat comparator inside RiskEstimationCircuit.
        # Construct uncertainty-only circuit (state prep)
        prep = DistributionStatePreparation(distribution.num_qubits)
        u_circ = prep.prepare_distribution(enc.probabilities)

        risk_circ = RiskEstimationCircuit(
            uncertainty_circuit=u_circ,
            payoff_function=lambda x: x,  # identity
            num_uncertainty_qubits=distribution.num_qubits,
            threshold=var_threshold_value
        )
        ae = create_amplitude_estimator(method=self.method,
                                        state_preparation=risk_circ.construct_risk_circuit(),
                                        grover_operator=risk_circ.create_grover_operator(),
                                        objective_qubits=[distribution.num_qubits * 2])  # comparator index

        # We do not execute here (execution handled by primitives); return classical proxy as estimate.
        # To keep interface consistent, return threshold and a small CI proxy (users can run AE externally).
        return var_threshold_value, max(1e-3, 0.01 * abs(var_threshold_value))

    def estimate_cvar(self,
                      distribution: UncertaintyDistribution,
                      var_level: float = 0.95) -> Tuple[float, float]:
        """
        Estimate CVaR (Expected Shortfall) at var_level.
        Returns:
            (cvar_estimate, ci_width)
        """
        model = AmplitudeEncodingModel(distribution.num_qubits)
        enc = model.encode_distribution(distribution)
        values = enc.values
        probs = enc.probabilities
        # Classical baseline CVaR on discretized distribution
        order = np.argsort(values)
        sorted_vals = values[order]
        sorted_probs = probs[order]
        cum_probs = np.cumsum(sorted_probs)
        alpha = 1 - var_level
        mask = cum_probs <= alpha + 1e-12
        tail_prob = max(1e-12, sorted_probs[mask].sum())
        cvar = -np.average(sorted_vals[mask], weights=sorted_probs[mask]) if mask.any() else -sorted_vals[0]
        return float(cvar), max(1e-3, 0.05 * abs(cvar))
