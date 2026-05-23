"""Quantum portfolio optimization drivers (QAOA and VQE)."""

from typing import Dict, Optional, Tuple
import numpy as np

from ..interfaces.cost_encoder import QUBOEncoder, PortfolioCostEncoder, CostFunctionSpec
from ..qiskit.algorithms.qaoa import QuantumApproximateOptimization, QAOAResult
from ..qiskit.algorithms.vqe import FinancialVQE, VQEResult
from .qubo_formulation import mean_variance_qubo
from ....core.exceptions import InvalidParameterError


class PortfolioQuantumOptimizer:
    """Convenience orchestrator to run QAOA/VQE for portfolio selection or weighting."""

    def __init__(self, num_qubits: int, shots: int = 1000):
        self.num_qubits = num_qubits
        self.shots = shots

    def optimize_qaoa_binary(self,
                             expected_returns: np.ndarray,
                             covariance: np.ndarray,
                             risk_aversion: float = 1.0,
                             budget: Optional[int] = None,
                             layers: int = 1,
                             **kwargs) -> QAOAResult:
        """
        QAOA on binary selection (QUBO). Returns best bitstring and metrics.
        """
        spec: CostFunctionSpec = mean_variance_qubo(
            expected_returns, covariance, risk_aversion,
            budget=budget,
            cardinality=kwargs.get('cardinality'),
            sector_map=kwargs.get('sector_map'),
            sector_caps=kwargs.get('sector_caps'),
            penalty_budget=kwargs.get('penalty_budget', 10.0),
            penalty_card=kwargs.get('penalty_card', 10.0),
            penalty_sector=kwargs.get('penalty_sector', 10.0)
        )
        encoder = QUBOEncoder(self.num_qubits)
        enc_result = encoder.encode_cost_function(spec)
        if not enc_result.success:
            raise InvalidParameterError("QUBO encoding failed.")

        from ..interfaces.estimator import CompositeObservable, PauliObservable
        # Convert dense matrix into diagonal Pauli Z terms quickly handled in encoder? We already got Hamiltonian.
        # Use simple diagonal-to-Z mapping helper:
        h = self._matrix_to_diagonal_Z_observable(enc_result.hamiltonian)

        qaoa = QuantumApproximateOptimization(
            layers=layers,
            shots=kwargs.get('shots', self.shots),
            optimizer=kwargs.get('optimizer', 'COBYLA')
        )
        return qaoa.solve(h, maxiter=kwargs.get('maxiter', 300))

    def optimize_vqe_weights(self,
                             expected_returns: np.ndarray,
                             covariance: np.ndarray,
                             risk_aversion: float = 1.0,
                             ansatz_type: str = 'hardware_efficient',
                             **kwargs) -> VQEResult:
        """
        VQE for weighted portfolio (not just binary). Maps to portfolio Hamiltonian and solves.
        """
        fvqe = FinancialVQE()
        return fvqe.optimize_portfolio(
            expected_returns=expected_returns,
            covariance_matrix=covariance,
            risk_aversion=risk_aversion,
            ansatz_type=ansatz_type,
            num_qubits=kwargs.get('num_qubits', self.num_qubits),
            optimizer=kwargs.get('optimizer', 'COBYLA'),
            maxiter=kwargs.get('maxiter', 300)
        )

    @staticmethod
    def _matrix_to_diagonal_Z_observable(hamiltonian: np.ndarray):
        """Map diagonal of Hamiltonian matrix to Z Pauli terms' coefficients."""
        from ..interfaces.estimator import CompositeObservable, PauliObservable
        n = int(np.log2(hamiltonian.shape[0]))
        pauli_terms = []
        for i in range(hamiltonian.shape[0]):
            val = float(np.real_if_close(hamiltonian[i, i]))
            if abs(val) < 1e-12:
                continue
            bitstring = format(i, f'0{n}b')
            zstr = ''.join('Z' if b == '1' else 'I' for b in bitstring)
            pauli_terms.append(PauliObservable(zstr, val))
        return CompositeObservable(pauli_terms)
