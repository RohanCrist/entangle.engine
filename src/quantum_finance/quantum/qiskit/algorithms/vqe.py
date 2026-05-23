"""Variational Quantum Eigensolver (VQE) for quantum finance optimization."""

import numpy as np
from typing import List, Dict, Optional, Union, Tuple, Callable
import time
import logging
from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

from ..primitives.estimator_impl import QiskitEstimatorImpl
from ..interfaces.estimator import Observable, PauliObservable
from ..circuits.ansatz_library import VariationalAnsatz, create_ansatz
from ....core.exceptions import QuantumExecutionError, InvalidParameterError
from ....core.utils import timing_decorator

logger = logging.getLogger(__name__)


@dataclass
class VQEResult:
    """Result from VQE optimization."""
    
    optimal_value: float
    optimal_parameters: np.ndarray
    num_evaluations: int
    execution_time: float
    success: bool
    convergence_history: List[float]
    ansatz_type: str
    optimizer_name: str
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class VariationalQuantumEigensolver:
    """Variational Quantum Eigensolver implementation."""
    
    def __init__(self, 
                 ansatz: VariationalAnsatz,
                 estimator: Optional[QiskitEstimatorImpl] = None,
                 optimizer: str = "COBYLA",
                 initial_parameters: Optional[np.ndarray] = None):
        """
        Initialize VQE.
        
        Args:
            ansatz: Variational ansatz circuit
            estimator: Quantum estimator for expectation values
            optimizer: Classical optimizer name
            initial_parameters: Initial parameter values
        """
        self.ansatz = ansatz
        self.estimator = estimator or QiskitEstimatorImpl()
        self.optimizer_name = optimizer
        self.initial_parameters = initial_parameters
        
        # Optimization tracking
        self.evaluation_count = 0
        self.convergence_history = []
        self.best_value = float('inf')
        self.best_parameters = None
        
    @timing_decorator
    def solve(self, 
             hamiltonian: Observable,
             maxiter: int = 1000,
             tol: float = 1e-6) -> VQEResult:
        """
        Solve eigenvalue problem using VQE.
        
        Args:
            hamiltonian: Hamiltonian observable
            maxiter: Maximum iterations
            tol: Convergence tolerance
            
        Returns:
            VQE optimization result
        """
        start_time = time.time()
        
        try:
            # Reset tracking
            self.evaluation_count = 0
            self.convergence_history = []
            self.best_value = float('inf')
            
            # Get ansatz circuit and parameters
            circuit = self.ansatz.construct_circuit()
            num_params = self.ansatz.get_parameter_count()
            
            # Set initial parameters
            if self.initial_parameters is None:
                initial_params = np.random.uniform(0, 2*np.pi, num_params)
            else:
                initial_params = self.initial_parameters.copy()
            
            # Define objective function
            def objective_function(params):
                return self._evaluate_energy(circuit, hamiltonian, params)
            
            # Classical optimization
            optimizer_options = {
                'maxiter': maxiter,
                'tol': tol,
                'disp': False
            }
            
            if self.optimizer_name == "COBYLA":
                from scipy.optimize import minimize
                result = minimize(
                    objective_function,
                    initial_params,
                    method='COBYLA',
                    options=optimizer_options
                )
                
            elif self.optimizer_name == "SLSQP":
                result = minimize(
                    objective_function,
                    initial_params,
                    method='SLSQP',
                    options=optimizer_options
                )
                
            elif self.optimizer_name == "Powell":
                result = minimize(
                    objective_function,
                    initial_params,
                    method='Powell',
                    options=optimizer_options
                )
                
            else:
                raise InvalidParameterError(f"Unknown optimizer: {self.optimizer_name}")
            
            execution_time = time.time() - start_time
            
            return VQEResult(
                optimal_value=result.fun,
                optimal_parameters=result.x,
                num_evaluations=self.evaluation_count,
                execution_time=execution_time,
                success=result.success,
                convergence_history=self.convergence_history,
                ansatz_type=type(self.ansatz).__name__,
                optimizer_name=self.optimizer_name,
                metadata={
                    'optimizer_result': result,
                    'num_parameters': num_params,
                    'initial_parameters': initial_params
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"VQE optimization failed: {e}")
            
            return VQEResult(
                optimal_value=float('inf'),
                optimal_parameters=initial_params,
                num_evaluations=self.evaluation_count,
                execution_time=execution_time,
                success=False,
                convergence_history=self.convergence_history,
                ansatz_type=type(self.ansatz).__name__,
                optimizer_name=self.optimizer_name,
                metadata={'error': str(e)}
            )
    
    def _evaluate_energy(self, 
                        circuit: QuantumCircuit,
                        hamiltonian: Observable,
                        parameters: np.ndarray) -> float:
        """Evaluate energy for given parameters."""
        try:
            # Bind parameters to circuit
            bound_circuit = self.ansatz.bind_parameters(parameters)
            
            # Estimate expectation value
            result = self.estimator.estimate_expectation(bound_circuit, hamiltonian)
            
            if not result.success:
                logger.warning("Energy evaluation failed, returning large value")
                return 1e6
            
            energy = result.expectation_value
            
            # Update tracking
            self.evaluation_count += 1
            self.convergence_history.append(energy)
            
            if energy < self.best_value:
                self.best_value = energy
                self.best_parameters = parameters.copy()
            
            return energy
            
        except Exception as e:
            logger.error(f"Energy evaluation error: {e}")
            return 1e6


class FinancialVQE:
    """Specialized VQE for financial optimization problems."""
    
    def __init__(self, estimator: Optional[QiskitEstimatorImpl] = None):
        """Initialize financial VQE."""
        self.estimator = estimator or QiskitEstimatorImpl()
    
    def optimize_portfolio(self,
                          expected_returns: np.ndarray,
                          covariance_matrix: np.ndarray,
                          risk_aversion: float = 1.0,
                          ansatz_type: str = "hardware_efficient",
                          **kwargs) -> VQEResult:
        """
        Optimize portfolio using VQE.
        
        Args:
            expected_returns: Expected returns vector
            covariance_matrix: Covariance matrix
            risk_aversion: Risk aversion parameter
            ansatz_type: Type of variational ansatz
            **kwargs: Additional parameters
            
        Returns:
            VQE optimization result
        """
        num_assets = len(expected_returns)
        num_qubits = kwargs.get('num_qubits', num_assets)
        
        # Create portfolio optimization Hamiltonian
        hamiltonian = self._create_portfolio_hamiltonian(
            expected_returns, covariance_matrix, risk_aversion, num_qubits
        )
        
        # Create ansatz
        ansatz = create_ansatz(
            ansatz_type, 
            num_qubits,
            problem_type="portfolio",
            **kwargs
        )
        
        # Initialize VQE
        vqe = VariationalQuantumEigensolver(
            ansatz=ansatz,
            estimator=self.estimator,
            optimizer=kwargs.get('optimizer', 'COBYLA')
        )
        
        # Solve optimization problem
        result = vqe.solve(hamiltonian, **kwargs)
        
        if result.success:
            # Convert optimal parameters to portfolio weights
            weights = self._parameters_to_weights(result.optimal_parameters, num_assets)
            result.metadata['portfolio_weights'] = weights
            result.metadata['expected_return'] = np.dot(weights, expected_returns)
            result.metadata['portfolio_risk'] = np.sqrt(weights @ covariance_matrix @ weights)
        
        return result
    
    def optimize_risk_measure(self,
                             returns_data: np.ndarray,
                             risk_measure: str = "var",
                             confidence_level: float = 0.95,
                             ansatz_type: str = "hardware_efficient",
                             **kwargs) -> VQEResult:
        """
        Optimize risk measure using VQE.
        
        Args:
            returns_data: Historical returns data
            risk_measure: Risk measure type ('var', 'cvar')
            confidence_level: Confidence level
            ansatz_type: Ansatz type
            **kwargs: Additional parameters
            
        Returns:
            VQE optimization result
        """
        num_qubits = kwargs.get('num_qubits', 4)
        
        # Create risk measure Hamiltonian
        hamiltonian = self._create_risk_hamiltonian(
            returns_data, risk_measure, confidence_level, num_qubits
        )
        
        # Create ansatz
        ansatz = create_ansatz(
            ansatz_type,
            num_qubits,
            problem_type="risk",
            **kwargs
        )
        
        # Initialize and run VQE
        vqe = VariationalQuantumEigensolver(
            ansatz=ansatz,
            estimator=self.estimator,
            optimizer=kwargs.get('optimizer', 'COBYLA')
        )
        
        result = vqe.solve(hamiltonian, **kwargs)
        
        if result.success:
            result.metadata['risk_measure'] = risk_measure
            result.metadata['confidence_level'] = confidence_level
        
        return result
    
    def _create_portfolio_hamiltonian(self,
                                    expected_returns: np.ndarray,
                                    covariance_matrix: np.ndarray,
                                    risk_aversion: float,
                                    num_qubits: int) -> Observable:
        """Create Hamiltonian for portfolio optimization."""
        # Simplified portfolio Hamiltonian
        # H = risk_aversion * w^T Σ w - μ^T w
        
        # This is a simplified implementation
        # Full implementation would properly encode portfolio constraints
        
        pauli_terms = []
        
        # Linear terms (expected returns)
        for i in range(min(num_qubits, len(expected_returns))):
            pauli_string = 'I' * i + 'Z' + 'I' * (num_qubits - i - 1)
            coefficient = -expected_returns[i] / 2  # Negative for maximization
            pauli_terms.append(PauliObservable(pauli_string, coefficient))
        
        # Quadratic terms (risk)
        for i in range(min(num_qubits, covariance_matrix.shape[0])):
            for j in range(i, min(num_qubits, covariance_matrix.shape[1])):
                if i == j:
                    # Diagonal terms
                    pauli_string = 'I' * i + 'Z' + 'I' * (num_qubits - i - 1)
                    coefficient = risk_aversion * covariance_matrix[i, j] / 4
                else:
                    # Off-diagonal terms
                    pauli_string = ['I'] * num_qubits
                    pauli_string[i] = 'Z'
                    pauli_string[j] = 'Z'
                    coefficient = risk_aversion * covariance_matrix[i, j] / 2
                    pauli_string = ''.join(pauli_string)
                
                pauli_terms.append(PauliObservable(pauli_string, coefficient))
        
        # Return composite observable
        from ..interfaces.estimator import CompositeObservable
        return CompositeObservable(pauli_terms)
    
    def _create_risk_hamiltonian(self,
                               returns_data: np.ndarray,
                               risk_measure: str,
                               confidence_level: float,
                               num_qubits: int) -> Observable:
        """Create Hamiltonian for risk measure optimization."""
        # Simplified risk Hamiltonian
        # This would encode the risk measure computation
        
        # For demonstration, create a simple Hamiltonian
        pauli_terms = []
        
        # Add terms based on risk measure
        if risk_measure == "var":
            # VaR-based Hamiltonian
            for i in range(num_qubits):
                pauli_string = 'I' * i + 'Z' + 'I' * (num_qubits - i - 1)
                coefficient = (1 - confidence_level) * (i + 1) / num_qubits
                pauli_terms.append(PauliObservable(pauli_string, coefficient))
        
        elif risk_measure == "cvar":
            # CVaR-based Hamiltonian
            alpha = 1 - confidence_level
            for i in range(num_qubits):
                pauli_string = 'I' * i + 'Z' + 'I' * (num_qubits - i - 1)
                coefficient = alpha * (i + 1) / num_qubits
                pauli_terms.append(PauliObservable(pauli_string, coefficient))
        
        from ..interfaces.estimator import CompositeObservable
        return CompositeObservable(pauli_terms)
    
    def _parameters_to_weights(self, 
                             parameters: np.ndarray,
                             num_assets: int) -> np.ndarray:
        """Convert VQE parameters to portfolio weights."""
        # Simplified conversion - full implementation would be more sophisticated
        
        # Use softmax to ensure weights sum to 1
        if len(parameters) >= num_assets:
            raw_weights = parameters[:num_assets]
        else:
            # Pad with zeros if needed
            raw_weights = np.zeros(num_assets)
            raw_weights[:len(parameters)] = parameters
        
        # Softmax transformation
        exp_weights = np.exp(raw_weights - np.max(raw_weights))
        weights = exp_weights / np.sum(exp_weights)
        
        return weights


class AdaptiveVQE(VariationalQuantumEigensolver):
    """Adaptive VQE with dynamic ansatz growth."""
    
    def __init__(self, 
                 initial_ansatz: VariationalAnsatz,
                 estimator: Optional[QiskitEstimatorImpl] = None,
                 optimizer: str = "COBYLA",
                 growth_threshold: float = 1e-3):
        """
        Initialize adaptive VQE.
        
        Args:
            initial_ansatz: Initial ansatz
            estimator: Quantum estimator
            optimizer: Classical optimizer
            growth_threshold: Threshold for ansatz growth
        """
        super().__init__(initial_ansatz, estimator, optimizer)
        self.growth_threshold = growth_threshold
        self.adaptation_history = []
    
    def solve_adaptive(self,
                      hamiltonian: Observable,
                      max_adaptations: int = 3,
                      **kwargs) -> VQEResult:
        """
        Solve using adaptive ansatz growth.
        
        Args:
            hamiltonian: Hamiltonian observable
            max_adaptations: Maximum number of adaptations
            **kwargs: Additional parameters
            
        Returns:
            Adaptive VQE result
        """
        best_result = None
        adaptation_count = 0
        
        while adaptation_count <= max_adaptations:
            # Solve with current ansatz
            result = self.solve(hamiltonian, **kwargs)
            
            if best_result is None or result.optimal_value < best_result.optimal_value:
                best_result = result
            
            # Record adaptation
            self.adaptation_history.append({
                'adaptation': adaptation_count,
                'ansatz_depth': getattr(self.ansatz, 'current_depth', 'unknown'),
                'optimal_value': result.optimal_value,
                'num_parameters': self.ansatz.get_parameter_count()
            })
            
            # Check if should adapt ansatz
            if adaptation_count < max_adaptations:
                should_adapt = self._should_adapt_ansatz(result)
                
                if should_adapt and hasattr(self.ansatz, 'grow_ansatz'):
                    grown = self.ansatz.grow_ansatz()
                    if not grown:
                        break  # Cannot grow further
                else:
                    break  # No adaptation needed or possible
            
            adaptation_count += 1
        
        # Add adaptation information to result
        if best_result:
            best_result.metadata['adaptations'] = adaptation_count
            best_result.metadata['adaptation_history'] = self.adaptation_history
        
        return best_result
    
    def _should_adapt_ansatz(self, result: VQEResult) -> bool:
        """Determine if ansatz should be adapted."""
        # Simple adaptation criterion based on convergence
        if len(result.convergence_history) < 10:
            return False
        
        # Check if convergence has stalled
        recent_values = result.convergence_history[-10:]
        improvement = abs(max(recent_values) - min(recent_values))
        
        return improvement < self.growth_threshold


# Utility functions
def compare_vqe_ansatz(hamiltonian: Observable,
                      num_qubits: int,
                      ansatz_types: List[str],
                      estimator: Optional[QiskitEstimatorImpl] = None) -> Dict[str, VQEResult]:
    """
    Compare VQE performance with different ansatz types.
    
    Args:
        hamiltonian: Hamiltonian to optimize
        num_qubits: Number of qubits
        ansatz_types: List of ansatz types to compare
        estimator: Quantum estimator
        
    Returns:
        Dictionary of results for each ansatz type
    """
    results = {}
    
    for ansatz_type in ansatz_types:
        try:
            ansatz = create_ansatz(ansatz_type, num_qubits, depth=2)
            vqe = VariationalQuantumEigensolver(ansatz, estimator)
            result = vqe.solve(hamiltonian, maxiter=100)
            results[ansatz_type] = result
            
        except Exception as e:
            logger.error(f"VQE with {ansatz_type} ansatz failed: {e}")
    
    return results


def create_molecular_hamiltonian(num_qubits: int) -> Observable:
    """Create example molecular Hamiltonian for testing."""
    pauli_terms = []
    
    # Add random Pauli terms for demonstration
    np.random.seed(42)  # For reproducible results
    
    for i in range(num_qubits):
        # Single-qubit terms
        for pauli in ['X', 'Y', 'Z']:
            pauli_string = 'I' * i + pauli + 'I' * (num_qubits - i - 1)
            coefficient = np.random.uniform(-1, 1)
            pauli_terms.append(PauliObservable(pauli_string, coefficient))
    
    # Two-qubit terms
    for i in range(num_qubits - 1):
        pauli_string = 'I' * i + 'ZZ' + 'I' * (num_qubits - i - 2)
        coefficient = np.random.uniform(-0.5, 0.5)
        pauli_terms.append(PauliObservable(pauli_string, coefficient))
    
    from ..interfaces.estimator import CompositeObservable
    return CompositeObservable(pauli_terms)
