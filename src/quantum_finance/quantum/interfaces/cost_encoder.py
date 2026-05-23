"""Quantum cost function encoding for optimization problems."""

from abc import ABC, abstractmethod
from typing import Union, Optional, List, Dict, Any, Tuple, Callable
import numpy as np
from dataclasses import dataclass
from scipy.optimize import minimize

from .base import QuantumProcessor, QuantumCircuitSpec
from ....core.types import Returns, Weights
from ....core.exceptions import QuantumExecutionError, OptimizationError


@dataclass
class CostFunctionSpec:
    """Specification for quantum cost function encoding."""
    
    function_type: str  # 'quadratic', 'ising', 'qubo', 'custom'
    coefficients: Dict[str, float]
    constraints: Optional[List[Dict[str, Any]]] = None
    num_variables: Optional[int] = None
    encoding_method: str = 'penalty'
    penalty_strength: float = 1.0


@dataclass
class EncodingResult:
    """Result from cost function encoding."""
    
    hamiltonian: np.ndarray
    num_qubits: int
    encoding_method: str
    penalty_terms: Optional[Dict[str, float]] = None
    classical_offset: float = 0.0
    success: bool = True
    metadata: Optional[Dict[str, Any]] = None


class QuantumCostEncoder(ABC):
    """Abstract base class for quantum cost function encoders."""
    
    def __init__(self, num_qubits: int):
        """
        Initialize cost encoder.
        
        Args:
            num_qubits: Number of qubits for encoding
        """
        self.num_qubits = num_qubits
        self._pauli_matrices = self._initialize_pauli_matrices()
    
    def _initialize_pauli_matrices(self) -> Dict[str, np.ndarray]:
        """Initialize Pauli matrices."""
        I = np.array([[1, 0], [0, 1]], dtype=complex)
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        
        return {'I': I, 'X': X, 'Y': Y, 'Z': Z}
    
    @abstractmethod
    def encode_cost_function(self, cost_spec: CostFunctionSpec) -> EncodingResult:
        """
        Encode cost function as quantum Hamiltonian.
        
        Args:
            cost_spec: Cost function specification
            
        Returns:
            Encoding result
        """
        pass
    
    @abstractmethod
    def prepare_ansatz(self, 
                      cost_spec: CostFunctionSpec,
                      parameters: np.ndarray) -> Any:
        """
        Prepare variational ansatz for optimization.
        
        Args:
            cost_spec: Cost function specification
            parameters: Variational parameters
            
        Returns:
            Quantum circuit
        """
        pass
    
    def construct_pauli_operator(self, 
                                pauli_string: str, 
                                coefficient: float = 1.0) -> np.ndarray:
        """
        Construct Pauli operator from string.
        
        Args:
            pauli_string: Pauli string (e.g., 'XZYI')
            coefficient: Coefficient
            
        Returns:
            Pauli operator matrix
        """
        if len(pauli_string) > self.num_qubits:
            raise ValueError("Pauli string too long for number of qubits")
        
        # Pad with identity if needed
        padded_string = pauli_string.ljust(self.num_qubits, 'I')
        
        # Build tensor product
        operator = np.array([[1]], dtype=complex)
        for pauli_char in padded_string:
            operator = np.kron(operator, self._pauli_matrices[pauli_char])
        
        return coefficient * operator
    
    def validate_encoding(self, 
                         hamiltonian: np.ndarray,
                         cost_spec: CostFunctionSpec) -> bool:
        """Validate encoded Hamiltonian."""
        # Check Hermiticity
        if not np.allclose(hamiltonian, hamiltonian.conj().T):
            return False
        
        # Check dimensions
        expected_dim = 2 ** self.num_qubits
        if hamiltonian.shape != (expected_dim, expected_dim):
            return False
        
        return True


class QUBOEncoder(QuantumCostEncoder):
    """Encoder for Quadratic Unconstrained Binary Optimization (QUBO) problems."""
    
    def encode_cost_function(self, cost_spec: CostFunctionSpec) -> EncodingResult:
        """
        Encode QUBO problem as Ising Hamiltonian.
        
        Args:
            cost_spec: QUBO cost function specification
            
        Returns:
            Encoding result with Ising Hamiltonian
        """
        if cost_spec.function_type != 'qubo':
            raise ValueError("Cost function must be QUBO type")
        
        # Extract QUBO coefficients
        linear_terms = {}
        quadratic_terms = {}
        
        for key, coeff in cost_spec.coefficients.items():
            if isinstance(key, str):
                # Parse coefficient keys
                if '_' in key:
                    # Quadratic term like 'x0_x1'
                    vars = key.split('_')
                    if len(vars) == 2:
                        quadratic_terms[(int(vars[0][1:]), int(vars[1][1:]))] = coeff
                else:
                    # Linear term like 'x0'
                    linear_terms[int(key[1:])] = coeff
            elif isinstance(key, tuple):
                # Direct tuple specification
                if len(key) == 1:
                    linear_terms[key[0]] = coeff
                elif len(key) == 2:
                    quadratic_terms[key] = coeff
        
        # Convert QUBO to Ising
        hamiltonian = self._qubo_to_ising(linear_terms, quadratic_terms)
        
        # Add constraint penalties if any
        if cost_spec.constraints:
            penalty_hamiltonian = self._encode_constraints(
                cost_spec.constraints, 
                cost_spec.penalty_strength
            )
            hamiltonian += penalty_hamiltonian
        
        return EncodingResult(
            hamiltonian=hamiltonian,
            num_qubits=self.num_qubits,
            encoding_method='qubo_to_ising',
            success=True,
            metadata={
                'linear_terms': len(linear_terms),
                'quadratic_terms': len(quadratic_terms),
                'constraints': len(cost_spec.constraints) if cost_spec.constraints else 0
            }
        )
    
    def _qubo_to_ising(self, 
                      linear_terms: Dict[int, float],
                      quadratic_terms: Dict[Tuple[int, int], float]) -> np.ndarray:
        """Convert QUBO to Ising Hamiltonian."""
        hamiltonian = np.zeros((2**self.num_qubits, 2**self.num_qubits), dtype=complex)
        
        # Linear terms: h_i * Z_i
        for i, h_i in linear_terms.items():
            if i < self.num_qubits:
                z_string = 'I' * i + 'Z' + 'I' * (self.num_qubits - i - 1)
                hamiltonian += self.construct_pauli_operator(z_string, -0.5 * h_i)
        
        # Quadratic terms: J_ij * Z_i * Z_j
        for (i, j), J_ij in quadratic_terms.items():
            if i < self.num_qubits and j < self.num_qubits and i != j:
                z_string = ['I'] * self.num_qubits
                z_string[i] = 'Z'
                z_string[j] = 'Z'
                hamiltonian += self.construct_pauli_operator(''.join(z_string), -0.25 * J_ij)
        
        return hamiltonian
    
    def _encode_constraints(self, 
                          constraints: List[Dict[str, Any]],
                          penalty_strength: float) -> np.ndarray:
        """Encode constraints as penalty terms."""
        penalty_hamiltonian = np.zeros((2**self.num_qubits, 2**self.num_qubits), dtype=complex)
        
        for constraint in constraints:
            constraint_type = constraint.get('type', 'equality')
            variables = constraint.get('variables', [])
            target_value = constraint.get('target', 0)
            
            if constraint_type == 'sum_equality':
                # Constraint: sum(x_i) = target_value
                penalty_term = self._sum_constraint_penalty(variables, target_value, penalty_strength)
                penalty_hamiltonian += penalty_term
            
        return penalty_hamiltonian
    
    def _sum_constraint_penalty(self, 
                              variables: List[int],
                              target: int,
                              penalty: float) -> np.ndarray:
        """Create penalty term for sum constraint."""
        # Penalty = penalty * (sum(Z_i) - target)^2
        # Simplified implementation
        constraint_op = np.zeros((2**self.num_qubits, 2**self.num_qubits), dtype=complex)
        
        # This is a simplified version - full implementation would expand the squared sum
        for i in variables:
            if i < self.num_qubits:
                z_string = 'I' * i + 'Z' + 'I' * (self.num_qubits - i - 1)
                constraint_op += self.construct_pauli_operator(z_string, penalty)
        
        return constraint_op
    
    def prepare_ansatz(self, cost_spec: CostFunctionSpec, parameters: np.ndarray) -> Any:
        """Prepare QAOA ansatz for QUBO problem."""
        return {
            'type': 'qaoa',
            'layers': len(parameters) // 2,
            'beta_parameters': parameters[:len(parameters)//2],
            'gamma_parameters': parameters[len(parameters)//2:],
            'problem_hamiltonian': self.encode_cost_function(cost_spec).hamiltonian
        }


class PortfolioCostEncoder(QuantumCostEncoder):
    """Specialized encoder for portfolio optimization problems."""
    
    def __init__(self, num_qubits: int, num_assets: int):
        """
        Initialize portfolio cost encoder.
        
        Args:
            num_qubits: Number of qubits
            num_assets: Number of assets
        """
        super().__init__(num_qubits)
        self.num_assets = num_assets
        
        if num_qubits < num_assets:
            raise ValueError("Need at least one qubit per asset")
    
    def encode_portfolio_optimization(self,
                                    expected_returns: np.ndarray,
                                    covariance_matrix: np.ndarray,
                                    risk_aversion: float = 1.0) -> EncodingResult:
        """
        Encode portfolio optimization as QUBO problem.
        
        Args:
            expected_returns: Expected returns vector
            covariance_matrix: Covariance matrix
            risk_aversion: Risk aversion parameter
            
        Returns:
            Encoding result
        """
        if len(expected_returns) != self.num_assets:
            raise ValueError("Expected returns length must match number of assets")
        
        if covariance_matrix.shape != (self.num_assets, self.num_assets):
            raise ValueError("Covariance matrix shape must match number of assets")
        
        # Create cost function specification
        coefficients = {}
        
        # Linear terms (expected returns)
        for i in range(self.num_assets):
            coefficients[f'x{i}'] = -expected_returns[i]  # Negative for maximization
        
        # Quadratic terms (risk)
        for i in range(self.num_assets):
            for j in range(i, self.num_assets):
                coeff = risk_aversion * covariance_matrix[i, j]
                if i == j:
                    # Diagonal terms
                    if f'x{i}' in coefficients:
                        coefficients[f'x{i}'] += coeff
                    else:
                        coefficients[f'x{i}'] = coeff
                else:
                    # Off-diagonal terms
                    coefficients[f'x{i}_x{j}'] = 2 * coeff  # Factor of 2 for symmetry
        
        # Budget constraint (sum of weights = 1)
        # This adds penalty terms for the constraint
        budget_penalty = 10.0  # Large penalty for budget constraint
        
        # Add budget constraint as penalty: penalty * (sum(x_i) - 1)^2
        # This expands to: penalty * (sum(x_i)^2 + sum_i sum_j x_i x_j - 2*sum(x_i) + 1)
        
        # Quadratic terms from constraint
        for i in range(self.num_assets):
            # x_i^2 terms
            key = f'x{i}'
            coefficients[key] = coefficients.get(key, 0) + budget_penalty
            
            # Cross terms x_i * x_j
            for j in range(i + 1, self.num_assets):
                key = f'x{i}_x{j}'
                coefficients[key] = coefficients.get(key, 0) + 2 * budget_penalty
        
        # Linear terms from constraint
        for i in range(self.num_assets):
            key = f'x{i}'
            coefficients[key] = coefficients.get(key, 0) - 2 * budget_penalty
        
        # Constant term (penalty * 1) is handled as classical offset
        classical_offset = budget_penalty
        
        cost_spec = CostFunctionSpec(
            function_type='qubo',
            coefficients=coefficients,
            num_variables=self.num_assets,
            encoding_method='penalty',
            penalty_strength=budget_penalty
        )
        
        # Use QUBO encoder
        qubo_encoder = QUBOEncoder(self.num_qubits)
        result = qubo_encoder.encode_cost_function(cost_spec)
        result.classical_offset = classical_offset
        result.metadata = {
            'problem_type': 'portfolio_optimization',
            'num_assets': self.num_assets,
            'risk_aversion': risk_aversion,
            'budget_penalty': budget_penalty
        }
        
        return result
    
    def encode_cost_function(self, cost_spec: CostFunctionSpec) -> EncodingResult:
        """Encode general cost function."""
        if cost_spec.function_type == 'portfolio':
            # Extract portfolio-specific parameters
            expected_returns = cost_spec.coefficients.get('expected_returns', np.zeros(self.num_assets))
            covariance_matrix = cost_spec.coefficients.get('covariance_matrix', np.eye(self.num_assets))
            risk_aversion = cost_spec.coefficients.get('risk_aversion', 1.0)
            
            return self.encode_portfolio_optimization(expected_returns, covariance_matrix, risk_aversion)
        else:
            # Use QUBO encoder for other types
            qubo_encoder = QUBOEncoder(self.num_qubits)
            return qubo_encoder.encode_cost_function(cost_spec)
    
    def prepare_ansatz(self, cost_spec: CostFunctionSpec, parameters: np.ndarray) -> Any:
        """Prepare ansatz for portfolio optimization."""
        return {
            'type': 'portfolio_qaoa',
            'num_assets': self.num_assets,
            'layers': len(parameters) // 2,
            'parameters': parameters,
            'encoding': self.encode_cost_function(cost_spec)
        }


class MaxCutEncoder(QuantumCostEncoder):
    """Encoder for Maximum Cut problems."""
    
    def __init__(self, num_qubits: int, adjacency_matrix: np.ndarray):
        """
        Initialize MaxCut encoder.
        
        Args:
            num_qubits: Number of qubits
            adjacency_matrix: Graph adjacency matrix
        """
        super().__init__(num_qubits)
        self.adjacency_matrix = adjacency_matrix
        
        if adjacency_matrix.shape[0] > num_qubits:
            raise ValueError("Graph too large for number of qubits")
    
    def encode_cost_function(self, cost_spec: CostFunctionSpec) -> EncodingResult:
        """Encode MaxCut problem."""
        hamiltonian = np.zeros((2**self.num_qubits, 2**self.num_qubits), dtype=complex)
        
        n_vertices = self.adjacency_matrix.shape[0]
        
        # MaxCut Hamiltonian: -0.5 * sum_ij w_ij (1 - Z_i Z_j)
        for i in range(n_vertices):
            for j in range(i + 1, n_vertices):
                weight = self.adjacency_matrix[i, j]
                if weight != 0:
                    # Add -0.5 * w_ij * (1 - Z_i Z_j) = -0.5 * w_ij + 0.5 * w_ij * Z_i Z_j
                    
                    # Z_i Z_j term
                    z_string = ['I'] * self.num_qubits
                    z_string[i] = 'Z'
                    z_string[j] = 'Z'
                    hamiltonian += self.construct_pauli_operator(''.join(z_string), 0.5 * weight)
                    
                    # Constant term (-0.5 * w_ij) contributes to classical offset
        
        # Classical offset from constant terms
        classical_offset = -0.5 * np.sum(self.adjacency_matrix)
        
        return EncodingResult(
            hamiltonian=hamiltonian,
            num_qubits=self.num_qubits,
            encoding_method='maxcut_ising',
            classical_offset=classical_offset,
            success=True,
            metadata={
                'problem_type': 'maxcut',
                'num_vertices': n_vertices,
                'num_edges': np.count_nonzero(self.adjacency_matrix) // 2
            }
        )
    
    def prepare_ansatz(self, cost_spec: CostFunctionSpec, parameters: np.ndarray) -> Any:
        """Prepare QAOA ansatz for MaxCut."""
        return {
            'type': 'maxcut_qaoa',
            'adjacency_matrix': self.adjacency_matrix,
            'layers': len(parameters) // 2,
            'parameters': parameters
        }


# Utility functions for cost encoding
def create_qubo_from_matrix(Q: np.ndarray, num_qubits: int) -> CostFunctionSpec:
    """Create QUBO specification from matrix."""
    n = Q.shape[0]
    if n > num_qubits:
        raise ValueError("Matrix too large for number of qubits")
    
    coefficients = {}
    
    # Extract coefficients from Q matrix
    for i in range(n):
        for j in range(n):
            if i == j and Q[i, j] != 0:
                coefficients[f'x{i}'] = Q[i, j]
            elif i < j and Q[i, j] != 0:
                coefficients[f'x{i}_x{j}'] = Q[i, j]
    
    return CostFunctionSpec(
        function_type='qubo',
        coefficients=coefficients,
        num_variables=n
    )


def portfolio_to_qubo(returns: Returns, 
                     risk_aversion: float = 1.0,
                     num_qubits: int = None) -> CostFunctionSpec:
    """Convert portfolio optimization to QUBO specification."""
    expected_returns = returns.mean().values
    covariance_matrix = returns.cov().values
    num_assets = len(expected_returns)
    
    if num_qubits is None:
        num_qubits = num_assets
    
    return CostFunctionSpec(
        function_type='portfolio',
        coefficients={
            'expected_returns': expected_returns,
            'covariance_matrix': covariance_matrix,
            'risk_aversion': risk_aversion
        },
        num_variables=num_assets
    )
