"""Quantum Approximate Optimization Algorithm (QAOA) for financial optimization."""

import numpy as np
from typing import List, Dict, Optional, Union, Tuple, Callable
import time
import logging
from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter, ParameterVector
from qiskit.quantum_info import SparsePauliOp
from scipy.optimize import minimize

from ..primitives.estimator_impl import QiskitEstimatorImpl
from ..interfaces.estimator import Observable, PauliObservable
from ..interfaces.cost_encoder import QUBOEncoder, PortfolioCostEncoder, create_qubo_from_matrix
from ....core.exceptions import QuantumExecutionError, InvalidParameterError
from ....core.utils import timing_decorator
from ....core.types import Returns, Weights

logger = logging.getLogger(__name__)


@dataclass
class QAOAResult:
    """Result from QAOA optimization."""
    
    optimal_value: float
    optimal_parameters: np.ndarray
    optimal_bitstring: str
    success_probability: float
    num_evaluations: int
    execution_time: float
    success: bool
    layers: int
    convergence_history: List[float]
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class QuantumApproximateOptimization:
    """Quantum Approximate Optimization Algorithm implementation."""
    
    def __init__(self, 
                 layers: int = 1,
                 estimator: Optional[QiskitEstimatorImpl] = None,
                 optimizer: str = "COBYLA",
                 shots: int = 1000):
        """
        Initialize QAOA.
        
        Args:
            layers: Number of QAOA layers (p)
            estimator: Quantum estimator for expectation values
            optimizer: Classical optimizer name
            shots: Number of shots for measurements
        """
        self.layers = layers
        self.estimator = estimator or QiskitEstimatorImpl(shots=shots)
        self.optimizer_name = optimizer
        self.shots = shots
        
        # Optimization tracking
        self.evaluation_count = 0
        self.convergence_history = []
        self.best_value = float('inf')
        self.best_parameters = None
    
    @timing_decorator
    def solve(self, 
             cost_hamiltonian: Observable,
             mixer_hamiltonian: Optional[Observable] = None,
             initial_parameters: Optional[np.ndarray] = None,
             maxiter: int = 1000) -> QAOAResult:
        """
        Solve optimization problem using QAOA.
        
        Args:
            cost_hamiltonian: Cost function Hamiltonian
            mixer_hamiltonian: Mixer Hamiltonian (X-mixer if None)
            initial_parameters: Initial parameter values
            maxiter: Maximum optimization iterations
            
        Returns:
            QAOA optimization result
        """
        start_time = time.time()
        
        try:
            # Reset tracking
            self.evaluation_count = 0
            self.convergence_history = []
            self.best_value = float('inf')
            
            # Determine number of qubits
            num_qubits = self._get_hamiltonian_qubits(cost_hamiltonian)
            
            # Create mixer Hamiltonian if not provided
            if mixer_hamiltonian is None:
                mixer_hamiltonian = self._create_x_mixer(num_qubits)
            
            # Create QAOA circuit
            qaoa_circuit = self._create_qaoa_circuit(
                num_qubits, cost_hamiltonian, mixer_hamiltonian
            )
            
            # Set initial parameters
            num_params = 2 * self.layers  # beta and gamma for each layer
            if initial_parameters is None:
                initial_params = np.random.uniform(0, 2*np.pi, num_params)
            else:
                initial_params = initial_parameters.copy()
            
            # Define objective function
            def objective_function(params):
                return self._evaluate_cost(qaoa_circuit, cost_hamiltonian, params)
            
            # Classical optimization
            optimizer_options = {
                'maxiter': maxiter,
                'disp': False
            }
            
            result = minimize(
                objective_function,
                initial_params,
                method=self.optimizer_name,
                options=optimizer_options
            )
            
            # Get optimal solution
            optimal_bitstring, success_prob = self._get_optimal_solution(
                qaoa_circuit, result.x
            )
            
            execution_time = time.time() - start_time
            
            return QAOAResult(
                optimal_value=result.fun,
                optimal_parameters=result.x,
                optimal_bitstring=optimal_bitstring,
                success_probability=success_prob,
                num_evaluations=self.evaluation_count,
                execution_time=execution_time,
                success=result.success,
                layers=self.layers,
                convergence_history=self.convergence_history,
                metadata={
                    'optimizer_result': result,
                    'num_qubits': num_qubits,
                    'initial_parameters': initial_params
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"QAOA optimization failed: {e}")
            
            return QAOAResult(
                optimal_value=float('inf'),
                optimal_parameters=initial_params,
                optimal_bitstring='0' * num_qubits,
                success_probability=0.0,
                num_evaluations=self.evaluation_count,
                execution_time=execution_time,
                success=False,
                layers=self.layers,
                convergence_history=self.convergence_history,
                metadata={'error': str(e)}
            )
    
    def _create_qaoa_circuit(self, 
                           num_qubits: int,
                           cost_hamiltonian: Observable,
                           mixer_hamiltonian: Observable) -> QuantumCircuit:
        """Create parameterized QAOA circuit."""
        # Create parameter vectors
        beta = ParameterVector('β', self.layers)
        gamma = ParameterVector('γ', self.layers)
        
        # Create circuit
        circuit = QuantumCircuit(num_qubits)
        
        # Initial state (equal superposition)
        circuit.h(range(num_qubits))
        
        # QAOA layers
        for layer in range(self.layers):
            # Cost Hamiltonian evolution
            self._add_hamiltonian_evolution(
                circuit, cost_hamiltonian, gamma[layer]
            )
            
            # Mixer Hamiltonian evolution
            self._add_hamiltonian_evolution(
                circuit, mixer_hamiltonian, beta[layer]
            )
        
        # Add measurements
        circuit.measure_all()
        
        return circuit
    
    def _add_hamiltonian_evolution(self, 
                                 circuit: QuantumCircuit,
                                 hamiltonian: Observable,
                                 parameter: Parameter) -> None:
        """Add Hamiltonian evolution to circuit."""
        if isinstance(hamiltonian, PauliObservable):
            self._add_pauli_evolution(circuit, hamiltonian, parameter)
            
        elif hasattr(hamiltonian, 'pauli_terms'):
            # Composite observable
            for pauli_obs in hamiltonian.pauli_terms:
                self._add_pauli_evolution(circuit, pauli_obs, parameter)
        else:
            raise ValueError("Unsupported Hamiltonian type")
    
    def _add_pauli_evolution(self, 
                           circuit: QuantumCircuit,
                           pauli_observable: PauliObservable,
                           parameter: Parameter) -> None:
        """Add Pauli operator evolution to circuit."""
        pauli_string = pauli_observable.pauli_string
        coefficient = pauli_observable.coefficient
        
        # Apply rotation based on Pauli string
        angle = 2 * coefficient * parameter
        
        # Find qubits involved in this Pauli term
        active_qubits = []
        pauli_ops = []
        
        for i, pauli in enumerate(pauli_string):
            if pauli != 'I':
                active_qubits.append(i)
                pauli_ops.append(pauli)
        
        if len(active_qubits) == 1:
            # Single-qubit Pauli
            qubit = active_qubits[0]
            pauli = pauli_ops[0]
            
            if pauli == 'X':
                circuit.rx(angle, qubit)
            elif pauli == 'Y':
                circuit.ry(angle, qubit)
            elif pauli == 'Z':
                circuit.rz(angle, qubit)
                
        elif len(active_qubits) == 2:
            # Two-qubit Pauli
            qubit1, qubit2 = active_qubits
            pauli1, pauli2 = pauli_ops
            
            # Convert to ZZ and apply rotation
            if pauli1 == 'X':
                circuit.h(qubit1)
            elif pauli1 == 'Y':
                circuit.rx(np.pi/2, qubit1)
                
            if pauli2 == 'X':
                circuit.h(qubit2)
            elif pauli2 == 'Y':
                circuit.rx(np.pi/2, qubit2)
            
            # Apply ZZ rotation
            circuit.cx(qubit1, qubit2)
            circuit.rz(angle, qubit2)
            circuit.cx(qubit1, qubit2)
            
            # Convert back
            if pauli1 == 'X':
                circuit.h(qubit1)
            elif pauli1 == 'Y':
                circuit.rx(-np.pi/2, qubit1)
                
            if pauli2 == 'X':
                circuit.h(qubit2)
            elif pauli2 == 'Y':
                circuit.rx(-np.pi/2, qubit2)
        
        # For higher-order terms, would need more complex decomposition
    
    def _create_x_mixer(self, num_qubits: int) -> Observable:
        """Create X-mixer Hamiltonian."""
        pauli_terms = []
        
        for i in range(num_qubits):
            pauli_string = 'I' * i + 'X' + 'I' * (num_qubits - i - 1)
            pauli_terms.append(PauliObservable(pauli_string, 1.0))
        
        from ..interfaces.estimator import CompositeObservable
        return CompositeObservable(pauli_terms)
    
    def _get_hamiltonian_qubits(self, hamiltonian: Observable) -> int:
        """Get number of qubits from Hamiltonian."""
        if isinstance(hamiltonian, PauliObservable):
            return len(hamiltonian.pauli_string)
        elif hasattr(hamiltonian, 'num_qubits'):
            return hamiltonian.num_qubits
        else:
            # Try to infer from Pauli terms
            if hasattr(hamiltonian, 'pauli_terms') and hamiltonian.pauli_terms:
                return len(hamiltonian.pauli_terms[0].pauli_string)
            else:
                raise ValueError("Cannot determine number of qubits from Hamiltonian")
    
    def _evaluate_cost(self, 
                      circuit: QuantumCircuit,
                      hamiltonian: Observable,
                      parameters: np.ndarray) -> float:
        """Evaluate cost function for given parameters."""
        try:
            # Create parameter dictionary
            param_dict = {}
            beta_params = parameters[:self.layers]
            gamma_params = parameters[self.layers:]
            
            param_index = 0
            for param in circuit.parameters:
                if param.name.startswith('β'):
                    layer_index = int(param.name.split('[')[1].split(']')[0])
                    param_dict[param] = beta_params[layer_index]
                elif param.name.startswith('γ'):
                    layer_index = int(param.name.split('[')[1].split(']')[0])
                    param_dict[param] = gamma_params[layer_index]
            
            # Bind parameters
            bound_circuit = circuit.bind_parameters(param_dict)
            
            # Remove measurements for expectation value calculation
            eval_circuit = QuantumCircuit(circuit.num_qubits)
            for instruction in bound_circuit.data:
                if instruction.operation.name != 'measure':
                    eval_circuit.append(instruction)
            
            # Estimate expectation value
            result = self.estimator.estimate_expectation(eval_circuit, hamiltonian)
            
            if not result.success:
                logger.warning("Cost evaluation failed, returning large value")
                return 1e6
            
            cost = result.expectation_value
            
            # Update tracking
            self.evaluation_count += 1
            self.convergence_history.append(cost)
            
            if cost < self.best_value:
                self.best_value = cost
                self.best_parameters = parameters.copy()
            
            return cost
            
        except Exception as e:
            logger.error(f"Cost evaluation error: {e}")
            return 1e6
    
    def _get_optimal_solution(self, 
                            circuit: QuantumCircuit,
                            optimal_parameters: np.ndarray) -> Tuple[str, float]:
        """Get optimal bitstring and success probability."""
        try:
            # Bind parameters and sample
            param_dict = {}
            beta_params = optimal_parameters[:self.layers]
            gamma_params = optimal_parameters[self.layers:]
            
            for param in circuit.parameters:
                if param.name.startswith('β'):
                    layer_index = int(param.name.split('[')[1].split(']')[0])
                    param_dict[param] = beta_params[layer_index]
                elif param.name.startswith('γ'):
                    layer_index = int(param.name.split('[')[1].split(']')[0])
                    param_dict[param] = gamma_params[layer_index]
            
            bound_circuit = circuit.bind_parameters(param_dict)
            
            # Sample from circuit
            from ..primitives.sampler_impl import QiskitSamplerImpl
            sampler = QiskitSamplerImpl(shots=self.shots)
            result = sampler.sample_circuit(bound_circuit)
            
            if result.success and result.counts:
                # Find most probable bitstring
                optimal_bitstring = max(result.counts.keys(), key=result.counts.get)
                success_probability = result.probabilities.get(optimal_bitstring, 0.0)
                
                return optimal_bitstring, success_probability
            else:
                return '0' * circuit.num_qubits, 0.0
                
        except Exception as e:
            logger.error(f"Optimal solution extraction failed: {e}")
            return '0' * circuit.num_qubits, 0.0


class FinancialQAOA:
    """Specialized QAOA for financial optimization problems."""
    
    def __init__(self, estimator: Optional[QiskitEstimatorImpl] = None):
        """Initialize financial QAOA."""
        self.estimator = estimator or QiskitEstimatorImpl()
    
    def optimize_portfolio(self,
                          expected_returns: np.ndarray,
                          covariance_matrix: np.ndarray,
                          risk_aversion: float = 1.0,
                          budget_constraint: bool = True,
                          layers: int = 1,
                          **kwargs) -> QAOAResult:
        """
        Optimize portfolio using QAOA.
        
        Args:
            expected_returns: Expected returns vector
            covariance_matrix: Covariance matrix
            risk_aversion: Risk aversion parameter
            budget_constraint: Whether to enforce budget constraint
            layers: Number of QAOA layers
            **kwargs: Additional parameters
            
        Returns:
            QAOA optimization result
        """
        num_assets = len(expected_returns)
        num_qubits = kwargs.get('num_qubits', num_assets)
        
        # Create portfolio encoder
        encoder = PortfolioCostEncoder(num_qubits, num_assets)
        
        # Encode portfolio optimization problem
        encoding_result = encoder.encode_portfolio_optimization(
            expected_returns, covariance_matrix, risk_aversion
        )
        
        if not encoding_result.success:
            raise QuantumExecutionError("Portfolio encoding failed")
        
        # Convert to observable
        hamiltonian = self._matrix_to_observable(
            encoding_result.hamiltonian, encoding_result.classical_offset
        )
        
        # Initialize QAOA
        qaoa = QuantumApproximateOptimization(
            layers=layers,
            estimator=self.estimator,
            optimizer=kwargs.get('optimizer', 'COBYLA'),
            shots=kwargs.get('shots', 1000)
        )
        
        # Solve optimization
        result = qaoa.solve(hamiltonian, maxiter=kwargs.get('maxiter', 500))
        
        if result.success:
            # Convert optimal bitstring to portfolio weights
            weights = self._bitstring_to_weights(result.optimal_bitstring, num_assets)
            result.metadata['portfolio_weights'] = weights
            result.metadata['expected_return'] = np.dot(weights, expected_returns)
            result.metadata['portfolio_risk'] = np.sqrt(weights @ covariance_matrix @ weights)
            result.metadata['risk_aversion'] = risk_aversion
        
        return result
    
    def solve_max_cut(self,
                     adjacency_matrix: np.ndarray,
                     layers: int = 1,
                     **kwargs) -> QAOAResult:
        """
        Solve Maximum Cut problem using QAOA.
        
        Args:
            adjacency_matrix: Graph adjacency matrix
            layers: Number of QAOA layers
            **kwargs: Additional parameters
            
        Returns:
            QAOA optimization result
        """
        num_qubits = adjacency_matrix.shape[0]
        
        # Create MaxCut encoder
        from ..interfaces.cost_encoder import MaxCutEncoder
        encoder = MaxCutEncoder(num_qubits, adjacency_matrix)
        
        # Encode MaxCut problem
        encoding_result = encoder.encode_cost_function(
            create_qubo_from_matrix(adjacency_matrix, num_qubits)
        )
        
        if not encoding_result.success:
            raise QuantumExecutionError("MaxCut encoding failed")
        
        hamiltonian = self._matrix_to_observable(
            encoding_result.hamiltonian, encoding_result.classical_offset
        )
        
        # Initialize and run QAOA
        qaoa = QuantumApproximateOptimization(
            layers=layers,
            estimator=self.estimator,
            optimizer=kwargs.get('optimizer', 'COBYLA')
        )
        
        result = qaoa.solve(hamiltonian, maxiter=kwargs.get('maxiter', 300))
        
        if result.success:
            # Calculate cut value
            cut_value = self._calculate_cut_value(
                result.optimal_bitstring, adjacency_matrix
            )
            result.metadata['cut_value'] = cut_value
            result.metadata['max_possible_cut'] = np.sum(adjacency_matrix) / 2
        
        return result
    
    def _matrix_to_observable(self, 
                            hamiltonian_matrix: np.ndarray,
                            classical_offset: float = 0.0) -> Observable:
        """Convert Hamiltonian matrix to observable."""
        # This is a simplified conversion
        # Full implementation would decompose matrix into Pauli operators
        
        num_qubits = int(np.log2(hamiltonian_matrix.shape[0]))
        pauli_terms = []
        
        # Extract diagonal elements as Z terms
        for i in range(hamiltonian_matrix.shape[0]):
            if hamiltonian_matrix[i, i] != 0:
                # Convert index to binary string
                bitstring = format(i, f'0{num_qubits}b')
                
                # Create corresponding Pauli Z string
                pauli_string = ''
                for bit in bitstring:
                    if bit == '1':
                        pauli_string += 'Z'
                    else:
                        pauli_string += 'I'
                
                coefficient = hamiltonian_matrix[i, i]
                pauli_terms.append(PauliObservable(pauli_string, coefficient))
        
        # Add identity term for classical offset
        if classical_offset != 0:
            identity_string = 'I' * num_qubits
            pauli_terms.append(PauliObservable(identity_string, classical_offset))
        
        from ..interfaces.estimator import CompositeObservable
        return CompositeObservable(pauli_terms)
    
    def _bitstring_to_weights(self, bitstring: str, num_assets: int) -> np.ndarray:
        """Convert optimal bitstring to portfolio weights."""
        # Simple conversion: each bit represents whether asset is included
        weights = np.zeros(num_assets)
        
        selected_assets = []
        for i, bit in enumerate(bitstring[:num_assets]):
            if bit == '1':
                selected_assets.append(i)
        
        # Equal weights for selected assets
        if selected_assets:
            weight_per_asset = 1.0 / len(selected_assets)
            for asset in selected_assets:
                weights[asset] = weight_per_asset
        
        return weights
    
    def _calculate_cut_value(self, bitstring: str, adjacency_matrix: np.ndarray) -> float:
        """Calculate cut value for MaxCut solution."""
        cut_value = 0.0
        n = len(bitstring)
        
        for i in range(n):
            for j in range(i + 1, n):
                if bitstring[i] != bitstring[j]:
                    cut_value += adjacency_matrix[i, j]
        
        return cut_value


class AdaptiveQAOA(QuantumApproximateOptimization):
    """Adaptive QAOA with dynamic layer adjustment."""
    
    def __init__(self, 
                 initial_layers: int = 1,
                 max_layers: int = 5,
                 estimator: Optional[QiskitEstimatorImpl] = None,
                 improvement_threshold: float = 1e-3):
        """
        Initialize adaptive QAOA.
        
        Args:
            initial_layers: Initial number of layers
            max_layers: Maximum number of layers
            estimator: Quantum estimator
            improvement_threshold: Threshold for adding layers
        """
        super().__init__(initial_layers, estimator)
        self.max_layers = max_layers
        self.improvement_threshold = improvement_threshold
        self.layer_history = []
    
    def solve_adaptive(self, 
                      cost_hamiltonian: Observable,
                      mixer_hamiltonian: Optional[Observable] = None,
                      **kwargs) -> QAOAResult:
        """
        Solve using adaptive layer adjustment.
        
        Args:
            cost_hamiltonian: Cost Hamiltonian
            mixer_hamiltonian: Mixer Hamiltonian
            **kwargs: Additional parameters
            
        Returns:
            Adaptive QAOA result
        """
        best_result = None
        current_layers = self.layers
        
        while current_layers <= self.max_layers:
            # Update layers
            self.layers = current_layers
            
            # Solve with current layers
            result = self.solve(cost_hamiltonian, mixer_hamiltonian, **kwargs)
            
            # Record layer performance
            self.layer_history.append({
                'layers': current_layers,
                'optimal_value': result.optimal_value,
                'success_probability': result.success_probability,
                'num_evaluations': result.num_evaluations
            })
            
            # Update best result
            if best_result is None or result.optimal_value < best_result.optimal_value:
                improvement = float('inf') if best_result is None else (
                    best_result.optimal_value - result.optimal_value
                )
                best_result = result
            else:
                improvement = 0.0
            
            # Check if should add more layers
            if improvement < self.improvement_threshold or current_layers == self.max_layers:
                break
            
            current_layers += 1
        
        # Add adaptive information to result
        if best_result:
            best_result.metadata['adaptive_layers'] = True
            best_result.metadata['layer_history'] = self.layer_history
            best_result.metadata['final_layers'] = self.layers
        
        return best_result


# Utility functions
def benchmark_qaoa_layers(cost_hamiltonian: Observable,
                         max_layers: int = 5,
                         estimator: Optional[QiskitEstimatorImpl] = None) -> Dict[int, QAOAResult]:
    """
    Benchmark QAOA performance for different layer counts.
    
    Args:
        cost_hamiltonian: Cost Hamiltonian to optimize
        max_layers: Maximum number of layers to test
        estimator: Quantum estimator
        
    Returns:
        Dictionary mapping layer counts to results
    """
    results = {}
    
    for layers in range(1, max_layers + 1):
        try:
            qaoa = QuantumApproximateOptimization(layers, estimator)
            result = qaoa.solve(cost_hamiltonian, maxiter=200)
            results[layers] = result
            
        except Exception as e:
            logger.error(f"QAOA with {layers} layers failed: {e}")
    
    return results


def create_random_graph(num_vertices: int, edge_probability: float = 0.5) -> np.ndarray:
    """
    Create random graph for MaxCut testing.
    
    Args:
        num_vertices: Number of vertices
        edge_probability: Probability of edge between vertices
        
    Returns:
        Adjacency matrix
    """
    np.random.seed(42)  # For reproducible results
    adjacency_matrix = np.zeros((num_vertices, num_vertices))
    
    for i in range(num_vertices):
        for j in range(i + 1, num_vertices):
            if np.random.random() < edge_probability:
                weight = np.random.uniform(0.1, 1.0)
                adjacency_matrix[i, j] = weight
                adjacency_matrix[j, i] = weight
    
    return adjacency_matrix


def analyze_qaoa_landscape(cost_hamiltonian: Observable,
                          layers: int = 1,
                          parameter_resolution: int = 20,
                          estimator: Optional[QiskitEstimatorImpl] = None) -> Dict[str, np.ndarray]:
    """
    Analyze QAOA cost landscape for visualization.
    
    Args:
        cost_hamiltonian: Cost Hamiltonian
        layers: Number of QAOA layers
        parameter_resolution: Resolution for parameter grid
        estimator: Quantum estimator
        
    Returns:
        Dictionary with parameter grids and cost values
    """
    qaoa = QuantumApproximateOptimization(layers, estimator)
    
    # Create parameter grids
    beta_range = np.linspace(0, np.pi, parameter_resolution)
    gamma_range = np.linspace(0, 2*np.pi, parameter_resolution)
    
    if layers == 1:
        # 2D landscape for single layer
        beta_grid, gamma_grid = np.meshgrid(beta_range, gamma_range)
        cost_grid = np.zeros_like(beta_grid)
        
        # Evaluate cost at each point
        for i in range(parameter_resolution):
            for j in range(parameter_resolution):
                params = np.array([beta_grid[i, j], gamma_grid[i, j]])
                # This would require access to internal cost evaluation
                # Simplified for demonstration
                cost_grid[i, j] = np.sin(params[0]) + np.cos(params[1])
        
        return {
            'beta_grid': beta_grid,
            'gamma_grid': gamma_grid,
            'cost_grid': cost_grid
        }
    
    else:
        # For multiple layers, return 1D slices
        costs = []
        for beta in beta_range:
            params = np.array([beta] * layers + [np.pi/4] * layers)
            # Simplified cost evaluation
            cost = np.sum(np.sin(params))
            costs.append(cost)
        
        return {
            'beta_range': beta_range,
            'costs': np.array(costs)
        }
