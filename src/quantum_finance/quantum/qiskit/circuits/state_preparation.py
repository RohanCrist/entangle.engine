"""Quantum state preparation circuits for financial applications."""

import numpy as np
from typing import List, Dict, Optional, Union, Tuple
from scipy import stats
import warnings

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import UniformDistribution, NormalDistribution
from qiskit.circuit import Parameter, ParameterVector
from qiskit.quantum_info import Statevector

from ....core.types import Returns
from ....core.exceptions import QuantumExecutionError, InvalidParameterError
from ....core.utils import validate_input


class StatePreparationCircuit:
    """Base class for quantum state preparation circuits."""
    
    def __init__(self, num_qubits: int):
        """
        Initialize state preparation circuit.
        
        Args:
            num_qubits: Number of qubits for state preparation
        """
        if num_qubits <= 0:
            raise InvalidParameterError("Number of qubits must be positive")
        
        self.num_qubits = num_qubits
        self.num_states = 2 ** num_qubits
        self._circuit = None
        self._prepared_amplitudes = None
    
    def prepare_state(self, amplitudes: np.ndarray) -> QuantumCircuit:
        """
        Prepare quantum state with given amplitudes.
        
        Args:
            amplitudes: Complex amplitudes for quantum state
            
        Returns:
            Quantum circuit for state preparation
        """
        if len(amplitudes) != self.num_states:
            raise InvalidParameterError(f"Expected {self.num_states} amplitudes, got {len(amplitudes)}")
        
        # Normalize amplitudes
        norm = np.linalg.norm(amplitudes)
        if norm == 0:
            raise InvalidParameterError("Amplitudes cannot all be zero")
        
        normalized_amplitudes = amplitudes / norm
        
        # Create quantum circuit
        circuit = QuantumCircuit(self.num_qubits)
        
        # Use Qiskit's state preparation
        circuit.initialize(normalized_amplitudes, range(self.num_qubits))
        
        self._circuit = circuit
        self._prepared_amplitudes = normalized_amplitudes
        
        return circuit
    
    def get_prepared_amplitudes(self) -> Optional[np.ndarray]:
        """Get the prepared amplitudes."""
        return self._prepared_amplitudes.copy() if self._prepared_amplitudes is not None else None
    
    def get_prepared_probabilities(self) -> Optional[np.ndarray]:
        """Get the prepared probabilities."""
        if self._prepared_amplitudes is not None:
            return np.abs(self._prepared_amplitudes) ** 2
        return None


class UniformStatePreparation(StatePreparationCircuit):
    """Uniform superposition state preparation."""
    
    def __init__(self, num_qubits: int):
        """Initialize uniform state preparation."""
        super().__init__(num_qubits)
    
    def create_uniform_superposition(self) -> QuantumCircuit:
        """
        Create uniform superposition state.
        
        Returns:
            Quantum circuit creating |+⟩^⊗n state
        """
        circuit = QuantumCircuit(self.num_qubits)
        
        # Apply Hadamard gates to all qubits
        for qubit in range(self.num_qubits):
            circuit.h(qubit)
        
        # Set prepared amplitudes
        self._prepared_amplitudes = np.ones(self.num_states) / np.sqrt(self.num_states)
        self._circuit = circuit
        
        return circuit


class DistributionStatePreparation(StatePreparationCircuit):
    """State preparation for probability distributions."""
    
    def __init__(self, num_qubits: int):
        """Initialize distribution state preparation."""
        super().__init__(num_qubits)
    
    def prepare_distribution(self, 
                           probabilities: np.ndarray,
                           method: str = "amplitude_encoding") -> QuantumCircuit:
        """
        Prepare quantum state encoding probability distribution.
        
        Args:
            probabilities: Probability distribution to encode
            method: Encoding method ('amplitude_encoding' or 'angle_encoding')
            
        Returns:
            Quantum circuit
        """
        if len(probabilities) > self.num_states:
            raise InvalidParameterError(f"Too many probabilities for {self.num_qubits} qubits")
        
        # Pad probabilities if needed
        if len(probabilities) < self.num_states:
            padded_probs = np.zeros(self.num_states)
            padded_probs[:len(probabilities)] = probabilities
            probabilities = padded_probs
        
        # Normalize probabilities
        probabilities = probabilities / np.sum(probabilities)
        
        if method == "amplitude_encoding":
            return self._amplitude_encoding(probabilities)
        elif method == "angle_encoding":
            return self._angle_encoding(probabilities)
        else:
            raise InvalidParameterError("Invalid encoding method")
    
    def _amplitude_encoding(self, probabilities: np.ndarray) -> QuantumCircuit:
        """Encode probabilities in quantum amplitudes."""
        # Convert probabilities to amplitudes
        amplitudes = np.sqrt(probabilities)
        
        return self.prepare_state(amplitudes)
    
    def _angle_encoding(self, probabilities: np.ndarray) -> QuantumCircuit:
        """Encode probabilities using rotation angles."""
        circuit = QuantumCircuit(self.num_qubits)
        
        # Recursive angle encoding (simplified tree structure)
        self._recursive_angle_encoding(circuit, probabilities, list(range(self.num_qubits)), 0)
        
        self._circuit = circuit
        self._prepared_amplitudes = np.sqrt(probabilities)
        
        return circuit
    
    def _recursive_angle_encoding(self, 
                                circuit: QuantumCircuit,
                                probabilities: np.ndarray,
                                qubits: List[int],
                                depth: int) -> None:
        """Recursively encode probabilities using controlled rotations."""
        if len(qubits) == 0 or depth >= len(qubits):
            return
        
        # Split probabilities into two halves
        mid = len(probabilities) // 2
        left_probs = probabilities[:mid]
        right_probs = probabilities[mid:]
        
        # Calculate rotation angle
        left_sum = np.sum(left_probs)
        right_sum = np.sum(right_probs)
        total_sum = left_sum + right_sum
        
        if total_sum > 0:
            theta = 2 * np.arccos(np.sqrt(left_sum / total_sum))
            
            # Apply rotation
            if depth == 0:
                circuit.ry(theta, qubits[depth])
            else:
                # Apply controlled rotation
                circuit.cry(theta, qubits[depth-1], qubits[depth])
        
        # Recurse on sub-problems
        if len(qubits) > depth + 1:
            self._recursive_angle_encoding(circuit, left_probs, qubits, depth + 1)
            self._recursive_angle_encoding(circuit, right_probs, qubits, depth + 1)


class NormalDistributionPreparation(StatePreparationCircuit):
    """Quantum state preparation for normal distributions."""
    
    def __init__(self, num_qubits: int):
        """Initialize normal distribution preparation."""
        super().__init__(num_qubits)
    
    def prepare_normal_distribution(self, 
                                   mean: float = 0.0,
                                   std: float = 1.0,
                                   bounds: Tuple[float, float] = (-3, 3)) -> QuantumCircuit:
        """
        Prepare quantum state encoding normal distribution.
        
        Args:
            mean: Mean of the distribution
            std: Standard deviation
            bounds: (min, max) bounds for discretization
            
        Returns:
            Quantum circuit
        """
        # Discretize the normal distribution
        x_values = np.linspace(bounds[0], bounds[1], self.num_states)
        probabilities = stats.norm.pdf(x_values, loc=mean, scale=std)
        probabilities = probabilities / np.sum(probabilities)  # Normalize
        
        # Create distribution preparation circuit
        dist_prep = DistributionStatePreparation(self.num_qubits)
        circuit = dist_prep.prepare_distribution(probabilities)
        
        # Store prepared amplitudes
        self._prepared_amplitudes = dist_prep.get_prepared_amplitudes()
        self._circuit = circuit
        
        return circuit


class LogNormalDistributionPreparation(StatePreparationCircuit):
    """Quantum state preparation for log-normal distributions."""
    
    def __init__(self, num_qubits: int):
        """Initialize log-normal distribution preparation."""
        super().__init__(num_qubits)
    
    def prepare_lognormal_distribution(self,
                                     mu: float = 0.0,
                                     sigma: float = 1.0,
                                     bounds: Tuple[float, float] = (0.1, 10)) -> QuantumCircuit:
        """
        Prepare quantum state encoding log-normal distribution.
        
        Args:
            mu: Mean of underlying normal distribution
            sigma: Standard deviation of underlying normal
            bounds: (min, max) bounds for discretization
            
        Returns:
            Quantum circuit
        """
        # Discretize the log-normal distribution
        x_values = np.linspace(bounds[0], bounds[1], self.num_states)
        probabilities = stats.lognorm.pdf(x_values, s=sigma, scale=np.exp(mu))
        probabilities = probabilities / np.sum(probabilities)
        
        # Create distribution preparation circuit
        dist_prep = DistributionStatePreparation(self.num_qubits)
        circuit = dist_prep.prepare_distribution(probabilities)
        
        self._prepared_amplitudes = dist_prep.get_prepared_amplitudes()
        self._circuit = circuit
        
        return circuit


class MultiVariateStatePreparation:
    """State preparation for multivariate distributions."""
    
    def __init__(self, qubits_per_variable: List[int]):
        """
        Initialize multivariate state preparation.
        
        Args:
            qubits_per_variable: Number of qubits for each variable
        """
        self.qubits_per_variable = qubits_per_variable
        self.total_qubits = sum(qubits_per_variable)
        self.num_variables = len(qubits_per_variable)
    
    def prepare_independent_distributions(self,
                                        distributions: List[np.ndarray]) -> QuantumCircuit:
        """
        Prepare independent multivariate distribution.
        
        Args:
            distributions: List of probability distributions for each variable
            
        Returns:
            Quantum circuit
        """
        if len(distributions) != self.num_variables:
            raise InvalidParameterError("Number of distributions must match number of variables")
        
        circuit = QuantumCircuit(self.total_qubits)
        qubit_offset = 0
        
        # Prepare each variable independently
        for i, (distribution, n_qubits) in enumerate(zip(distributions, self.qubits_per_variable)):
            # Create sub-circuit for this variable
            var_prep = DistributionStatePreparation(n_qubits)
            var_circuit = var_prep.prepare_distribution(distribution)
            
            # Add to main circuit
            circuit.compose(var_circuit, qubits=range(qubit_offset, qubit_offset + n_qubits), inplace=True)
            qubit_offset += n_qubits
        
        return circuit
    
    def prepare_correlated_distributions(self,
                                       distributions: List[np.ndarray],
                                       correlation_matrix: np.ndarray) -> QuantumCircuit:
        """
        Prepare correlated multivariate distribution using copula approach.
        
        Args:
            distributions: List of marginal distributions
            correlation_matrix: Correlation matrix
            
        Returns:
            Quantum circuit
        """
        # This is a simplified implementation
        # Full correlated distribution preparation is complex
        
        # For now, prepare independent distributions
        # In practice, would use copula-based methods or variational circuits
        circuit = self.prepare_independent_distributions(distributions)
        
        # Add correlation-inducing gates (simplified)
        self._add_correlation_gates(circuit, correlation_matrix)
        
        return circuit
    
    def _add_correlation_gates(self, 
                             circuit: QuantumCircuit,
                             correlation_matrix: np.ndarray) -> None:
        """Add gates to introduce correlations between variables."""
        # Simplified correlation introduction using controlled rotations
        
        qubit_ranges = []
        offset = 0
        for n_qubits in self.qubits_per_variable:
            qubit_ranges.append((offset, offset + n_qubits))
            offset += n_qubits
        
        # Add correlation gates between variable pairs
        for i in range(self.num_variables):
            for j in range(i + 1, self.num_variables):
                correlation = correlation_matrix[i, j]
                
                if abs(correlation) > 0.1:  # Only add gates for significant correlations
                    # Add controlled rotation based on correlation strength
                    angle = correlation * np.pi / 4  # Simple mapping
                    
                    control_qubit = qubit_ranges[i][0]  # First qubit of variable i
                    target_qubit = qubit_ranges[j][0]   # First qubit of variable j
                    
                    circuit.cry(angle, control_qubit, target_qubit)


class ParametricStatePreparation(StatePreparationCircuit):
    """Parametric state preparation for variational algorithms."""
    
    def __init__(self, num_qubits: int, num_parameters: int):
        """
        Initialize parametric state preparation.
        
        Args:
            num_qubits: Number of qubits
            num_parameters: Number of parameters
        """
        super().__init__(num_qubits)
        self.num_parameters = num_parameters
        self.parameters = ParameterVector('θ', num_parameters)
    
    def create_parametric_circuit(self, 
                                 layers: int = 1,
                                 entanglement: str = "circular") -> QuantumCircuit:
        """
        Create parametric quantum circuit.
        
        Args:
            layers: Number of layers
            entanglement: Entanglement pattern ('circular', 'linear', 'full')
            
        Returns:
            Parametric quantum circuit
        """
        circuit = QuantumCircuit(self.num_qubits)
        param_index = 0
        
        for layer in range(layers):
            # Rotation layer
            for qubit in range(self.num_qubits):
                if param_index < len(self.parameters):
                    circuit.ry(self.parameters[param_index], qubit)
                    param_index += 1
                if param_index < len(self.parameters):
                    circuit.rz(self.parameters[param_index], qubit)
                    param_index += 1
            
            # Entanglement layer
            if entanglement == "circular":
                for qubit in range(self.num_qubits):
                    circuit.cx(qubit, (qubit + 1) % self.num_qubits)
            elif entanglement == "linear":
                for qubit in range(self.num_qubits - 1):
                    circuit.cx(qubit, qubit + 1)
            elif entanglement == "full":
                for i in range(self.num_qubits):
                    for j in range(i + 1, self.num_qubits):
                        circuit.cx(i, j)
        
        self._circuit = circuit
        return circuit
    
    def bind_parameters(self, parameter_values: np.ndarray) -> QuantumCircuit:
        """
        Bind parameter values to create concrete circuit.
        
        Args:
            parameter_values: Parameter values
            
        Returns:
            Concrete quantum circuit
        """
        if self._circuit is None:
            raise ValueError("Must create parametric circuit first")
        
        if len(parameter_values) != len(self.parameters):
            raise InvalidParameterError("Parameter count mismatch")
        
        param_dict = {param: value for param, value in zip(self.parameters, parameter_values)}
        return self._circuit.bind_parameters(param_dict)


# Utility functions
def prepare_uniform_superposition(num_qubits: int) -> QuantumCircuit:
    """Create uniform superposition state."""
    prep = UniformStatePreparation(num_qubits)
    return prep.create_uniform_superposition()


def prepare_probability_distribution(probabilities: np.ndarray,
                                   num_qubits: Optional[int] = None) -> QuantumCircuit:
    """
    Prepare quantum state encoding probability distribution.
    
    Args:
        probabilities: Probability distribution
        num_qubits: Number of qubits (auto-determined if None)
        
    Returns:
        Quantum circuit
    """
    if num_qubits is None:
        num_qubits = int(np.ceil(np.log2(len(probabilities))))
    
    prep = DistributionStatePreparation(num_qubits)
    return prep.prepare_distribution(probabilities)


def prepare_normal_distribution(mean: float = 0.0,
                               std: float = 1.0,
                               num_qubits: int = 3,
                               bounds: Tuple[float, float] = (-3, 3)) -> QuantumCircuit:
    """Prepare normal distribution state."""
    prep = NormalDistributionPreparation(num_qubits)
    return prep.prepare_normal_distribution(mean, std, bounds)


@validate_input
def prepare_returns_distribution(returns: Returns,
                               asset: str,
                               num_qubits: int = 3,
                               distribution_type: str = "empirical") -> QuantumCircuit:
    """
    Prepare quantum state from return data.
    
    Args:
        returns: Return data
        asset: Asset to use
        num_qubits: Number of qubits
        distribution_type: Type of distribution fitting
        
    Returns:
        Quantum circuit
    """
    if asset not in returns.columns:
        raise InvalidParameterError(f"Asset {asset} not found in returns")
    
    asset_returns = returns[asset].dropna()
    
    if len(asset_returns) < 50:
        warnings.warn("Limited data for distribution fitting")
    
    if distribution_type == "empirical":
        # Use empirical distribution
        hist, bin_edges = np.histogram(asset_returns, bins=2**num_qubits, density=True)
        probabilities = hist / np.sum(hist)
        
    elif distribution_type == "normal":
        # Fit normal distribution
        mean = asset_returns.mean()
        std = asset_returns.std()
        
        prep = NormalDistributionPreparation(num_qubits)
        return prep.prepare_normal_distribution(mean, std)
        
    elif distribution_type == "lognormal":
        # Fit log-normal distribution (for positive returns)
        positive_returns = asset_returns[asset_returns > 0]
        if len(positive_returns) == 0:
            raise ValueError("No positive returns for log-normal fitting")
        
        sigma = np.std(np.log(positive_returns))
        mu = np.mean(np.log(positive_returns))
        
        prep = LogNormalDistributionPreparation(num_qubits)
        return prep.prepare_lognormal_distribution(mu, sigma)
        
    else:
        raise InvalidParameterError("Invalid distribution type")
    
    # Create distribution preparation circuit
    prep = DistributionStatePreparation(num_qubits)
    return prep.prepare_distribution(probabilities)


def create_entangled_state(num_qubits: int, entanglement_type: str = "ghz") -> QuantumCircuit:
    """
    Create entangled quantum state.
    
    Args:
        num_qubits: Number of qubits
        entanglement_type: Type of entanglement ('ghz', 'w', 'bell')
        
    Returns:
        Quantum circuit creating entangled state
    """
    circuit = QuantumCircuit(num_qubits)
    
    if entanglement_type == "ghz":
        # GHZ state: (|00...0⟩ + |11...1⟩)/√2
        circuit.h(0)
        for i in range(1, num_qubits):
            circuit.cx(0, i)
            
    elif entanglement_type == "w":
        # W state: (|100...0⟩ + |010...0⟩ + ... + |000...1⟩)/√n
        # Simplified W state preparation
        angle = np.arccos(np.sqrt(1/num_qubits))
        circuit.ry(2*angle, 0)
        
        for i in range(1, num_qubits):
            angle = np.arccos(np.sqrt(1/(num_qubits-i)))
            circuit.cry(2*angle, 0, i)
            
    elif entanglement_type == "bell" and num_qubits == 2:
        # Bell state: (|00⟩ + |11⟩)/√2
        circuit.h(0)
        circuit.cx(0, 1)
        
    else:
        raise InvalidParameterError(f"Invalid entanglement type: {entanglement_type}")
    
    return circuit
