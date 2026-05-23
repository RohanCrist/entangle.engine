"""Quantum uncertainty modeling for financial applications."""

from abc import ABC, abstractmethod
from typing import Union, Optional, List, Dict, Any, Tuple, Callable
import numpy as np
from dataclasses import dataclass
from scipy import stats

from .base import QuantumProcessor, QuantumCircuitSpec
from ....core.types import Returns
from ....core.exceptions import QuantumExecutionError, InvalidParameterError


@dataclass
class UncertaintyDistribution:
    """Container for uncertainty distribution parameters."""
    
    distribution_type: str  # 'normal', 'log_normal', 'uniform', 'custom'
    parameters: Dict[str, float]
    bounds: Tuple[float, float]
    num_qubits: int
    discretization_method: str = 'linear'
    
    def validate(self) -> bool:
        """Validate distribution parameters."""
        if self.num_qubits <= 0:
            return False
        
        if self.bounds[0] >= self.bounds[1]:
            return False
        
        required_params = {
            'normal': ['mean', 'std'],
            'log_normal': ['mu', 'sigma'],
            'uniform': ['low', 'high'],
            'exponential': ['rate']
        }
        
        if self.distribution_type in required_params:
            return all(param in self.parameters for param in required_params[self.distribution_type])
        
        return True


@dataclass
class UncertaintyModelResult:
    """Result from quantum uncertainty modeling."""
    
    amplitudes: np.ndarray
    probabilities: np.ndarray
    values: np.ndarray
    num_qubits: int
    fidelity: Optional[float] = None
    encoding_error: Optional[float] = None
    success: bool = True
    metadata: Optional[Dict[str, Any]] = None


class QuantumUncertaintyModel(ABC):
    """Abstract base class for quantum uncertainty models."""
    
    def __init__(self, num_qubits: int):
        """
        Initialize uncertainty model.
        
        Args:
            num_qubits: Number of qubits for encoding
        """
        self.num_qubits = num_qubits
        self.num_states = 2 ** num_qubits
        
    @abstractmethod
    def encode_distribution(self, 
                          distribution: UncertaintyDistribution) -> UncertaintyModelResult:
        """
        Encode probability distribution into quantum amplitudes.
        
        Args:
            distribution: Distribution to encode
            
        Returns:
            Encoding result with amplitudes and metadata
        """
        pass
    
    @abstractmethod
    def prepare_circuit(self, 
                       distribution: UncertaintyDistribution) -> Any:
        """
        Prepare quantum circuit for the uncertainty model.
        
        Args:
            distribution: Distribution to encode
            
        Returns:
            Quantum circuit
        """
        pass
    
    def discretize_distribution(self, 
                              distribution: UncertaintyDistribution) -> Tuple[np.ndarray, np.ndarray]:
        """
        Discretize continuous distribution for quantum encoding.
        
        Args:
            distribution: Distribution to discretize
            
        Returns:
            Tuple of (values, probabilities)
        """
        lower, upper = distribution.bounds
        
        if distribution.discretization_method == 'linear':
            values = np.linspace(lower, upper, self.num_states)
        elif distribution.discretization_method == 'chebyshev':
            # Chebyshev nodes for better approximation
            k = np.arange(1, self.num_states + 1)
            values = 0.5 * (lower + upper) + 0.5 * (upper - lower) * np.cos(
                (2 * k - 1) * np.pi / (2 * self.num_states)
            )
            values = np.sort(values)
        else:
            raise InvalidParameterError(f"Unknown discretization method: {distribution.discretization_method}")
        
        # Calculate probabilities
        probabilities = self._calculate_probabilities(values, distribution)
        
        # Normalize probabilities
        probabilities = probabilities / np.sum(probabilities)
        
        return values, probabilities
    
    def _calculate_probabilities(self, 
                               values: np.ndarray,
                               distribution: UncertaintyDistribution) -> np.ndarray:
        """Calculate probabilities for discretized values."""
        if distribution.distribution_type == 'normal':
            mean = distribution.parameters['mean']
            std = distribution.parameters['std']
            probabilities = stats.norm.pdf(values, loc=mean, scale=std)
            
        elif distribution.distribution_type == 'log_normal':
            mu = distribution.parameters['mu']
            sigma = distribution.parameters['sigma']
            probabilities = stats.lognorm.pdf(values, s=sigma, scale=np.exp(mu))
            
        elif distribution.distribution_type == 'uniform':
            low = distribution.parameters['low']
            high = distribution.parameters['high']
            probabilities = stats.uniform.pdf(values, loc=low, scale=high-low)
            
        elif distribution.distribution_type == 'exponential':
            rate = distribution.parameters['rate']
            # Shift to handle bounds
            shifted_values = np.maximum(values - distribution.bounds[0], 0)
            probabilities = stats.expon.pdf(shifted_values, scale=1/rate)
            
        else:
            raise InvalidParameterError(f"Unsupported distribution type: {distribution.distribution_type}")
        
        # Handle potential numerical issues
        probabilities = np.maximum(probabilities, 1e-10)
        
        return probabilities
    
    def calculate_encoding_fidelity(self, 
                                  encoded_probs: np.ndarray,
                                  target_probs: np.ndarray) -> float:
        """Calculate fidelity between encoded and target probabilities."""
        # Quantum state fidelity for probability distributions
        return np.sum(np.sqrt(encoded_probs * target_probs)) ** 2
    
    def estimate_encoding_error(self,
                               encoded_probs: np.ndarray,
                               target_probs: np.ndarray) -> float:
        """Estimate encoding error using total variation distance."""
        return 0.5 * np.sum(np.abs(encoded_probs - target_probs))


class AmplitudeEncodingModel(QuantumUncertaintyModel):
    """Uncertainty model using amplitude encoding."""
    
    def encode_distribution(self, distribution: UncertaintyDistribution) -> UncertaintyModelResult:
        """
        Encode distribution using amplitude encoding.
        
        Args:
            distribution: Distribution to encode
            
        Returns:
            Encoding result
        """
        # Discretize distribution
        values, target_probs = self.discretize_distribution(distribution)
        
        # Ensure we have the right number of states
        if len(target_probs) != self.num_states:
            raise ValueError(f"Expected {self.num_states} states, got {len(target_probs)}")
        
        # Calculate amplitudes (square root of probabilities)
        amplitudes = np.sqrt(target_probs)
        
        # Normalize amplitudes
        amplitude_norm = np.linalg.norm(amplitudes)
        if amplitude_norm > 0:
            amplitudes = amplitudes / amplitude_norm
        
        # Calculate actual probabilities from normalized amplitudes
        actual_probs = amplitudes ** 2
        
        # Calculate fidelity and error
        fidelity = self.calculate_encoding_fidelity(actual_probs, target_probs)
        encoding_error = self.estimate_encoding_error(actual_probs, target_probs)
        
        return UncertaintyModelResult(
            amplitudes=amplitudes,
            probabilities=actual_probs,
            values=values,
            num_qubits=self.num_qubits,
            fidelity=fidelity,
            encoding_error=encoding_error,
            success=True,
            metadata={
                'encoding_type': 'amplitude',
                'distribution_type': distribution.distribution_type,
                'distribution_parameters': distribution.parameters
            }
        )
    
    def prepare_circuit(self, distribution: UncertaintyDistribution) -> Any:
        """Prepare quantum circuit for amplitude encoding."""
        # This would return a quantum circuit that prepares the amplitude-encoded state
        # Implementation depends on the quantum computing framework (Qiskit, Cirq, etc.)
        
        # For now, return the encoding specification
        encoding_result = self.encode_distribution(distribution)
        
        return {
            'type': 'amplitude_encoding',
            'amplitudes': encoding_result.amplitudes,
            'num_qubits': self.num_qubits,
            'encoding_method': 'state_preparation'
        }


class AngleEncodingModel(QuantumUncertaintyModel):
    """Uncertainty model using angle encoding."""
    
    def __init__(self, num_qubits: int, encoding_layers: int = 1):
        """
        Initialize angle encoding model.
        
        Args:
            num_qubits: Number of qubits
            encoding_layers: Number of encoding layers
        """
        super().__init__(num_qubits)
        self.encoding_layers = encoding_layers
    
    def encode_distribution(self, distribution: UncertaintyDistribution) -> UncertaintyModelResult:
        """
        Encode distribution using angle encoding.
        
        Args:
            distribution: Distribution to encode
            
        Returns:
            Encoding result
        """
        # Discretize distribution
        values, target_probs = self.discretize_distribution(distribution)
        
        # For angle encoding, we encode parameters in rotation angles
        # This is a simplified approach - full implementation would optimize angles
        
        # Map probabilities to angles (simple mapping)
        max_prob = np.max(target_probs)
        angles = np.arcsin(np.sqrt(target_probs / max_prob)) if max_prob > 0 else np.zeros_like(target_probs)
        
        # Calculate resulting amplitudes from angles
        amplitudes = np.sin(angles) * np.sqrt(max_prob)
        
        # Normalize
        amplitude_norm = np.linalg.norm(amplitudes)
        if amplitude_norm > 0:
            amplitudes = amplitudes / amplitude_norm
        
        actual_probs = amplitudes ** 2
        
        fidelity = self.calculate_encoding_fidelity(actual_probs, target_probs)
        encoding_error = self.estimate_encoding_error(actual_probs, target_probs)
        
        return UncertaintyModelResult(
            amplitudes=amplitudes,
            probabilities=actual_probs,
            values=values,
            num_qubits=self.num_qubits,
            fidelity=fidelity,
            encoding_error=encoding_error,
            success=True,
            metadata={
                'encoding_type': 'angle',
                'angles': angles,
                'encoding_layers': self.encoding_layers
            }
        )
    
    def prepare_circuit(self, distribution: UncertaintyDistribution) -> Any:
        """Prepare quantum circuit for angle encoding."""
        encoding_result = self.encode_distribution(distribution)
        angles = encoding_result.metadata['angles']
        
        return {
            'type': 'angle_encoding',
            'angles': angles,
            'num_qubits': self.num_qubits,
            'encoding_layers': self.encoding_layers
        }


class MultiVariateUncertaintyModel:
    """Uncertainty model for multivariate distributions."""
    
    def __init__(self, 
                 individual_models: List[QuantumUncertaintyModel],
                 correlation_model: Optional[str] = None):
        """
        Initialize multivariate uncertainty model.
        
        Args:
            individual_models: List of individual uncertainty models
            correlation_model: Method for modeling correlations ('product', 'copula')
        """
        self.individual_models = individual_models
        self.correlation_model = correlation_model or 'product'
        self.total_qubits = sum(model.num_qubits for model in individual_models)
    
    def encode_joint_distribution(self, 
                                 distributions: List[UncertaintyDistribution],
                                 correlation_matrix: Optional[np.ndarray] = None) -> UncertaintyModelResult:
        """
        Encode joint distribution.
        
        Args:
            distributions: List of individual distributions
            correlation_matrix: Correlation matrix (if applicable)
            
        Returns:
            Joint encoding result
        """
        if len(distributions) != len(self.individual_models):
            raise ValueError("Number of distributions must match number of models")
        
        # Encode individual distributions
        individual_results = []
        for model, dist in zip(self.individual_models, distributions):
            result = model.encode_distribution(dist)
            individual_results.append(result)
        
        if self.correlation_model == 'product':
            # Independent case - tensor product
            joint_amplitudes = self._compute_product_amplitudes(individual_results)
            joint_values = self._compute_product_values(individual_results)
            
        elif self.correlation_model == 'copula':
            # Correlated case using copula
            if correlation_matrix is None:
                raise ValueError("Correlation matrix required for copula model")
            joint_amplitudes, joint_values = self._compute_copula_amplitudes(
                individual_results, correlation_matrix
            )
        else:
            raise InvalidParameterError(f"Unknown correlation model: {self.correlation_model}")
        
        joint_probabilities = joint_amplitudes ** 2
        
        return UncertaintyModelResult(
            amplitudes=joint_amplitudes,
            probabilities=joint_probabilities,
            values=joint_values,
            num_qubits=self.total_qubits,
            success=True,
            metadata={
                'correlation_model': self.correlation_model,
                'individual_results': len(individual_results)
            }
        )
    
    def _compute_product_amplitudes(self, individual_results: List[UncertaintyModelResult]) -> np.ndarray:
        """Compute tensor product of individual amplitudes."""
        joint_amplitudes = individual_results[0].amplitudes
        
        for result in individual_results[1:]:
            joint_amplitudes = np.kron(joint_amplitudes, result.amplitudes)
        
        return joint_amplitudes
    
    def _compute_product_values(self, individual_results: List[UncertaintyModelResult]) -> np.ndarray:
        """Compute tensor product of individual values."""
        # Create meshgrid of all value combinations
        value_grids = np.meshgrid(*[result.values for result in individual_results], indexing='ij')
        
        # Flatten and stack to get all combinations
        joint_values = np.column_stack([grid.flatten() for grid in value_grids])
        
        return joint_values
    
    def _compute_copula_amplitudes(self, 
                                 individual_results: List[UncertaintyModelResult],
                                 correlation_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute amplitudes with correlation structure."""
        # Simplified copula implementation
        # Full implementation would use proper copula methods
        
        # For now, apply correlation to the product state
        joint_amplitudes = self._compute_product_amplitudes(individual_results)
        joint_values = self._compute_product_values(individual_results)
        
        # Apply correlation adjustment (simplified)
        # This would be more sophisticated in a full implementation
        correlation_factor = np.exp(-0.1 * np.trace(correlation_matrix))
        adjusted_amplitudes = joint_amplitudes * correlation_factor
        
        # Renormalize
        norm = np.linalg.norm(adjusted_amplitudes)
        if norm > 0:
            adjusted_amplitudes = adjusted_amplitudes / norm
        
        return adjusted_amplitudes, joint_values


# Utility functions for uncertainty modeling
def create_normal_uncertainty(mean: float, 
                            std: float,
                            bounds: Tuple[float, float],
                            num_qubits: int) -> UncertaintyDistribution:
    """Create normal uncertainty distribution."""
    return UncertaintyDistribution(
        distribution_type='normal',
        parameters={'mean': mean, 'std': std},
        bounds=bounds,
        num_qubits=num_qubits
    )


def create_lognormal_uncertainty(mu: float,
                               sigma: float, 
                               bounds: Tuple[float, float],
                               num_qubits: int) -> UncertaintyDistribution:
    """Create log-normal uncertainty distribution."""
    return UncertaintyDistribution(
        distribution_type='log_normal',
        parameters={'mu': mu, 'sigma': sigma},
        bounds=bounds,
        num_qubits=num_qubits
    )


def returns_to_uncertainty_distribution(returns: Returns,
                                       asset: str,
                                       num_qubits: int,
                                       distribution_type: str = 'normal') -> UncertaintyDistribution:
    """Convert return data to uncertainty distribution."""
    asset_returns = returns[asset].dropna()
    
    if distribution_type == 'normal':
        mean = asset_returns.mean()
        std = asset_returns.std()
        
        # Set bounds to cover 99.9% of distribution
        lower = mean - 4 * std
        upper = mean + 4 * std
        
        return create_normal_uncertainty(mean, std, (lower, upper), num_qubits)
        
    elif distribution_type == 'log_normal':
        # Fit log-normal to positive returns
        positive_returns = asset_returns[asset_returns > 0]
        if len(positive_returns) == 0:
            raise ValueError("No positive returns for log-normal fitting")
        
        # Fit log-normal parameters
        sigma = np.std(np.log(positive_returns))
        mu = np.mean(np.log(positive_returns))
        
        lower = positive_returns.min()
        upper = positive_returns.max()
        
        return create_lognormal_uncertainty(mu, sigma, (lower, upper), num_qubits)
        
    else:
        raise InvalidParameterError(f"Unsupported distribution type: {distribution_type}")


def optimize_encoding_qubits(target_error: float,
                           distribution: UncertaintyDistribution,
                           max_qubits: int = 10) -> int:
    """Find optimal number of qubits for target encoding error."""
    best_qubits = 1
    best_error = float('inf')
    
    for num_qubits in range(1, max_qubits + 1):
        # Create model with this number of qubits
        model = AmplitudeEncodingModel(num_qubits)
        
        # Update distribution
        test_dist = UncertaintyDistribution(
            distribution_type=distribution.distribution_type,
            parameters=distribution.parameters,
            bounds=distribution.bounds,
            num_qubits=num_qubits,
            discretization_method=distribution.discretization_method
        )
        
        try:
            result = model.encode_distribution(test_dist)
            error = result.encoding_error or float('inf')
            
            if error < target_error:
                return num_qubits
            
            if error < best_error:
                best_error = error
                best_qubits = num_qubits
                
        except Exception:
            continue
    
    return best_qubits
