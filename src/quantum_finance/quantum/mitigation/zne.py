"""Zero-Noise Extrapolation (ZNE) for quantum error mitigation."""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple, Callable, Any
from dataclasses import dataclass
from scipy.optimize import curve_fit
from abc import ABC, abstractmethod

from qiskit import QuantumCircuit
from qiskit.transpiler.passes import Unroller
from qiskit.transpiler import PassManager

from ..primitives.estimator_impl import QiskitEstimatorImpl
from ..interfaces.estimator import EstimationResult, Observable
from ....core.exceptions import QuantumExecutionError, InvalidParameterError
from ....core.utils import timing_decorator

logger = logging.getLogger(__name__)


@dataclass
class ZNEResult:
    """Result from Zero-Noise Extrapolation."""
    
    extrapolated_value: float
    noise_scaled_values: List[float]
    noise_factors: List[float]
    fit_parameters: Dict[str, float]
    extrapolation_error: Optional[float]
    fit_quality: Dict[str, float]
    success: bool
    metadata: Dict[str, Any] = None


class NoiseAmplifier(ABC):
    """Abstract base class for noise amplification methods."""
    
    @abstractmethod
    def amplify_noise(self, circuit: QuantumCircuit, scale_factor: float) -> QuantumCircuit:
        """Amplify noise in circuit by given scale factor."""
        pass
    
    @abstractmethod
    def get_effective_noise_factor(self, scale_factor: float) -> float:
        """Get effective noise scaling factor."""
        pass


class FoldingAmplifier(NoiseAmplifier):
    """Noise amplification via gate folding (G -> G G† G)."""
    
    def __init__(self, folding_method: str = "global"):
        """
        Initialize folding amplifier.
        
        Args:
            folding_method: 'global' or 'local' folding
        """
        self.folding_method = folding_method
    
    def amplify_noise(self, circuit: QuantumCircuit, scale_factor: float) -> QuantumCircuit:
        """
        Amplify noise by folding gates.
        
        Args:
            circuit: Original circuit
            scale_factor: Noise scale factor (must be odd: 1, 3, 5, ...)
            
        Returns:
            Circuit with folded gates
        """
        if not isinstance(scale_factor, int) or scale_factor % 2 == 0 or scale_factor < 1:
            raise InvalidParameterError("Scale factor must be odd positive integer")
        
        if scale_factor == 1:
            return circuit.copy()
        
        folded_circuit = QuantumCircuit(circuit.num_qubits, circuit.num_clbits)
        
        # Copy original circuit
        folded_circuit = folded_circuit.compose(circuit)
        
        # Add folding layers
        num_folds = (scale_factor - 1) // 2
        
        for _ in range(num_folds):
            # Add inverse of circuit
            inverse_circuit = circuit.inverse()
            folded_circuit = folded_circuit.compose(inverse_circuit)
            
            # Add original circuit again
            folded_circuit = folded_circuit.compose(circuit)
        
        return folded_circuit
    
    def get_effective_noise_factor(self, scale_factor: float) -> float:
        """For folding, effective noise scales linearly with fold factor."""
        return float(scale_factor)


class ParameterNoiseAmplifier(NoiseAmplifier):
    """Noise amplification by scaling rotation angles."""
    
    def __init__(self, scaling_method: str = "multiplicative"):
        """
        Initialize parameter noise amplifier.
        
        Args:
            scaling_method: 'multiplicative' or 'additive'
        """
        self.scaling_method = scaling_method
    
    def amplify_noise(self, circuit: QuantumCircuit, scale_factor: float) -> QuantumCircuit:
        """
        Amplify noise by scaling parametric gates.
        
        Args:
            circuit: Parametric circuit
            scale_factor: Noise scale factor
            
        Returns:
            Circuit with scaled parameters
        """
        if scale_factor <= 0:
            raise InvalidParameterError("Scale factor must be positive")
        
        scaled_circuit = circuit.copy()
        
        # Scale all rotation gate parameters
        for instruction in scaled_circuit.data:
            if instruction.operation.name in ['rx', 'ry', 'rz', 'u1', 'u2', 'u3']:
                if hasattr(instruction.operation, 'params'):
                    new_params = []
                    for param in instruction.operation.params:
                        if isinstance(param, (int, float)):
                            if self.scaling_method == "multiplicative":
                                new_params.append(param * scale_factor)
                            else:  # additive
                                new_params.append(param + (scale_factor - 1) * np.pi / 4)
                        else:
                            new_params.append(param)  # Keep parametric gates unchanged
                    instruction.operation.params = new_params
        
        return scaled_circuit
    
    def get_effective_noise_factor(self, scale_factor: float) -> float:
        """Effective noise scaling depends on method."""
        if self.scaling_method == "multiplicative":
            return scale_factor
        else:
            return 1.0 + (scale_factor - 1) * 0.5  # Simplified scaling


class ExtrapolationModel(ABC):
    """Abstract base class for extrapolation models."""
    
    @abstractmethod
    def fit(self, noise_factors: np.ndarray, values: np.ndarray) -> Dict[str, float]:
        """Fit model to noise-scaled data."""
        pass
    
    @abstractmethod
    def extrapolate(self, fit_params: Dict[str, float]) -> float:
        """Extrapolate to zero noise."""
        pass
    
    @abstractmethod
    def model_name(self) -> str:
        """Get model name."""
        pass


class ExponentialModel(ExtrapolationModel):
    """Exponential extrapolation model: f(x) = A + B * exp(-C * x)."""
    
    def fit(self, noise_factors: np.ndarray, values: np.ndarray) -> Dict[str, float]:
        """Fit exponential model."""
        def exponential_func(x, A, B, C):
            return A + B * np.exp(-C * x)
        
        try:
            # Initial guess
            p0 = [values[-1], values[0] - values[-1], 1.0]
            
            popt, pcov = curve_fit(
                exponential_func, 
                noise_factors, 
                values,
                p0=p0,
                maxfev=5000
            )
            
            # Calculate fit quality
            y_pred = exponential_func(noise_factors, *popt)
            r_squared = 1 - np.sum((values - y_pred)**2) / np.sum((values - np.mean(values))**2)
            
            return {
                'A': popt[0],
                'B': popt[1], 
                'C': popt[2],
                'r_squared': r_squared,
                'covariance': pcov.tolist()
            }
            
        except Exception as e:
            logger.warning(f"Exponential fit failed: {e}")
            return {'A': values[0], 'B': 0.0, 'C': 0.0, 'r_squared': 0.0}
    
    def extrapolate(self, fit_params: Dict[str, float]) -> float:
        """Extrapolate exponential model to zero noise."""
        return fit_params['A'] + fit_params['B']
    
    def model_name(self) -> str:
        return "exponential"


class PolynomialModel(ExtrapolationModel):
    """Polynomial extrapolation model."""
    
    def __init__(self, degree: int = 2):
        """Initialize polynomial model."""
        self.degree = degree
    
    def fit(self, noise_factors: np.ndarray, values: np.ndarray) -> Dict[str, float]:
        """Fit polynomial model."""
        try:
            coeffs = np.polyfit(noise_factors, values, self.degree)
            
            # Calculate R-squared
            y_pred = np.polyval(coeffs, noise_factors)
            r_squared = 1 - np.sum((values - y_pred)**2) / np.sum((values - np.mean(values))**2)
            
            fit_params = {f'coeff_{i}': coeffs[i] for i in range(len(coeffs))}
            fit_params['r_squared'] = r_squared
            fit_params['degree'] = self.degree
            
            return fit_params
            
        except Exception as e:
            logger.warning(f"Polynomial fit failed: {e}")
            return {f'coeff_{i}': 0.0 for i in range(self.degree + 1)}
    
    def extrapolate(self, fit_params: Dict[str, float]) -> float:
        """Extrapolate polynomial to zero noise."""
        degree = fit_params.get('degree', self.degree)
        coeffs = [fit_params.get(f'coeff_{i}', 0.0) for i in range(degree + 1)]
        return np.polyval(coeffs, 0.0)
    
    def model_name(self) -> str:
        return f"polynomial_degree_{self.degree}"


class LinearModel(ExtrapolationModel):
    """Linear extrapolation model: f(x) = A + B * x."""
    
    def fit(self, noise_factors: np.ndarray, values: np.ndarray) -> Dict[str, float]:
        """Fit linear model."""
        try:
            A, B = np.polyfit(noise_factors, values, 1)
            
            # Calculate R-squared
            y_pred = A * noise_factors + B
            r_squared = 1 - np.sum((values - y_pred)**2) / np.sum((values - np.mean(values))**2)
            
            return {'A': A, 'B': B, 'r_squared': r_squared}
            
        except Exception as e:
            logger.warning(f"Linear fit failed: {e}")
            return {'A': 0.0, 'B': values[0] if len(values) > 0 else 0.0, 'r_squared': 0.0}
    
    def extrapolate(self, fit_params: Dict[str, float]) -> float:
        """Extrapolate linear model to zero noise."""
        return fit_params['B']  # f(0) = A*0 + B = B
    
    def model_name(self) -> str:
        return "linear"


class ZeroNoiseExtrapolator:
    """Zero-Noise Extrapolation implementation."""
    
    def __init__(self,
                 estimator: Optional[QiskitEstimatorImpl] = None,
                 noise_amplifier: Optional[NoiseAmplifier] = None,
                 extrapolation_model: Optional[ExtrapolationModel] = None):
        """
        Initialize ZNE.
        
        Args:
            estimator: Quantum estimator
            noise_amplifier: Noise amplification method
            extrapolation_model: Extrapolation model
        """
        self.estimator = estimator or QiskitEstimatorImpl()
        self.noise_amplifier = noise_amplifier or FoldingAmplifier()
        self.extrapolation_model = extrapolation_model or ExponentialModel()
    
    @timing_decorator
    def mitigate_expectation(self,
                           circuit: QuantumCircuit,
                           observable: Observable,
                           noise_factors: List[float],
                           shots_per_factor: Optional[int] = None) -> ZNEResult:
        """
        Apply ZNE to expectation value estimation.
        
        Args:
            circuit: Quantum circuit
            observable: Observable to measure
            noise_factors: List of noise scaling factors
            shots_per_factor: Shots per noise factor
            
        Returns:
            ZNE result with extrapolated value
        """
        if not noise_factors:
            raise InvalidParameterError("Must provide noise factors")
        
        if 1.0 not in noise_factors:
            noise_factors = sorted([1.0] + list(noise_factors))
        
        logger.info(f"Running ZNE with noise factors: {noise_factors}")
        
        # Collect noise-scaled measurements
        noise_scaled_values = []
        effective_noise_factors = []
        
        for scale_factor in noise_factors:
            try:
                # Amplify noise in circuit
                noisy_circuit = self.noise_amplifier.amplify_noise(circuit, scale_factor)
                effective_factor = self.noise_amplifier.get_effective_noise_factor(scale_factor)
                
                # Measure expectation value
                if shots_per_factor:
                    result = self.estimator.estimate_expectation(
                        noisy_circuit, observable, shots_per_factor
                    )
                else:
                    result = self.estimator.estimate_expectation(noisy_circuit, observable)
                
                if result.success:
                    noise_scaled_values.append(result.expectation_value)
                    effective_noise_factors.append(effective_factor)
                    logger.debug(f"Scale factor {scale_factor}: expectation = {result.expectation_value:.6f}")
                else:
                    logger.warning(f"Measurement failed for scale factor {scale_factor}")
                    
            except Exception as e:
                logger.error(f"Error with scale factor {scale_factor}: {e}")
                continue
        
        if len(noise_scaled_values) < 2:
            return ZNEResult(
                extrapolated_value=noise_scaled_values[0] if noise_scaled_values else 0.0,
                noise_scaled_values=noise_scaled_values,
                noise_factors=effective_noise_factors,
                fit_parameters={},
                extrapolation_error=None,
                fit_quality={},
                success=False,
                metadata={'error': 'Insufficient data points for extrapolation'}
            )
        
        # Fit extrapolation model
        noise_array = np.array(effective_noise_factors)
        values_array = np.array(noise_scaled_values)
        
        fit_params = self.extrapolation_model.fit(noise_array, values_array)
        
        # Extrapolate to zero noise
        extrapolated_value = self.extrapolation_model.extrapolate(fit_params)
        
        # Estimate extrapolation uncertainty
        extrapolation_error = self._estimate_extrapolation_error(
            noise_array, values_array, fit_params
        )
        
        # Calculate fit quality metrics
        fit_quality = self._calculate_fit_quality(noise_array, values_array, fit_params)
        
        logger.info(f"ZNE complete. Extrapolated value: {extrapolated_value:.6f}")
        
        return ZNEResult(
            extrapolated_value=extrapolated_value,
            noise_scaled_values=noise_scaled_values,
            noise_factors=effective_noise_factors,
            fit_parameters=fit_params,
            extrapolation_error=extrapolation_error,
            fit_quality=fit_quality,
            success=True,
            metadata={
                'model': self.extrapolation_model.model_name(),
                'amplifier': type(self.noise_amplifier).__name__,
                'num_data_points': len(noise_scaled_values)
            }
        )
    
    def _estimate_extrapolation_error(self,
                                    noise_factors: np.ndarray,
                                    values: np.ndarray,
                                    fit_params: Dict[str, float]) -> Optional[float]:
        """Estimate uncertainty in extrapolated value."""
        try:
            # Use bootstrap resampling to estimate uncertainty
            n_bootstrap = 100
            extrapolated_values = []
            
            for _ in range(n_bootstrap):
                # Resample data points
                indices = np.random.choice(len(values), size=len(values), replace=True)
                boot_noise = noise_factors[indices]
                boot_values = values[indices]
                
                # Fit model to bootstrap sample
                boot_params = self.extrapolation_model.fit(boot_noise, boot_values)
                boot_extrapolated = self.extrapolation_model.extrapolate(boot_params)
                extrapolated_values.append(boot_extrapolated)
            
            # Return standard error
            return float(np.std(extrapolated_values))
            
        except Exception as e:
            logger.warning(f"Error estimating extrapolation uncertainty: {e}")
            return None
    
    def _calculate_fit_quality(self,
                             noise_factors: np.ndarray,
                             values: np.ndarray,
                             fit_params: Dict[str, float]) -> Dict[str, float]:
        """Calculate fit quality metrics."""
        try:
            r_squared = fit_params.get('r_squared', 0.0)
            
            # Calculate additional metrics
            if len(values) > 1:
                residual_std = np.std(values)
                mean_value = np.mean(values)
                cv = residual_std / abs(mean_value) if mean_value != 0 else float('inf')
            else:
                residual_std = 0.0
                cv = 0.0
            
            return {
                'r_squared': r_squared,
                'residual_std': residual_std,
                'coefficient_of_variation': cv,
                'num_points': len(values)
            }
            
        except Exception:
            return {'r_squared': 0.0}


class AdaptiveZNE(ZeroNoiseExtrapolator):
    """Adaptive ZNE with automatic noise factor selection."""
    
    def __init__(self, *args, **kwargs):
        """Initialize adaptive ZNE."""
        super().__init__(*args, **kwargs)
        self.convergence_threshold = 1e-3
        self.max_noise_factor = 10.0
    
    def adaptive_mitigate(self,
                         circuit: QuantumCircuit,
                         observable: Observable,
                         initial_factors: Optional[List[float]] = None,
                         max_iterations: int = 5) -> ZNEResult:
        """
        Adaptively select noise factors and perform ZNE.
        
        Args:
            circuit: Quantum circuit
            observable: Observable to measure
            initial_factors: Initial noise factors to try
            max_iterations: Maximum adaptation iterations
            
        Returns:
            ZNE result
        """
        if initial_factors is None:
            current_factors = [1.0, 3.0, 5.0]
        else:
            current_factors = list(initial_factors)
        
        best_result = None
        
        for iteration in range(max_iterations):
            logger.info(f"Adaptive ZNE iteration {iteration + 1}")
            
            # Perform ZNE with current factors
            result = self.mitigate_expectation(circuit, observable, current_factors)
            
            if not result.success:
                break
            
            # Check if we should continue
            if best_result is None:
                best_result = result
            else:
                # Compare with previous result
                value_diff = abs(result.extrapolated_value - best_result.extrapolated_value)
                relative_diff = value_diff / max(abs(best_result.extrapolated_value), 1e-10)
                
                if relative_diff < self.convergence_threshold:
                    logger.info(f"ZNE converged after {iteration + 1} iterations")
                    break
                
                # Update best result if fit quality improved
                if result.fit_quality.get('r_squared', 0) > best_result.fit_quality.get('r_squared', 0):
                    best_result = result
            
            # Adapt noise factors for next iteration
            current_factors = self._adapt_noise_factors(result, current_factors)
        
        return best_result or result
    
    def _adapt_noise_factors(self, 
                           result: ZNEResult,
                           current_factors: List[float]) -> List[float]:
        """Adapt noise factors based on current result."""
        # Simple adaptation strategy: add intermediate points or extend range
        max_factor = max(current_factors)
        
        if result.fit_quality.get('r_squared', 0) < 0.8:
            # Poor fit - add intermediate points
            new_factors = current_factors.copy()
            for i in range(len(current_factors) - 1):
                mid_point = (current_factors[i] + current_factors[i + 1]) / 2
                if mid_point not in new_factors:
                    new_factors.append(mid_point)
            
            return sorted(new_factors)
        
        elif max_factor < self.max_noise_factor:
            # Good fit - extend range
            next_factor = min(max_factor + 2, self.max_noise_factor)
            return current_factors + [next_factor]
        
        else:
            return current_factors


# Utility functions
def create_zne_mitigator(method: str = "folding",
                        model: str = "exponential",
                        **kwargs) -> ZeroNoiseExtrapolator:
    """
    Create ZNE mitigator with specified method and model.
    
    Args:
        method: Noise amplification method ('folding', 'parameter')
        model: Extrapolation model ('exponential', 'linear', 'polynomial')
        **kwargs: Additional parameters
        
    Returns:
        ZNE mitigator instance
    """
    # Create noise amplifier
    if method == "folding":
        amplifier = FoldingAmplifier(kwargs.get('folding_method', 'global'))
    elif method == "parameter":
        amplifier = ParameterNoiseAmplifier(kwargs.get('scaling_method', 'multiplicative'))
    else:
        raise InvalidParameterError(f"Unknown amplification method: {method}")
    
    # Create extrapolation model
    if model == "exponential":
        extrap_model = ExponentialModel()
    elif model == "linear":
        extrap_model = LinearModel()
    elif model == "polynomial":
        degree = kwargs.get('degree', 2)
        extrap_model = PolynomialModel(degree)
    else:
        raise InvalidParameterError(f"Unknown extrapolation model: {model}")
    
    # Create estimator if provided
    estimator = kwargs.get('estimator')
    
    return ZeroNoiseExtrapolator(estimator, amplifier, extrap_model)


def benchmark_zne_methods(circuit: QuantumCircuit,
                         observable: Observable,
                         noise_factors: List[float],
                         methods: List[str] = None) -> Dict[str, ZNEResult]:
    """
    Benchmark different ZNE methods on the same problem.
    
    Args:
        circuit: Test circuit
        observable: Observable to measure
        noise_factors: Noise scaling factors
        methods: List of method combinations to test
        
    Returns:
        Dictionary of results for each method
    """
    if methods is None:
        methods = [
            "folding_exponential",
            "folding_linear", 
            "folding_polynomial",
            "parameter_exponential"
        ]
    
    results = {}
    
    for method in methods:
        try:
            parts = method.split('_')
            amplification = parts[0]
            model = parts[1]
            
            mitigator = create_zne_mitigator(method=amplification, model=model)
            result = mitigator.mitigate_expectation(circuit, observable, noise_factors)
            results[method] = result
            
        except Exception as e:
            logger.error(f"Benchmark failed for method {method}: {e}")
    
    return results
