"""Quantum Amplitude Estimation algorithms for financial risk analysis."""

import numpy as np
from typing import List, Dict, Optional, Union, Tuple, Callable
import time
import logging
from dataclasses import dataclass

from qiskit import QuantumCircuit
from qiskit.algorithms import AmplitudeEstimation, IterativeAmplitudeEstimation
from qiskit.algorithms import EstimationProblem
from qiskit.circuit.library import GroverOperator

from ..primitives.sampler_impl import QiskitSamplerImpl
from ..primitives.estimator_impl import QiskitEstimatorImpl
from ..circuits.amplitude_estimation import (
    ClassicalAmplitudeEstimation,
    QuantumAmplitudeEstimation,
    IterativeAmplitudeEstimation as CustomIterativeAE
)
from ....core.exceptions import QuantumExecutionError, InvalidParameterError
from ....core.utils import timing_decorator

logger = logging.getLogger(__name__)


@dataclass
class AmplitudeEstimationResult:
    """Result from amplitude estimation algorithm."""
    
    estimated_value: float
    confidence_interval: Tuple[float, float]
    num_oracle_queries: int
    execution_time: float
    success: bool
    algorithm_type: str
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class QuantumAmplitudeEstimator:
    """Quantum amplitude estimation for financial applications."""
    
    def __init__(self, 
                 sampler: Optional[QiskitSamplerImpl] = None,
                 algorithm_type: str = "classical"):
        """
        Initialize quantum amplitude estimator.
        
        Args:
            sampler: Quantum sampler for circuit execution
            algorithm_type: Type of AE algorithm ('classical', 'quantum', 'iterative')
        """
        self.sampler = sampler or QiskitSamplerImpl()
        self.algorithm_type = algorithm_type
        
        # Algorithm instances
        self._classical_ae = None
        self._quantum_ae = None
        self._iterative_ae = None
        
    @timing_decorator
    def estimate_amplitude(self,
                          state_preparation: QuantumCircuit,
                          objective_function: Callable[[str], bool],
                          grover_operator: Optional[QuantumCircuit] = None,
                          **kwargs) -> AmplitudeEstimationResult:
        """
        Estimate amplitude using specified algorithm.
        
        Args:
            state_preparation: Circuit preparing the quantum state
            objective_function: Function defining success condition
            grover_operator: Grover operator for amplitude amplification
            **kwargs: Algorithm-specific parameters
            
        Returns:
            Amplitude estimation result
        """
        start_time = time.time()
        
        try:
            if self.algorithm_type == "classical":
                result = self._run_classical_ae(
                    state_preparation, objective_function, grover_operator, **kwargs
                )
            elif self.algorithm_type == "quantum":
                result = self._run_quantum_ae(
                    state_preparation, objective_function, grover_operator, **kwargs
                )
            elif self.algorithm_type == "iterative":
                result = self._run_iterative_ae(
                    state_preparation, objective_function, grover_operator, **kwargs
                )
            else:
                raise InvalidParameterError(f"Unknown algorithm type: {self.algorithm_type}")
            
            execution_time = time.time() - start_time
            result.execution_time = execution_time
            result.algorithm_type = self.algorithm_type
            
            return result
            
        except Exception as e:
            logger.error(f"Amplitude estimation failed: {e}")
            
            return AmplitudeEstimationResult(
                estimated_value=0.0,
                confidence_interval=(0.0, 1.0),
                num_oracle_queries=0,
                execution_time=time.time() - start_time,
                success=False,
                algorithm_type=self.algorithm_type,
                metadata={'error': str(e)}
            )
    
    def _run_classical_ae(self,
                         state_preparation: QuantumCircuit,
                         objective_function: Callable[[str], bool],
                         grover_operator: Optional[QuantumCircuit],
                         **kwargs) -> AmplitudeEstimationResult:
        """Run classical amplitude estimation."""
        max_power = kwargs.get('max_power', 3)
        shots = kwargs.get('shots', 1000)
        
        # Create classical AE instance
        objective_qubits = list(range(state_preparation.num_qubits))
        ae = ClassicalAmplitudeEstimation(
            state_preparation, grover_operator, objective_qubits, max_power
        )
        
        # Execute circuits for all powers
        circuits = ae.construct_all_circuits()
        measurement_results = []
        num_oracle_queries = 0
        
        for power, circuit in enumerate(circuits):
            result = self.sampler.sample_circuit(circuit, shots)
            
            if result.success:
                # Convert to format expected by AE
                processed_counts = self._process_counts_for_objective(
                    result.counts, objective_function
                )
                measurement_results.append(processed_counts)
                num_oracle_queries += power * shots
            else:
                measurement_results.append({})
        
        # Estimate amplitude
        try:
            amplitude_estimate, confidence_width = ae.estimate_amplitude(measurement_results)
            
            # Convert to confidence interval
            confidence_interval = (
                max(0.0, amplitude_estimate - confidence_width/2),
                min(1.0, amplitude_estimate + confidence_width/2)
            )
            
            return AmplitudeEstimationResult(
                estimated_value=amplitude_estimate,
                confidence_interval=confidence_interval,
                num_oracle_queries=num_oracle_queries,
                execution_time=0.0,  # Will be set by caller
                success=True,
                algorithm_type="classical",
                metadata={
                    'max_power': max_power,
                    'shots_per_circuit': shots,
                    'num_circuits': len(circuits)
                }
            )
            
        except Exception as e:
            raise QuantumExecutionError(f"Classical AE estimation failed: {e}")
    
    def _run_quantum_ae(self,
                       state_preparation: QuantumCircuit,
                       objective_function: Callable[[str], bool],
                       grover_operator: Optional[QuantumCircuit],
                       **kwargs) -> AmplitudeEstimationResult:
        """Run quantum amplitude estimation with phase estimation."""
        estimation_qubits = kwargs.get('estimation_qubits', 4)
        shots = kwargs.get('shots', 1000)
        
        # Create quantum AE instance
        objective_qubits = list(range(state_preparation.num_qubits))
        ae = QuantumAmplitudeEstimation(
            state_preparation, grover_operator, objective_qubits, estimation_qubits
        )
        
        # Execute QAE circuit
        circuit = ae.construct_circuit()
        result = self.sampler.sample_circuit(circuit, shots)
        
        if not result.success:
            raise QuantumExecutionError("QAE circuit execution failed")
        
        # Estimate amplitude from phase estimation results
        amplitude_estimate = ae.estimate_amplitude(result.counts)
        
        # Estimate confidence interval (simplified)
        std_error = np.sqrt(amplitude_estimate * (1 - amplitude_estimate) / shots)
        confidence_interval = (
            max(0.0, amplitude_estimate - 1.96 * std_error),
            min(1.0, amplitude_estimate + 1.96 * std_error)
        )
        
        # Oracle queries = 2^estimation_qubits (from controlled operations)
        num_oracle_queries = shots * (2 ** estimation_qubits - 1)
        
        return AmplitudeEstimationResult(
            estimated_value=amplitude_estimate,
            confidence_interval=confidence_interval,
            num_oracle_queries=num_oracle_queries,
            execution_time=0.0,
            success=True,
            algorithm_type="quantum",
            metadata={
                'estimation_qubits': estimation_qubits,
                'shots': shots
            }
        )
    
    def _run_iterative_ae(self,
                         state_preparation: QuantumCircuit,
                         objective_function: Callable[[str], bool],
                         grover_operator: Optional[QuantumCircuit],
                         **kwargs) -> AmplitudeEstimationResult:
        """Run iterative amplitude estimation."""
        epsilon = kwargs.get('epsilon', 0.01)
        alpha = kwargs.get('alpha', 0.05)
        max_iterations = kwargs.get('max_iterations', 10)
        
        # Create iterative AE instance
        objective_qubits = list(range(state_preparation.num_qubits))
        ae = CustomIterativeAE(
            state_preparation, grover_operator, objective_qubits, epsilon, alpha
        )
        
        # Generate iteration sequence
        iteration_sequence = ae.generate_iteration_sequence(max_iterations)
        
        # Execute iterations
        iteration_results = []
        total_oracle_queries = 0
        
        for power, shots in iteration_sequence:
            circuit = ae.construct_circuit(power)
            result = self.sampler.sample_circuit(circuit, shots)
            
            if result.success:
                processed_counts = self._process_counts_for_objective(
                    result.counts, objective_function
                )
                iteration_results.append((power, processed_counts))
                total_oracle_queries += power * shots
            else:
                break
        
        # Estimate amplitude from all iterations
        try:
            amplitude_estimate, confidence_width = ae.estimate_amplitude(iteration_results)
            
            confidence_interval = (
                max(0.0, amplitude_estimate - confidence_width/2),
                min(1.0, amplitude_estimate + confidence_width/2)
            )
            
            return AmplitudeEstimationResult(
                estimated_value=amplitude_estimate,
                confidence_interval=confidence_interval,
                num_oracle_queries=total_oracle_queries,
                execution_time=0.0,
                success=True,
                algorithm_type="iterative",
                metadata={
                    'epsilon': epsilon,
                    'alpha': alpha,
                    'num_iterations': len(iteration_results),
                    'max_iterations': max_iterations
                }
            )
            
        except Exception as e:
            raise QuantumExecutionError(f"Iterative AE estimation failed: {e}")
    
    def _process_counts_for_objective(self,
                                    counts: Dict[str, int],
                                    objective_function: Callable[[str], bool]) -> Dict[str, int]:
        """Process measurement counts based on objective function."""
        processed_counts = {'success': 0, 'failure': 0}
        
        for bitstring, count in counts.items():
            if objective_function(bitstring):
                processed_counts['success'] += count
            else:
                processed_counts['failure'] += count
        
        return processed_counts


class FinancialAmplitudeEstimation:
    """Specialized amplitude estimation for financial applications."""
    
    def __init__(self, sampler: Optional[QiskitSamplerImpl] = None):
        """Initialize financial amplitude estimator."""
        self.sampler = sampler or QiskitSamplerImpl()
        
    def estimate_var(self,
                    return_distribution_circuit: QuantumCircuit,
                    var_threshold: float,
                    confidence_level: float = 0.95,
                    **kwargs) -> AmplitudeEstimationResult:
        """
        Estimate Value at Risk using amplitude estimation.
        
        Args:
            return_distribution_circuit: Circuit encoding return distribution
            var_threshold: VaR threshold value
            confidence_level: Confidence level for VaR
            **kwargs: Algorithm parameters
            
        Returns:
            Amplitude estimation result for VaR
        """
        # Create objective function for VaR estimation
        def var_objective(bitstring: str) -> bool:
            # Convert bitstring to return value (simplified)
            # In practice, would use proper encoding mapping
            state_index = int(bitstring, 2)
            num_states = 2 ** len(bitstring)
            
            # Map to return range (example: -50% to +50%)
            return_value = -0.5 + (state_index / num_states) * 1.0
            
            # Success if return is below VaR threshold
            return return_value < var_threshold
        
        # Use quantum amplitude estimator
        estimator = QuantumAmplitudeEstimator(self.sampler, "classical")
        
        result = estimator.estimate_amplitude(
            return_distribution_circuit,
            var_objective,
            **kwargs
        )
        
        # Convert amplitude to VaR probability
        if result.success:
            var_probability = result.estimated_value ** 2  # Square of amplitude
            result.metadata['var_probability'] = var_probability
            result.metadata['var_threshold'] = var_threshold
            result.metadata['confidence_level'] = confidence_level
        
        return result
    
    def estimate_expected_shortfall(self,
                                  return_distribution_circuit: QuantumCircuit,
                                  var_threshold: float,
                                  **kwargs) -> AmplitudeEstimationResult:
        """
        Estimate Expected Shortfall (CVaR) using amplitude estimation.
        
        Args:
            return_distribution_circuit: Circuit encoding return distribution
            var_threshold: VaR threshold for ES calculation
            **kwargs: Algorithm parameters
            
        Returns:
            Amplitude estimation result for Expected Shortfall
        """
        # Create objective function for ES estimation
        def es_objective(bitstring: str) -> bool:
            state_index = int(bitstring, 2)
            num_states = 2 ** len(bitstring)
            return_value = -0.5 + (state_index / num_states) * 1.0
            
            # For ES, we need conditional expectation below VaR
            # This is simplified - full implementation would be more complex
            return return_value < var_threshold
        
        estimator = QuantumAmplitudeEstimator(self.sampler, "iterative")
        
        result = estimator.estimate_amplitude(
            return_distribution_circuit,
            es_objective,
            **kwargs
        )
        
        if result.success:
            result.metadata['es_threshold'] = var_threshold
            result.metadata['measure_type'] = 'expected_shortfall'
        
        return result
    
    def estimate_option_price(self,
                             price_evolution_circuit: QuantumCircuit,
                             strike_price: float,
                             option_type: str = "call",
                             **kwargs) -> AmplitudeEstimationResult:
        """
        Estimate option price using amplitude estimation.
        
        Args:
            price_evolution_circuit: Circuit encoding price evolution
            strike_price: Option strike price
            option_type: Type of option ('call' or 'put')
            **kwargs: Algorithm parameters
            
        Returns:
            Amplitude estimation result for option price
        """
        # Create payoff function for option
        def option_payoff(bitstring: str) -> bool:
            state_index = int(bitstring, 2)
            num_states = 2 ** len(bitstring)
            
            # Map to price range (example: $50 to $150)
            spot_price = 50 + (state_index / num_states) * 100
            
            if option_type == "call":
                # Call option: max(S - K, 0) > 0
                return spot_price > strike_price
            elif option_type == "put":
                # Put option: max(K - S, 0) > 0
                return spot_price < strike_price
            else:
                raise ValueError("Invalid option type")
        
        estimator = QuantumAmplitudeEstimator(self.sampler, "quantum")
        
        result = estimator.estimate_amplitude(
            price_evolution_circuit,
            option_payoff,
            **kwargs
        )
        
        if result.success:
            result.metadata['strike_price'] = strike_price
            result.metadata['option_type'] = option_type
            result.metadata['payoff_type'] = 'european_option'
        
        return result


# Utility functions
def create_grover_operator(state_preparation: QuantumCircuit,
                          objective_qubits: List[int]) -> QuantumCircuit:
    """
    Create Grover operator for amplitude amplification.
    
    Args:
        state_preparation: State preparation circuit
        objective_qubits: Qubits representing the objective
        
    Returns:
        Grover operator circuit
    """
    num_qubits = state_preparation.num_qubits
    grover_op = QuantumCircuit(num_qubits)
    
    # Oracle: flip phase for objective states
    # Simplified oracle - full implementation would be problem-specific
    for qubit in objective_qubits:
        grover_op.z(qubit)
    
    # Diffusion operator
    # H^⊗n
    grover_op.h(range(num_qubits))
    
    # 2|0⟩⟨0| - I
    grover_op.x(range(num_qubits))
    
    # Multi-controlled Z
    if num_qubits > 1:
        grover_op.h(num_qubits - 1)
        grover_op.mcx(list(range(num_qubits - 1)), num_qubits - 1)
        grover_op.h(num_qubits - 1)
    else:
        grover_op.z(0)
    
    grover_op.x(range(num_qubits))
    grover_op.h(range(num_qubits))
    
    return grover_op


def compare_ae_algorithms(state_preparation: QuantumCircuit,
                         objective_function: Callable[[str], bool],
                         sampler: Optional[QiskitSamplerImpl] = None) -> Dict[str, AmplitudeEstimationResult]:
    """
    Compare different amplitude estimation algorithms.
    
    Args:
        state_preparation: State preparation circuit
        objective_function: Objective function
        sampler: Quantum sampler
        
    Returns:
        Dictionary of results from different algorithms
    """
    results = {}
    algorithms = ["classical", "iterative"]  # Quantum AE requires more setup
    
    for algorithm_type in algorithms:
        try:
            estimator = QuantumAmplitudeEstimator(sampler, algorithm_type)
            result = estimator.estimate_amplitude(state_preparation, objective_function)
            results[algorithm_type] = result
            
        except Exception as e:
            logger.error(f"Algorithm {algorithm_type} failed: {e}")
            results[algorithm_type] = AmplitudeEstimationResult(
                estimated_value=0.0,
                confidence_interval=(0.0, 1.0),
                num_oracle_queries=0,
                execution_time=0.0,
                success=False,
                algorithm_type=algorithm_type,
                metadata={'error': str(e)}
            )
    
    return results


def benchmark_ae_performance(num_qubits_list: List[int],
                            algorithm_type: str = "classical",
                            sampler: Optional[QiskitSamplerImpl] = None) -> Dict[int, AmplitudeEstimationResult]:
    """
    Benchmark amplitude estimation performance for different qubit counts.
    
    Args:
        num_qubits_list: List of qubit counts to test
        algorithm_type: Algorithm type to benchmark
        sampler: Quantum sampler
        
    Returns:
        Dictionary mapping qubit counts to results
    """
    results = {}
    
    for num_qubits in num_qubits_list:
        try:
            # Create simple uniform superposition state
            from ..circuits.state_preparation import prepare_uniform_superposition
            state_prep = prepare_uniform_superposition(num_qubits)
            
            # Simple objective: first qubit is |1⟩
            def simple_objective(bitstring: str) -> bool:
                return bitstring[0] == '1'
            
            estimator = QuantumAmplitudeEstimator(sampler, algorithm_type)
            result = estimator.estimate_amplitude(state_prep, simple_objective)
            
            results[num_qubits] = result
            
        except Exception as e:
            logger.error(f"Benchmark failed for {num_qubits} qubits: {e}")
    
    return results
