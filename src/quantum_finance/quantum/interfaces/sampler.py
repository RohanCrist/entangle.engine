"""Quantum sampler interface for probability estimation."""

from abc import ABC, abstractmethod
from typing import Union, Optional, List, Dict, Any, Callable
import numpy as np
from dataclasses import dataclass

from .base import QuantumProcessor, QuantumResult, QuantumCircuitSpec
from ....core.exceptions import QuantumExecutionError


@dataclass
class SamplingResult:
    """Result from quantum sampling."""
    
    counts: Dict[str, int]
    probabilities: Dict[str, float]
    shots: int
    execution_time: float
    backend_name: str
    success: bool
    metadata: Optional[Dict[str, Any]] = None
    
    def get_probability(self, bitstring: str) -> float:
        """Get probability for specific bitstring."""
        return self.probabilities.get(bitstring, 0.0)
    
    def get_expectation_value(self, observable: np.ndarray) -> float:
        """Calculate expectation value of observable."""
        expectation = 0.0
        
        for bitstring, prob in self.probabilities.items():
            # Convert bitstring to integer
            state_index = int(bitstring, 2)
            
            # Calculate contribution to expectation value
            # This is simplified - full implementation would handle Pauli observables
            if state_index < len(observable):
                expectation += prob * observable[state_index]
        
        return expectation
    
    def get_variance(self, observable: np.ndarray) -> float:
        """Calculate variance of observable."""
        expectation = self.get_expectation_value(observable)
        
        second_moment = 0.0
        for bitstring, prob in self.probabilities.items():
            state_index = int(bitstring, 2)
            if state_index < len(observable):
                second_moment += prob * (observable[state_index] ** 2)
        
        return second_moment - expectation ** 2


class QuantumSampler(QuantumProcessor):
    """Abstract quantum sampler for probability estimation."""
    
    def __init__(self, backend, shots: int = 1000):
        """
        Initialize quantum sampler.
        
        Args:
            backend: Quantum backend
            shots: Number of shots for sampling
        """
        super().__init__(backend)
        self.shots = shots
        self._sampling_cache = {}
    
    @abstractmethod
    def sample_circuit(self, 
                      circuit: Any, 
                      shots: Optional[int] = None) -> SamplingResult:
        """
        Sample from quantum circuit.
        
        Args:
            circuit: Quantum circuit to sample
            shots: Number of shots (uses default if None)
            
        Returns:
            Sampling result
        """
        pass
    
    @abstractmethod
    def sample_observable(self, 
                         circuit: Any, 
                         observable: Any,
                         shots: Optional[int] = None) -> float:
        """
        Sample expectation value of observable.
        
        Args:
            circuit: Quantum circuit
            observable: Observable to measure
            shots: Number of shots
            
        Returns:
            Expectation value
        """
        pass
    
    def sample_multiple_circuits(self, 
                                circuits: List[Any],
                                shots: Optional[int] = None) -> List[SamplingResult]:
        """
        Sample from multiple circuits.
        
        Args:
            circuits: List of quantum circuits
            shots: Number of shots per circuit
            
        Returns:
            List of sampling results
        """
        results = []
        shots = shots or self.shots
        
        for circuit in circuits:
            try:
                result = self.sample_circuit(circuit, shots)
                results.append(result)
            except Exception as e:
                # Create failed result
                failed_result = SamplingResult(
                    counts={},
                    probabilities={},
                    shots=shots,
                    execution_time=0.0,
                    backend_name=self.backend.backend_name,
                    success=False,
                    metadata={'error': str(e)}
                )
                results.append(failed_result)
        
        return results
    
    def estimate_probability(self, 
                           circuit: Any, 
                           target_states: Union[str, List[str]],
                           shots: Optional[int] = None) -> Union[float, Dict[str, float]]:
        """
        Estimate probability of measuring target states.
        
        Args:
            circuit: Quantum circuit
            target_states: Target bitstring(s)
            shots: Number of shots
            
        Returns:
            Probability or dictionary of probabilities
        """
        result = self.sample_circuit(circuit, shots)
        
        if isinstance(target_states, str):
            return result.get_probability(target_states)
        else:
            return {state: result.get_probability(state) for state in target_states}
    
    def estimate_success_probability(self, 
                                   circuit: Any,
                                   success_condition: Callable[[str], bool],
                                   shots: Optional[int] = None) -> float:
        """
        Estimate probability of success condition.
        
        Args:
            circuit: Quantum circuit
            success_condition: Function that returns True for success states
            shots: Number of shots
            
        Returns:
            Success probability
        """
        result = self.sample_circuit(circuit, shots)
        
        success_prob = 0.0
        for bitstring, prob in result.probabilities.items():
            if success_condition(bitstring):
                success_prob += prob
        
        return success_prob
    
    def cache_sampling_result(self, circuit_hash: str, result: SamplingResult) -> None:
        """Cache sampling result."""
        self._sampling_cache[circuit_hash] = result
    
    def get_cached_result(self, circuit_hash: str) -> Optional[SamplingResult]:
        """Get cached sampling result."""
        return self._sampling_cache.get(circuit_hash)


class ProbabilityAmplificationSampler(QuantumSampler):
    """Quantum sampler with amplitude amplification."""
    
    def __init__(self, backend, shots: int = 1000, amplification_rounds: int = 1):
        """
        Initialize amplitude amplification sampler.
        
        Args:
            backend: Quantum backend
            shots: Number of shots
            amplification_rounds: Number of amplitude amplification rounds
        """
        super().__init__(backend, shots)
        self.amplification_rounds = amplification_rounds
    
    def amplify_probability(self, 
                          circuit: Any,
                          target_condition: Callable[[str], bool],
                          shots: Optional[int] = None) -> SamplingResult:
        """
        Use amplitude amplification to boost success probability.
        
        Args:
            circuit: Base quantum circuit
            target_condition: Condition defining success states
            shots: Number of shots
            
        Returns:
            Amplified sampling result
        """
        # This is a simplified implementation
        # Full implementation would construct Grover-like amplification
        
        # For now, just sample the original circuit
        # In practice, would apply amplitude amplification iterations
        return self.sample_circuit(circuit, shots)


class AdaptiveSampler(QuantumSampler):
    """Adaptive quantum sampler that adjusts shots based on precision."""
    
    def __init__(self, 
                 backend, 
                 initial_shots: int = 100,
                 max_shots: int = 10000,
                 target_precision: float = 0.01):
        """
        Initialize adaptive sampler.
        
        Args:
            backend: Quantum backend
            initial_shots: Initial number of shots
            max_shots: Maximum number of shots
            target_precision: Target precision for estimates
        """
        super().__init__(backend, initial_shots)
        self.max_shots = max_shots
        self.target_precision = target_precision
    
    def adaptive_sample(self, 
                       circuit: Any,
                       observable: Optional[Any] = None) -> SamplingResult:
        """
        Adaptively sample until target precision is reached.
        
        Args:
            circuit: Quantum circuit
            observable: Observable to measure (None for probability sampling)
            
        Returns:
            Final sampling result
        """
        current_shots = self.shots
        accumulated_counts = {}
        total_shots = 0
        
        while current_shots <= self.max_shots:
            # Sample with current shots
            result = self.sample_circuit(circuit, current_shots)
            
            # Accumulate counts
            for bitstring, count in result.counts.items():
                accumulated_counts[bitstring] = accumulated_counts.get(bitstring, 0) + count
            
            total_shots += current_shots
            
            # Calculate current probabilities
            current_probs = {bs: count / total_shots for bs, count in accumulated_counts.items()}
            
            # Check if precision target is met
            if self._check_precision(current_probs, total_shots):
                break
            
            # Increase shots for next iteration
            current_shots = min(current_shots * 2, self.max_shots - total_shots)
            if current_shots <= 0:
                break
        
        # Return final result
        return SamplingResult(
            counts=accumulated_counts,
            probabilities=current_probs,
            shots=total_shots,
            execution_time=result.execution_time,  # Approximation
            backend_name=self.backend.backend_name,
            success=True
        )
    
    def _check_precision(self, probabilities: Dict[str, float], total_shots: int) -> bool:
        """Check if current precision meets target."""
        # Simple precision check based on standard error
        max_prob = max(probabilities.values()) if probabilities else 0
        
        if max_prob > 0:
            # Standard error for binomial distribution
            std_error = np.sqrt(max_prob * (1 - max_prob) / total_shots)
            return std_error < self.target_precision
        
        return False


# Utility functions for sampling
def counts_to_probabilities(counts: Dict[str, int]) -> Dict[str, float]:
    """Convert counts to probabilities."""
    total_shots = sum(counts.values())
    if total_shots == 0:
        return {}
    
    return {bitstring: count / total_shots for bitstring, count in counts.items()}


def merge_sampling_results(results: List[SamplingResult]) -> SamplingResult:
    """Merge multiple sampling results."""
    if not results:
        raise ValueError("No results to merge")
    
    # Merge counts
    merged_counts = {}
    total_shots = 0
    total_time = 0.0
    
    for result in results:
        for bitstring, count in result.counts.items():
            merged_counts[bitstring] = merged_counts.get(bitstring, 0) + count
        total_shots += result.shots
        total_time += result.execution_time
    
    # Calculate merged probabilities
    merged_probs = counts_to_probabilities(merged_counts)
    
    return SamplingResult(
        counts=merged_counts,
        probabilities=merged_probs,
        shots=total_shots,
        execution_time=total_time,
        backend_name=results[0].backend_name,
        success=all(r.success for r in results)
    )


def bootstrap_sampling_uncertainty(result: SamplingResult, 
                                 n_bootstrap: int = 1000) -> Dict[str, float]:
    """Estimate uncertainty in probabilities using bootstrap."""
    # Create bootstrap samples
    bootstrap_probs = {bs: [] for bs in result.probabilities.keys()}
    
    for _ in range(n_bootstrap):
        # Resample with replacement
        bootstrap_counts = {}
        for _ in range(result.shots):
            # Sample according to original probabilities
            rand_val = np.random.random()
            cumulative_prob = 0.0
            
            for bitstring, prob in result.probabilities.items():
                cumulative_prob += prob
                if rand_val <= cumulative_prob:
                    bootstrap_counts[bitstring] = bootstrap_counts.get(bitstring, 0) + 1
                    break
        
        # Calculate probabilities for this bootstrap sample
        bootstrap_total = sum(bootstrap_counts.values())
        for bitstring in result.probabilities.keys():
            count = bootstrap_counts.get(bitstring, 0)
            prob = count / bootstrap_total if bootstrap_total > 0 else 0
            bootstrap_probs[bitstring].append(prob)
    
    # Calculate standard deviations
    uncertainties = {}
    for bitstring, probs in bootstrap_probs.items():
        uncertainties[bitstring] = np.std(probs)
    
    return uncertainties
