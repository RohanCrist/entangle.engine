"""Qiskit Sampler primitive implementation for quantum finance."""

import time
import logging
from typing import Union, Optional, List, Dict, Any, Sequence
import numpy as np

from qiskit import QuantumCircuit, transpile
from qiskit.primitives import BaseSampler
from qiskit.result import QuasiDistribution
from qiskit.providers import Backend

from ..interfaces.sampler import QuantumSampler, SamplingResult
from ..interfaces.base import QuantumResult, QuantumBackendType
from ....core.exceptions import QuantumExecutionError
from ..backends.manager import get_backend

logger = logging.getLogger(__name__)


class QiskitSamplerImpl(QuantumSampler):
    """Qiskit implementation of quantum sampler primitive."""
    
    def __init__(self, 
                 backend: Optional[Backend] = None,
                 shots: int = 1000,
                 seed: Optional[int] = None):
        """
        Initialize Qiskit sampler.
        
        Args:
            backend: Qiskit backend (uses default if None)
            shots: Number of shots for sampling
            seed: Random seed for reproducible results
        """
        if backend is None:
            backend = get_backend()
        
        super().__init__(backend, shots)
        self.seed = seed
        self._transpiled_circuits = {}
    
    def sample_circuit(self, 
                      circuit: QuantumCircuit, 
                      shots: Optional[int] = None) -> SamplingResult:
        """
        Sample from quantum circuit.
        
        Args:
            circuit: Quantum circuit to sample
            shots: Number of shots (uses default if None)
            
        Returns:
            Sampling result
        """
        shots = shots or self.shots
        start_time = time.time()
        
        try:
            # Ensure circuit has measurements
            measured_circuit = self._ensure_measurements(circuit)
            
            # Transpile circuit for backend
            transpiled = self._transpile_circuit(measured_circuit)
            
            # Execute circuit
            job = self.backend.run(transpiled, shots=shots, seed_simulator=self.seed)
            result = job.result()
            
            # Extract counts
            counts = result.get_counts(transpiled)
            
            # Convert to probabilities
            total_shots = sum(counts.values())
            probabilities = {bitstring: count / total_shots for bitstring, count in counts.items()}
            
            execution_time = time.time() - start_time
            
            return SamplingResult(
                counts=counts,
                probabilities=probabilities,
                shots=total_shots,
                execution_time=execution_time,
                backend_name=self.backend.name,
                success=True,
                metadata={
                    'job_id': job.job_id(),
                    'transpiled': True,
                    'seed': self.seed
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Sampling failed: {e}")
            
            return SamplingResult(
                counts={},
                probabilities={},
                shots=shots,
                execution_time=execution_time,
                backend_name=self.backend.name,
                success=False,
                metadata={'error': str(e)}
            )
    
    def sample_observable(self, 
                         circuit: QuantumCircuit, 
                         observable: Any,
                         shots: Optional[int] = None) -> float:
        """
        Sample expectation value of observable.
        
        Args:
            circuit: Quantum circuit
            observable: Observable to measure (Pauli string)
            shots: Number of shots
            
        Returns:
            Expectation value estimate
        """
        shots = shots or self.shots
        
        # Handle different observable types
        if isinstance(observable, str):
            pauli_string = observable
        elif hasattr(observable, 'pauli_string'):
            pauli_string = observable.pauli_string
        else:
            raise ValueError("Observable must be Pauli string or have pauli_string attribute")
        
        # Create measurement circuit based on observable
        measured_circuit = self._create_pauli_measurement_circuit(circuit, pauli_string)
        
        # Sample circuit
        result = self.sample_circuit(measured_circuit, shots)
        
        if not result.success:
            raise QuantumExecutionError("Observable sampling failed")
        
        # Calculate expectation value from measurement results
        expectation = self._calculate_pauli_expectation(result.counts, pauli_string)
        
        return expectation
    
    def _ensure_measurements(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """Ensure circuit has measurement operations."""
        measured_circuit = circuit.copy()
        
        # Add classical register if needed
        if not measured_circuit.cregs:
            measured_circuit.add_register(measured_circuit.cregs[0] if measured_circuit.cregs else 
                                         measured_circuit.add_register(circuit.num_qubits))
        
        # Add measurements if not present
        if not any(op.operation.name == 'measure' for op in measured_circuit.data):
            measured_circuit.measure_all()
        
        return measured_circuit
    
    def _transpile_circuit(self, circuit: QuantumCircuit) -> QuantumCircuit:
        """Transpile circuit for backend."""
        # Check cache first
        circuit_hash = hash(str(circuit))
        if circuit_hash in self._transpiled_circuits:
            return self._transpiled_circuits[circuit_hash]
        
        # Transpile circuit
        transpiled = transpile(
            circuit,
            backend=self.backend,
            optimization_level=1,
            seed_transpiler=self.seed
        )
        
        # Cache result
        self._transpiled_circuits[circuit_hash] = transpiled
        
        return transpiled
    
    def _create_pauli_measurement_circuit(self, 
                                        circuit: QuantumCircuit,
                                        pauli_string: str) -> QuantumCircuit:
        """Create circuit with Pauli measurements."""
        # Ensure pauli_string matches circuit qubits
        if len(pauli_string) > circuit.num_qubits:
            raise ValueError("Pauli string too long for circuit")
        
        # Pad pauli string if needed
        padded_pauli = pauli_string.ljust(circuit.num_qubits, 'I')
        
        # Create measurement circuit
        measured_circuit = circuit.copy()
        
        # Add classical register
        if not measured_circuit.cregs:
            from qiskit import ClassicalRegister
            creg = ClassicalRegister(circuit.num_qubits, 'c')
            measured_circuit.add_register(creg)
        
        # Add basis rotations for X and Y measurements
        for i, pauli in enumerate(padded_pauli):
            if pauli == 'X':
                measured_circuit.ry(-np.pi/2, i)
            elif pauli == 'Y':
                measured_circuit.rx(np.pi/2, i)
            # Z and I don't need rotation
        
        # Add measurements
        measured_circuit.measure_all()
        
        return measured_circuit
    
    def _calculate_pauli_expectation(self, 
                                   counts: Dict[str, int],
                                   pauli_string: str) -> float:
        """Calculate Pauli expectation value from counts."""
        total_shots = sum(counts.values())
        expectation = 0.0
        
        for bitstring, count in counts.items():
            # Calculate eigenvalue for this measurement outcome
            eigenvalue = 1.0
            
            # Reverse bitstring to match qubit ordering
            reversed_bits = bitstring[::-1]
            
            for i, pauli in enumerate(pauli_string):
                if i < len(reversed_bits):
                    bit = int(reversed_bits[i])
                    
                    if pauli in ['X', 'Y', 'Z']:
                        # Pauli eigenvalue is (-1)^bit
                        eigenvalue *= (-1) ** bit
                    # I contributes +1
            
            # Add weighted contribution
            expectation += (count / total_shots) * eigenvalue
        
        return expectation
    
    def prepare_circuit(self, spec):
        """Prepare circuit from specification (inherited from base class)."""
        # This would create a quantum circuit based on the specification
        # For now, return a simple circuit
        from qiskit import QuantumCircuit
        
        circuit = QuantumCircuit(spec.n_qubits, spec.classical_bits or spec.n_qubits)
        
        # Add operations based on circuit type
        if hasattr(spec, 'circuit_type'):
            if spec.circuit_type == 'random':
                # Add random gates
                for i in range(spec.n_qubits):
                    circuit.ry(np.random.random() * 2 * np.pi, i)
                    if i < spec.n_qubits - 1:
                        circuit.cx(i, i + 1)
        
        return circuit
    
    def process(self, circuit: QuantumCircuit, **kwargs) -> QuantumResult:
        """Process quantum computation (inherited from base class)."""
        shots = kwargs.get('shots', self.shots)
        result = self.sample_circuit(circuit, shots)
        
        return QuantumResult(
            result=result.counts,
            execution_time=result.execution_time,
            backend_name=result.backend_name,
            backend_type=QuantumBackendType.SIMULATOR,  # Determine actual type
            shots=result.shots,
            success=result.success,
            metadata=result.metadata
        )


class BatchSampler(QiskitSamplerImpl):
    """Batch sampler for efficient multi-circuit execution."""
    
    def __init__(self, 
                 backend: Optional[Backend] = None,
                 shots: int = 1000,
                 max_batch_size: int = 10):
        """
        Initialize batch sampler.
        
        Args:
            backend: Qiskit backend
            shots: Number of shots per circuit
            max_batch_size: Maximum circuits per batch
        """
        super().__init__(backend, shots)
        self.max_batch_size = max_batch_size
    
    def sample_circuits_batch(self, 
                             circuits: List[QuantumCircuit],
                             shots: Optional[int] = None) -> List[SamplingResult]:
        """
        Sample multiple circuits in batches.
        
        Args:
            circuits: List of quantum circuits
            shots: Number of shots per circuit
            
        Returns:
            List of sampling results
        """
        shots = shots or self.shots
        results = []
        
        # Process circuits in batches
        for i in range(0, len(circuits), self.max_batch_size):
            batch = circuits[i:i + self.max_batch_size]
            batch_results = self._execute_batch(batch, shots)
            results.extend(batch_results)
        
        return results
    
    def _execute_batch(self, 
                      circuits: List[QuantumCircuit],
                      shots: int) -> List[SamplingResult]:
        """Execute a batch of circuits."""
        start_time = time.time()
        
        try:
            # Prepare circuits
            measured_circuits = [self._ensure_measurements(circuit) for circuit in circuits]
            transpiled_circuits = [self._transpile_circuit(circuit) for circuit in measured_circuits]
            
            # Execute batch
            job = self.backend.run(transpiled_circuits, shots=shots, seed_simulator=self.seed)
            result = job.result()
            
            # Process results
            batch_results = []
            total_time = time.time() - start_time
            
            for i, circuit in enumerate(transpiled_circuits):
                try:
                    counts = result.get_counts(i)
                    total_shots = sum(counts.values())
                    probabilities = {bs: count / total_shots for bs, count in counts.items()}
                    
                    batch_results.append(SamplingResult(
                        counts=counts,
                        probabilities=probabilities,
                        shots=total_shots,
                        execution_time=total_time / len(circuits),  # Approximate
                        backend_name=self.backend.name,
                        success=True,
                        metadata={
                            'job_id': job.job_id(),
                            'batch_index': i,
                            'batch_execution': True
                        }
                    ))
                    
                except Exception as e:
                    batch_results.append(SamplingResult(
                        counts={},
                        probabilities={},
                        shots=shots,
                        execution_time=0,
                        backend_name=self.backend.name,
                        success=False,
                        metadata={'error': str(e), 'circuit_index': i}
                    ))
            
            return batch_results
            
        except Exception as e:
            # Return failed results for all circuits
            return [
                SamplingResult(
                    counts={},
                    probabilities={},
                    shots=shots,
                    execution_time=0,
                    backend_name=self.backend.name,
                    success=False,
                    metadata={'error': str(e)}
                )
                for _ in circuits
            ]


# Utility functions
def sample_expectation_value(circuit: QuantumCircuit,
                           observable: str,
                           backend: Optional[Backend] = None,
                           shots: int = 1000) -> float:
    """
    Convenience function to sample expectation value.
    
    Args:
        circuit: Quantum circuit
        observable: Pauli string observable
        backend: Qiskit backend
        shots: Number of shots
        
    Returns:
        Expectation value
    """
    sampler = QiskitSamplerImpl(backend, shots)
    return sampler.sample_observable(circuit, observable, shots)


def sample_multiple_observables(circuit: QuantumCircuit,
                              observables: List[str],
                              backend: Optional[Backend] = None,
                              shots: int = 1000) -> Dict[str, float]:
    """
    Sample multiple observables from the same circuit.
    
    Args:
        circuit: Quantum circuit
        observables: List of Pauli string observables
        backend: Qiskit backend
        shots: Number of shots
        
    Returns:
        Dictionary mapping observables to expectation values
    """
    sampler = QiskitSamplerImpl(backend, shots)
    results = {}
    
    for observable in observables:
        results[observable] = sampler.sample_observable(circuit, observable, shots)
    
    return results


def create_optimized_sampler(backend: Optional[Backend] = None,
                           shots: int = 1000,
                           enable_batching: bool = True) -> Union[QiskitSamplerImpl, BatchSampler]:
    """
    Create optimized sampler based on backend capabilities.
    
    Args:
        backend: Qiskit backend
        shots: Number of shots
        enable_batching: Whether to enable batch execution
        
    Returns:
        Optimized sampler instance
    """
    if backend is None:
        backend = get_backend()
    
    if enable_batching:
        return BatchSampler(backend, shots)
    else:
        return QiskitSamplerImpl(backend, shots)
