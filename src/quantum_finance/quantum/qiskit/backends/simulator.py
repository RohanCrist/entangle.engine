"""Qiskit simulator backend implementations."""

import time
import logging
from typing import Union, Optional, List, Dict, Any, Tuple
import numpy as np

from qiskit import QuantumCircuit, execute, Aer
from qiskit.providers.aer import AerBackend, noise
from qiskit.providers.aer.noise import NoiseModel
from qiskit.result import Result
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import Optimize1qGatesDecomposition

from ..interfaces.base import (
    QuantumBackend, 
    QuantumBackendType, 
    QuantumResult,
    QuantumCircuitSpec
)
from ....core.config import get_quantum_config
from ....core.exceptions import QuantumExecutionError, QuantumBackendError

logger = logging.getLogger(__name__)


class QiskitSimulatorBackend(QuantumBackend):
    """Qiskit Aer simulator backend wrapper."""
    
    def __init__(self, 
                 backend_name: str = 'aer_simulator',
                 noise_model: Optional[NoiseModel] = None):
        """
        Initialize Qiskit simulator backend.
        
        Args:
            backend_name: Name of Aer backend
            noise_model: Optional noise model for realistic simulation
        """
        super().__init__(backend_name, QuantumBackendType.SIMULATOR)
        
        self.noise_model = noise_model
        self._aer_backend = None
        self._initialize_backend()
    
    def _initialize_backend(self) -> None:
        """Initialize the Aer backend."""
        try:
            self._aer_backend = Aer.get_backend(self.backend_name)
            self._is_available = True
            
            logger.info(f"Initialized simulator backend: {self.backend_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize backend {self.backend_name}: {e}")
            self._is_available = False
            raise QuantumBackendError(f"Backend initialization failed: {e}")
    
    def is_available(self) -> bool:
        """Check if simulator backend is available."""
        return self._is_available and self._aer_backend is not None
    
    def get_backend_properties(self) -> Dict[str, Any]:
        """Get simulator backend properties."""
        if not self.is_available():
            return {}
        
        config = self._aer_backend.configuration()
        
        properties = {
            'backend_name': self.backend_name,
            'backend_type': self.backend_type.value,
            'simulator': True,
            'local': True,
            'max_qubits': getattr(config, 'n_qubits', 32),
            'max_shots': getattr(config, 'max_shots', 1000000),
            'basis_gates': getattr(config, 'basis_gates', []),
            'coupling_map': getattr(config, 'coupling_map', None),
            'conditional': getattr(config, 'conditional', False),
            'memory': getattr(config, 'memory', False),
            'open_pulse': getattr(config, 'open_pulse', False),
            'max_experiments': getattr(config, 'max_experiments', 1000),
            'supports_noise': True,
            'noise_model_active': self.noise_model is not None
        }
        
        return properties
    
    def execute_circuit(self, 
                       circuit: QuantumCircuit, 
                       shots: int = 1000,
                       **kwargs) -> QuantumResult:
        """
        Execute single quantum circuit.
        
        Args:
            circuit: Quantum circuit to execute
            shots: Number of shots
            **kwargs: Additional execution parameters
            
        Returns:
            Quantum execution result
        """
        if not self.is_available():
            raise QuantumBackendError("Simulator backend not available")
        
        start_time = time.time()
        
        try:
            # Prepare execution parameters
            execution_params = {
                'shots': shots,
                'memory': kwargs.get('memory', False),
                'optimization_level': kwargs.get('optimization_level', 1)
            }
            
            # Add noise model if available
            if self.noise_model is not None:
                execution_params['noise_model'] = self.noise_model
            
            # Execute circuit
            job = execute(
                circuit,
                self._aer_backend,
                **execution_params
            )
            
            # Get result
            result = job.result()
            execution_time = time.time() - start_time
            
            # Extract counts or statevector
            if hasattr(result, 'get_counts'):
                circuit_result = result.get_counts(circuit)
            elif hasattr(result, 'get_statevector'):
                circuit_result = result.get_statevector(circuit)
            else:
                circuit_result = result.data(circuit)
            
            return QuantumResult(
                result=circuit_result,
                execution_time=execution_time,
                backend_name=self.backend_name,
                backend_type=self.backend_type,
                shots=shots,
                success=True,
                metadata={
                    'job_id': job.job_id(),
                    'qiskit_result': result,
                    'noise_model': self.noise_model is not None,
                    'execution_params': execution_params
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Circuit execution failed: {e}")
            
            return QuantumResult(
                result=None,
                execution_time=execution_time,
                backend_name=self.backend_name,
                backend_type=self.backend_type,
                shots=shots,
                success=False,
                error_message=str(e)
            )
    
    def execute_circuits(self, 
                        circuits: List[QuantumCircuit], 
                        shots: int = 1000,
                        **kwargs) -> List[QuantumResult]:
        """
        Execute multiple quantum circuits.
        
        Args:
            circuits: List of quantum circuits
            shots: Number of shots per circuit
            **kwargs: Additional execution parameters
            
        Returns:
            List of quantum execution results
        """
        if not self.is_available():
            raise QuantumBackendError("Simulator backend not available")
        
        start_time = time.time()
        results = []
        
        try:
            # Batch execution for efficiency
            execution_params = {
                'shots': shots,
                'memory': kwargs.get('memory', False),
                'optimization_level': kwargs.get('optimization_level', 1)
            }
            
            if self.noise_model is not None:
                execution_params['noise_model'] = self.noise_model
            
            # Execute all circuits
            job = execute(
                circuits,
                self._aer_backend,
                **execution_params
            )
            
            result = job.result()
            total_execution_time = time.time() - start_time
            
            # Process results for each circuit
            for i, circuit in enumerate(circuits):
                try:
                    if hasattr(result, 'get_counts'):
                        circuit_result = result.get_counts(i)
                    elif hasattr(result, 'get_statevector'):
                        circuit_result = result.get_statevector(i)
                    else:
                        circuit_result = result.data(i)
                    
                    results.append(QuantumResult(
                        result=circuit_result,
                        execution_time=total_execution_time / len(circuits),  # Approximate
                        backend_name=self.backend_name,
                        backend_type=self.backend_type,
                        shots=shots,
                        success=True,
                        metadata={
                            'job_id': job.job_id(),
                            'circuit_index': i,
                            'batch_execution': True
                        }
                    ))
                    
                except Exception as e:
                    results.append(QuantumResult(
                        result=None,
                        execution_time=0,
                        backend_name=self.backend_name,
                        backend_type=self.backend_type,
                        shots=shots,
                        success=False,
                        error_message=f"Circuit {i} failed: {str(e)}"
                    ))
            
        except Exception as e:
            logger.error(f"Batch circuit execution failed: {e}")
            
            # Return failed results for all circuits
            for i in range(len(circuits)):
                results.append(QuantumResult(
                    result=None,
                    execution_time=0,
                    backend_name=self.backend_name,
                    backend_type=self.backend_type,
                    shots=shots,
                    success=False,
                    error_message=str(e)
                ))
        
        return results
    
    def set_noise_model(self, noise_model: Optional[NoiseModel]) -> None:
        """Set noise model for realistic simulation."""
        self.noise_model = noise_model
        logger.info(f"Noise model {'enabled' if noise_model else 'disabled'}")
    
    def create_device_noise_model(self, 
                                 gate_error_rate: float = 0.001,
                                 readout_error_rate: float = 0.01,
                                 thermal_relaxation: bool = True) -> NoiseModel:
        """
        Create device-like noise model.
        
        Args:
            gate_error_rate: Single and two-qubit gate error rate
            readout_error_rate: Measurement error rate
            thermal_relaxation: Include thermal relaxation errors
            
        Returns:
            Configured noise model
        """
        noise_model = NoiseModel()
        
        # Gate errors
        from qiskit.providers.aer.noise import depolarizing_error, readout_error
        
        # Single-qubit gate errors
        single_qubit_error = depolarizing_error(gate_error_rate, 1)
        noise_model.add_all_qubit_quantum_error(single_qubit_error, ['u1', 'u2', 'u3'])
        
        # Two-qubit gate errors
        two_qubit_error = depolarizing_error(gate_error_rate * 2, 2)
        noise_model.add_all_qubit_quantum_error(two_qubit_error, ['cx'])
        
        # Readout errors
        readout_error_probs = [[1 - readout_error_rate, readout_error_rate],
                              [readout_error_rate, 1 - readout_error_rate]]
        ro_error = readout_error(readout_error_probs)
        noise_model.add_all_qubit_readout_error(ro_error)
        
        # Thermal relaxation (if enabled)
        if thermal_relaxation:
            from qiskit.providers.aer.noise import thermal_relaxation_error
            
            # Typical T1 and T2 times (in microseconds)
            t1_times = [50000] * 32  # 50 ms
            t2_times = [70000] * 32  # 70 ms
            gate_times = {'u1': 0, 'u2': 50, 'u3': 100, 'cx': 300}  # nanoseconds
            
            for qubit in range(32):  # Max qubits
                for gate, gate_time in gate_times.items():
                    if gate_time > 0:
                        thermal_error = thermal_relaxation_error(
                            t1_times[qubit], t2_times[qubit], gate_time / 1000
                        )
                        noise_model.add_quantum_error(thermal_error, gate, [qubit])
        
        return noise_model


class StatevectorSimulator(QiskitSimulatorBackend):
    """Statevector simulator for exact quantum simulation."""
    
    def __init__(self):
        """Initialize statevector simulator."""
        super().__init__('statevector_simulator')
    
    def execute_circuit(self, 
                       circuit: QuantumCircuit, 
                       shots: int = 1000,
                       **kwargs) -> QuantumResult:
        """Execute circuit and return statevector."""
        if not self.is_available():
            raise QuantumBackendError("Statevector simulator not available")
        
        start_time = time.time()
        
        try:
            # Remove measurements for statevector simulation
            sv_circuit = circuit.copy()
            sv_circuit.remove_final_measurements()
            
            # Execute circuit
            job = execute(sv_circuit, self._aer_backend)
            result = job.result()
            
            statevector = result.get_statevector(sv_circuit)
            execution_time = time.time() - start_time
            
            return QuantumResult(
                result=statevector,
                execution_time=execution_time,
                backend_name=self.backend_name,
                backend_type=self.backend_type,
                shots=1,  # Statevector is exact
                success=True,
                metadata={
                    'result_type': 'statevector',
                    'amplitudes': np.abs(statevector)**2,
                    'phases': np.angle(statevector)
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            return QuantumResult(
                result=None,
                execution_time=execution_time,
                backend_name=self.backend_name,
                backend_type=self.backend_type,
                shots=1,
                success=False,
                error_message=str(e)
            )


class UnitarySimulator(QiskitSimulatorBackend):
    """Unitary simulator for quantum circuit unitary matrix."""
    
    def __init__(self):
        """Initialize unitary simulator."""
        super().__init__('unitary_simulator')
    
    def execute_circuit(self, 
                       circuit: QuantumCircuit, 
                       shots: int = 1000,
                       **kwargs) -> QuantumResult:
        """Execute circuit and return unitary matrix."""
        if not self.is_available():
            raise QuantumBackendError("Unitary simulator not available")
        
        start_time = time.time()
        
        try:
            # Remove measurements for unitary simulation
            unitary_circuit = circuit.copy()
            unitary_circuit.remove_final_measurements()
            
            # Execute circuit
            job = execute(unitary_circuit, self._aer_backend)
            result = job.result()
            
            unitary = result.get_unitary(unitary_circuit)
            execution_time = time.time() - start_time
            
            return QuantumResult(
                result=unitary,
                execution_time=execution_time,
                backend_name=self.backend_name,
                backend_type=self.backend_type,
                shots=1,  # Unitary is exact
                success=True,
                metadata={
                    'result_type': 'unitary',
                    'matrix_shape': unitary.shape,
                    'is_unitary': np.allclose(unitary @ unitary.conj().T, np.eye(len(unitary)))
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            return QuantumResult(
                result=None,
                execution_time=execution_time,
                backend_name=self.backend_name,
                backend_type=self.backend_type,
                shots=1,
                success=False,
                error_message=str(e)
            )


class DensityMatrixSimulator(QiskitSimulatorBackend):
    """Density matrix simulator for mixed state simulation."""
    
    def __init__(self, noise_model: Optional[NoiseModel] = None):
        """Initialize density matrix simulator."""
        super().__init__('density_matrix_simulator', noise_model)
    
    def execute_circuit(self, 
                       circuit: QuantumCircuit, 
                       shots: int = 1000,
                       **kwargs) -> QuantumResult:
        """Execute circuit and return density matrix."""
        if not self.is_available():
            raise QuantumBackendError("Density matrix simulator not available")
        
        start_time = time.time()
        
        try:
            # Remove measurements for density matrix simulation
            dm_circuit = circuit.copy()
            dm_circuit.remove_final_measurements()
            
            # Execute circuit
            execution_params = {}
            if self.noise_model is not None:
                execution_params['noise_model'] = self.noise_model
            
            job = execute(dm_circuit, self._aer_backend, **execution_params)
            result = job.result()
            
            density_matrix = result.get_density_matrix(dm_circuit)
            execution_time = time.time() - start_time
            
            # Calculate purity and von Neumann entropy
            purity = np.trace(density_matrix @ density_matrix).real
            eigenvals = np.linalg.eigvals(density_matrix)
            eigenvals = eigenvals[eigenvals > 1e-12]  # Remove numerical zeros
            entropy = -np.sum(eigenvals * np.log2(eigenvals)).real
            
            return QuantumResult(
                result=density_matrix,
                execution_time=execution_time,
                backend_name=self.backend_name,
                backend_type=self.backend_type,
                shots=1,  # Density matrix is exact
                success=True,
                metadata={
                    'result_type': 'density_matrix',
                    'purity': purity,
                    'von_neumann_entropy': entropy,
                    'trace': np.trace(density_matrix).real,
                    'is_hermitian': np.allclose(density_matrix, density_matrix.conj().T)
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            return QuantumResult(
                result=None,
                execution_time=execution_time,
                backend_name=self.backend_name,
                backend_type=self.backend_type,
                shots=1,
                success=False,
                error_message=str(e)
            )


# Factory functions
def create_qasm_simulator(noise_model: Optional[NoiseModel] = None) -> QiskitSimulatorBackend:
    """Create QASM simulator backend."""
    return QiskitSimulatorBackend('qasm_simulator', noise_model)


def create_statevector_simulator() -> StatevectorSimulator:
    """Create statevector simulator backend."""
    return StatevectorSimulator()


def create_unitary_simulator() -> UnitarySimulator:
    """Create unitary simulator backend."""
    return UnitarySimulator()


def create_density_matrix_simulator(noise_model: Optional[NoiseModel] = None) -> DensityMatrixSimulator:
    """Create density matrix simulator backend."""
    return DensityMatrixSimulator(noise_model)


def create_noisy_simulator(gate_error: float = 0.001, 
                          readout_error: float = 0.01) -> QiskitSimulatorBackend:
    """Create realistic noisy simulator."""
    simulator = QiskitSimulatorBackend('qasm_simulator')
    noise_model = simulator.create_device_noise_model(gate_error, readout_error)
    simulator.set_noise_model(noise_model)
    return simulator
