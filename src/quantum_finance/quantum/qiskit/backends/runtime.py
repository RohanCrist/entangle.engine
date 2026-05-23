"""Qiskit Runtime backend implementations for optimized quantum execution."""

import time
import logging
from typing import Union, Optional, List, Dict, Any, Callable
import json
from datetime import datetime

from qiskit import QuantumCircuit
from qiskit_ibm_runtime import QiskitRuntimeService, Session, Sampler, Estimator
from qiskit_ibm_runtime import RuntimeJob
from qiskit.circuit.library import RealAmplitudes
from qiskit.quantum_info import SparsePauliOp

from ..interfaces.base import (
    QuantumBackend, 
    QuantumBackendType, 
    QuantumResult
)
from ..interfaces.sampler import SamplingResult
from ..interfaces.estimator import EstimationResult, Observable, PauliObservable
from ....core.config import get_quantum_config
from ....core.exceptions import (
    QuantumBackendError, 
    QuantumExecutionError,
    BackendNotAvailableError
)

logger = logging.getLogger(__name__)


class QiskitRuntimeBackend(QuantumBackend):
    """Qiskit Runtime backend for optimized quantum execution."""
    
    def __init__(self, backend_name: str = None):
        """
        Initialize Qiskit Runtime backend.
        
        Args:
            backend_name: Name of backend (uses least busy if None)
        """
        super().__init__(backend_name or 'runtime', QuantumBackendType.RUNTIME)
        
        self.config = get_quantum_config()
        self._service = None
        self._session = None
        self._backend_name = backend_name
        
        self._initialize_runtime()
    
    def _initialize_runtime(self) -> None:
        """Initialize Qiskit Runtime service."""
        try:
            # Initialize runtime service
            if hasattr(self.config, 'ibm_quantum_token') and self.config.ibm_quantum_token:
                self._service = QiskitRuntimeService(
                    channel=getattr(self.config, 'ibm_quantum_channel', 'ibm_quantum'),
                    token=self.config.ibm_quantum_token
                )
            else:
                # Try to use saved credentials
                self._service = QiskitRuntimeService()
            
            self._is_available = True
            logger.info("Initialized Qiskit Runtime service")
            
        except Exception as e:
            logger.error(f"Failed to initialize Qiskit Runtime: {e}")
            self._is_available = False
            raise QuantumBackendError(f"Runtime initialization failed: {e}")
    
    def is_available(self) -> bool:
        """Check if runtime service is available."""
        if not self._is_available or self._service is None:
            return False
        
        try:
            # Check if we can list backends
            backends = self._service.backends()
            return len(backends) > 0
        except Exception:
            return False
    
    def get_backend_properties(self) -> Dict[str, Any]:
        """Get runtime backend properties."""
        if not self.is_available():
            return {}
        
        try:
            # Get backend information
            if self._backend_name:
                backend = self._service.backend(self._backend_name)
                config = backend.configuration()
                status = backend.status()
                
                return {
                    'backend_name': self._backend_name,
                    'backend_type': self.backend_type.value,
                    'runtime_enabled': True,
                    'max_qubits': config.n_qubits,
                    'basis_gates': config.basis_gates,
                    'coupling_map': config.coupling_map,
                    'operational': status.operational,
                    'pending_jobs': status.pending_jobs,
                    'simulator': config.simulator
                }
            else:
                # Generic runtime properties
                return {
                    'backend_type': self.backend_type.value,
                    'runtime_enabled': True,
                    'service_available': True
                }
                
        except Exception as e:
            logger.error(f"Failed to get runtime properties: {e}")
            return {}
    
    def execute_circuit(self, 
                       circuit: QuantumCircuit, 
                       shots: int = 1000,
                       **kwargs) -> QuantumResult:
        """Execute circuit using Runtime sampler."""
        return self.execute_circuits([circuit], shots, **kwargs)[0]
    
    def execute_circuits(self, 
                        circuits: List[QuantumCircuit], 
                        shots: int = 1000,
                        **kwargs) -> List[QuantumResult]:
        """Execute circuits using Runtime sampler."""
        if not self.is_available():
            raise BackendNotAvailableError("Runtime service not available")
        
        start_time = time.time()
        results = []
        
        try:
            # Get backend for session
            backend_name = self._backend_name or self._get_best_backend(**kwargs)
            backend = self._service.backend(backend_name)
            
            # Create session
            with Session(service=self._service, backend=backend) as session:
                sampler = Sampler(session=session)
                
                # Set execution options
                sampler.options.default_shots = shots
                if 'resilience_level' in kwargs:
                    sampler.options.resilience_level = kwargs['resilience_level']
                
                # Execute circuits
                job = sampler.run(circuits)
                result = job.result()
                
                execution_time = time.time() - start_time
                
                # Process results
                for i, circuit in enumerate(circuits):
                    try:
                        # Get quasi-distributions and convert to counts
                        quasi_dist = result.quasi_dists[i]
                        counts = self._quasi_dist_to_counts(quasi_dist, shots)
                        
                        results.append(QuantumResult(
                            result=counts,
                            execution_time=execution_time / len(circuits),
                            backend_name=backend_name,
                            backend_type=self.backend_type,
                            shots=shots,
                            success=True,
                            metadata={
                                'job_id': job.job_id(),
                                'session_id': session.session_id,
                                'runtime_execution': True,
                                'quasi_distributions': quasi_dist
                            }
                        ))
                        
                    except Exception as e:
                        results.append(QuantumResult(
                            result=None,
                            execution_time=0,
                            backend_name=backend_name,
                            backend_type=self.backend_type,
                            shots=shots,
                            success=False,
                            error_message=f"Circuit {i} failed: {str(e)}"
                        ))
                        
        except Exception as e:
            logger.error(f"Runtime execution failed: {e}")
            
            # Return failed results
            for i in range(len(circuits)):
                results.append(QuantumResult(
                    result=None,
                    execution_time=0,
                    backend_name=self._backend_name or 'runtime',
                    backend_type=self.backend_type,
                    shots=shots,
                    success=False,
                    error_message=str(e)
                ))
        
        return results
    
    def estimate_expectation_values(self,
                                  circuits: List[QuantumCircuit],
                                  observables: List[SparsePauliOp],
                                  **kwargs) -> List[EstimationResult]:
        """
        Estimate expectation values using Runtime estimator.
        
        Args:
            circuits: List of quantum circuits
            observables: List of observables (as SparsePauliOp)
            **kwargs: Additional parameters
            
        Returns:
            List of estimation results
        """
        if not self.is_available():
            raise BackendNotAvailableError("Runtime service not available")
        
        start_time = time.time()
        results = []
        
        try:
            # Get backend
            backend_name = self._backend_name or self._get_best_backend(**kwargs)
            backend = self._service.backend(backend_name)
            
            # Create session
            with Session(service=self._service, backend=backend) as session:
                estimator = Estimator(session=session)
                
                # Set options
                if 'resilience_level' in kwargs:
                    estimator.options.resilience_level = kwargs['resilience_level']
                if 'shots' in kwargs:
                    estimator.options.default_shots = kwargs['shots']
                
                # Execute estimation
                job = estimator.run(circuits, observables)
                result = job.result()
                
                execution_time = time.time() - start_time
                
                # Process results
                for i, (circuit, observable) in enumerate(zip(circuits, observables)):
                    try:
                        expectation_value = result.values[i]
                        variance = result.metadata[i].get('variance', None)
                        shots = result.metadata[i].get('shots', kwargs.get('shots', 1000))
                        
                        # Calculate standard error
                        standard_error = None
                        if variance is not None and shots > 0:
                            standard_error = (variance / shots) ** 0.5
                        
                        results.append(EstimationResult(
                            expectation_value=expectation_value,
                            variance=variance,
                            standard_error=standard_error,
                            shots=shots,
                            execution_time=execution_time / len(circuits),
                            backend_name=backend_name,
                            success=True,
                            metadata={
                                'job_id': job.job_id(),
                                'session_id': session.session_id,
                                'runtime_estimation': True
                            }
                        ))
                        
                    except Exception as e:
                        results.append(EstimationResult(
                            expectation_value=0.0,
                            variance=None,
                            standard_error=None,
                            shots=0,
                            execution_time=0,
                            backend_name=backend_name,
                            success=False,
                            metadata={'error': str(e)}
                        ))
                        
        except Exception as e:
            logger.error(f"Runtime estimation failed: {e}")
            
            # Return failed results
            for i in range(len(circuits)):
                results.append(EstimationResult(
                    expectation_value=0.0,
                    variance=None,
                    standard_error=None,
                    shots=0,
                    execution_time=0,
                    backend_name=self._backend_name or 'runtime',
                    success=False,
                    metadata={'error': str(e)}
                ))
        
        return results
    
    def _quasi_dist_to_counts(self, quasi_dist: Dict[int, float], shots: int) -> Dict[str, int]:
        """Convert quasi-probability distribution to counts."""
        counts = {}
        
        for outcome, probability in quasi_dist.items():
            # Convert outcome integer to binary string
            n_bits = max(1, outcome.bit_length())
            bitstring = format(outcome, f'0{n_bits}b')
            
            # Convert probability to count
            count = int(probability * shots)
            if count > 0:
                counts[bitstring] = count
        
        return counts
    
    def _get_best_backend(self, **kwargs) -> str:
        """Get best available backend for runtime execution."""
        min_qubits = kwargs.get('min_qubits', 5)
        simulator_ok = kwargs.get('allow_simulator', True)
        
        try:
            backends = self._service.backends(
                filters=lambda x: (
                    x.configuration().n_qubits >= min_qubits and
                    (simulator_ok or not x.configuration().simulator) and
                    x.status().operational
                )
            )
            
            if not backends:
                raise BackendNotAvailableError("No suitable backends available")
            
            # Find least busy backend
            best_backend = min(backends, key=lambda x: x.status().pending_jobs)
            return best_backend.name()
            
        except Exception as e:
            logger.error(f"Failed to find best backend: {e}")
            # Fallback to simulator
            return 'ibmq_qasm_simulator'
    
    def create_session(self, backend_name: Optional[str] = None) -> Session:
        """Create a new runtime session."""
        if not self.is_available():
            raise BackendNotAvailableError("Runtime service not available")
        
        backend_name = backend_name or self._backend_name or self._get_best_backend()
        backend = self._service.backend(backend_name)
        
        return Session(service=self._service, backend=backend)
    
    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get status of a runtime job."""
        try:
            job = self._service.job(job_id)
            status = job.status()
            
            return {
                'job_id': job_id,
                'status': status.name,
                'backend': getattr(job, 'backend', {}).name() if hasattr(job, 'backend') else 'unknown',
                'creation_date': job.creation_date.isoformat() if hasattr(job, 'creation_date') else None,
                'runtime_job': True
            }
            
        except Exception as e:
            return {
                'job_id': job_id,
                'status': 'UNKNOWN',
                'error': str(e)
            }
    
    def cancel_job(self, job_id: str) -> bool:
        """Cancel a runtime job."""
        try:
            job = self._service.job(job_id)
            job.cancel()
            return True
        except Exception as e:
            logger.error(f"Failed to cancel runtime job {job_id}: {e}")
            return False


class RuntimeSampler:
    """Wrapper for Qiskit Runtime Sampler primitive."""
    
    def __init__(self, 
                 service: QiskitRuntimeService,
                 backend_name: Optional[str] = None):
        """Initialize runtime sampler."""
        self.service = service
        self.backend_name = backend_name
        self._session = None
    
    def sample_circuits(self,
                       circuits: List[QuantumCircuit],
                       shots: int = 1000,
                       **kwargs) -> List[SamplingResult]:
        """Sample from quantum circuits."""
        backend = self.service.backend(self.backend_name) if self.backend_name else None
        
        with Session(service=self.service, backend=backend) as session:
            sampler = Sampler(session=session)
            sampler.options.default_shots = shots
            
            if 'resilience_level' in kwargs:
                sampler.options.resilience_level = kwargs['resilience_level']
            
            job = sampler.run(circuits)
            result = job.result()
            
            # Convert to SamplingResult objects
            sampling_results = []
            for i, quasi_dist in enumerate(result.quasi_dists):
                counts = self._quasi_dist_to_counts(quasi_dist, shots)
                probabilities = {k: v/shots for k, v in counts.items()}
                
                sampling_results.append(SamplingResult(
                    counts=counts,
                    probabilities=probabilities,
                    shots=shots,
                    execution_time=0.0,  # Not available from runtime
                    backend_name=self.backend_name or 'runtime',
                    success=True,
                    metadata={'job_id': job.job_id()}
                ))
            
            return sampling_results
    
    def _quasi_dist_to_counts(self, quasi_dist: Dict[int, float], shots: int) -> Dict[str, int]:
        """Convert quasi-distribution to counts."""
        counts = {}
        for outcome, probability in quasi_dist.items():
            n_bits = max(1, outcome.bit_length())
            bitstring = format(outcome, f'0{n_bits}b')
            count = int(probability * shots)
            if count > 0:
                counts[bitstring] = count
        return counts


class RuntimeEstimator:
    """Wrapper for Qiskit Runtime Estimator primitive."""
    
    def __init__(self, 
                 service: QiskitRuntimeService,
                 backend_name: Optional[str] = None):
        """Initialize runtime estimator."""
        self.service = service
        self.backend_name = backend_name
    
    def estimate_expectation_values(self,
                                  circuits: List[QuantumCircuit],
                                  observables: List[SparsePauliOp],
                                  **kwargs) -> List[EstimationResult]:
        """Estimate expectation values."""
        backend = self.service.backend(self.backend_name) if self.backend_name else None
        
        with Session(service=self.service, backend=backend) as session:
            estimator = Estimator(session=session)
            
            if 'resilience_level' in kwargs:
                estimator.options.resilience_level = kwargs['resilience_level']
            if 'shots' in kwargs:
                estimator.options.default_shots = kwargs['shots']
            
            job = estimator.run(circuits, observables)
            result = job.result()
            
            # Convert to EstimationResult objects
            estimation_results = []
            for i, expectation_value in enumerate(result.values):
                metadata = result.metadata[i]
                variance = metadata.get('variance')
                shots = metadata.get('shots', kwargs.get('shots', 1000))
                
                standard_error = None
                if variance is not None and shots > 0:
                    standard_error = (variance / shots) ** 0.5
                
                estimation_results.append(EstimationResult(
                    expectation_value=expectation_value,
                    variance=variance,
                    standard_error=standard_error,
                    shots=shots,
                    execution_time=0.0,  # Not available
                    backend_name=self.backend_name or 'runtime',
                    success=True,
                    metadata={'job_id': job.job_id()}
                ))
            
            return estimation_results


# Factory functions
def create_runtime_backend(backend_name: Optional[str] = None) -> QiskitRuntimeBackend:
    """Create Qiskit Runtime backend."""
    return QiskitRuntimeBackend(backend_name)


def create_runtime_sampler(backend_name: Optional[str] = None) -> RuntimeSampler:
    """Create Runtime sampler."""
    service = QiskitRuntimeService()
    return RuntimeSampler(service, backend_name)


def create_runtime_estimator(backend_name: Optional[str] = None) -> RuntimeEstimator:
    """Create Runtime estimator."""
    service = QiskitRuntimeService()
    return RuntimeEstimator(service, backend_name)
