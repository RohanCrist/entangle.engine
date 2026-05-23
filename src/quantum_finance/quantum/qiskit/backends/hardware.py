"""Qiskit hardware backend implementations for real quantum devices."""

import time
import logging
from typing import Union, Optional, List, Dict, Any
from datetime import datetime, timedelta

from qiskit import IBMQ, transpile
from qiskit.circuit import QuantumCircuit
from qiskit.providers.ibmq import IBMQBackend
from qiskit.providers.ibmq.job import IBMQJob
from qiskit.transpiler import PassManager, CouplingMap
from qiskit.providers.jobstatus import JobStatus

from ..interfaces.base import (
    QuantumBackend, 
    QuantumBackendType, 
    QuantumResult
)
from ....core.config import get_quantum_config
from ....core.exceptions import (
    QuantumBackendError, 
    QuantumExecutionError,
    BackendNotAvailableError
)

logger = logging.getLogger(__name__)


class QiskitHardwareBackend(QuantumBackend):
    """Qiskit IBM Quantum hardware backend wrapper."""
    
    def __init__(self, backend_name: str):
        """
        Initialize IBM Quantum hardware backend.
        
        Args:
            backend_name: Name of IBM Quantum backend
        """
        super().__init__(backend_name, QuantumBackendType.HARDWARE)
        
        self._ibmq_backend = None
        self._provider = None
        self.config = get_quantum_config()
        
        self._initialize_backend()
    
    def _initialize_backend(self) -> None:
        """Initialize IBM Quantum backend."""
        try:
            # Load IBM Quantum account
            if not IBMQ.active_account():
                if hasattr(self.config, 'ibm_quantum_token') and self.config.ibm_quantum_token:
                    IBMQ.save_account(self.config.ibm_quantum_token, overwrite=True)
                IBMQ.load_account()
            
            # Get provider
            self._provider = IBMQ.get_provider(
                hub=getattr(self.config, 'ibm_quantum_hub', 'ibm-q'),
                group=getattr(self.config, 'ibm_quantum_group', 'open'),
                project=getattr(self.config, 'ibm_quantum_project', 'main')
            )
            
            # Get specific backend
            self._ibmq_backend = self._provider.get_backend(self.backend_name)
            self._is_available = True
            
            logger.info(f"Initialized hardware backend: {self.backend_name}")
            
        except Exception as e:
            logger.error(f"Failed to initialize hardware backend {self.backend_name}: {e}")
            self._is_available = False
            raise QuantumBackendError(f"Hardware backend initialization failed: {e}")
    
    def is_available(self) -> bool:
        """Check if hardware backend is available."""
        if not self._is_available or self._ibmq_backend is None:
            return False
        
        try:
            status = self._ibmq_backend.status()
            return status.operational
        except Exception:
            return False
    
    def get_backend_properties(self) -> Dict[str, Any]:
        """Get hardware backend properties."""
        if not self.is_available():
            return {}
        
        try:
            config = self._ibmq_backend.configuration()
            status = self._ibmq_backend.status()
            properties = self._ibmq_backend.properties()
            
            # Extract error rates
            error_rates = {}
            if properties:
                # Gate error rates
                for gate in properties.gates:
                    gate_name = gate.gate
                    if hasattr(gate, 'parameters') and gate.parameters:
                        error_rates[f"{gate_name}_error"] = gate.parameters[0].value
                
                # Readout error rates
                for i, qubit in enumerate(properties.qubits):
                    for param in qubit:
                        if param.name == 'readout_error':
                            error_rates[f"readout_error_q{i}"] = param.value
                
                # T1 and T2 times
                for i, qubit in enumerate(properties.qubits):
                    for param in qubit:
                        if param.name == 'T1':
                            error_rates[f"T1_q{i}"] = param.value
                        elif param.name == 'T2':
                            error_rates[f"T2_q{i}"] = param.value
            
            backend_props = {
                'backend_name': self.backend_name,
                'backend_type': self.backend_type.value,
                'simulator': False,
                'local': False,
                'max_qubits': config.n_qubits,
                'max_shots': config.max_shots,
                'basis_gates': config.basis_gates,
                'coupling_map': config.coupling_map,
                'conditional': config.conditional,
                'memory': config.memory,
                'open_pulse': config.open_pulse,
                'max_experiments': config.max_experiments,
                'operational': status.operational,
                'pending_jobs': status.pending_jobs,
                'status_msg': status.status_msg,
                'error_rates': error_rates,
                'calibration_date': properties.last_update_date.isoformat() if properties else None
            }
            
            return backend_props
            
        except Exception as e:
            logger.error(f"Failed to get properties for {self.backend_name}: {e}")
            return {}
    
    def execute_circuit(self, 
                       circuit: QuantumCircuit, 
                       shots: int = 1000,
                       **kwargs) -> QuantumResult:
        """
        Execute single quantum circuit on hardware.
        
        Args:
            circuit: Quantum circuit to execute
            shots: Number of shots
            **kwargs: Additional execution parameters
            
        Returns:
            Quantum execution result
        """
        if not self.is_available():
            raise BackendNotAvailableError(f"Hardware backend {self.backend_name} not available")
        
        start_time = time.time()
        
        try:
            # Transpile circuit for hardware
            transpiled_circuit = self._transpile_circuit(circuit, **kwargs)
            
            # Submit job
            job = self._ibmq_backend.run(
                transpiled_circuit,
                shots=shots,
                memory=kwargs.get('memory', False),
                max_credits=kwargs.get('max_credits', 10)
            )
            
            logger.info(f"Submitted job {job.job_id()} to {self.backend_name}")
            
            # Wait for completion
            result = self._wait_for_job(job, **kwargs)
            execution_time = time.time() - start_time
            
            if result is not None:
                counts = result.get_counts(transpiled_circuit)
                
                return QuantumResult(
                    result=counts,
                    execution_time=execution_time,
                    backend_name=self.backend_name,
                    backend_type=self.backend_type,
                    shots=shots,
                    success=True,
                    metadata={
                        'job_id': job.job_id(),
                        'qiskit_result': result,
                        'transpiled': True,
                        'queue_time': getattr(job, 'queue_info', {}).get('queue_time', 0),
                        'execution_date': datetime.now().isoformat()
                    }
                )
            else:
                raise QuantumExecutionError("Job failed or was cancelled")
                
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Hardware circuit execution failed: {e}")
            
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
        Execute multiple quantum circuits on hardware.
        
        Args:
            circuits: List of quantum circuits
            shots: Number of shots per circuit
            **kwargs: Additional execution parameters
            
        Returns:
            List of quantum execution results
        """
        if not self.is_available():
            raise BackendNotAvailableError(f"Hardware backend {self.backend_name} not available")
        
        start_time = time.time()
        results = []
        
        try:
            # Transpile all circuits
            transpiled_circuits = []
            for circuit in circuits:
                transpiled = self._transpile_circuit(circuit, **kwargs)
                transpiled_circuits.append(transpiled)
            
            # Submit batch job
            job = self._ibmq_backend.run(
                transpiled_circuits,
                shots=shots,
                memory=kwargs.get('memory', False),
                max_credits=kwargs.get('max_credits', 10)
            )
            
            logger.info(f"Submitted batch job {job.job_id()} with {len(circuits)} circuits")
            
            # Wait for completion
            result = self._wait_for_job(job, **kwargs)
            total_execution_time = time.time() - start_time
            
            if result is not None:
                # Process results for each circuit
                for i, circuit in enumerate(transpiled_circuits):
                    try:
                        counts = result.get_counts(i)
                        
                        results.append(QuantumResult(
                            result=counts,
                            execution_time=total_execution_time / len(circuits),  # Approximate
                            backend_name=self.backend_name,
                            backend_type=self.backend_type,
                            shots=shots,
                            success=True,
                            metadata={
                                'job_id': job.job_id(),
                                'circuit_index': i,
                                'batch_execution': True,
                                'transpiled': True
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
            else:
                # Job failed - return failed results for all circuits
                for i in range(len(circuits)):
                    results.append(QuantumResult(
                        result=None,
                        execution_time=0,
                        backend_name=self.backend_name,
                        backend_type=self.backend_type,
                        shots=shots,
                        success=False,
                        error_message="Batch job failed"
                    ))
                    
        except Exception as e:
            logger.error(f"Batch hardware execution failed: {e}")
            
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
    
    def _transpile_circuit(self, circuit: QuantumCircuit, **kwargs) -> QuantumCircuit:
        """Transpile circuit for hardware backend."""
        optimization_level = kwargs.get('optimization_level', self.config.optimization_level)
        
        transpiled = transpile(
            circuit,
            backend=self._ibmq_backend,
            optimization_level=optimization_level,
            seed_transpiler=kwargs.get('seed_transpiler', None)
        )
        
        return transpiled
    
    def _wait_for_job(self, job: IBMQJob, timeout: Optional[int] = None, **kwargs) -> Optional[Any]:
        """
        Wait for job completion with optional timeout.
        
        Args:
            job: IBM Quantum job
            timeout: Timeout in seconds
            **kwargs: Additional parameters
            
        Returns:
            Job result or None if failed
        """
        if timeout is None:
            timeout = kwargs.get('max_execution_time', 3600)  # 1 hour default
        
        try:
            # Monitor job status
            start_time = time.time()
            
            while True:
                status = job.status()
                
                if status == JobStatus.DONE:
                    return job.result()
                elif status in [JobStatus.CANCELLED, JobStatus.ERROR]:
                    logger.error(f"Job {job.job_id()} failed with status: {status}")
                    return None
                elif time.time() - start_time > timeout:
                    logger.error(f"Job {job.job_id()} timed out after {timeout} seconds")
                    try:
                        job.cancel()
                    except:
                        pass
                    return None
                
                # Wait before checking again
                time.sleep(min(10, max(1, timeout / 100)))  # Adaptive polling
                
        except Exception as e:
            logger.error(f"Error waiting for job {job.job_id()}: {e}")
            return None
    
    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get status of a submitted job."""
        try:
            job = self._ibmq_backend.retrieve_job(job_id)
            status = job.status()
            
            job_info = {
                'job_id': job_id,
                'status': status.name,
                'backend': self.backend_name,
                'creation_date': job.creation_date().isoformat() if job.creation_date() else None,
                'queue_info': getattr(job, 'queue_info', lambda: {})()
            }
            
            if status == JobStatus.DONE:
                result = job.result()
                job_info['success'] = result.success
                job_info['completion_date'] = getattr(result, 'date', datetime.now()).isoformat()
            
            return job_info
            
        except Exception as e:
            return {
                'job_id': job_id,
                'status': 'UNKNOWN',
                'error': str(e)
            }
    
    def cancel_job(self, job_id: str) -> bool:
        """Cancel a submitted job."""
        try:
            job = self._ibmq_backend.retrieve_job(job_id)
            job.cancel()
            return True
        except Exception as e:
            logger.error(f"Failed to cancel job {job_id}: {e}")
            return False
    
    def get_queue_status(self) -> Dict[str, Any]:
        """Get current queue status for the backend."""
        try:
            status = self._ibmq_backend.status()
            return {
                'backend': self.backend_name,
                'operational': status.operational,
                'pending_jobs': status.pending_jobs,
                'status_message': status.status_msg
            }
        except Exception as e:
            return {
                'backend': self.backend_name,
                'operational': False,
                'error': str(e)
            }


# Factory functions for common IBM Quantum backends
def create_ibm_washington() -> QiskitHardwareBackend:
    """Create IBM Washington (127-qubit) backend."""
    return QiskitHardwareBackend('ibm_washington')


def create_ibm_brooklyn() -> QiskitHardwareBackend:
    """Create IBM Brooklyn (65-qubit) backend."""
    return QiskitHardwareBackend('ibm_brooklyn')


def create_ibm_lagos() -> QiskitHardwareBackend:
    """Create IBM Lagos (7-qubit) backend."""
    return QiskitHardwareBackend('ibm_lagos')


def create_ibm_perth() -> QiskitHardwareBackend:
    """Create IBM Perth (7-qubit) backend."""
    return QiskitHardwareBackend('ibm_perth')


def get_available_hardware_backends() -> List[str]:
    """Get list of available IBM Quantum hardware backends."""
    try:
        if not IBMQ.active_account():
            IBMQ.load_account()
        
        provider = IBMQ.get_provider(hub='ibm-q', group='open', project='main')
        backends = provider.backends(simulator=False, operational=True)
        
        return [backend.name() for backend in backends]
        
    except Exception as e:
        logger.error(f"Failed to get available backends: {e}")
        return []


def get_least_busy_backend(min_qubits: int = 5) -> Optional[str]:
    """Get the least busy hardware backend with minimum qubits."""
    try:
        if not IBMQ.active_account():
            IBMQ.load_account()
        
        provider = IBMQ.get_provider(hub='ibm-q', group='open', project='main')
        
        # Filter backends by qubit count and operational status
        backends = provider.backends(
            filters=lambda x: (
                not x.configuration().simulator and
                x.configuration().n_qubits >= min_qubits and
                x.status().operational
            )
        )
        
        if not backends:
            return None
        
        # Find least busy backend
        least_busy = min(backends, key=lambda x: x.status().pending_jobs)
        return least_busy.name()
        
    except Exception as e:
        logger.error(f"Failed to find least busy backend: {e}")
        return None
