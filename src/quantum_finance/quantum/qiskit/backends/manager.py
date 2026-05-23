"""Quantum backend manager for Qiskit integration."""

import logging
from typing import Union, Optional, List, Dict, Any, Type
from dataclasses import dataclass, field
import time

from qiskit import IBMQ, Aer
from qiskit.providers import Backend, BaseBackend
from qiskit.providers.ibmq import IBMQBackend
from qiskit.providers.aer import AerBackend

from ..interfaces.base import QuantumBackend, QuantumBackendType, QuantumResult
from ....core.config import get_quantum_config
from ....core.exceptions import (
    QuantumBackendError, 
    BackendNotAvailableError,
    ConfigurationError
)

logger = logging.getLogger(__name__)


@dataclass
class BackendStatus:
    """Status information for a quantum backend."""
    name: str
    backend_type: QuantumBackendType
    is_available: bool
    is_operational: bool = True
    pending_jobs: int = 0
    queue_length: int = 0
    max_qubits: int = 0
    basis_gates: List[str] = field(default_factory=list)
    coupling_map: Optional[List[List[int]]] = None
    error_rates: Optional[Dict[str, float]] = None
    last_updated: Optional[float] = None

    @property
    def is_ready(self) -> bool:
        """Check if backend is ready for execution."""
        return self.is_available and self.is_operational


class QuantumBackendManager:
    """Manager for quantum computing backends."""
    
    def __init__(self):
        """Initialize backend manager."""
        self.config = get_quantum_config()
        self._backends = {}
        self._backend_status = {}
        self._ibmq_loaded = False
        
        # Initialize available backends
        self._initialize_backends()
    
    def _initialize_backends(self) -> None:
        """Initialize and register available backends."""
        try:
            # Initialize local simulators
            self._register_local_simulators()
            
            # Initialize IBM Quantum backends if credentials available
            if self.config.backend_type == QuantumBackendType.HARDWARE:
                self._initialize_ibmq()
                
        except Exception as e:
            logger.warning(f"Backend initialization warning: {e}")
    
    def _register_local_simulators(self) -> None:
        """Register local Qiskit Aer simulators."""
        try:
            # Get available Aer backends
            aer_backends = Aer.backends()
            
            for backend in aer_backends:
                backend_name = backend.name()
                
                self._backends[backend_name] = backend
                self._backend_status[backend_name] = BackendStatus(
                    name=backend_name,
                    backend_type=QuantumBackendType.SIMULATOR,
                    is_available=True,
                    is_operational=True,
                    max_qubits=getattr(backend.configuration(), 'n_qubits', 32),
                    basis_gates=getattr(backend.configuration(), 'basis_gates', []),
                    last_updated=time.time()
                )
                
                logger.info(f"Registered simulator: {backend_name}")
                
        except Exception as e:
            logger.error(f"Failed to register local simulators: {e}")
    
    def _initialize_ibmq(self) -> None:
        """Initialize IBM Quantum backends."""
        try:
            # Check if already loaded
            if self._ibmq_loaded:
                return
            
            # Load IBM Quantum account
            if hasattr(self.config, 'ibm_quantum_token') and self.config.ibm_quantum_token:
                IBMQ.save_account(
                    self.config.ibm_quantum_token,
                    overwrite=True
                )
                
            # Load account
            IBMQ.load_account()
            
            # Get provider
            provider = IBMQ.get_provider(
                hub='ibm-q',
                group='open',
                project='main'
            )
            
            # Register IBM backends
            ibm_backends = provider.backends()
            
            for backend in ibm_backends:
                backend_name = backend.name()
                
                # Skip simulators if we only want hardware
                if 'simulator' in backend_name.lower() and self.config.backend_type == QuantumBackendType.HARDWARE:
                    continue
                
                self._backends[backend_name] = backend
                
                # Get backend status
                try:
                    status = backend.status()
                    config = backend.configuration()
                    properties = backend.properties()
                    
                    # Extract error rates if available
                    error_rates = {}
                    if properties:
                        # Gate errors
                        for gate in properties.gates:
                            error_rates[f"{gate.gate}_error"] = gate.parameters[0].value
                        
                        # Readout errors
                        for qubit_idx, qubit in enumerate(properties.qubits):
                            for param in qubit:
                                if param.name == 'readout_error':
                                    error_rates[f"readout_error_q{qubit_idx}"] = param.value
                    
                    self._backend_status[backend_name] = BackendStatus(
                        name=backend_name,
                        backend_type=QuantumBackendType.HARDWARE if not config.simulator else QuantumBackendType.SIMULATOR,
                        is_available=status.operational,
                        is_operational=status.operational,
                        pending_jobs=status.pending_jobs,
                        queue_length=getattr(status, 'queue_length', 0),
                        max_qubits=config.n_qubits,
                        basis_gates=config.basis_gates,
                        coupling_map=config.coupling_map,
                        error_rates=error_rates,
                        last_updated=time.time()
                    )
                    
                    logger.info(f"Registered IBM backend: {backend_name}")
                    
                except Exception as e:
                    logger.warning(f"Failed to get status for {backend_name}: {e}")
                    
                    # Register with minimal info
                    self._backend_status[backend_name] = BackendStatus(
                        name=backend_name,
                        backend_type=QuantumBackendType.HARDWARE,
                        is_available=False,
                        last_updated=time.time()
                    )
            
            self._ibmq_loaded = True
            
        except Exception as e:
            logger.error(f"Failed to initialize IBM Quantum backends: {e}")
            raise ConfigurationError(f"IBM Quantum initialization failed: {e}")
    
    def get_backend(self, backend_name: str) -> Backend:
        """
        Get backend by name.
        
        Args:
            backend_name: Name of the backend
            
        Returns:
            Qiskit backend instance
            
        Raises:
            BackendNotAvailableError: If backend not found or not available
        """
        if backend_name not in self._backends:
            raise BackendNotAvailableError(f"Backend '{backend_name}' not found")
        
        backend = self._backends[backend_name]
        status = self._backend_status.get(backend_name)
        
        if status and not status.is_ready:
            raise BackendNotAvailableError(f"Backend '{backend_name}' is not ready")
        
        return backend
    
    def get_best_backend(self, 
                        backend_type: Optional[QuantumBackendType] = None,
                        min_qubits: int = 1,
                        max_queue_length: Optional[int] = None) -> str:
        """
        Get best available backend based on criteria.
        
        Args:
            backend_type: Type of backend to find
            min_qubits: Minimum number of qubits required
            max_queue_length: Maximum acceptable queue length
            
        Returns:
            Name of best backend
            
        Raises:
            BackendNotAvailableError: If no suitable backend found
        """
        candidates = []
        
        for name, status in self._backend_status.items():
            # Filter by availability
            if not status.is_ready:
                continue
            
            # Filter by backend type
            if backend_type and status.backend_type != backend_type:
                continue
            
            # Filter by qubit count
            if status.max_qubits < min_qubits:
                continue
            
            # Filter by queue length
            if max_queue_length and status.queue_length > max_queue_length:
                continue
            
            candidates.append((name, status))
        
        if not candidates:
            raise BackendNotAvailableError("No suitable backend found")
        
        # Score backends (prefer fewer pending jobs, more qubits)
        def score_backend(item):
            name, status = item
            score = 0
            
            # Prefer simulators for quick execution
            if status.backend_type == QuantumBackendType.SIMULATOR:
                score += 100
            
            # Prefer backends with more qubits
            score += status.max_qubits
            
            # Penalize pending jobs
            score -= status.pending_jobs * 10
            
            # Penalize queue length
            score -= status.queue_length * 5
            
            return score
        
        # Return best backend
        best_backend = max(candidates, key=score_backend)
        return best_backend[0]
    
    def list_backends(self, 
                     backend_type: Optional[QuantumBackendType] = None,
                     available_only: bool = True) -> List[str]:
        """
        List available backends.
        
        Args:
            backend_type: Filter by backend type
            available_only: Only list available backends
            
        Returns:
            List of backend names
        """
        backend_names = []
        
        for name, status in self._backend_status.items():
            # Filter by availability
            if available_only and not status.is_ready:
                continue
            
            # Filter by type
            if backend_type and status.backend_type != backend_type:
                continue
            
            backend_names.append(name)
        
        return sorted(backend_names)
    
    def get_backend_status(self, backend_name: str) -> BackendStatus:
        """
        Get status information for backend.
        
        Args:
            backend_name: Name of backend
            
        Returns:
            Backend status information
        """
        if backend_name not in self._backend_status:
            raise BackendNotAvailableError(f"Backend '{backend_name}' not found")
        
        return self._backend_status[backend_name]
    
    def update_backend_status(self, backend_name: str) -> None:
        """
        Update status information for a backend.
        
        Args:
            backend_name: Name of backend to update
        """
        if backend_name not in self._backends:
            return
        
        backend = self._backends[backend_name]
        
        try:
            # Update status for IBM backends
            if isinstance(backend, IBMQBackend):
                status = backend.status()
                properties = backend.properties()
                
                # Update error rates
                error_rates = {}
                if properties:
                    for gate in properties.gates:
                        error_rates[f"{gate.gate}_error"] = gate.parameters[0].value
                
                self._backend_status[backend_name].is_operational = status.operational
                self._backend_status[backend_name].pending_jobs = status.pending_jobs
                self._backend_status[backend_name].queue_length = getattr(status, 'queue_length', 0)
                self._backend_status[backend_name].error_rates = error_rates
                self._backend_status[backend_name].last_updated = time.time()
                
            # Simulators are always operational
            elif isinstance(backend, AerBackend):
                self._backend_status[backend_name].is_operational = True
                self._backend_status[backend_name].last_updated = time.time()
                
        except Exception as e:
            logger.warning(f"Failed to update status for {backend_name}: {e}")
            self._backend_status[backend_name].is_operational = False
    
    def refresh_all_backends(self) -> None:
        """Refresh status for all backends."""
        for backend_name in self._backends.keys():
            self.update_backend_status(backend_name)
    
    def get_backend_info(self) -> Dict[str, Dict[str, Any]]:
        """Get comprehensive information about all backends."""
        info = {}
        
        for name, status in self._backend_status.items():
            info[name] = {
                'type': status.backend_type.value,
                'available': status.is_ready,
                'qubits': status.max_qubits,
                'pending_jobs': status.pending_jobs,
                'queue_length': status.queue_length,
                'basis_gates': status.basis_gates,
                'coupling_map': status.coupling_map,
                'error_rates': status.error_rates,
                'last_updated': status.last_updated
            }
        
        return info
    
    def cleanup(self) -> None:
        """Cleanup backend manager resources."""
        self._backends.clear()
        self._backend_status.clear()
        
        # Optionally delete saved IBM account
        # IBMQ.delete_account()


# Global backend manager instance
_backend_manager = None


def get_backend_manager() -> QuantumBackendManager:
    """Get global backend manager instance."""
    global _backend_manager
    
    if _backend_manager is None:
        _backend_manager = QuantumBackendManager()
    
    return _backend_manager


def get_backend(backend_name: Optional[str] = None) -> Backend:
    """
    Get quantum backend.
    
    Args:
        backend_name: Name of backend (uses best if None)
        
    Returns:
        Qiskit backend instance
    """
    manager = get_backend_manager()
    
    if backend_name is None:
        # Get best available backend
        config = get_quantum_config()
        backend_name = manager.get_best_backend(
            backend_type=config.backend_type,
            min_qubits=1
        )
    
    return manager.get_backend(backend_name)


def list_available_backends(backend_type: Optional[QuantumBackendType] = None) -> List[str]:
    """List available quantum backends."""
    manager = get_backend_manager()
    return manager.list_backends(backend_type=backend_type)


def get_backend_status_info(backend_name: str) -> Dict[str, Any]:
    """Get status information for a backend."""
    manager = get_backend_manager()
    status = manager.get_backend_status(backend_name)
    
    return {
        'name': status.name,
        'type': status.backend_type.value,
        'available': status.is_ready,
        'operational': status.is_operational,
        'qubits': status.max_qubits,
        'pending_jobs': status.pending_jobs,
        'queue_length': status.queue_length,
        'basis_gates': status.basis_gates,
        'coupling_map': status.coupling_map,
        'error_rates': status.error_rates
    }
