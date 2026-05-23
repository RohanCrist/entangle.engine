"""Base interfaces for quantum computing components."""

from abc import ABC, abstractmethod
from typing import Union, Optional, List, Dict, Any, Tuple
import numpy as np
from dataclasses import dataclass
from enum import Enum

from ....core.exceptions import QuantumBackendError, QuantumExecutionError


class QuantumBackendType(Enum):
    """Types of quantum backends."""
    SIMULATOR = "simulator"
    HARDWARE = "hardware"
    RUNTIME = "runtime"


@dataclass
class QuantumResult:
    """Container for quantum computation results."""
    
    result: Any
    execution_time: float
    backend_name: str
    backend_type: QuantumBackendType
    shots: int
    success: bool
    error_message: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'result': self.result,
            'execution_time': self.execution_time,
            'backend_name': self.backend_name,
            'backend_type': self.backend_type.value,
            'shots': self.shots,
            'success': self.success,
            'error_message': self.error_message,
            'metadata': self.metadata or {}
        }


@dataclass
class QuantumCircuitSpec:
    """Specification for quantum circuit construction."""
    
    n_qubits: int
    parameters: Optional[Dict[str, float]] = None
    classical_bits: Optional[int] = None
    circuit_type: Optional[str] = None
    depth: Optional[int] = None
    
    def __post_init__(self):
        """Validate circuit specification."""
        if self.n_qubits <= 0:
            raise ValueError("Number of qubits must be positive")
        
        if self.classical_bits is None:
            self.classical_bits = self.n_qubits


class QuantumBackend(ABC):
    """Abstract base class for quantum backends."""
    
    def __init__(self, backend_name: str, backend_type: QuantumBackendType):
        """
        Initialize quantum backend.
        
        Args:
            backend_name: Name of the backend
            backend_type: Type of backend
        """
        self.backend_name = backend_name
        self.backend_type = backend_type
        self._is_available = False
        self._capabilities = {}
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if backend is available."""
        pass
    
    @abstractmethod
    def get_backend_properties(self) -> Dict[str, Any]:
        """Get backend properties and capabilities."""
        pass
    
    @abstractmethod
    def execute_circuit(self, 
                       circuit: Any, 
                       shots: int = 1000,
                       **kwargs) -> QuantumResult:
        """Execute quantum circuit on backend."""
        pass
    
    @abstractmethod
    def execute_circuits(self, 
                        circuits: List[Any], 
                        shots: int = 1000,
                        **kwargs) -> List[QuantumResult]:
        """Execute multiple quantum circuits."""
        pass
    
    def get_max_qubits(self) -> int:
        """Get maximum number of qubits supported."""
        properties = self.get_backend_properties()
        return properties.get('max_qubits', 32)
    
    def get_coupling_map(self) -> Optional[List[List[int]]]:
        """Get coupling map for hardware backends."""
        properties = self.get_backend_properties()
        return properties.get('coupling_map')
    
    def get_basis_gates(self) -> List[str]:
        """Get supported basis gates."""
        properties = self.get_backend_properties()
        return properties.get('basis_gates', ['u1', 'u2', 'u3', 'cx'])
    
    def validate_circuit(self, circuit: Any) -> bool:
        """Validate circuit for this backend."""
        # Basic validation - can be overridden
        try:
            # Check qubit count
            max_qubits = self.get_max_qubits()
            if hasattr(circuit, 'num_qubits'):
                if circuit.num_qubits > max_qubits:
                    return False
            
            return True
        except Exception:
            return False


class QuantumProcessor(ABC):
    """Abstract base class for quantum processors."""
    
    def __init__(self, backend: QuantumBackend):
        """
        Initialize quantum processor.
        
        Args:
            backend: Quantum backend to use
        """
        self.backend = backend
        self._cache = {}
    
    @abstractmethod
    def prepare_circuit(self, spec: QuantumCircuitSpec) -> Any:
        """Prepare quantum circuit from specification."""
        pass
    
    @abstractmethod
    def process(self, *args, **kwargs) -> QuantumResult:
        """Process quantum computation."""
        pass
    
    def validate_backend(self) -> bool:
        """Validate that backend is suitable for this processor."""
        return self.backend.is_available()
    
    def clear_cache(self) -> None:
        """Clear processor cache."""
        self._cache.clear()


class QuantumAlgorithm(ABC):
    """Abstract base class for quantum algorithms."""
    
    def __init__(self, processor: QuantumProcessor):
        """
        Initialize quantum algorithm.
        
        Args:
            processor: Quantum processor to use
        """
        self.processor = processor
        self._parameters = {}
        self._results = {}
    
    @abstractmethod
    def run(self, *args, **kwargs) -> QuantumResult:
        """Run the quantum algorithm."""
        pass
    
    @abstractmethod
    def get_circuit_depth(self) -> int:
        """Get circuit depth for this algorithm."""
        pass
    
    @abstractmethod
    def get_required_qubits(self) -> int:
        """Get number of qubits required."""
        pass
    
    def set_parameters(self, **parameters) -> None:
        """Set algorithm parameters."""
        self._parameters.update(parameters)
    
    def get_parameters(self) -> Dict[str, Any]:
        """Get algorithm parameters."""
        return self._parameters.copy()
    
    def validate_parameters(self) -> bool:
        """Validate algorithm parameters."""
        # Override in subclasses for specific validation
        return True


class QuantumErrorMitigation(ABC):
    """Abstract base class for quantum error mitigation."""
    
    @abstractmethod
    def apply_mitigation(self, 
                        results: Union[QuantumResult, List[QuantumResult]]) -> Union[QuantumResult, List[QuantumResult]]:
        """Apply error mitigation to quantum results."""
        pass
    
    @abstractmethod
    def calibrate(self, backend: QuantumBackend) -> None:
        """Calibrate error mitigation for specific backend."""
        pass


class QuantumOptimizer(ABC):
    """Abstract base class for quantum optimization algorithms."""
    
    def __init__(self, 
                 max_iterations: int = 100,
                 convergence_threshold: float = 1e-6):
        """
        Initialize quantum optimizer.
        
        Args:
            max_iterations: Maximum number of iterations
            convergence_threshold: Convergence threshold
        """
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self._iteration_count = 0
        self._convergence_history = []
    
    @abstractmethod
    def optimize(self, 
                cost_function: Any, 
                initial_parameters: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Optimize parameters using quantum algorithm.
        
        Args:
            cost_function: Cost function to minimize
            initial_parameters: Initial parameter values
            
        Returns:
            Tuple of (optimal_parameters, optimal_value)
        """
        pass
    
    def reset(self) -> None:
        """Reset optimizer state."""
        self._iteration_count = 0
        self._convergence_history.clear()
    
    def has_converged(self, current_value: float, previous_value: float) -> bool:
        """Check if optimization has converged."""
        return abs(current_value - previous_value) < self.convergence_threshold
    
    def get_convergence_history(self) -> List[float]:
        """Get convergence history."""
        return self._convergence_history.copy()


# Utility functions for quantum interfaces
def validate_quantum_state(state_vector: np.ndarray) -> bool:
    """Validate quantum state vector."""
    # Check if normalized
    norm = np.linalg.norm(state_vector)
    return np.isclose(norm, 1.0, atol=1e-10)


def fidelity(state1: np.ndarray, state2: np.ndarray) -> float:
    """Calculate fidelity between two quantum states."""
    return abs(np.vdot(state1, state2)) ** 2


def trace_distance(rho1: np.ndarray, rho2: np.ndarray) -> float:
    """Calculate trace distance between two density matrices."""
    diff = rho1 - rho2
    eigenvals = np.linalg.eigvals(diff @ diff.conj().T)
    return 0.5 * np.sum(np.sqrt(np.real(eigenvals)))


def quantum_fisher_information(state_vector: np.ndarray, 
                             generator: np.ndarray) -> float:
    """Calculate quantum Fisher information."""
    # Simplified implementation
    psi = state_vector.reshape(-1, 1)
    gen_psi = generator @ psi
    
    # QFI = 4 * (⟨∂ψ|∂ψ⟩ - |⟨ψ|∂ψ⟩|²)
    overlap = np.vdot(psi, gen_psi)
    norm_sq = np.vdot(gen_psi, gen_psi)
    
    return 4 * (np.real(norm_sq) - abs(overlap) ** 2)
