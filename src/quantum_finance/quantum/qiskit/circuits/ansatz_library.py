"""Library of quantum ansatz circuits for variational algorithms."""

import numpy as np
from typing import List, Dict, Optional, Union, Tuple, Callable
from abc import ABC, abstractmethod

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter, ParameterVector
from qiskit.circuit.library import (
    RealAmplitudes, EfficientSU2, TwoLocal, 
    NLocal, ExcitationPreserving
)

from ....core.exceptions import InvalidParameterError
from ....core.utils import validate_input


class VariationalAnsatz(ABC):
    """Base class for variational quantum ansatz."""
    
    def __init__(self, num_qubits: int, num_parameters: Optional[int] = None):
        """
        Initialize variational ansatz.
        
        Args:
            num_qubits: Number of qubits
            num_parameters: Number of parameters (auto-calculated if None)
        """
        if num_qubits <= 0:
            raise InvalidParameterError("Number of qubits must be positive")
        
        self.num_qubits = num_qubits
        self.num_parameters = num_parameters
        self.parameters = None
        self._circuit = None
        
    @abstractmethod
    def construct_circuit(self) -> QuantumCircuit:
        """Construct the ansatz circuit."""
        pass
    
    def bind_parameters(self, parameter_values: np.ndarray) -> QuantumCircuit:
        """Bind parameter values to create concrete circuit."""
        if self._circuit is None:
            self.construct_circuit()
        
        if len(parameter_values) != len(self.parameters):
            raise InvalidParameterError("Parameter count mismatch")
        
        param_dict = {param: value for param, value in zip(self.parameters, parameter_values)}
        return self._circuit.bind_parameters(param_dict)
    
    def get_parameter_count(self) -> int:
        """Get total number of parameters."""
        if self.parameters is not None:
            return len(self.parameters)
        return self.num_parameters or 0


class HardwareEfficientAnsatz(VariationalAnsatz):
    """Hardware-efficient ansatz with alternating rotation and entanglement layers."""
    
    def __init__(self, 
                 num_qubits: int,
                 depth: int = 1,
                 rotation_gates: List[str] = None,
                 entanglement: str = "circular",
                 skip_final_rotation: bool = False):
        """
        Initialize hardware-efficient ansatz.
        
        Args:
            num_qubits: Number of qubits
            depth: Number of ansatz layers
            rotation_gates: List of single-qubit rotation gates
            entanglement: Entanglement pattern ('circular', 'linear', 'full')
            skip_final_rotation: Whether to skip final rotation layer
        """
        self.depth = depth
        self.rotation_gates = rotation_gates or ['ry', 'rz']
        self.entanglement = entanglement
        self.skip_final_rotation = skip_final_rotation
        
        # Calculate number of parameters
        num_rotation_layers = depth + (0 if skip_final_rotation else 1)
        num_params = num_qubits * len(self.rotation_gates) * num_rotation_layers
        
        super().__init__(num_qubits, num_params)
        
    def construct_circuit(self) -> QuantumCircuit:
        """Construct hardware-efficient ansatz circuit."""
        if self._circuit is not None:
            return self._circuit
        
        # Create parameters
        self.parameters = ParameterVector('θ', self.num_parameters)
        
        # Create circuit
        circuit = QuantumCircuit(self.num_qubits)
        param_index = 0
        
        # Initial rotation layer
        for qubit in range(self.num_qubits):
            for gate in self.rotation_gates:
                if gate == 'rx':
                    circuit.rx(self.parameters[param_index], qubit)
                elif gate == 'ry':
                    circuit.ry(self.parameters[param_index], qubit)
                elif gate == 'rz':
                    circuit.rz(self.parameters[param_index], qubit)
                param_index += 1
        
        # Alternating entanglement and rotation layers
        for layer in range(self.depth):
            # Entanglement layer
            self._add_entanglement_layer(circuit)
            
            # Rotation layer (if not skipping final or not final layer)
            if not self.skip_final_rotation or layer < self.depth - 1:
                for qubit in range(self.num_qubits):
                    for gate in self.rotation_gates:
                        if gate == 'rx':
                            circuit.rx(self.parameters[param_index], qubit)
                        elif gate == 'ry':
                            circuit.ry(self.parameters[param_index], qubit)
                        elif gate == 'rz':
                            circuit.rz(self.parameters[param_index], qubit)
                        param_index += 1
        
        self._circuit = circuit
        return circuit
    
    def _add_entanglement_layer(self, circuit: QuantumCircuit) -> None:
        """Add entanglement layer to circuit."""
        if self.entanglement == "circular":
            for qubit in range(self.num_qubits):
                circuit.cx(qubit, (qubit + 1) % self.num_qubits)
                
        elif self.entanglement == "linear":
            for qubit in range(self.num_qubits - 1):
                circuit.cx(qubit, qubit + 1)
                
        elif self.entanglement == "full":
            for i in range(self.num_qubits):
                for j in range(i + 1, self.num_qubits):
                    circuit.cx(i, j)
                    
        elif self.entanglement == "pairwise":
            # Pair neighboring qubits
            for i in range(0, self.num_qubits - 1, 2):
                circuit.cx(i, i + 1)
                
        else:
            raise InvalidParameterError(f"Unknown entanglement pattern: {self.entanglement}")


class ChemistryInspiredAnsatz(VariationalAnsatz):
    """Chemistry-inspired ansatz with excitation-preserving gates."""
    
    def __init__(self, 
                 num_qubits: int,
                 depth: int = 1,
                 excitations: str = "both"):
        """
        Initialize chemistry-inspired ansatz.
        
        Args:
            num_qubits: Number of qubits
            depth: Number of ansatz layers
            excitations: Type of excitations ('single', 'double', 'both')
        """
        self.depth = depth
        self.excitations = excitations
        
        # Calculate number of parameters based on excitations
        num_single = num_qubits * (num_qubits - 1) // 2  # Single excitations
        num_double = num_qubits * (num_qubits - 1) * (num_qubits - 2) * (num_qubits - 3) // 8  # Double excitations
        
        if excitations == "single":
            num_params = num_single * depth
        elif excitations == "double":
            num_params = num_double * depth
        else:  # both
            num_params = (num_single + num_double) * depth
        
        super().__init__(num_qubits, num_params)
    
    def construct_circuit(self) -> QuantumCircuit:
        """Construct chemistry-inspired ansatz circuit."""
        if self._circuit is not None:
            return self._circuit
        
        # Use Qiskit's ExcitationPreserving ansatz
        ansatz = ExcitationPreserving(
            num_qubits=self.num_qubits,
            mode='iswap',  # Use iSWAP gates
            entanglement='full',
            reps=self.depth
        )
        
        self.parameters = ansatz.parameters
        self.num_parameters = len(self.parameters)
        self._circuit = ansatz
        
        return self._circuit


class ProblemSpecificAnsatz(VariationalAnsatz):
    """Problem-specific ansatz for quantum finance applications."""
    
    def __init__(self, 
                 num_qubits: int,
                 problem_type: str = "portfolio",
                 depth: int = 1):
        """
        Initialize problem-specific ansatz.
        
        Args:
            num_qubits: Number of qubits
            problem_type: Type of finance problem ('portfolio', 'option', 'risk')
            depth: Number of ansatz layers
        """
        self.problem_type = problem_type
        self.depth = depth
        
        super().__init__(num_qubits)
        
    def construct_circuit(self) -> QuantumCircuit:
        """Construct problem-specific ansatz circuit."""
        if self._circuit is not None:
            return self._circuit
        
        if self.problem_type == "portfolio":
            return self._construct_portfolio_ansatz()
        elif self.problem_type == "option":
            return self._construct_option_ansatz()
        elif self.problem_type == "risk":
            return self._construct_risk_ansatz()
        else:
            raise InvalidParameterError(f"Unknown problem type: {self.problem_type}")
    
    def _construct_portfolio_ansatz(self) -> QuantumCircuit:
        """Construct ansatz for portfolio optimization."""
        # Portfolio ansatz with weight constraints
        num_params = self.num_qubits * 2 * self.depth  # RY and RZ for each qubit per layer
        self.parameters = ParameterVector('θ', num_params)
        
        circuit = QuantumCircuit(self.num_qubits)
        param_index = 0
        
        for layer in range(self.depth):
            # Rotation layer
            for qubit in range(self.num_qubits):
                circuit.ry(self.parameters[param_index], qubit)
                param_index += 1
                circuit.rz(self.parameters[param_index], qubit)
                param_index += 1
            
            # Entanglement layer with financial meaning
            # Connect assets that might be correlated
            for i in range(self.num_qubits - 1):
                circuit.cx(i, i + 1)
            
            # Add global correlation
            if self.num_qubits > 2:
                circuit.cx(0, self.num_qubits - 1)
        
        self._circuit = circuit
        self.num_parameters = num_params
        return circuit
    
    def _construct_option_ansatz(self) -> QuantumCircuit:
        """Construct ansatz for option pricing."""
        # Option ansatz with price evolution structure
        num_params = self.num_qubits * 3 * self.depth  # RX, RY, RZ
        self.parameters = ParameterVector('θ', num_params)
        
        circuit = QuantumCircuit(self.num_qubits)
        param_index = 0
        
        for layer in range(self.depth):
            # Price evolution layer
            for qubit in range(self.num_qubits):
                circuit.rx(self.parameters[param_index], qubit)
                param_index += 1
                circuit.ry(self.parameters[param_index], qubit)
                param_index += 1
                circuit.rz(self.parameters[param_index], qubit)
                param_index += 1
            
            # Time evolution coupling
            for i in range(self.num_qubits - 1):
                circuit.cz(i, i + 1)
        
        self._circuit = circuit
        self.num_parameters = num_params
        return circuit
    
    def _construct_risk_ansatz(self) -> QuantumCircuit:
        """Construct ansatz for risk analysis."""
        # Risk ansatz with tail correlation structure
        num_params = self.num_qubits * 2 * self.depth
        self.parameters = ParameterVector('θ', num_params)
        
        circuit = QuantumCircuit(self.num_qubits)
        param_index = 0
        
        for layer in range(self.depth):
            # Risk factor layer
            for qubit in range(self.num_qubits):
                circuit.ry(self.parameters[param_index], qubit)
                param_index += 1
            
            # Tail dependency layer
            for i in range(0, self.num_qubits - 1, 2):
                circuit.cz(i, i + 1)
            
            # Global risk factor coupling
            for qubit in range(self.num_qubits):
                circuit.rz(self.parameters[param_index], qubit)
                param_index += 1
            
            # Cross-asset tail correlation
            for i in range(1, self.num_qubits - 1, 2):
                circuit.cz(i, i + 1)
        
        self._circuit = circuit
        self.num_parameters = num_params
        return circuit


class AdaptiveAnsatz(VariationalAnsatz):
    """Adaptive ansatz that grows during optimization."""
    
    def __init__(self, 
                 num_qubits: int,
                 initial_depth: int = 1,
                 max_depth: int = 5,
                 growth_strategy: str = "gradual"):
        """
        Initialize adaptive ansatz.
        
        Args:
            num_qubits: Number of qubits
            initial_depth: Initial depth
            max_depth: Maximum depth
            growth_strategy: Strategy for growing ('gradual', 'doubling')
        """
        self.initial_depth = initial_depth
        self.max_depth = max_depth
        self.growth_strategy = growth_strategy
        self.current_depth = initial_depth
        
        super().__init__(num_qubits)
        
    def construct_circuit(self) -> QuantumCircuit:
        """Construct adaptive ansatz circuit."""
        # Use hardware-efficient ansatz with current depth
        he_ansatz = HardwareEfficientAnsatz(
            self.num_qubits, 
            depth=self.current_depth
        )
        
        self._circuit = he_ansatz.construct_circuit()
        self.parameters = he_ansatz.parameters
        self.num_parameters = he_ansatz.num_parameters
        
        return self._circuit
    
    def grow_ansatz(self) -> bool:
        """
        Grow the ansatz depth.
        
        Returns:
            True if ansatz was grown, False if at maximum depth
        """
        if self.current_depth >= self.max_depth:
            return False
        
        if self.growth_strategy == "gradual":
            self.current_depth += 1
        elif self.growth_strategy == "doubling":
            self.current_depth = min(self.current_depth * 2, self.max_depth)
        
        # Reset circuit to force reconstruction
        self._circuit = None
        self.parameters = None
        
        return True
    
    def reset_depth(self) -> None:
        """Reset to initial depth."""
        self.current_depth = self.initial_depth
        self._circuit = None
        self.parameters = None


class SymmetryPreservingAnsatz(VariationalAnsatz):
    """Ansatz that preserves certain symmetries."""
    
    def __init__(self, 
                 num_qubits: int,
                 symmetry_type: str = "particle_number",
                 depth: int = 1):
        """
        Initialize symmetry-preserving ansatz.
        
        Args:
            num_qubits: Number of qubits
            symmetry_type: Type of symmetry to preserve
            depth: Number of layers
        """
        self.symmetry_type = symmetry_type
        self.depth = depth
        
        super().__init__(num_qubits)
        
    def construct_circuit(self) -> QuantumCircuit:
        """Construct symmetry-preserving ansatz."""
        if self._circuit is not None:
            return self._circuit
        
        if self.symmetry_type == "particle_number":
            # Use excitation-preserving gates
            ansatz = ExcitationPreserving(
                num_qubits=self.num_qubits,
                reps=self.depth
            )
            
        elif self.symmetry_type == "parity":
            # Custom parity-preserving ansatz
            ansatz = self._construct_parity_preserving()
            
        else:
            raise InvalidParameterError(f"Unknown symmetry type: {self.symmetry_type}")
        
        self._circuit = ansatz
        self.parameters = ansatz.parameters
        self.num_parameters = len(self.parameters)
        
        return self._circuit
    
    def _construct_parity_preserving(self) -> QuantumCircuit:
        """Construct parity-preserving ansatz."""
        num_params = self.num_qubits * self.depth
        self.parameters = ParameterVector('θ', num_params)
        
        circuit = QuantumCircuit(self.num_qubits)
        param_index = 0
        
        for layer in range(self.depth):
            # Parity-preserving rotations
            for qubit in range(self.num_qubits):
                circuit.ry(self.parameters[param_index], qubit)
                param_index += 1
            
            # Parity-preserving entanglement
            for i in range(0, self.num_qubits - 1, 2):
                circuit.cx(i, i + 1)
                circuit.cx(i + 1, i)
        
        return circuit


# Factory functions and utilities
def create_ansatz(ansatz_type: str, 
                 num_qubits: int,
                 **kwargs) -> VariationalAnsatz:
    """
    Create variational ansatz of specified type.
    
    Args:
        ansatz_type: Type of ansatz
        num_qubits: Number of qubits
        **kwargs: Ansatz-specific parameters
        
    Returns:
        Variational ansatz instance
    """
    if ansatz_type == "hardware_efficient":
        return HardwareEfficientAnsatz(num_qubits, **kwargs)
        
    elif ansatz_type == "chemistry_inspired":
        return ChemistryInspiredAnsatz(num_qubits, **kwargs)
        
    elif ansatz_type == "problem_specific":
        return ProblemSpecificAnsatz(num_qubits, **kwargs)
        
    elif ansatz_type == "adaptive":
        return AdaptiveAnsatz(num_qubits, **kwargs)
        
    elif ansatz_type == "symmetry_preserving":
        return SymmetryPreservingAnsatz(num_qubits, **kwargs)
        
    else:
        raise InvalidParameterError(f"Unknown ansatz type: {ansatz_type}")


def get_ansatz_for_problem(problem_type: str,
                          num_qubits: int,
                          depth: int = 2) -> VariationalAnsatz:
    """
    Get recommended ansatz for specific problem type.
    
    Args:
        problem_type: Type of problem ('portfolio', 'option', 'risk', 'general')
        num_qubits: Number of qubits
        depth: Ansatz depth
        
    Returns:
        Recommended ansatz
    """
    if problem_type in ["portfolio", "option", "risk"]:
        return ProblemSpecificAnsatz(num_qubits, problem_type, depth)
        
    elif problem_type == "general":
        return HardwareEfficientAnsatz(num_qubits, depth)
        
    else:
        # Default to hardware-efficient
        return HardwareEfficientAnsatz(num_qubits, depth)


def optimize_ansatz_depth(ansatz_type: str,
                         num_qubits: int,
                         cost_function: Callable,
                         max_depth: int = 5) -> Tuple[int, float]:
    """
    Find optimal ansatz depth using cost function evaluation.
    
    Args:
        ansatz_type: Type of ansatz
        num_qubits: Number of qubits
        cost_function: Function to evaluate ansatz performance
        max_depth: Maximum depth to test
        
    Returns:
        Tuple of (optimal_depth, best_cost)
    """
    best_depth = 1
    best_cost = float('inf')
    
    for depth in range(1, max_depth + 1):
        ansatz = create_ansatz(ansatz_type, num_qubits, depth=depth)
        
        # Evaluate with random parameters
        circuit = ansatz.construct_circuit()
        random_params = np.random.uniform(0, 2*np.pi, ansatz.get_parameter_count())
        bound_circuit = ansatz.bind_parameters(random_params)
        
        try:
            cost = cost_function(bound_circuit)
            
            if cost < best_cost:
                best_cost = cost
                best_depth = depth
                
        except Exception:
            continue
    
    return best_depth, best_cost


# Ansatz library registry
ANSATZ_LIBRARY = {
    'hardware_efficient': HardwareEfficientAnsatz,
    'chemistry_inspired': ChemistryInspiredAnsatz,
    'problem_specific': ProblemSpecificAnsatz,
    'adaptive': AdaptiveAnsatz,
    'symmetry_preserving': SymmetryPreservingAnsatz
}


def list_available_ansatz() -> List[str]:
    """List all available ansatz types."""
    return list(ANSATZ_LIBRARY.keys())


def get_ansatz_info(ansatz_type: str) -> Dict[str, Any]:
    """Get information about a specific ansatz type."""
    if ansatz_type not in ANSATZ_LIBRARY:
        raise InvalidParameterError(f"Unknown ansatz type: {ansatz_type}")
    
    ansatz_class = ANSATZ_LIBRARY[ansatz_type]
    
    return {
        'name': ansatz_type,
        'class': ansatz_class.__name__,
        'description': ansatz_class.__doc__ or "No description available",
        'parameters': getattr(ansatz_class, '_parameter_info', {}),
        'suitable_for': getattr(ansatz_class, '_suitable_problems', ['general'])
    }
