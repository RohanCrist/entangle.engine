"""Readout error mitigation techniques for quantum financial computations."""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
from scipy.optimize import minimize
from scipy.linalg import inv, pinv

from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
from qiskit.providers import Backend
from qiskit.result import Result

from ..interfaces.base import QuantumResult
from ..primitives.sampler_impl import QiskitSamplerImpl
from ....core.exceptions import QuantumExecutionError, InvalidParameterError
from ....core.utils import timing_decorator

logger = logging.getLogger(__name__)


@dataclass
class ReadoutCalibrationData:
    """Container for readout calibration measurements."""
    
    assignment_matrix: np.ndarray
    state_labels: List[str]
    fidelities: Dict[str, float]
    calibration_shots: int
    backend_name: str
    timestamp: float
    metadata: Dict[str, any] = None


class ReadoutErrorMitigator:
    """Readout error mitigation using calibration matrix inversion."""
    
    def __init__(self, 
                 backend: Optional[Backend] = None,
                 calibration_shots: int = 8192):
        """
        Initialize readout error mitigator.
        
        Args:
            backend: Quantum backend for calibration
            calibration_shots: Number of shots for calibration measurements
        """
        self.backend = backend
        self.calibration_shots = calibration_shots
        self.calibration_data: Optional[ReadoutCalibrationData] = None
        self._sampler = QiskitSamplerImpl(backend, calibration_shots)
    
    @timing_decorator
    def calibrate(self, qubits: List[int]) -> ReadoutCalibrationData:
        """
        Perform readout calibration on specified qubits.
        
        Args:
            qubits: List of qubit indices to calibrate
            
        Returns:
            Calibration data with assignment matrix
        """
        if not qubits:
            raise InvalidParameterError("Must specify qubits for calibration")
        
        num_qubits = len(qubits)
        num_states = 2 ** num_qubits
        
        # Generate all computational basis states
        state_labels = [format(i, f'0{num_qubits}b') for i in range(num_states)]
        
        # Measure each basis state
        assignment_matrix = np.zeros((num_states, num_states))
        fidelities = {}
        
        logger.info(f"Starting readout calibration for {num_qubits} qubits")
        
        for i, state_label in enumerate(state_labels):
            # Create circuit to prepare basis state |i>
            cal_circuit = self._create_basis_state_circuit(qubits, state_label)
            
            # Execute calibration circuit
            result = self._sampler.sample_circuit(cal_circuit, self.calibration_shots)
            
            if not result.success:
                raise QuantumExecutionError(f"Calibration failed for state {state_label}")
            
            # Extract assignment probabilities
            total_shots = sum(result.counts.values())
            for j, measured_label in enumerate(state_labels):
                count = result.counts.get(measured_label, 0)
                assignment_matrix[j, i] = count / total_shots
            
            # Calculate fidelity for this state
            correct_count = result.counts.get(state_label, 0)
            fidelity = correct_count / total_shots
            fidelities[state_label] = fidelity
            
            logger.debug(f"State {state_label}: fidelity = {fidelity:.4f}")
        
        # Store calibration data
        import time
        self.calibration_data = ReadoutCalibrationData(
            assignment_matrix=assignment_matrix,
            state_labels=state_labels,
            fidelities=fidelities,
            calibration_shots=self.calibration_shots,
            backend_name=self.backend.name if self.backend else 'unknown',
            timestamp=time.time(),
            metadata={
                'qubits': qubits,
                'num_states': num_states,
                'average_fidelity': np.mean(list(fidelities.values()))
            }
        )
        
        logger.info(f"Calibration complete. Average fidelity: {self.calibration_data.metadata['average_fidelity']:.4f}")
        
        return self.calibration_data
    
    def mitigate_counts(self, 
                       raw_counts: Dict[str, int],
                       calibration_data: Optional[ReadoutCalibrationData] = None) -> Dict[str, float]:
        """
        Apply readout error mitigation to measurement counts.
        
        Args:
            raw_counts: Raw measurement counts
            calibration_data: Calibration data (uses stored if None)
            
        Returns:
            Mitigated counts (can be non-integer)
        """
        if calibration_data is None:
            calibration_data = self.calibration_data
        
        if calibration_data is None:
            raise ValueError("No calibration data available. Run calibrate() first.")
        
        # Convert counts to probability vector
        total_shots = sum(raw_counts.values())
        measured_probs = np.zeros(len(calibration_data.state_labels))
        
        for i, state_label in enumerate(calibration_data.state_labels):
            count = raw_counts.get(state_label, 0)
            measured_probs[i] = count / total_shots
        
        # Apply matrix inversion
        try:
            # Use pseudoinverse for numerical stability
            inv_matrix = pinv(calibration_data.assignment_matrix, rcond=1e-10)
            mitigated_probs = inv_matrix @ measured_probs
            
            # Clip negative probabilities (can occur due to noise)
            mitigated_probs = np.maximum(mitigated_probs, 0)
            
            # Renormalize
            prob_sum = np.sum(mitigated_probs)
            if prob_sum > 1e-10:
                mitigated_probs = mitigated_probs / prob_sum
            
        except Exception as e:
            logger.warning(f"Matrix inversion failed: {e}. Using least squares.")
            # Fallback to constrained least squares
            mitigated_probs = self._constrained_least_squares(
                calibration_data.assignment_matrix, measured_probs
            )
        
        # Convert back to counts
        mitigated_counts = {}
        for i, state_label in enumerate(calibration_data.state_labels):
            mitigated_counts[state_label] = float(mitigated_probs[i] * total_shots)
        
        return mitigated_counts
    
    def mitigate_expectation_value(self,
                                  raw_counts: Dict[str, int],
                                  observable_weights: Dict[str, float],
                                  calibration_data: Optional[ReadoutCalibrationData] = None) -> float:
        """
        Mitigate expectation value calculation.
        
        Args:
            raw_counts: Raw measurement counts
            observable_weights: Weights for each computational basis state
            calibration_data: Calibration data
            
        Returns:
            Mitigated expectation value
        """
        mitigated_counts = self.mitigate_counts(raw_counts, calibration_data)
        
        # Calculate expectation value
        total_shots = sum(mitigated_counts.values())
        expectation = 0.0
        
        for state, count in mitigated_counts.items():
            weight = observable_weights.get(state, 0.0)
            expectation += weight * count / total_shots
        
        return expectation
    
    def _create_basis_state_circuit(self, qubits: List[int], state_label: str) -> QuantumCircuit:
        """Create circuit to prepare computational basis state."""
        num_qubits = len(qubits)
        circuit = QuantumCircuit(num_qubits)
        
        # Apply X gates to prepare desired state
        for i, bit in enumerate(state_label):
            if bit == '1':
                circuit.x(i)
        
        # Add measurements
        circuit.measure_all()
        
        return circuit
    
    def _constrained_least_squares(self, 
                                 assignment_matrix: np.ndarray,
                                 measured_probs: np.ndarray) -> np.ndarray:
        """Solve constrained least squares for probability estimation."""
        def objective(x):
            return np.linalg.norm(assignment_matrix @ x - measured_probs) ** 2
        
        def constraint_sum(x):
            return np.sum(x) - 1.0
        
        num_states = len(measured_probs)
        constraints = [{'type': 'eq', 'fun': constraint_sum}]
        bounds = [(0, 1) for _ in range(num_states)]
        
        x0 = np.ones(num_states) / num_states
        
        result = minimize(
            objective, x0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'maxiter': 1000}
        )
        
        if result.success:
            return result.x
        else:
            logger.warning("Constrained optimization failed, using uniform distribution")
            return np.ones(num_states) / num_states


class CompleteMitigator:
    """Complete measurement error mitigation using tensored single-qubit calibrations."""
    
    def __init__(self, backend: Optional[Backend] = None):
        """Initialize complete mitigator."""
        self.backend = backend
        self.single_qubit_calibrations: Dict[int, ReadoutCalibrationData] = {}
        self._sampler = QiskitSamplerImpl(backend)
    
    def calibrate_qubits(self, qubits: List[int], shots: int = 8192) -> None:
        """Calibrate individual qubits."""
        logger.info(f"Calibrating {len(qubits)} individual qubits")
        
        for qubit in qubits:
            mitigator = ReadoutErrorMitigator(self.backend, shots)
            calibration = mitigator.calibrate([qubit])
            self.single_qubit_calibrations[qubit] = calibration
            
            logger.debug(f"Qubit {qubit} calibrated with fidelity {calibration.fidelities['0']:.4f} (|0>), {calibration.fidelities['1']:.4f} (|1>)")
    
    def mitigate_counts(self, 
                       raw_counts: Dict[str, int],
                       qubits: List[int]) -> Dict[str, float]:
        """
        Mitigate counts using tensor product of single-qubit calibrations.
        
        Args:
            raw_counts: Raw measurement counts
            qubits: Qubits corresponding to bitstring positions
            
        Returns:
            Mitigated counts
        """
        if not all(q in self.single_qubit_calibrations for q in qubits):
            missing = [q for q in qubits if q not in self.single_qubit_calibrations]
            raise ValueError(f"Missing calibration for qubits: {missing}")
        
        # Build tensor product assignment matrix
        assignment_matrices = []
        for qubit in qubits:
            cal_data = self.single_qubit_calibrations[qubit]
            assignment_matrices.append(cal_data.assignment_matrix)
        
        # Tensor product of assignment matrices
        full_assignment = assignment_matrices[0]
        for matrix in assignment_matrices[1:]:
            full_assignment = np.kron(full_assignment, matrix)
        
        # Convert counts to probability vector
        num_qubits = len(qubits)
        state_labels = [format(i, f'0{num_qubits}b') for i in range(2**num_qubits)]
        
        total_shots = sum(raw_counts.values())
        measured_probs = np.array([
            raw_counts.get(label, 0) / total_shots 
            for label in state_labels
        ])
        
        # Apply mitigation
        try:
            inv_matrix = pinv(full_assignment, rcond=1e-10)
            mitigated_probs = inv_matrix @ measured_probs
            mitigated_probs = np.maximum(mitigated_probs, 0)
            
            # Renormalize
            prob_sum = np.sum(mitigated_probs)
            if prob_sum > 1e-10:
                mitigated_probs = mitigated_probs / prob_sum
            
        except Exception as e:
            logger.warning(f"Mitigation failed: {e}")
            mitigated_probs = measured_probs
        
        # Convert back to counts
        mitigated_counts = {}
        for i, label in enumerate(state_labels):
            mitigated_counts[label] = float(mitigated_probs[i] * total_shots)
        
        return mitigated_counts


class AdaptiveMitigator:
    """Adaptive readout error mitigation with drift compensation."""
    
    def __init__(self, 
                 backend: Optional[Backend] = None,
                 recalibration_threshold: float = 0.05,
                 max_drift_time: float = 3600.0):
        """
        Initialize adaptive mitigator.
        
        Args:
            backend: Quantum backend
            recalibration_threshold: Fidelity drop threshold for recalibration
            max_drift_time: Maximum time between calibrations (seconds)
        """
        self.backend = backend
        self.recalibration_threshold = recalibration_threshold
        self.max_drift_time = max_drift_time
        
        self.base_mitigator = ReadoutErrorMitigator(backend)
        self.last_calibration_time = 0.0
        self.baseline_fidelities: Dict[str, float] = {}
    
    def mitigate_with_adaptation(self,
                               raw_counts: Dict[str, int],
                               qubits: List[int],
                               force_recalibration: bool = False) -> Dict[str, float]:
        """
        Apply mitigation with automatic recalibration if needed.
        
        Args:
            raw_counts: Raw measurement counts
            qubits: Qubits used in measurement
            force_recalibration: Force recalibration regardless of conditions
            
        Returns:
            Mitigated counts
        """
        import time
        current_time = time.time()
        
        # Check if recalibration is needed
        needs_recalibration = (
            force_recalibration or
            self.base_mitigator.calibration_data is None or
            (current_time - self.last_calibration_time) > self.max_drift_time or
            self._check_drift_threshold(qubits)
        )
        
        if needs_recalibration:
            logger.info("Performing adaptive recalibration")
            calibration_data = self.base_mitigator.calibrate(qubits)
            self.last_calibration_time = current_time
            self.baseline_fidelities = calibration_data.fidelities.copy()
        
        # Apply mitigation
        return self.base_mitigator.mitigate_counts(raw_counts)
    
    def _check_drift_threshold(self, qubits: List[int]) -> bool:
        """Check if readout fidelity has drifted beyond threshold."""
        if not self.baseline_fidelities:
            return True
        
        # Quick fidelity check (simplified)
        try:
            # Create simple test circuit
            test_circuit = QuantumCircuit(len(qubits))
            test_circuit.measure_all()
            
            result = self.base_mitigator._sampler.sample_circuit(test_circuit, 1000)
            if not result.success:
                return True
            
            # Check |0...0> state fidelity
            zero_state = '0' * len(qubits)
            measured_fidelity = result.probabilities.get(zero_state, 0.0)
            baseline_fidelity = self.baseline_fidelities.get(zero_state, 1.0)
            
            drift = abs(measured_fidelity - baseline_fidelity)
            return drift > self.recalibration_threshold
            
        except Exception:
            # If check fails, assume recalibration is needed
            return True


# Utility functions
def estimate_readout_fidelity(backend: Backend, 
                            qubits: List[int],
                            shots: int = 1000) -> Dict[int, Tuple[float, float]]:
    """
    Quick estimate of single-qubit readout fidelities.
    
    Args:
        backend: Quantum backend
        qubits: List of qubits to test
        shots: Number of shots per test
        
    Returns:
        Dictionary mapping qubit -> (fidelity_0, fidelity_1)
    """
    sampler = QiskitSamplerImpl(backend, shots)
    fidelities = {}
    
    for qubit in qubits:
        # Test |0> state
        circuit_0 = QuantumCircuit(1)
        circuit_0.measure_all()
        result_0 = sampler.sample_circuit(circuit_0)
        
        # Test |1> state
        circuit_1 = QuantumCircuit(1)
        circuit_1.x(0)
        circuit_1.measure_all()
        result_1 = sampler.sample_circuit(circuit_1)
        
        if result_0.success and result_1.success:
            fid_0 = result_0.probabilities.get('0', 0.0)
            fid_1 = result_1.probabilities.get('1', 0.0)
            fidelities[qubit] = (fid_0, fid_1)
        else:
            fidelities[qubit] = (0.0, 0.0)
    
    return fidelities


def create_readout_mitigator(backend: Optional[Backend] = None,
                           mitigation_type: str = "standard",
                           **kwargs) -> Union[ReadoutErrorMitigator, CompleteMitigator, AdaptiveMitigator]:
    """
    Factory function to create readout error mitigator.
    
    Args:
        backend: Quantum backend
        mitigation_type: Type of mitigator ('standard', 'complete', 'adaptive')
        **kwargs: Additional parameters
        
    Returns:
        Readout error mitigator instance
    """
    if mitigation_type == "standard":
        return ReadoutErrorMitigator(backend, **kwargs)
    elif mitigation_type == "complete":
        return CompleteMitigator(backend)
    elif mitigation_type == "adaptive":
        return AdaptiveMitigator(backend, **kwargs)
    else:
        raise InvalidParameterError(f"Unknown mitigation type: {mitigation_type}")
