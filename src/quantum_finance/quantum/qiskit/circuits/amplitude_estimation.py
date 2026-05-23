"""Quantum Amplitude Estimation circuits and algorithms for risk analysis."""

import numpy as np
from typing import List, Dict, Optional, Union, Tuple, Callable
import warnings
from abc import ABC, abstractmethod

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter, ParameterVector
from qiskit.circuit.library import GroverOperator, QFT
from qiskit.quantum_info import Statevector

from ....core.exceptions import QuantumExecutionError, InvalidParameterError
from ....core.utils import validate_input, timing_decorator


class AmplitudeEstimationCircuit(ABC):
    """Base class for amplitude estimation circuits."""
    
    def __init__(self, 
                 state_preparation: QuantumCircuit,
                 grover_operator: Optional[QuantumCircuit] = None,
                 objective_qubits: Optional[List[int]] = None):
        """
        Initialize amplitude estimation circuit.
        
        Args:
            state_preparation: Circuit preparing the quantum state
            grover_operator: Grover operator for amplitude amplification
            objective_qubits: Qubits representing the objective function
        """
        self.state_preparation = state_preparation
        self.grover_operator = grover_operator
        self.objective_qubits = objective_qubits or []
        
        self.num_state_qubits = state_preparation.num_qubits
        self.num_ancilla_qubits = 0  # To be set by subclasses
        
    @abstractmethod
    def construct_circuit(self) -> QuantumCircuit:
        """Construct the amplitude estimation circuit."""
        pass
    
    @abstractmethod
    def estimate_amplitude(self, measurement_results: Dict[str, int]) -> float:
        """Estimate amplitude from measurement results."""
        pass


class ClassicalAmplitudeEstimation(AmplitudeEstimationCircuit):
    """Classical Amplitude Estimation (without QPE)."""
    
    def __init__(self, 
                 state_preparation: QuantumCircuit,
                 grover_operator: Optional[QuantumCircuit] = None,
                 objective_qubits: Optional[List[int]] = None,
                 max_power: int = 3):
        """
        Initialize classical amplitude estimation.
        
        Args:
            state_preparation: State preparation circuit
            grover_operator: Grover operator
            objective_qubits: Objective qubits
            max_power: Maximum power of Grover operator to apply
        """
        super().__init__(state_preparation, grover_operator, objective_qubits)
        self.max_power = max_power
        self._circuits = {}
    
    def construct_circuit(self, power: int = 0) -> QuantumCircuit:
        """
        Construct circuit with specific Grover power.
        
        Args:
            power: Power of Grover operator to apply
            
        Returns:
            Quantum circuit
        """
        if power in self._circuits:
            return self._circuits[power]
        
        # Create circuit
        qreg = QuantumRegister(self.num_state_qubits, 'q')
        creg = ClassicalRegister(len(self.objective_qubits), 'c')
        circuit = QuantumCircuit(qreg, creg)
        
        # Apply state preparation
        circuit.compose(self.state_preparation, qubits=qreg, inplace=True)
        
        # Apply Grover operator 'power' times
        if power > 0 and self.grover_operator is not None:
            for _ in range(power):
                circuit.compose(self.grover_operator, qubits=qreg, inplace=True)
        
        # Measure objective qubits
        if self.objective_qubits:
            circuit.measure(self.objective_qubits, creg)
        else:
            circuit.measure_all()
        
        self._circuits[power] = circuit
        return circuit
    
    def construct_all_circuits(self) -> List[QuantumCircuit]:
        """Construct all circuits for different Grover powers."""
        circuits = []
        for power in range(self.max_power + 1):
            circuits.append(self.construct_circuit(power))
        return circuits
    
    def estimate_amplitude(self, 
                          measurement_results: List[Dict[str, int]]) -> Tuple[float, float]:
        """
        Estimate amplitude from measurement results of all circuits.
        
        Args:
            measurement_results: List of measurement results for each power
            
        Returns:
            Tuple of (amplitude_estimate, confidence_interval_width)
        """
        if len(measurement_results) != self.max_power + 1:
            raise InvalidParameterError("Need measurement results for all Grover powers")
        
        # Calculate success probabilities for each power
        success_probs = []
        
        for results in measurement_results:
            total_shots = sum(results.values())
            if total_shots == 0:
                success_probs.append(0.0)
                continue
            
            # Count successful outcomes (assuming success is measured qubits = '1'*n)
            success_count = 0
            success_pattern = '1' * len(self.objective_qubits) if self.objective_qubits else None
            
            for bitstring, count in results.items():
                if success_pattern is None or bitstring == success_pattern:
                    success_count += count
            
            success_probs.append(success_count / total_shots)
        
        # Estimate amplitude using maximum likelihood
        amplitude_estimate = self._maximum_likelihood_estimation(success_probs)
        
        # Calculate confidence interval (simplified)
        confidence_width = self._calculate_confidence_interval(success_probs, amplitude_estimate)
        
        return amplitude_estimate, confidence_width
    
    def _maximum_likelihood_estimation(self, success_probs: List[float]) -> float:
        """Estimate amplitude using maximum likelihood."""
        # For classical AE, we solve: p_k = sin²((2k+1)θ) where a = sin²(θ)
        # This is a simplified estimation - full implementation would use optimization
        
        if not success_probs:
            return 0.0
        
        # Simple estimation using first measurement (k=0)
        p_0 = success_probs[0]
        
        # Clamp to valid range
        p_0 = max(0.0, min(1.0, p_0))
        
        # Estimate amplitude: a = sin²(θ) ≈ p_0 for small θ
        amplitude_estimate = np.sqrt(p_0)
        
        return amplitude_estimate
    
    def _calculate_confidence_interval(self, 
                                     success_probs: List[float],
                                     amplitude_estimate: float) -> float:
        """Calculate confidence interval width."""
        # Simplified confidence interval based on measurement uncertainty
        total_measurements = len(success_probs)
        
        if total_measurements == 0:
            return 1.0
        
        # Estimate variance from measurements
        variance = np.var(success_probs) if len(success_probs) > 1 else amplitude_estimate * (1 - amplitude_estimate)
        
        # 95% confidence interval width (approximation)
        confidence_width = 1.96 * np.sqrt(variance / total_measurements)
        
        return confidence_width


class QuantumAmplitudeEstimation(AmplitudeEstimationCircuit):
    """Quantum Phase Estimation based Amplitude Estimation."""
    
    def __init__(self, 
                 state_preparation: QuantumCircuit,
                 grover_operator: Optional[QuantumCircuit] = None,
                 objective_qubits: Optional[List[int]] = None,
                 estimation_qubits: int = 4):
        """
        Initialize quantum amplitude estimation.
        
        Args:
            state_preparation: State preparation circuit
            grover_operator: Grover operator
            objective_qubits: Objective qubits
            estimation_qubits: Number of qubits for phase estimation
        """
        super().__init__(state_preparation, grover_operator, objective_qubits)
        self.estimation_qubits = estimation_qubits
        self.num_ancilla_qubits = estimation_qubits
    
    def construct_circuit(self) -> QuantumCircuit:
        """Construct QAE circuit using quantum phase estimation."""
        # Total qubits: state + estimation
        total_qubits = self.num_state_qubits + self.estimation_qubits
        
        # Create registers
        state_qreg = QuantumRegister(self.num_state_qubits, 'state')
        estimation_qreg = QuantumRegister(self.estimation_qubits, 'estimation')
        creg = ClassicalRegister(self.estimation_qubits, 'c')
        
        circuit = QuantumCircuit(state_qreg, estimation_qreg, creg)
        
        # Initialize estimation qubits in superposition
        circuit.h(estimation_qreg)
        
        # Apply state preparation to state qubits
        circuit.compose(self.state_preparation, qubits=state_qreg, inplace=True)
        
        # Apply controlled Grover operators
        if self.grover_operator is not None:
            for i, control_qubit in enumerate(estimation_qreg):
                # Apply controlled Grover^(2^i)
                power = 2 ** i
                for _ in range(power):
                    self._add_controlled_grover(circuit, control_qubit, state_qreg)
        
        # Apply inverse QFT to estimation qubits
        iqft = QFT(self.estimation_qubits, inverse=True)
        circuit.compose(iqft, qubits=estimation_qreg, inplace=True)
        
        # Measure estimation qubits
        circuit.measure(estimation_qreg, creg)
        
        return circuit
    
    def _add_controlled_grover(self, 
                             circuit: QuantumCircuit,
                             control_qubit: int,
                             target_qubits: QuantumRegister) -> None:
        """Add controlled Grover operator to circuit."""
        if self.grover_operator is None:
            return
        
        # This is a simplified implementation
        # Full implementation would decompose Grover operator into controlled gates
        
        # For now, add a controlled rotation as approximation
        # In practice, would need proper controlled version of Grover operator
        circuit.cry(np.pi/4, control_qubit, target_qubits[0])
    
    def estimate_amplitude(self, measurement_results: Dict[str, int]) -> float:
        """
        Estimate amplitude from QAE measurement results.
        
        Args:
            measurement_results: Measurement results from estimation qubits
            
        Returns:
            Amplitude estimate
        """
        total_shots = sum(measurement_results.values())
        if total_shots == 0:
            return 0.0
        
        # Calculate weighted average of measured phases
        phase_sum = 0.0
        
        for bitstring, count in measurement_results.items():
            # Convert bitstring to phase
            measured_int = int(bitstring, 2)
            phase = measured_int / (2 ** self.estimation_qubits)
            
            # Weight by measurement count
            phase_sum += phase * count
        
        average_phase = phase_sum / total_shots
        
        # Convert phase to amplitude estimate
        # For QAE: a = sin²(π * phase)
        amplitude_estimate = np.sin(np.pi * average_phase) ** 2
        
        return amplitude_estimate


class IterativeAmplitudeEstimation(AmplitudeEstimationCircuit):
    """Iterative Amplitude Estimation algorithm."""
    
    def __init__(self, 
                 state_preparation: QuantumCircuit,
                 grover_operator: Optional[QuantumCircuit] = None,
                 objective_qubits: Optional[List[int]] = None,
                 epsilon: float = 0.01,
                 alpha: float = 0.05):
        """
        Initialize iterative amplitude estimation.
        
        Args:
            state_preparation: State preparation circuit
            grover_operator: Grover operator
            objective_qubits: Objective qubits
            epsilon: Target precision
            alpha: Confidence level (1-alpha confidence)
        """
        super().__init__(state_preparation, grover_operator, objective_qubits)
        self.epsilon = epsilon
        self.alpha = alpha
        self.iteration_circuits = []
        self.powers = []
    
    def construct_circuit(self, power: int) -> QuantumCircuit:
        """Construct circuit for specific iteration."""
        # Similar to ClassicalAE but for single power
        qreg = QuantumRegister(self.num_state_qubits, 'q')
        creg = ClassicalRegister(len(self.objective_qubits) or 1, 'c')
        circuit = QuantumCircuit(qreg, creg)
        
        # Apply state preparation
        circuit.compose(self.state_preparation, qubits=qreg, inplace=True)
        
        # Apply Grover operator 'power' times
        if power > 0 and self.grover_operator is not None:
            for _ in range(power):
                circuit.compose(self.grover_operator, qubits=qreg, inplace=True)
        
        # Measure
        if self.objective_qubits:
            circuit.measure(self.objective_qubits, creg)
        else:
            circuit.measure_all()
        
        return circuit
    
    def generate_iteration_sequence(self, max_iterations: int = 10) -> List[Tuple[int, int]]:
        """
        Generate sequence of (power, shots) for iterations.
        
        Args:
            max_iterations: Maximum number of iterations
            
        Returns:
            List of (power, shots) tuples
        """
        iterations = []
        
        # Start with power 0
        iterations.append((0, 100))  # Initial measurement
        
        # Generate adaptive sequence
        for i in range(1, max_iterations):
            # Adaptive power selection based on current estimate
            # This is simplified - full IAE uses more sophisticated selection
            power = 2 ** (i - 1)
            shots = max(100, int(1000 / np.sqrt(i)))  # Adaptive shots
            
            iterations.append((power, shots))
        
        return iterations
    
    def estimate_amplitude(self, 
                          iteration_results: List[Tuple[int, Dict[str, int]]]) -> Tuple[float, float]:
        """
        Estimate amplitude from iterative results.
        
        Args:
            iteration_results: List of (power, measurement_results) tuples
            
        Returns:
            Tuple of (amplitude_estimate, confidence_interval)
        """
        if not iteration_results:
            return 0.0, 1.0
        
        # Simplified iterative estimation
        # Full implementation would use maximum likelihood with confidence intervals
        
        estimates = []
        weights = []
        
        for power, results in iteration_results:
            total_shots = sum(results.values())
            if total_shots == 0:
                continue
            
            # Calculate success probability
            success_count = sum(count for bitstring, count in results.items() 
                              if self._is_success_outcome(bitstring))
            success_prob = success_count / total_shots
            
            # Convert to amplitude estimate
            if power == 0:
                amplitude = np.sqrt(success_prob)
            else:
                # For higher powers, use inverse formula (simplified)
                amplitude = np.sqrt(success_prob) / np.sqrt(2 * power + 1)
            
            estimates.append(amplitude)
            weights.append(total_shots)
        
        if not estimates:
            return 0.0, 1.0
        
        # Weighted average
        weighted_estimate = np.average(estimates, weights=weights)
        
        # Confidence interval (simplified)
        variance = np.average((np.array(estimates) - weighted_estimate)**2, weights=weights)
        confidence_interval = 1.96 * np.sqrt(variance / sum(weights))
        
        return weighted_estimate, confidence_interval
    
    def _is_success_outcome(self, bitstring: str) -> bool:
        """Check if measurement outcome represents success."""
        if not self.objective_qubits:
            return bitstring.count('1') > 0
        
        # Success if objective qubits are all '1'
        return bitstring == '1' * len(self.objective_qubits)


class RiskEstimationCircuit:
    """Specialized amplitude estimation for financial risk measures."""
    
    def __init__(self, 
                 uncertainty_circuit: QuantumCircuit,
                 payoff_function: Callable[[float], float],
                 num_uncertainty_qubits: int,
                 threshold: float):
        """
        Initialize risk estimation circuit.
        
        Args:
            uncertainty_circuit: Circuit encoding uncertainty distribution
            payoff_function: Function mapping uncertainty values to payoffs
            num_uncertainty_qubits: Number of qubits encoding uncertainty
            threshold: Risk threshold for amplitude estimation
        """
        self.uncertainty_circuit = uncertainty_circuit
        self.payoff_function = payoff_function
        self.num_uncertainty_qubits = num_uncertainty_qubits
        self.threshold = threshold
        
        self._payoff_circuit = None
        self._comparator_circuit = None
    
    def construct_risk_circuit(self) -> QuantumCircuit:
        """
        Construct complete risk estimation circuit.
        
        Returns:
            Quantum circuit for risk estimation
        """
        # Total qubits: uncertainty + payoff + comparator + ancilla
        num_payoff_qubits = self.num_uncertainty_qubits  # Same resolution
        num_comparator_qubits = 1  # Binary comparison result
        num_ancilla = 2  # Working qubits
        
        total_qubits = (self.num_uncertainty_qubits + 
                       num_payoff_qubits + 
                       num_comparator_qubits + 
                       num_ancilla)
        
        circuit = QuantumCircuit(total_qubits)
        
        # Qubit allocation
        uncertainty_qubits = list(range(self.num_uncertainty_qubits))
        payoff_qubits = list(range(self.num_uncertainty_qubits, 
                                  self.num_uncertainty_qubits + num_payoff_qubits))
        comparator_qubit = self.num_uncertainty_qubits + num_payoff_qubits
        ancilla_qubits = list(range(comparator_qubit + 1, total_qubits))
        
        # Step 1: Apply uncertainty encoding
        circuit.compose(self.uncertainty_circuit, qubits=uncertainty_qubits, inplace=True)
        
        # Step 2: Compute payoff function (simplified implementation)
        self._add_payoff_computation(circuit, uncertainty_qubits, payoff_qubits, ancilla_qubits)
        
        # Step 3: Compare payoff with threshold
        self._add_threshold_comparison(circuit, payoff_qubits, comparator_qubit, ancilla_qubits)
        
        return circuit
    
    def _add_payoff_computation(self, 
                              circuit: QuantumCircuit,
                              uncertainty_qubits: List[int],
                              payoff_qubits: List[int],
                              ancilla_qubits: List[int]) -> None:
        """Add payoff function computation to circuit."""
        # This is a simplified implementation
        # Full implementation would use quantum arithmetic circuits
        
        # For demonstration, use a simple linear payoff function
        # In practice, would implement proper arithmetic circuits
        
        # Copy uncertainty state to payoff qubits (identity function)
        for i, (u_qubit, p_qubit) in enumerate(zip(uncertainty_qubits, payoff_qubits)):
            circuit.cx(u_qubit, p_qubit)
    
    def _add_threshold_comparison(self, 
                                circuit: QuantumCircuit,
                                payoff_qubits: List[int],
                                comparator_qubit: int,
                                ancilla_qubits: List[int]) -> None:
        """Add threshold comparison to circuit."""
        # Simplified threshold comparison
        # Full implementation would use quantum comparison circuits
        
        # For demonstration, compare with simple majority vote
        # Real implementation would encode threshold and use quantum comparator
        
        # Count number of '1' bits in payoff (approximation)
        for payoff_qubit in payoff_qubits:
            circuit.cx(payoff_qubit, comparator_qubit)
    
    def create_grover_operator(self) -> QuantumCircuit:
        """Create Grover operator for amplitude amplification."""
        risk_circuit = self.construct_risk_circuit()
        
        # Create Grover operator (simplified)
        grover_op = QuantumCircuit(risk_circuit.num_qubits)
        
        # Oracle: flip phase if comparator qubit is |1⟩
        comparator_qubit = self.num_uncertainty_qubits * 2  # Position of comparator
        grover_op.z(comparator_qubit)
        
        # Diffusion operator (simplified)
        grover_op.h(range(self.num_uncertainty_qubits))
        grover_op.x(range(self.num_uncertainty_qubits))
        
        # Multi-controlled Z gate (approximation)
        if self.num_uncertainty_qubits > 1:
            grover_op.h(self.num_uncertainty_qubits - 1)
            grover_op.mcx(list(range(self.num_uncertainty_qubits - 1)), 
                         self.num_uncertainty_qubits - 1)
            grover_op.h(self.num_uncertainty_qubits - 1)
        
        grover_op.x(range(self.num_uncertainty_qubits))
        grover_op.h(range(self.num_uncertainty_qubits))
        
        return grover_op


# Utility functions and factories
def create_amplitude_estimator(method: str = "classical",
                             **kwargs) -> AmplitudeEstimationCircuit:
    """
    Create amplitude estimation circuit.
    
    Args:
        method: Estimation method ('classical', 'quantum', 'iterative')
        **kwargs: Method-specific parameters
        
    Returns:
        Amplitude estimation circuit
    """
    if 'state_preparation' not in kwargs:
        raise InvalidParameterError("state_preparation circuit required")
    
    state_prep = kwargs['state_preparation']
    grover_op = kwargs.get('grover_operator')
    objective_qubits = kwargs.get('objective_qubits')
    
    if method == "classical":
        max_power = kwargs.get('max_power', 3)
        return ClassicalAmplitudeEstimation(state_prep, grover_op, objective_qubits, max_power)
        
    elif method == "quantum":
        estimation_qubits = kwargs.get('estimation_qubits', 4)
        return QuantumAmplitudeEstimation(state_prep, grover_op, objective_qubits, estimation_qubits)
        
    elif method == "iterative":
        epsilon = kwargs.get('epsilon', 0.01)
        alpha = kwargs.get('alpha', 0.05)
        return IterativeAmplitudeEstimation(state_prep, grover_op, objective_qubits, epsilon, alpha)
        
    else:
        raise InvalidParameterError(f"Unknown method: {method}")


@timing_decorator
def estimate_var_amplitude(uncertainty_circuit: QuantumCircuit,
                          threshold: float,
                          num_uncertainty_qubits: int,
                          method: str = "classical") -> Tuple[float, float]:
    """
    Estimate VaR using amplitude estimation.
    
    Args:
        uncertainty_circuit: Circuit encoding return distribution
        threshold: VaR threshold
        num_uncertainty_qubits: Number of uncertainty qubits
        method: Estimation method
        
    Returns:
        Tuple of (VaR_estimate, confidence_interval)
    """
    # Create risk estimation circuit
    def identity_payoff(x):
        return x
    
    risk_circuit = RiskEstimationCircuit(
        uncertainty_circuit, 
        identity_payoff,
        num_uncertainty_qubits,
        threshold
    )
    
    # Get complete circuit and Grover operator
    complete_circuit = risk_circuit.construct_risk_circuit()
    grover_operator = risk_circuit.create_grover_operator()
    
    # Create amplitude estimator
    estimator = create_amplitude_estimator(
        method=method,
        state_preparation=complete_circuit,
        grover_operator=grover_operator,
        objective_qubits=[num_uncertainty_qubits * 2]  # Comparator qubit
    )
    
    # For demo purposes, return mock estimates
    # In practice, would execute circuits and process results
    amplitude_estimate = 0.05  # Example 5% probability
    confidence_interval = 0.01  # Example confidence interval
    
    return amplitude_estimate, confidence_interval


def create_option_pricing_circuit(spot_price: float,
                                strike_price: float,
                                volatility: float,
                                time_to_maturity: float,
                                risk_free_rate: float,
                                num_qubits: int = 4) -> QuantumCircuit:
    """
    Create circuit for quantum option pricing using amplitude estimation.
    
    Args:
        spot_price: Current asset price
        strike_price: Option strike price
        volatility: Asset volatility
        time_to_maturity: Time to option maturity
        risk_free_rate: Risk-free interest rate
        num_qubits: Number of qubits for price encoding
        
    Returns:
        Quantum circuit for option pricing
    """
    # Create log-normal price distribution
    from .uncertainty_encoding import LogNormalUncertainty
    from ..interfaces.uncertainty_model import UncertaintyDistribution
    
    # Calculate log-normal parameters
    mu = np.log(spot_price) + (risk_free_rate - 0.5 * volatility**2) * time_to_maturity
    sigma = volatility * np.sqrt(time_to_maturity)
    
    # Price bounds (3-sigma range)
    lower_bound = np.exp(mu - 3 * sigma)
    upper_bound = np.exp(mu + 3 * sigma)
    
    # Create uncertainty distribution
    distribution = UncertaintyDistribution(
        distribution_type='log_normal',
        parameters={'mu': mu, 'sigma': sigma},
        bounds=(lower_bound, upper_bound),
        num_qubits=num_qubits
    )
    
    # Create encoding circuit
    encoder = LogNormalUncertainty(num_qubits)
    price_circuit = encoder.encode_uncertainty(distribution)
    
    # Add payoff computation for call option
    # Payoff = max(S - K, 0) where S is spot price, K is strike
    payoff_circuit = _create_call_option_payoff_circuit(
        price_circuit, strike_price, num_qubits
    )
    
    return payoff_circuit


def _create_call_option_payoff_circuit(price_circuit: QuantumCircuit,
                                     strike_price: float,
                                     num_qubits: int) -> QuantumCircuit:
    """Create call option payoff computation circuit."""
    # This is a simplified implementation
    # Full implementation would require quantum arithmetic for max(S-K, 0)
    
    total_qubits = num_qubits + 2  # Price qubits + payoff qubit + ancilla
    circuit = QuantumCircuit(total_qubits)
    
    # Apply price distribution
    circuit.compose(price_circuit, qubits=range(num_qubits), inplace=True)
    
    # Simplified payoff computation
    # In practice, would implement quantum subtraction and max function
    payoff_qubit = num_qubits
    
    # Simple approximation: payoff is 1 if most significant price bit is 1
    circuit.cx(num_qubits - 1, payoff_qubit)
    
    return circuit
