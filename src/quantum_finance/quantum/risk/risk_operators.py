"""Quantum risk operators: payoff maps, comparators, tail/indicator operators."""

from typing import List, Dict, Optional, Tuple, Callable, Any
import numpy as np

from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import LinearAmplitudeFunction

from ..interfaces.uncertainty_model import UncertaintyDistribution, AmplitudeEncodingModel, UncertaintyModelResult
from ..qiskit.circuits.state_preparation import DistributionStatePreparation
from ....core.exceptions import InvalidParameterError


class ComparatorFactory:
    """Utility to create threshold comparators and indicators on register(s)."""

    @staticmethod
    def add_threshold_indicator(circuit: QuantumCircuit,
                                value_qubits: List[int],
                                indicator_qubit: int,
                                threshold_index: int) -> None:
        """
        Mark states where encoded value index <= threshold_index by flipping the indicator qubit.
        This is a simplified comparator that works on index ordering after discretization.

        Args:
            circuit: QuantumCircuit with value register already prepared
            value_qubits: Indices for value register (LSB ... MSB ordering consistent with encoding)
            indicator_qubit: Ancilla qubit to flip on "success"
            threshold_index: Integer threshold on basis index
        """
        if threshold_index < 0:
            return  # no states satisfy
        n = len(value_qubits)
        if threshold_index >= 2**n - 1:
            # All states satisfy; simply X the indicator
            circuit.x(indicator_qubit)
            return

        # Encode the binary threshold mask using multi-controlled-X decomposition:
        # For all basis |i> with i <= threshold_index, flip indicator.
        # This is exponential if built naively; for small n it's acceptable for demos/tests.
        # For production, replace with efficient quantum comparator / adders.
        for i in range(threshold_index + 1):
            bits = [int(b) for b in format(i, f'0{n}b')]
            # Flip qubits with 0 to turn state |i> into |11..1> pattern
            for q, b in zip(value_qubits, bits[::-1]):
                if b == 0:
                    circuit.x(q)
            # Multi-controlled X onto indicator
            if n == 1:
                circuit.cx(value_qubits[0], indicator_qubit)
            elif n == 2:
                circuit.ccx(value_qubits[0], value_qubits[1], indicator_qubit)
            else:
                circuit.mcx(value_qubits, indicator_qubit)
            # Uncompute flips
            for q, b in zip(value_qubits, bits[::-1]):
                if b == 0:
                    circuit.x(q)


class PayoffFactory:
    """Build payoff/utility amplitude functions atop an encoded uncertainty register."""

    @staticmethod
    def build_linear_payoff(num_qubits: int,
                            input_bounds: Tuple[float, float],
                            slope: float,
                            offset: float,
                            image: Tuple[float, float] = (0.0, 1.0)) -> LinearAmplitudeFunction:
        """
        Create a Qiskit LinearAmplitudeFunction that maps discretized values x in [a,b] to
        f(x) = slope * x + offset, with automatic clipping to `image` (0..1 by default).

        Args:
            num_qubits: Number of input qubits (discretization size)
            input_bounds: (a,b) domain for input values
            slope: Linear slope
            offset: Linear offset (intercept)
            image: Output range mapped to amplitude [0,1]

        Returns:
            LinearAmplitudeFunction
        """
        a, b = input_bounds
        if a >= b:
            raise InvalidParameterError("Invalid bounds for payoff.")
        return LinearAmplitudeFunction(
            num_state_qubits=num_qubits,
            slope=slope,
            offset=offset,
            domain=(a, b),
            image=image
        )

    @staticmethod
    def compose_payoff(circuit: QuantumCircuit,
                       payoff: LinearAmplitudeFunction,
                       value_qubits: List[int]) -> None:
        """Compose linear payoff on top of value register."""
        circuit.compose(payoff, qubits=value_qubits, inplace=True)


def prepare_uncertainty_register(distribution: UncertaintyDistribution) -> Tuple[QuantumCircuit, UncertaintyModelResult]:
    """
    Prepare amplitude-encoded uncertainty register given UncertaintyDistribution.
    Uses amplitude encoding by default.

    Returns:
        (circuit, encoding_result)
    """
    model = AmplitudeEncodingModel(distribution.num_qubits)
    result = model.encode_distribution(distribution)
    prep = DistributionStatePreparation(distribution.num_qubits)
    circ = prep.prepare_distribution(result.probabilities)
    return circ, result


def construct_var_indicator_circuit(distribution: UncertaintyDistribution,
                                    values: np.ndarray,
                                    var_threshold_value: float) -> Tuple[QuantumCircuit, int, int]:
    """
    Build a circuit that prepares uncertainty and flips an indicator if x <= VaR threshold.
    Returns:
        (circuit, indicator_qubit_index, num_qubits_total)
    """
    base_circ, enc = prepare_uncertainty_register(distribution)
    n = distribution.num_qubits
    circ = QuantumCircuit(n + 1)  # +1 indicator
    circ.compose(base_circ, qubits=list(range(n)), inplace=True)

    # Find index cutoff corresponding to var_threshold_value
    # values are sorted discretization grid
    idx = int(np.searchsorted(values, var_threshold_value, side='right') - 1)
    idx = max(-1, min(idx, len(values) - 1))

    indicator = n  # last qubit
    ComparatorFactory.add_threshold_indicator(circ, list(range(n)), indicator, idx)
    return circ, indicator, n + 1


def construct_cvar_payoff_circuit(distribution: UncertaintyDistribution,
                                  values: np.ndarray,
                                  var_threshold_value: float,
                                  image: Tuple[float, float] = (0.0, 1.0)) -> Tuple[QuantumCircuit, LinearAmplitudeFunction]:
    """
    Build circuit to encode tail payoff for CVaR: payoff = max(threshold - x, 0) scaled to [0,1].
    Simplified linear (hinge) approximation via two linear segments: we encode linear map on x
    then use threshold comparator to zero-out above threshold (approximation).
    """
    base_circ, _ = prepare_uncertainty_register(distribution)
    n = distribution.num_qubits
    circ = QuantumCircuit(n + 1)  # +1 indicator ancilla to gate payoff if x <= threshold
    circ.compose(base_circ, qubits=list(range(n)), inplace=True)

    # Indicator ancilla flips if x <= threshold
    idx = int(np.searchsorted(values, var_threshold_value, side='right') - 1)
    idx = max(-1, min(idx, len(values) - 1))
    indicator = n
    ComparatorFactory.add_threshold_indicator(circ, list(range(n)), indicator, idx)

    # Build linear payoff on x: g(x) = max(th - x, 0). Use slope = -1, intercept = th, then clamp to [0, th].
    a, b = (values.min(), values.max())
    slope = -1.0
    offset = var_threshold_value
    payoff = PayoffFactory.build_linear_payoff(n, (a, b), slope=slope, offset=offset, image=image)

    # Apply payoff only when indicator==1 — approximate by always applying and using image clipping.
    # For accuracy, controlled-amplitude function is needed; Qiskit does not natively support controlled LAF.
    PayoffFactory.compose_payoff(circ, payoff, list(range(n)))
    return circ, payoff
