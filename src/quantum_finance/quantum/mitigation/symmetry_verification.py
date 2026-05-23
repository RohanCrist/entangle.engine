"""Symmetry verification and error detection for quantum financial computations."""

import numpy as np
import logging
from typing import Dict, List, Optional, Tuple, Union, Callable, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod

from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, SparsePauliOp

from ..primitives.estimator_impl import QiskitEstimatorImpl
from ..interfaces.estimator import Observable, PauliObservable
from ....core.exceptions import QuantumExecutionError, InvalidParameterError
from ....core.utils import timing_decorator

logger = logging.getLogger(__name__)


@dataclass
class SymmetryResult:
    """Result from symmetry verification."""
    
    symmetry_name: str
    expected_value: float
    measured_value: float
    violation_magnitude: float
    significance: float
    passed: bool
    confidence_level: float
    num_measurements: int
    metadata: Dict[str, Any] = None


class SymmetryOperator(ABC):
    """Abstract base class for symmetry operators."""
    
    @abstractmethod
    def get_observable(self, num_qubits: int) -> Observable:
        """Get observable corresponding to this symmetry."""
        pass
    
    @abstractmethod
    def expected_value(self, circuit: QuantumCircuit) -> float:
        """Calculate expected value for this symmetry given the circuit."""
        pass
    
    @abstractmethod
    def name(self) -> str:
        """Get symmetry name."""
        pass


class ParticleNumberSymmetry(SymmetryOperator):
    """Particle number conservation symmetry."""
    
    def __init__(self, target_particle_number: int):
        """
        Initialize particle number symmetry.
        
        Args:
            target_particle_number: Expected particle number
        """
        self.target_particle_number = target_particle_number
    
    def get_observable(self, num_qubits: int) -> Observable:
        """Get particle number operator sum_i (I - Z_i)/2."""
        pauli_terms = []
        
        # Add identity term
        identity_coeff = num_qubits / 2.0
        identity_string = 'I' * num_qubits
        pauli_terms.append(PauliObservable(identity_string, identity_coeff))
        
        # Add Z terms
        for i in range(num_qubits):
            z_string = 'I' * i + 'Z' + 'I' * (num_qubits - i - 1)
            pauli_terms.append(PauliObservable(z_string, -0.5))
        
        from ..interfaces.estimator import CompositeObservable
        return CompositeObservable(pauli_terms)
    
    def expected_value(self, circuit: QuantumCircuit) -> float:
        """Expected particle number for this circuit."""
        return float(self.target_particle_number)
    
    def name(self) -> str:
        return f"particle_number_{self.target_particle_number}"


class ParitySymmetry(SymmetryOperator):
    """Parity symmetry (even/odd number of particles)."""
    
    def __init__(self, expected_parity: int = 0):
        """
        Initialize parity symmetry.
        
        Args:
            expected_parity: Expected parity (0 for even, 1 for odd)
        """
        self.expected_parity = expected_parity
    
    def get_observable(self, num_qubits: int) -> Observable:
        """Get parity operator prod_i Z_i."""
        if num_qubits == 0:
            raise InvalidParameterError("Need at least one qubit for parity")
        
        pauli_string = 'Z' * num_qubits
        return PauliObservable(pauli_string, 1.0)
    
    def expected_value(self, circuit: QuantumCircuit) -> float:
        """Expected parity: +1 for even, -1 for odd."""
        return 1.0 if self.expected_parity == 0 else -1.0
    
    def name(self) -> str:
        return f"parity_{self.expected_parity}"


class SpinSymmetry(SymmetryOperator):
    """Total spin symmetry S_z conservation."""
    
    def __init__(self, target_sz: float):
        """
        Initialize spin symmetry.
        
        Args:
            target_sz: Target S_z value
        """
        self.target_sz = target_sz
    
    def get_observable(self, num_qubits: int) -> Observable:
        """Get S_z operator = (1/2) * sum_i Z_i."""
        pauli_terms = []
        
        for i in range(num_qubits):
            z_string = 'I' * i + 'Z' + 'I' * (num_qubits - i - 1)
            pauli_terms.append(PauliObservable(z_string, 0.5))
        
        from ..interfaces.estimator import CompositeObservable
        return CompositeObservable(pauli_terms)
    
    def expected_value(self, circuit: QuantumCircuit) -> float:
        """Expected S_z value."""
        return float(self.target_sz)
    
    def name(self) -> str:
        return f"spin_sz_{self.target_sz}"


class ExchangeSymmetry(SymmetryOperator):
    """Exchange symmetry between qubits."""
    
    def __init__(self, qubit_pairs: List[Tuple[int, int]]):
        """
        Initialize exchange symmetry.
        
        Args:
            qubit_pairs: List of qubit pairs that should be equivalent
        """
        self.qubit_pairs = qubit_pairs
    
    def get_observable(self, num_qubits: int) -> Observable:
        """Get exchange operator sum_{i,j} (Z_i - Z_j)^2."""
        pauli_terms = []
        
        for i, j in self.qubit_pairs:
            if i >= num_qubits or j >= num_qubits:
                continue
            
            # (Z_i - Z_j)^2 = Z_i^2 + Z_j^2 - 2*Z_i*Z_j = 2*I - 2*Z_i*Z_j
            
            # Identity term
            identity_string = 'I' * num_qubits
            pauli_terms.append(PauliObservable(identity_string, 2.0))
            
            # Z_i * Z_j term
            zz_string = ['I'] * num_qubits
            zz_string[i] = 'Z'
            zz_string[j] = 'Z'
            pauli_terms.append(PauliObservable(''.join(zz_string), -2.0))
        
        from ..interfaces.estimator import CompositeObservable
        return CompositeObservable(pauli_terms)
    
    def expected_value(self, circuit: QuantumCircuit) -> float:
        """For perfect exchange symmetry, expect 0."""
        return 0.0
    
    def name(self) -> str:
        return f"exchange_{len(self.qubit_pairs)}_pairs"


class SymmetryVerifier:
    """Verify quantum circuit symmetries for error detection."""
    
    def __init__(self, 
                 estimator: Optional[QiskitEstimatorImpl] = None,
                 significance_threshold: float = 0.05):
        """
        Initialize symmetry verifier.
        
        Args:
            estimator: Quantum estimator
            significance_threshold: Statistical significance threshold
        """
        self.estimator = estimator or QiskitEstimatorImpl()
        self.significance_threshold = significance_threshold
    
    @timing_decorator
    def verify_symmetry(self,
                       circuit: QuantumCircuit,
                       symmetry: SymmetryOperator,
                       confidence_level: float = 0.95,
                       shots: Optional[int] = None) -> SymmetryResult:
        """
        Verify a single symmetry.
        
        Args:
            circuit: Quantum circuit to verify
            symmetry: Symmetry operator to check
            confidence_level: Statistical confidence level
            shots: Number of measurement shots
            
        Returns:
            Symmetry verification result
        """
        try:
            # Get symmetry observable
            observable = symmetry.get_observable(circuit.num_qubits)
            
            # Get expected value
            expected_value = symmetry.expected_value(circuit)
            
            # Measure observable
            if shots:
                result = self.estimator.estimate_expectation(circuit, observable, shots)
            else:
                result = self.estimator.estimate_expectation(circuit, observable)
            
            if not result.success:
                raise QuantumExecutionError("Symmetry measurement failed")
            
            measured_value = result.expectation_value
            violation_magnitude = abs(measured_value - expected_value)
            
            # Calculate statistical significance
            if result.standard_error and result.standard_error > 0:
                # Z-test for symmetry violation
                z_score = violation_magnitude / result.standard_error
                
                # Convert to p-value (two-tailed test)
                from scipy import stats
                p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
                significance = p_value
                
                # Test passes if p-value > significance_threshold
                passed = significance > self.significance_threshold
                
            else:
                # Fallback: simple threshold test
                # For financial applications, use relative tolerance
                relative_tolerance = 0.1  # 10%
                threshold = max(0.01, abs(expected_value) * relative_tolerance)
                passed = violation_magnitude <= threshold
                significance = 1.0 if passed else 0.0
            
            logger.info(f"Symmetry {symmetry.name()}: expected={expected_value:.4f}, "
                       f"measured={measured_value:.4f}, violation={violation_magnitude:.4f}, "
                       f"passed={passed}")
            
            return SymmetryResult(
                symmetry_name=symmetry.name(),
                expected_value=expected_value,
                measured_value=measured_value,
                violation_magnitude=violation_magnitude,
                significance=significance,
                passed=passed,
                confidence_level=confidence_level,
                num_measurements=shots or result.shots,
                metadata={
                    'standard_error': result.standard_error,
                    'variance': result.variance,
                    'relative_violation': violation_magnitude / max(abs(expected_value), 1e-10)
                }
            )
            
        except Exception as e:
            logger.error(f"Symmetry verification failed: {e}")
            
            return SymmetryResult(
                symmetry_name=symmetry.name(),
                expected_value=0.0,
                measured_value=0.0,
                violation_magnitude=float('inf'),
                significance=0.0,
                passed=False,
                confidence_level=confidence_level,
                num_measurements=0,
                metadata={'error': str(e)}
            )
    
    def verify_multiple_symmetries(self,
                                  circuit: QuantumCircuit,
                                  symmetries: List[SymmetryOperator],
                                  **kwargs) -> List[SymmetryResult]:
        """Verify multiple symmetries."""
        results = []
        
        for symmetry in symmetries:
            result = self.verify_symmetry(circuit, symmetry, **kwargs)
            results.append(result)
        
        return results
    
    def batch_verify(self,
                    circuits: List[QuantumCircuit],
                    symmetries: List[SymmetryOperator],
                    **kwargs) -> Dict[int, List[SymmetryResult]]:
        """Verify symmetries for multiple circuits."""
        batch_results = {}
        
        for i, circuit in enumerate(circuits):
            batch_results[i] = self.verify_multiple_symmetries(
                circuit, symmetries, **kwargs
            )
        
        return batch_results


class FinancialSymmetryVerifier(SymmetryVerifier):
    """Specialized symmetry verifier for financial quantum circuits."""
    
    def verify_portfolio_constraints(self,
                                   circuit: QuantumCircuit,
                                   budget_constraint: Optional[int] = None,
                                   sector_constraints: Optional[Dict[str, int]] = None,
                                   **kwargs) -> List[SymmetryResult]:
        """
        Verify portfolio optimization constraints as symmetries.
        
        Args:
            circuit: Portfolio optimization circuit
            budget_constraint: Total budget constraint
            sector_constraints: Sector-wise constraints
            **kwargs: Additional verification parameters
            
        Returns:
            List of constraint verification results
        """
        results = []
        
        # Budget constraint as particle number symmetry
        if budget_constraint is not None:
            budget_symmetry = ParticleNumberSymmetry(budget_constraint)
            result = self.verify_symmetry(circuit, budget_symmetry, **kwargs)
            results.append(result)
        
        # Sector constraints (simplified - would need sector mapping)
        if sector_constraints:
            for sector, constraint in sector_constraints.items():
                # Create sector-specific symmetry (placeholder)
                sector_symmetry = ParticleNumberSymmetry(constraint)
                result = self.verify_symmetry(circuit, sector_symmetry, **kwargs)
                result.symmetry_name = f"sector_{sector}_{constraint}"
                results.append(result)
        
        return results
    
    def verify_risk_measure_properties(self,
                                     circuit: QuantumCircuit,
                                     risk_measure: str = "var",
                                     **kwargs) -> List[SymmetryResult]:
        """
        Verify mathematical properties of risk measure circuits.
        
        Args:
            circuit: Risk measure circuit
            risk_measure: Type of risk measure
            **kwargs: Additional parameters
            
        Returns:
            Property verification results
        """
        results = []
        
        if risk_measure.lower() == "var":
            # VaR should satisfy monotonicity (simplified check)
            monotonicity_symmetry = self._create_monotonicity_symmetry()
            result = self.verify_symmetry(circuit, monotonicity_symmetry, **kwargs)
            results.append(result)
        
        elif risk_measure.lower() == "cvar":
            # CVaR should be coherent (subadditivity, etc.)
            coherence_symmetry = self._create_coherence_symmetry()
            result = self.verify_symmetry(circuit, coherence_symmetry, **kwargs)
            results.append(result)
        
        return results
    
    def _create_monotonicity_symmetry(self) -> SymmetryOperator:
        """Create symmetry for risk measure monotonicity."""
        # Placeholder implementation
        return ParitySymmetry(0)
    
    def _create_coherence_symmetry(self) -> SymmetryOperator:
        """Create symmetry for risk measure coherence."""
        # Placeholder implementation  
        return ParitySymmetry(0)


class AdaptiveSymmetryVerifier(SymmetryVerifier):
    """Adaptive symmetry verifier that adjusts verification based on results."""
    
    def __init__(self, *args, **kwargs):
        """Initialize adaptive verifier."""
        super().__init__(*args, **kwargs)
        self.violation_history: List[float] = []
        self.adaptive_threshold = 0.1
    
    def adaptive_verify(self,
                       circuit: QuantumCircuit,
                       symmetries: List[SymmetryOperator],
                       max_iterations: int = 3) -> List[SymmetryResult]:
        """
        Adaptively verify symmetries with increasing precision if violations detected.
        
        Args:
            circuit: Quantum circuit
            symmetries: List of symmetries to verify
            max_iterations: Maximum verification iterations
            
        Returns:
            Final verification results
        """
        base_shots = 1000
        results = []
        
        for symmetry in symmetries:
            current_shots = base_shots
            best_result = None
            
            for iteration in range(max_iterations):
                # Verify with current shot count
                result = self.verify_symmetry(circuit, symmetry, shots=current_shots)
                
                if best_result is None:
                    best_result = result
                
                # Check if we need higher precision
                if result.violation_magnitude < self.adaptive_threshold or iteration == max_iterations - 1:
                    break
                
                # Increase precision for next iteration
                current_shots *= 2
                logger.info(f"Increasing shots to {current_shots} for {symmetry.name()}")
            
            results.append(best_result)
            
            # Track violation history
            self.violation_history.append(best_result.violation_magnitude)
            
            # Adapt threshold based on history
            if len(self.violation_history) > 10:
                avg_violation = np.mean(self.violation_history[-10:])
                self.adaptive_threshold = max(0.01, avg_violation * 0.1)
        
        return results


# Utility functions
def create_financial_symmetries(problem_type: str,
                              num_assets: int,
                              **kwargs) -> List[SymmetryOperator]:
    """
    Create appropriate symmetries for financial problem type.
    
    Args:
        problem_type: Type of financial problem
        num_assets: Number of assets
        **kwargs: Problem-specific parameters
        
    Returns:
        List of relevant symmetries
    """
    symmetries = []
    
    if problem_type == "portfolio_selection":
        # Budget constraint
        budget = kwargs.get('budget', num_assets // 2)
        symmetries.append(ParticleNumberSymmetry(budget))
        
        # Portfolio balance (if specified)
        if kwargs.get('balanced', False):
            symmetries.append(ParitySymmetry(0))
    
    elif problem_type == "risk_parity":
        # Equal risk contributions imply certain exchange symmetries
        if num_assets >= 2:
            pairs = [(i, i+1) for i in range(num_assets-1)]
            symmetries.append(ExchangeSymmetry(pairs))
    
    elif problem_type == "sector_allocation":
        # Sector constraints as particle number symmetries
        sector_constraints = kwargs.get('sector_constraints', {})
        for sector, constraint in sector_constraints.items():
            symmetries.append(ParticleNumberSymmetry(constraint))
    
    return symmetries


def analyze_symmetry_violations(results: List[SymmetryResult]) -> Dict[str, Any]:
    """
    Analyze patterns in symmetry violations.
    
    Args:
        results: List of symmetry verification results
        
    Returns:
        Analysis summary
    """
    if not results:
        return {'error': 'No results to analyze'}
    
    violations = [r.violation_magnitude for r in results]
    passed_tests = sum(1 for r in results if r.passed)
    
    analysis = {
        'total_tests': len(results),
        'passed_tests': passed_tests,
        'failed_tests': len(results) - passed_tests,
        'pass_rate': passed_tests / len(results),
        'avg_violation': np.mean(violations),
        'max_violation': np.max(violations),
        'min_violation': np.min(violations),
        'std_violation': np.std(violations)
    }
    
    # Identify most problematic symmetries
    failed_results = [r for r in results if not r.passed]
    if failed_results:
        worst_violation = max(failed_results, key=lambda r: r.violation_magnitude)
        analysis['worst_symmetry'] = worst_violation.symmetry_name
        analysis['worst_violation'] = worst_violation.violation_magnitude
    
    return analysis


def create_symmetry_verifier(verifier_type: str = "standard",
                           **kwargs) -> SymmetryVerifier:
    """
    Create symmetry verifier of specified type.
    
    Args:
        verifier_type: Type of verifier ('standard', 'financial', 'adaptive')
        **kwargs: Additional parameters
        
    Returns:
        Symmetry verifier instance
    """
    estimator = kwargs.get('estimator')
    significance_threshold = kwargs.get('significance_threshold', 0.05)
    
    if verifier_type == "standard":
        return SymmetryVerifier(estimator, significance_threshold)
    elif verifier_type == "financial":
        return FinancialSymmetryVerifier(estimator, significance_threshold)
    elif verifier_type == "adaptive":
        return AdaptiveSymmetryVerifier(estimator, significance_threshold)
    else:
        raise InvalidParameterError(f"Unknown verifier type: {verifier_type}")
