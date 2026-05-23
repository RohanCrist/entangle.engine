"""Uncertainty encoding circuits for quantum finance applications."""

import numpy as np
from typing import List, Dict, Optional, Union, Tuple, Callable
from scipy import stats
import warnings

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter, ParameterVector
from qiskit.circuit.library import LinearAmplitudeFunction

from ..interfaces.uncertainty_model import (
    UncertaintyDistribution, 
    UncertaintyModelResult,
    AmplitudeEncodingModel
)
from ....core.types import Returns
from ....core.exceptions import QuantumExecutionError, InvalidParameterError
from .state_preparation import DistributionStatePreparation, NormalDistributionPreparation


class UncertaintyEncodingCircuit:
    """Base class for uncertainty encoding circuits."""
    
    def __init__(self, num_qubits: int):
        """
        Initialize uncertainty encoding circuit.
        
        Args:
            num_qubits: Number of qubits for encoding
        """
        self.num_qubits = num_qubits
        self.num_states = 2 ** num_qubits
        self._encoded_distribution = None
        self._encoding_circuit = None
    
    def encode_uncertainty(self, 
                          distribution: UncertaintyDistribution) -> QuantumCircuit:
        """
        Encode uncertainty distribution into quantum circuit.
        
        Args:
            distribution: Uncertainty distribution to encode
            
        Returns:
            Quantum circuit encoding the distribution
        """
        raise NotImplementedError("Subclasses must implement encode_uncertainty")
    
    def get_encoded_values(self) -> Optional[np.ndarray]:
        """Get the encoded values."""
        if self._encoded_distribution is not None:
            return self._encoded_distribution.values
        return None
    
    def get_encoded_probabilities(self) -> Optional[np.ndarray]:
        """Get the encoded probabilities."""
        if self._encoded_distribution is not None:
            return self._encoded_distribution.probabilities
        return None


class PiecewiseLinearUncertainty(UncertaintyEncodingCircuit):
    """Piecewise linear uncertainty encoding."""
    
    def __init__(self, 
                 num_qubits: int,
                 breakpoints: Optional[List[float]] = None):
        """
        Initialize piecewise linear uncertainty.
        
        Args:
            num_qubits: Number of qubits
            breakpoints: Breakpoints for piecewise approximation
        """
        super().__init__(num_qubits)
        self.breakpoints = breakpoints or []
    
    def encode_uncertainty(self, distribution: UncertaintyDistribution) -> QuantumCircuit:
        """Encode using piecewise linear approximation."""
        # Discretize the distribution
        model = AmplitudeEncodingModel(self.num_qubits)
        encoding_result = model.encode_distribution(distribution)
        
        if not encoding_result.success:
            raise QuantumExecutionError("Failed to encode uncertainty distribution")
        
        # Create piecewise linear approximation circuit
        circuit = QuantumCircuit(self.num_qubits)
        
        # Use linear amplitude function from Qiskit
        try:
            # Create linear function approximating the distribution
            domain = (distribution.bounds[0], distribution.bounds[1])
            
            # Simple linear approximation - in practice would use more sophisticated methods
            linear_func = LinearAmplitudeFunction(
                self.num_qubits,
                slope=1.0,
                offset=0.0,
                domain=domain,
                image=(0, 1)
            )
            
            circuit.compose(linear_func, inplace=True)
            
        except Exception:
            # Fallback to state preparation
            state_prep = DistributionStatePreparation(self.num_qubits)
            circuit = state_prep.prepare_distribution(encoding_result.probabilities)
        
        self._encoded_distribution = encoding_result
        self._encoding_circuit = circuit
        
        return circuit


class LogNormalUncertainty(UncertaintyEncodingCircuit):
    """Log-normal uncertainty encoding for asset prices."""
    
    def __init__(self, num_qubits: int):
        """Initialize log-normal uncertainty encoding."""
        super().__init__(num_qubits)
    
    def encode_uncertainty(self, distribution: UncertaintyDistribution) -> QuantumCircuit:
        """Encode log-normal distribution."""
        if distribution.distribution_type != 'log_normal':
            raise InvalidParameterError("Distribution must be log-normal type")
        
        mu = distribution.parameters['mu']
        sigma = distribution.parameters['sigma']
        
        # Create log-normal state preparation
        from .state_preparation import LogNormalDistributionPreparation
        
        prep = LogNormalDistributionPreparation(self.num_qubits)
        circuit = prep.prepare_lognormal_distribution(mu, sigma, distribution.bounds)
        
        # Store encoding information
        self._encoded_distribution = UncertaintyModelResult(
            amplitudes=prep.get_prepared_amplitudes(),
            probabilities=prep.get_prepared_probabilities(),
            values=np.linspace(distribution.bounds[0], distribution.bounds[1], self.num_states),
            num_qubits=self.num_qubits,
            success=True
        )
        
        self._encoding_circuit = circuit
        return circuit


class NormalUncertainty(UncertaintyEncodingCircuit):
    """Normal (Gaussian) uncertainty encoding."""
    
    def __init__(self, num_qubits: int):
        """Initialize normal uncertainty encoding."""
        super().__init__(num_qubits)
    
    def encode_uncertainty(self, distribution: UncertaintyDistribution) -> QuantumCircuit:
        """Encode normal distribution."""
        if distribution.distribution_type != 'normal':
            raise InvalidParameterError("Distribution must be normal type")
        
        mean = distribution.parameters['mean']
        std = distribution.parameters['std']
        
        # Create normal state preparation
        prep = NormalDistributionPreparation(self.num_qubits)
        circuit = prep.prepare_normal_distribution(mean, std, distribution.bounds)
        
        # Store encoding information
        self._encoded_distribution = UncertaintyModelResult(
            amplitudes=prep.get_prepared_amplitudes(),
            probabilities=prep.get_prepared_probabilities(),
            values=np.linspace(distribution.bounds[0], distribution.bounds[1], self.num_states),
            num_qubits=self.num_qubits,
            success=True
        )
        
        self._encoding_circuit = circuit
        return circuit


class EmpiricalUncertainty(UncertaintyEncodingCircuit):
    """Empirical uncertainty encoding from historical data."""
    
    def __init__(self, num_qubits: int):
        """Initialize empirical uncertainty encoding."""
        super().__init__(num_qubits)
    
    def encode_from_returns(self, 
                          returns: Returns,
                          asset: str,
                          method: str = "histogram") -> QuantumCircuit:
        """
        Encode uncertainty from return data.
        
        Args:
            returns: Historical return data
            asset: Asset to encode
            method: Encoding method ('histogram', 'kde')
            
        Returns:
            Quantum circuit
        """
        if asset not in returns.columns:
            raise InvalidParameterError(f"Asset {asset} not found")
        
        asset_returns = returns[asset].dropna()
        
        if len(asset_returns) < 30:
            warnings.warn("Limited data for empirical encoding")
        
        if method == "histogram":
            return self._encode_histogram(asset_returns)
        elif method == "kde":
            return self._encode_kde(asset_returns)
        else:
            raise InvalidParameterError("Invalid encoding method")
    
    def _encode_histogram(self, returns: np.ndarray) -> QuantumCircuit:
        """Encode using histogram approximation."""
        # Create histogram
        hist, bin_edges = np.histogram(returns, bins=self.num_states, density=True)
        probabilities = hist / np.sum(hist)
        
        # Get bin centers as values
        values = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        # Create state preparation circuit
        state_prep = DistributionStatePreparation(self.num_qubits)
        circuit = state_prep.prepare_distribution(probabilities)
        
        # Store encoding
        self._encoded_distribution = UncertaintyModelResult(
            amplitudes=state_prep.get_prepared_amplitudes(),
            probabilities=state_prep.get_prepared_probabilities(),
            values=values,
            num_qubits=self.num_qubits,
            success=True
        )
        
        self._encoding_circuit = circuit
        return circuit
    
    def _encode_kde(self, returns: np.ndarray) -> QuantumCircuit:
        """Encode using kernel density estimation."""
        from scipy.stats import gaussian_kde
        
        # Fit KDE
        kde = gaussian_kde(returns)
        
        # Evaluate KDE on grid
        min_val, max_val = returns.min(), returns.max()
        margin = (max_val - min_val) * 0.1
        values = np.linspace(min_val - margin, max_val + margin, self.num_states)
        
        probabilities = kde(values)
        probabilities = probabilities / np.sum(probabilities)
        
        # Create state preparation circuit
        state_prep = DistributionStatePreparation(self.num_qubits)
        circuit = state_prep.prepare_distribution(probabilities)
        
        # Store encoding
        self._encoded_distribution = UncertaintyModelResult(
            amplitudes=state_prep.get_prepared_amplitudes(),
            probabilities=state_prep.get_prepared_probabilities(),
            values=values,
            num_qubits=self.num_qubits,
            success=True
        )
        
        self._encoding_circuit = circuit
        return circuit


class MultiAssetUncertainty:
    """Multi-asset uncertainty encoding with correlations."""
    
    def __init__(self, qubits_per_asset: List[int]):
        """
        Initialize multi-asset uncertainty.
        
        Args:
            qubits_per_asset: Number of qubits for each asset
        """
        self.qubits_per_asset = qubits_per_asset
        self.total_qubits = sum(qubits_per_asset)
        self.num_assets = len(qubits_per_asset)
    
    def encode_independent_assets(self,
                                distributions: List[UncertaintyDistribution]) -> QuantumCircuit:
        """
        Encode independent asset uncertainties.
        
        Args:
            distributions: List of uncertainty distributions
            
        Returns:
            Multi-asset quantum circuit
        """
        if len(distributions) != self.num_assets:
            raise InvalidParameterError("Number of distributions must match number of assets")
        
        circuit = QuantumCircuit(self.total_qubits)
        qubit_offset = 0
        
        # Encode each asset independently
        for distribution, n_qubits in zip(distributions, self.qubits_per_asset):
            # Choose appropriate encoder
            if distribution.distribution_type == 'normal':
                encoder = NormalUncertainty(n_qubits)
            elif distribution.distribution_type == 'log_normal':
                encoder = LogNormalUncertainty(n_qubits)
            else:
                encoder = PiecewiseLinearUncertainty(n_qubits)
            
            # Encode distribution
            asset_circuit = encoder.encode_uncertainty(distribution)
            
            # Add to main circuit
            circuit.compose(
                asset_circuit, 
                qubits=range(qubit_offset, qubit_offset + n_qubits),
                inplace=True
            )
            
            qubit_offset += n_qubits
        
        return circuit
    
    def encode_correlated_assets(self,
                               distributions: List[UncertaintyDistribution],
                               correlation_matrix: np.ndarray) -> QuantumCircuit:
        """
        Encode correlated asset uncertainties.
        
        Args:
            distributions: List of uncertainty distributions
            correlation_matrix: Asset correlation matrix
            
        Returns:
            Multi-asset quantum circuit with correlations
        """
        # Start with independent encoding
        circuit = self.encode_independent_assets(distributions)
        
        # Add correlation-inducing gates
        self._add_correlation_gates(circuit, correlation_matrix)
        
        return circuit
    
    def _add_correlation_gates(self, 
                             circuit: QuantumCircuit,
                             correlation_matrix: np.ndarray) -> None:
        """Add gates to introduce correlations between assets."""
        qubit_ranges = []
        offset = 0
        for n_qubits in self.qubits_per_asset:
            qubit_ranges.append(list(range(offset, offset + n_qubits)))
            offset += n_qubits
        
        # Add correlation gates between asset pairs
        for i in range(self.num_assets):
            for j in range(i + 1, self.num_assets):
                correlation = correlation_matrix[i, j]
                
                if abs(correlation) > 0.05:  # Only for significant correlations
                    self._add_pairwise_correlation(
                        circuit, 
                        qubit_ranges[i], 
                        qubit_ranges[j], 
                        correlation
                    )
    
    def _add_pairwise_correlation(self,
                                circuit: QuantumCircuit,
                                qubits_i: List[int],
                                qubits_j: List[int],
                                correlation: float) -> None:
        """Add correlation gates between two assets."""
        # Simplified correlation introduction
        # In practice, would use more sophisticated methods like copula circuits
        
        # Use controlled rotations proportional to correlation strength
        angle = correlation * np.pi / 4
        
        # Apply controlled rotations between corresponding qubits
        min_qubits = min(len(qubits_i), len(qubits_j))
        
        for k in range(min_qubits):
            if abs(angle) > 0.01:  # Avoid very small rotations
                circuit.cry(angle, qubits_i[k], qubits_j[k])


class ParametricUncertainty(UncertaintyEncodingCircuit):
    """Parametric uncertainty encoding for optimization."""
    
    def __init__(self, num_qubits: int, num_parameters: int):
        """
        Initialize parametric uncertainty.
        
        Args:
            num_qubits: Number of qubits
            num_parameters: Number of parameters
        """
        super().__init__(num_qubits)
        self.num_parameters = num_parameters
        self.parameters = ParameterVector('theta', num_parameters)
    
    def create_parametric_encoding(self, 
                                 layers: int = 2) -> QuantumCircuit:
        """
        Create parametric uncertainty encoding circuit.
        
        Args:
            layers: Number of variational layers
            
        Returns:
            Parametric quantum circuit
        """
        circuit = QuantumCircuit(self.num_qubits)
        param_index = 0
        
        for layer in range(layers):
            # Rotation layer
            for qubit in range(self.num_qubits):
                if param_index < len(self.parameters):
                    circuit.ry(self.parameters[param_index], qubit)
                    param_index += 1
            
            # Entanglement layer
            for qubit in range(self.num_qubits - 1):
                circuit.cx(qubit, qubit + 1)
            
            # Additional parametric layer
            for qubit in range(self.num_qubits):
                if param_index < len(self.parameters):
                    circuit.rz(self.parameters[param_index], qubit)
                    param_index += 1
        
        self._encoding_circuit = circuit
        return circuit
    
    def bind_parameters(self, parameter_values: np.ndarray) -> QuantumCircuit:
        """Bind parameters to create concrete circuit."""
        if self._encoding_circuit is None:
            raise ValueError("Must create parametric circuit first")
        
        if len(parameter_values) != len(self.parameters):
            raise InvalidParameterError("Parameter count mismatch")
        
        param_dict = {param: value for param, value in zip(self.parameters, parameter_values)}
        return self._encoding_circuit.bind_parameters(param_dict)


# Utility functions
def create_uncertainty_encoder(distribution_type: str,
                             num_qubits: int) -> UncertaintyEncodingCircuit:
    """
    Create uncertainty encoder for given distribution type.
    
    Args:
        distribution_type: Type of distribution
        num_qubits: Number of qubits
        
    Returns:
        Uncertainty encoder instance
    """
    if distribution_type == 'normal':
        return NormalUncertainty(num_qubits)
    elif distribution_type == 'log_normal':
        return LogNormalUncertainty(num_qubits)
    elif distribution_type == 'piecewise_linear':
        return PiecewiseLinearUncertainty(num_qubits)
    else:
        raise InvalidParameterError(f"Unknown distribution type: {distribution_type}")


def encode_asset_returns(returns: Returns,
                        assets: List[str],
                        qubits_per_asset: int = 3,
                        method: str = "empirical") -> QuantumCircuit:
    """
    Encode multiple asset returns into quantum circuit.
    
    Args:
        returns: Return data
        assets: List of assets to encode
        qubits_per_asset: Number of qubits per asset
        method: Encoding method
        
    Returns:
        Multi-asset quantum circuit
    """
    # Validate assets
    missing_assets = set(assets) - set(returns.columns)
    if missing_assets:
        raise InvalidParameterError(f"Assets not found: {missing_assets}")
    
    # Create multi-asset encoder
    qubits_list = [qubits_per_asset] * len(assets)
    encoder = MultiAssetUncertainty(qubits_list)
    
    if method == "empirical":
        # Use empirical distributions
        circuit = QuantumCircuit(encoder.total_qubits)
        qubit_offset = 0
        
        for asset in assets:
            emp_encoder = EmpiricalUncertainty(qubits_per_asset)
            asset_circuit = emp_encoder.encode_from_returns(returns, asset)
            
            circuit.compose(
                asset_circuit,
                qubits=range(qubit_offset, qubit_offset + qubits_per_asset),
                inplace=True
            )
            
            qubit_offset += qubits_per_asset
        
        return circuit
        
    elif method == "normal":
        # Fit normal distributions
        distributions = []
        
        for asset in assets:
            asset_returns = returns[asset].dropna()
            mean = asset_returns.mean()
            std = asset_returns.std()
            
            # Set bounds based on data
            bounds = (
                asset_returns.min() - std,
                asset_returns.max() + std
            )
            
            distribution = UncertaintyDistribution(
                distribution_type='normal',
                parameters={'mean': mean, 'std': std},
                bounds=bounds,
                num_qubits=qubits_per_asset
            )
            distributions.append(distribution)
        
        return encoder.encode_independent_assets(distributions)
        
    else:
        raise InvalidParameterError(f"Unknown encoding method: {method}")


def encode_portfolio_uncertainty(returns: Returns,
                               weights: np.ndarray,
                               num_qubits: int = 4) -> QuantumCircuit:
    """
    Encode portfolio uncertainty as weighted combination.
    
    Args:
        returns: Return data
        weights: Portfolio weights
        num_qubits: Number of qubits for encoding
        
    Returns:
        Quantum circuit encoding portfolio uncertainty
    """
    if len(weights) != len(returns.columns):
        raise InvalidParameterError("Weight count must match number of assets")
    
    # Calculate portfolio returns
    portfolio_returns = (returns * weights).sum(axis=1)
    
    # Create empirical encoder
    encoder = EmpiricalUncertainty(num_qubits)
    
    # Convert to uncertainty distribution
    hist, bin_edges = np.histogram(portfolio_returns, bins=2**num_qubits, density=True)
    probabilities = hist / np.sum(hist)
    values = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    # Create distribution
    distribution = UncertaintyDistribution(
        distribution_type='empirical',
        parameters={'probabilities': probabilities, 'values': values},
        bounds=(values.min(), values.max()),
        num_qubits=num_qubits
    )
    
    # Encode distribution  
    state_prep = DistributionStatePreparation(num_qubits)
    return state_prep.prepare_distribution(probabilities)
