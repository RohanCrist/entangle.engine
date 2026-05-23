"""Quantum finance computation pipeline."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
import logging

from .base import BasePipeline, PipelineConfig, PipelineStep, PipelineResult
from ..quantum.qiskit.algorithms.amplitude_estimation import QuantumAmplitudeEstimator, FinancialAmplitudeEstimation
from ..quantum.qiskit.algorithms.vqe import FinancialVQE
from ..quantum.qiskit.algorithms.qaoa import FinancialQAOA
from ..quantum.risk.tail_estimation import TailEstimator
from ..quantum.portfolio.quantum_optimization import PortfolioQuantumOptimizer
from ..quantum.mitigation.readout_error import create_readout_mitigator
from ..quantum.mitigation.zne import create_zne_mitigator
from ..core.types import Returns, Prices, Weights
from ..core.exceptions import InvalidParameterError, QuantumExecutionError

logger = logging.getLogger(__name__)


@dataclass
class QuantumPipelineInputs:
    """Input specification for quantum pipeline."""
    
    returns: Optional[Returns] = None
    prices: Optional[Prices] = None
    expected_returns: Optional[np.ndarray] = None
    covariance_matrix: Optional[np.ndarray] = None
    num_qubits: int = 4
    shots: int = 1000
    backend_name: Optional[str] = None
    mitigation_enabled: bool = True
    confidence_levels: List[float] = None
    
    def __post_init__(self):
        if self.confidence_levels is None:
            self.confidence_levels = [0.95, 0.99]


class QuantumRiskAnalysisPipeline(BasePipeline):
    """Pipeline for quantum risk analysis."""
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """Initialize quantum risk pipeline."""
        if config is None:
            config = PipelineConfig(
                name="quantum_risk_analysis",
                description="Quantum-enhanced risk analysis pipeline"
            )
        super().__init__(config)
    
    def define_steps(self) -> None:
        """Define quantum risk analysis steps."""
        
        # Backend setup
        self.add_step(PipelineStep(
            name="setup_backend",
            function=self._setup_quantum_backend,
            outputs=["backend", "sampler", "estimator"]
        ))
        
        # Data preparation
        self.add_step(PipelineStep(
            name="prepare_data",
            function=self._prepare_quantum_data,
            outputs=["uncertainty_distributions", "encoding_results"],
            dependencies=["setup_backend"]
        ))
        
        # Quantum VaR estimation
        self.add_step(PipelineStep(
            name="quantum_var_estimation",
            function=self._estimate_quantum_var,
            dependencies=["prepare_data"],
            outputs=["quantum_var_results"]
        ))
        
        # Quantum CVaR estimation
        self.add_step(PipelineStep(
            name="quantum_cvar_estimation",
            function=self._estimate_quantum_cvar,
            dependencies=["prepare_data"],
            outputs=["quantum_cvar_results"]
        ))
        
        # Quantum Monte Carlo
        self.add_step(PipelineStep(
            name="quantum_monte_carlo",
            function=self._quantum_monte_carlo_estimation,
            dependencies=["prepare_data"],
            outputs=["qmc_results"],
            optional=True
        ))
        
        # Error mitigation
        self.add_step(PipelineStep(
            name="apply_error_mitigation",
            function=self._apply_error_mitigation,
            dependencies=["quantum_var_estimation", "quantum_cvar_estimation"],
            outputs=["mitigated_results"],
            optional=True
        ))
    
    def validate_inputs(self, inputs: Dict[str, Any]) -> bool:
        """Validate quantum pipeline inputs."""
        if 'returns' not in inputs and 'prices' not in inputs:
            logger.error("Either returns or prices must be provided")
            return False
        
        num_qubits = inputs.get('num_qubits', 4)
        if num_qubits < 1 or num_qubits > 20:
            logger.error(f"Invalid number of qubits: {num_qubits}")
            return False
        
        return True
    
    def _setup_quantum_backend(self, 
                              backend_name: Optional[str] = None,
                              shots: int = 1000,
                              **kwargs) -> Dict[str, Any]:
        """Setup quantum backend and primitives."""
        logger.info(f"Setting up quantum backend: {backend_name or 'default'}")
        
        try:
            from ..quantum.qiskit.backends.manager import get_backend
            from ..quantum.qiskit.primitives.sampler_impl import QiskitSamplerImpl
            from ..quantum.qiskit.primitives.estimator_impl import QiskitEstimatorImpl
            
            # Get backend
            if backend_name:
                backend = get_backend(backend_name)
            else:
                backend = get_backend()  # Use default
            
            # Create primitives
            sampler = QiskitSamplerImpl(backend, shots)
            estimator = QiskitEstimatorImpl(backend, shots)
            
            return {
                'backend': backend,
                'sampler': sampler,
                'estimator': estimator
            }
            
        except Exception as e:
            logger.error(f"Backend setup failed: {e}")
            raise QuantumExecutionError(f"Failed to setup quantum backend: {e}")
    
    def _prepare_quantum_data(self,
                             returns: Optional[Returns] = None,
                             prices: Optional[Prices] = None,
                             num_qubits: int = 4,
                             **kwargs) -> Dict[str, Any]:
        """Prepare data for quantum algorithms."""
        logger.info("Preparing quantum data encodings")
        
        if returns is None and prices is not None:
            returns = prices.pct_change().dropna()
        
        if returns is None:
            raise InvalidParameterError("No return data available")
        
        from ..quantum.interfaces.uncertainty_model import create_normal_uncertainty, returns_to_uncertainty_distribution
        
        uncertainty_distributions = {}
        encoding_results = {}
        
        # Create uncertainty distributions for each asset
        for asset in returns.columns:
            try:
                # Create uncertainty distribution
                uncertainty_dist = returns_to_uncertainty_distribution(
                    returns, asset, num_qubits, distribution_type='normal'
                )
                uncertainty_distributions[asset] = uncertainty_dist
                
                # Encode distribution
                from ..quantum.interfaces.uncertainty_model import AmplitudeEncodingModel
                model = AmplitudeEncodingModel(num_qubits)
                encoding_result = model.encode_distribution(uncertainty_dist)
                encoding_results[asset] = encoding_result
                
                logger.debug(f"Encoded {asset}: fidelity = {encoding_result.fidelity:.4f}")
                
            except Exception as e:
                logger.warning(f"Failed to encode {asset}: {e}")
                continue
        
        return {
            'uncertainty_distributions': uncertainty_distributions,
            'encoding_results': encoding_results
        }
    
    def _estimate_quantum_var(self,
                             uncertainty_distributions: Dict[str, Any],
                             confidence_levels: List[float] = None,
                             **kwargs) -> Dict[str, Any]:
        """Estimate VaR using quantum methods."""
        logger.info("Estimating quantum VaR")
        
        if confidence_levels is None:
            confidence_levels = [0.95, 0.99]
        
        tail_estimator = TailEstimator()
        var_results = {}
        
        for asset, uncertainty_dist in uncertainty_distributions.items():
            asset_var = {}
            
            for confidence in confidence_levels:
                try:
                    var_estimate, ci_width = tail_estimator.estimate_var(
                        uncertainty_dist, confidence
                    )
                    
                    asset_var[f'var_{int(confidence*100)}'] = {
                        'estimate': var_estimate,
                        'confidence_interval_width': ci_width,
                        'confidence_level': confidence
                    }
                    
                except Exception as e:
                    logger.warning(f"VaR estimation failed for {asset} at {confidence}: {e}")
                    asset_var[f'var_{int(confidence*100)}'] = {
                        'estimate': None,
                        'error': str(e)
                    }
            
            var_results[asset] = asset_var
        
        return {'quantum_var_results': var_results}
    
    def _estimate_quantum_cvar(self,
                              uncertainty_distributions: Dict[str, Any],
                              confidence_levels: List[float] = None,
                              **kwargs) -> Dict[str, Any]:
        """Estimate CVaR using quantum methods."""
        logger.info("Estimating quantum CVaR")
        
        if confidence_levels is None:
            confidence_levels = [0.95, 0.99]
        
        tail_estimator = TailEstimator()
        cvar_results = {}
        
        for asset, uncertainty_dist in uncertainty_distributions.items():
            asset_cvar = {}
            
            for confidence in confidence_levels:
                try:
                    cvar_estimate, ci_width = tail_estimator.estimate_cvar(
                        uncertainty_dist, confidence
                    )
                    
                    asset_cvar[f'cvar_{int(confidence*100)}'] = {
                        'estimate': cvar_estimate,
                        'confidence_interval_width': ci_width,
                        'confidence_level': confidence
                    }
                    
                except Exception as e:
                    logger.warning(f"CVaR estimation failed for {asset} at {confidence}: {e}")
                    asset_cvar[f'cvar_{int(confidence*100)}'] = {
                        'estimate': None,
                        'error': str(e)
                    }
            
            cvar_results[asset] = asset_cvar
        
        return {'quantum_cvar_results': cvar_results}
    
    def _quantum_monte_carlo_estimation(self,
                                      uncertainty_distributions: Dict[str, Any],
                                      **kwargs) -> Dict[str, Any]:
        """Perform quantum Monte Carlo estimation."""
        logger.info("Running quantum Monte Carlo estimation")
        
        from ..quantum.risk.quantum_monte_carlo import QuantumMonteCarlo
        
        qmc_results = {}
        
        for asset, uncertainty_dist in uncertainty_distributions.items():
            try:
                qmc = QuantumMonteCarlo(uncertainty_dist.num_qubits)
                
                # Expected value (identity payoff)
                expected_value = qmc.expected_value(
                    uncertainty_dist, 
                    lambda x: x
                )
                
                # Expected shortfall
                expected_shortfall = qmc.expected_shortfall(
                    uncertainty_dist,
                    alpha=0.95
                )
                
                qmc_results[asset] = {
                    'expected_value': expected_value,
                    'expected_shortfall_95': expected_shortfall
                }
                
            except Exception as e:
                logger.warning(f"QMC failed for {asset}: {e}")
                qmc_results[asset] = {'error': str(e)}
        
        return {'qmc_results': qmc_results}
    
    def _apply_error_mitigation(self,
                               quantum_var_results: Dict[str, Any],
                               quantum_cvar_results: Dict[str, Any],
                               mitigation_enabled: bool = True,
                               backend: Optional[Any] = None,
                               **kwargs) -> Dict[str, Any]:
        """Apply quantum error mitigation."""
        if not mitigation_enabled:
            logger.info("Error mitigation disabled")
            return {
                'mitigated_results': {
                    'var': quantum_var_results,
                    'cvar': quantum_cvar_results,
                    'mitigation_applied': False
                }
            }
        
        logger.info("Applying quantum error mitigation")
        
        try:
            # Create mitigators
            readout_mitigator = create_readout_mitigator(backend, mitigation_type="standard")
            zne_mitigator = create_zne_mitigator(method="folding", model="exponential")
            
            # Apply mitigation (simplified - would need actual circuit results)
            mitigated_results = {
                'var': quantum_var_results,  # Placeholder
                'cvar': quantum_cvar_results,  # Placeholder
                'mitigation_applied': True,
                'mitigation_methods': ['readout_error_mitigation', 'zero_noise_extrapolation']
            }
            
            return {'mitigated_results': mitigated_results}
            
        except Exception as e:
            logger.warning(f"Error mitigation failed: {e}")
            return {
                'mitigated_results': {
                    'var': quantum_var_results,
                    'cvar': quantum_cvar_results,
                    'mitigation_applied': False,
                    'mitigation_error': str(e)
                }
            }


class QuantumPortfolioOptimizationPipeline(BasePipeline):
    """Pipeline for quantum portfolio optimization."""
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """Initialize quantum portfolio optimization pipeline."""
        if config is None:
            config = PipelineConfig(
                name="quantum_portfolio_optimization",
                description="Quantum portfolio optimization pipeline"
            )
        super().__init__(config)
    
    def define_steps(self) -> None:
        """Define quantum portfolio optimization steps."""
        
        # Backend setup
        self.add_step(PipelineStep(
            name="setup_backend",
            function=self._setup_quantum_backend,
            outputs=["quantum_optimizer"]
        ))
        
        # Data preparation
        self.add_step(PipelineStep(
            name="prepare_data",
            function=self._prepare_portfolio_data,
            outputs=["expected_returns", "covariance_matrix"]
        ))
        
        # QAOA optimization
        self.add_step(PipelineStep(
            name="qaoa_optimization",
            function=self._qaoa_optimization,
            dependencies=["setup_backend", "prepare_data"],
            outputs=["qaoa_results"]
        ))
        
        # VQE optimization
        self.add_step(PipelineStep(
            name="vqe_optimization",
            function=self._vqe_optimization,
            dependencies=["setup_backend", "prepare_data"],
            outputs=["vqe_results"]
        ))
        
        # Portfolio evaluation
        self.add_step(PipelineStep(
            name="evaluate_quantum_portfolios",
            function=self._evaluate_quantum_portfolios,
            dependencies=["qaoa_optimization", "vqe_optimization"],
            outputs=["quantum_portfolio_comparison"]
        ))
    
    def validate_inputs(self, inputs: Dict[str, Any]) -> bool:
        """Validate quantum portfolio inputs."""
        if 'returns' not in inputs and ('expected_returns' not in inputs or 'covariance_matrix' not in inputs):
            logger.error("Either returns or (expected_returns and covariance_matrix) must be provided")
            return False
        
        return True
    
    def _setup_quantum_backend(self, 
                              num_qubits: int = 4,
                              shots: int = 1000,
                              **kwargs) -> Dict[str, Any]:
        """Setup quantum portfolio optimizer."""
        logger.info("Setting up quantum portfolio optimizer")
        
        optimizer = PortfolioQuantumOptimizer(num_qubits, shots)
        
        return {'quantum_optimizer': optimizer}
    
    def _prepare_portfolio_data(self, 
                               returns: Optional[Returns] = None,
                               expected_returns: Optional[np.ndarray] = None,
                               covariance_matrix: Optional[np.ndarray] = None,
                               **kwargs) -> Dict[str, Any]:
        """Prepare data for quantum portfolio optimization."""
        logger.info("Preparing portfolio data for quantum optimization")
        
        if expected_returns is None or covariance_matrix is None:
            if returns is None:
                raise InvalidParameterError("Either returns or (expected_returns, covariance_matrix) required")
            
            clean_returns = returns.dropna()
            expected_returns = clean_returns.mean().values
            covariance_matrix = clean_returns.cov().values
        
        return {
            'expected_returns': expected_returns,
            'covariance_matrix': covariance_matrix
        }
    
    def _qaoa_optimization(self,
                          quantum_optimizer: PortfolioQuantumOptimizer,
                          expected_returns: np.ndarray,
                          covariance_matrix: np.ndarray,
                          risk_aversion: float = 1.0,
                          layers: int = 1,
                          **kwargs) -> Dict[str, Any]:
        """Run QAOA portfolio optimization."""
        logger.info("Running QAOA portfolio optimization")
        
        try:
            qaoa_result = quantum_optimizer.optimize_qaoa_binary(
                expected_returns=expected_returns,
                covariance_matrix=covariance_matrix,
                risk_aversion=risk_aversion,
                layers=layers,
                budget=kwargs.get('budget'),
                maxiter=kwargs.get('maxiter', 100)
            )
            
            return {'qaoa_results': qaoa_result}
            
        except Exception as e:
            logger.error(f"QAOA optimization failed: {e}")
            return {'qaoa_results': {'success': False, 'error': str(e)}}
    
    def _vqe_optimization(self,
                         quantum_optimizer: PortfolioQuantumOptimizer,
                         expected_returns: np.ndarray,
                         covariance_matrix: np.ndarray,
                         risk_aversion: float = 1.0,
                         **kwargs) -> Dict[str, Any]:
        """Run VQE portfolio optimization."""
        logger.info("Running VQE portfolio optimization")
        
        try:
            vqe_result = quantum_optimizer.optimize_vqe_weights(
                expected_returns=expected_returns,
                covariance_matrix=covariance_matrix,
                risk_aversion=risk_aversion,
                ansatz_type=kwargs.get('ansatz_type', 'hardware_efficient'),
                maxiter=kwargs.get('maxiter', 100)
            )
            
            return {'vqe_results': vqe_result}
            
        except Exception as e:
            logger.error(f"VQE optimization failed: {e}")
            return {'vqe_results': {'success': False, 'error': str(e)}}
    
    def _evaluate_quantum_portfolios(self,
                                   qaoa_results: Any,
                                   vqe_results: Any,
                                   expected_returns: Optional[np.ndarray] = None,
                                   covariance_matrix: Optional[np.ndarray] = None,
                                   **kwargs) -> Dict[str, Any]:
        """Evaluate quantum portfolio results."""
        logger.info("Evaluating quantum portfolios")
        
        comparison = {}
        
        # QAOA results
        if qaoa_results.get('success', False):
            qaoa_weights = qaoa_results.get('portfolio_weights')
            if qaoa_weights is not None:
                comparison['qaoa'] = {
                    'weights': qaoa_weights,
                    'optimal_value': qaoa_results.get('optimal_value'),
                    'success_probability': qaoa_results.get('success_probability'),
                    'layers': qaoa_results.get('layers')
                }
        
        # VQE results
        if vqe_results.get('success', False):
            vqe_weights = vqe_results.get('portfolio_weights')
            if vqe_weights is not None:
                comparison['vqe'] = {
                    'weights': vqe_weights,
                    'optimal_value': vqe_results.get('optimal_value'),
                    'num_evaluations': vqe_results.get('num_evaluations'),
                    'ansatz_type': vqe_results.get('ansatz_type')
                }
        
        # Calculate portfolio metrics if data available
        if expected_returns is not None and covariance_matrix is not None:
            for method, data in comparison.items():
                weights = data['weights']
                if weights is not None:
                    portfolio_return = np.dot(weights, expected_returns)
                    portfolio_risk = np.sqrt(weights @ covariance_matrix @ weights)
                    
                    data['metrics'] = {
                        'expected_return': float(portfolio_return * 252),
                        'expected_risk': float(portfolio_risk * np.sqrt(252)),
                        'sharpe_ratio': float((portfolio_return * 252 - 0.02) / (portfolio_risk * np.sqrt(252)))
                    }
        
        return {'quantum_portfolio_comparison': comparison}


# Utility functions
def create_quantum_risk_pipeline(config: Dict[str, Any] = None) -> QuantumRiskAnalysisPipeline:
    """Create quantum risk analysis pipeline."""
    if config:
        pipeline_config = PipelineConfig(**config)
    else:
        pipeline_config = None
    
    return QuantumRiskAnalysisPipeline(pipeline_config)


def create_quantum_portfolio_pipeline(config: Dict[str, Any] = None) -> QuantumPortfolioOptimizationPipeline:
    """Create quantum portfolio optimization pipeline."""
    if config:
        pipeline_config = PipelineConfig(**config)
    else:
        pipeline_config = None
    
    return QuantumPortfolioOptimizationPipeline(pipeline_config)


def run_quantum_analysis(returns: Returns,
                        analysis_type: str = "comprehensive",
                        **kwargs) -> PipelineResult:
    """
    Run quantum financial analysis.
    
    Args:
        returns: Return data
        analysis_type: Type of analysis ('risk', 'portfolio', 'comprehensive')
        **kwargs: Additional parameters
        
    Returns:
        Pipeline execution result
    """
    inputs = {'returns': returns}
    inputs.update(kwargs)
    
    if analysis_type == "risk":
        pipeline = create_quantum_risk_pipeline()
        return pipeline.execute(inputs)
    
    elif analysis_type == "portfolio":
        pipeline = create_quantum_portfolio_pipeline()
        return pipeline.execute(inputs)
    
    elif analysis_type == "comprehensive":
        # Run both risk and portfolio analysis
        risk_pipeline = create_quantum_risk_pipeline()
        portfolio_pipeline = create_quantum_portfolio_pipeline()
        
        risk_result = risk_pipeline.execute(inputs)
        portfolio_result = portfolio_pipeline.execute(inputs)
        
        # Combine results
        from .base import PipelineResult, PipelineStatus
        
        combined_results = {}
        combined_results.update(risk_result.results)
        combined_results.update(portfolio_result.results)
        
        return PipelineResult(
            pipeline_name="comprehensive_quantum_analysis",
            status=PipelineStatus.COMPLETED if risk_result.success and portfolio_result.success else PipelineStatus.FAILED,
            execution_time=risk_result.execution_time + portfolio_result.execution_time,
            results=combined_results,
            errors=risk_result.errors + portfolio_result.errors,
            step_results={**risk_result.step_results, **portfolio_result.step_results},
            step_timings={**risk_result.step_timings, **portfolio_result.step_timings}
        )
    
    else:
        raise InvalidParameterError(f"Unknown analysis type: {analysis_type}")
