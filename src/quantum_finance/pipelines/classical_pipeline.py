"""Classical finance computation pipeline."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass
import logging

from .base import BasePipeline, PipelineConfig, PipelineStep, PipelineResult
from ..classical.metrics.basic import calculate_return_statistics, calculate_comprehensive_metrics
from ..classical.metrics.var import calculate_var, VaRCalculator
from ..classical.metrics.cvar import calculate_cvar
from ..classical.metrics.drawdown import calculate_maximum_drawdown, calculate_drawdown_statistics
from ..classical.metrics.sharpe import calculate_sharpe_ratio, calculate_risk_adjusted_metrics
from ..classical.portfolio.optimization import MeanVarianceOptimizer, BlackLittermanOptimizer
from ..classical.portfolio.risk_parity import RiskParityOptimizer
from ..core.types import Returns, Prices, Weights
from ..core.exceptions import InvalidParameterError

logger = logging.getLogger(__name__)


@dataclass
class ClassicalPipelineInputs:
    """Input specification for classical pipeline."""
    
    returns: Optional[Returns] = None
    prices: Optional[Prices] = None
    expected_returns: Optional[np.ndarray] = None
    covariance_matrix: Optional[np.ndarray] = None
    benchmark_returns: Optional[pd.Series] = None
    risk_free_rate: float = 0.02
    confidence_levels: List[float] = None
    
    def __post_init__(self):
        if self.confidence_levels is None:
            self.confidence_levels = [0.95, 0.99]


class ClassicalRiskAnalysisPipeline(BasePipeline):
    """Pipeline for classical risk analysis."""
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """Initialize classical risk pipeline."""
        if config is None:
            config = PipelineConfig(
                name="classical_risk_analysis",
                description="Comprehensive classical risk analysis pipeline"
            )
        super().__init__(config)
    
    def define_steps(self) -> None:
        """Define classical risk analysis steps."""
        
        # Data preparation
        self.add_step(PipelineStep(
            name="prepare_data",
            function=self._prepare_data,
            outputs=["clean_returns", "clean_prices"],
            dependencies=[]
        ))
        
        # Basic statistics
        self.add_step(PipelineStep(
            name="basic_statistics",
            function=self._calculate_basic_statistics,
            dependencies=["prepare_data"],
            outputs=["basic_stats"]
        ))
        
        # Risk metrics
        self.add_step(PipelineStep(
            name="risk_metrics",
            function=self._calculate_risk_metrics,
            dependencies=["prepare_data"],
            outputs=["var_estimates", "cvar_estimates", "drawdown_stats"]
        ))
        
        # Performance metrics
        self.add_step(PipelineStep(
            name="performance_metrics",
            function=self._calculate_performance_metrics,
            dependencies=["prepare_data"],
            outputs=["performance_stats"]
        ))
        
        # Correlation analysis
        self.add_step(PipelineStep(
            name="correlation_analysis",
            function=self._analyze_correlations,
            dependencies=["prepare_data"],
            outputs=["correlation_matrix", "correlation_analysis"]
        ))
        
        # Tail risk analysis
        self.add_step(PipelineStep(
            name="tail_risk_analysis",
            function=self._analyze_tail_risk,
            dependencies=["prepare_data"],
            outputs=["tail_risk_metrics"]
        ))
    
    def validate_inputs(self, inputs: Dict[str, Any]) -> bool:
        """Validate pipeline inputs."""
        if 'returns' not in inputs and 'prices' not in inputs:
            logger.error("Either returns or prices must be provided")
            return False
        
        if 'returns' in inputs:
            returns = inputs['returns']
            if not isinstance(returns, pd.DataFrame):
                logger.error("Returns must be a pandas DataFrame")
                return False
        
        if 'prices' in inputs:
            prices = inputs['prices']
            if not isinstance(prices, pd.DataFrame):
                logger.error("Prices must be a pandas DataFrame")
                return False
        
        return True
    
    def _prepare_data(self, **kwargs) -> Dict[str, Any]:
        """Prepare and clean data."""
        returns = kwargs.get('returns')
        prices = kwargs.get('prices')
        
        results = {}
        
        # Handle returns
        if returns is not None:
            clean_returns = returns.dropna()
            results['clean_returns'] = clean_returns
            logger.info(f"Prepared returns data: {clean_returns.shape}")
        
        # Handle prices
        if prices is not None:
            clean_prices = prices.dropna()
            results['clean_prices'] = clean_prices
            
            # Calculate returns from prices if returns not provided
            if returns is None:
                returns_from_prices = clean_prices.pct_change().dropna()
                results['clean_returns'] = returns_from_prices
                logger.info(f"Calculated returns from prices: {returns_from_prices.shape}")
        
        return results
    
    def _calculate_basic_statistics(self, clean_returns: Returns, **kwargs) -> Dict[str, Any]:
        """Calculate basic return statistics."""
        logger.info("Calculating basic statistics")
        
        basic_stats = calculate_return_statistics(clean_returns)
        
        return {'basic_stats': basic_stats}
    
    def _calculate_risk_metrics(self, 
                              clean_returns: Returns,
                              confidence_levels: List[float] = None,
                              **kwargs) -> Dict[str, Any]:
        """Calculate risk metrics."""
        logger.info("Calculating risk metrics")
        
        if confidence_levels is None:
            confidence_levels = [0.95, 0.99]
        
        results = {}
        
        # VaR calculations
        var_estimates = {}
        for confidence in confidence_levels:
            var_hist = calculate_var(clean_returns, confidence, method="historical")
            var_param = calculate_var(clean_returns, confidence, method="parametric")
            
            var_estimates[f'var_{int(confidence*100)}_historical'] = var_hist
            var_estimates[f'var_{int(confidence*100)}_parametric'] = var_param
        
        results['var_estimates'] = var_estimates
        
        # CVaR calculations
        cvar_estimates = {}
        for confidence in confidence_levels:
            cvar_hist = calculate_cvar(clean_returns, confidence, method="historical")
            cvar_param = calculate_cvar(clean_returns, confidence, method="parametric")
            
            cvar_estimates[f'cvar_{int(confidence*100)}_historical'] = cvar_hist
            cvar_estimates[f'cvar_{int(confidence*100)}_parametric'] = cvar_param
        
        results['cvar_estimates'] = cvar_estimates
        
        # Drawdown analysis
        drawdown_stats = calculate_drawdown_statistics(clean_returns)
        results['drawdown_stats'] = drawdown_stats
        
        return results
    
    def _calculate_performance_metrics(self, 
                                     clean_returns: Returns,
                                     benchmark_returns: Optional[pd.Series] = None,
                                     risk_free_rate: float = 0.02,
                                     **kwargs) -> Dict[str, Any]:
        """Calculate performance metrics."""
        logger.info("Calculating performance metrics")
        
        # Risk-adjusted metrics
        performance_stats = calculate_risk_adjusted_metrics(
            clean_returns,
            benchmark_returns=benchmark_returns,
            risk_free_rate=risk_free_rate
        )
        
        return {'performance_stats': performance_stats}
    
    def _analyze_correlations(self, clean_returns: Returns, **kwargs) -> Dict[str, Any]:
        """Analyze asset correlations."""
        logger.info("Analyzing correlations")
        
        correlation_matrix = clean_returns.corr()
        
        # Additional correlation analysis
        analysis = {
            'mean_correlation': correlation_matrix.values[np.triu_indices_from(correlation_matrix.values, k=1)].mean(),
            'max_correlation': correlation_matrix.values[np.triu_indices_from(correlation_matrix.values, k=1)].max(),
            'min_correlation': correlation_matrix.values[np.triu_indices_from(correlation_matrix.values, k=1)].min(),
            'correlation_std': correlation_matrix.values[np.triu_indices_from(correlation_matrix.values, k=1)].std()
        }
        
        return {
            'correlation_matrix': correlation_matrix,
            'correlation_analysis': analysis
        }
    
    def _analyze_tail_risk(self, 
                          clean_returns: Returns,
                          confidence_levels: List[float] = None,
                          **kwargs) -> Dict[str, Any]:
        """Analyze tail risk characteristics."""
        logger.info("Analyzing tail risk")
        
        if confidence_levels is None:
            confidence_levels = [0.95, 0.99]
        
        tail_metrics = {}
        
        for asset in clean_returns.columns:
            asset_returns = clean_returns[asset].dropna()
            
            asset_metrics = {}
            
            # Tail statistics
            asset_metrics['skewness'] = asset_returns.skew()
            asset_metrics['kurtosis'] = asset_returns.kurtosis()
            asset_metrics['excess_kurtosis'] = asset_returns.kurtosis() - 3
            
            # Extreme value analysis
            for confidence in confidence_levels:
                threshold = asset_returns.quantile(1 - confidence)
                tail_returns = asset_returns[asset_returns <= threshold]
                
                if len(tail_returns) > 0:
                    asset_metrics[f'tail_mean_{int(confidence*100)}'] = tail_returns.mean()
                    asset_metrics[f'tail_std_{int(confidence*100)}'] = tail_returns.std()
                    asset_metrics[f'tail_count_{int(confidence*100)}'] = len(tail_returns)
            
            tail_metrics[asset] = asset_metrics
        
        return {'tail_risk_metrics': tail_metrics}


class ClassicalPortfolioOptimizationPipeline(BasePipeline):
    """Pipeline for classical portfolio optimization."""
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """Initialize classical portfolio optimization pipeline."""
        if config is None:
            config = PipelineConfig(
                name="classical_portfolio_optimization",
                description="Classical portfolio optimization pipeline"
            )
        super().__init__(config)
    
    def define_steps(self) -> None:
        """Define portfolio optimization steps."""
        
        # Data preparation
        self.add_step(PipelineStep(
            name="prepare_data",
            function=self._prepare_portfolio_data,
            outputs=["expected_returns", "covariance_matrix", "clean_returns"]
        ))
        
        # Mean-variance optimization
        self.add_step(PipelineStep(
            name="mean_variance_optimization",
            function=self._mean_variance_optimization,
            dependencies=["prepare_data"],
            outputs=["mv_results"]
        ))
        
        # Risk parity optimization
        self.add_step(PipelineStep(
            name="risk_parity_optimization",
            function=self._risk_parity_optimization,
            dependencies=["prepare_data"],
            outputs=["rp_results"]
        ))
        
        # Black-Litterman optimization
        self.add_step(PipelineStep(
            name="black_litterman_optimization",
            function=self._black_litterman_optimization,
            dependencies=["prepare_data"],
            outputs=["bl_results"],
            optional=True
        ))
        
        # Portfolio evaluation
        self.add_step(PipelineStep(
            name="evaluate_portfolios",
            function=self._evaluate_portfolios,
            dependencies=["mean_variance_optimization", "risk_parity_optimization"],
            outputs=["portfolio_comparison"]
        ))
    
    def validate_inputs(self, inputs: Dict[str, Any]) -> bool:
        """Validate portfolio optimization inputs."""
        if 'returns' not in inputs:
            logger.error("Returns data must be provided")
            return False
        
        returns = inputs['returns']
        if not isinstance(returns, pd.DataFrame) or returns.empty:
            logger.error("Returns must be a non-empty pandas DataFrame")
            return False
        
        return True
    
    def _prepare_portfolio_data(self, returns: Returns, **kwargs) -> Dict[str, Any]:
        """Prepare data for portfolio optimization."""
        logger.info("Preparing portfolio data")
        
        clean_returns = returns.dropna()
        expected_returns = clean_returns.mean().values
        covariance_matrix = clean_returns.cov().values
        
        return {
            'expected_returns': expected_returns,
            'covariance_matrix': covariance_matrix,
            'clean_returns': clean_returns
        }
    
    def _mean_variance_optimization(self, 
                                  expected_returns: np.ndarray,
                                  covariance_matrix: np.ndarray,
                                  risk_aversion: float = 1.0,
                                  **kwargs) -> Dict[str, Any]:
        """Perform mean-variance optimization."""
        logger.info("Running mean-variance optimization")
        
        optimizer = MeanVarianceOptimizer()
        
        # Efficient frontier
        try:
            efficient_frontier = optimizer.efficient_frontier(
                expected_returns, covariance_matrix, num_points=50
            )
            
            # Maximum Sharpe ratio portfolio
            max_sharpe_weights = optimizer.max_sharpe_portfolio(
                expected_returns, covariance_matrix
            )
            
            # Minimum variance portfolio
            min_var_weights = optimizer.min_variance_portfolio(covariance_matrix)
            
            results = {
                'efficient_frontier': efficient_frontier,
                'max_sharpe_weights': max_sharpe_weights,
                'min_variance_weights': min_var_weights,
                'optimization_success': True
            }
            
        except Exception as e:
            logger.error(f"Mean-variance optimization failed: {e}")
            results = {'optimization_success': False, 'error': str(e)}
        
        return {'mv_results': results}
    
    def _risk_parity_optimization(self, 
                                covariance_matrix: np.ndarray,
                                **kwargs) -> Dict[str, Any]:
        """Perform risk parity optimization."""
        logger.info("Running risk parity optimization")
        
        optimizer = RiskParityOptimizer()
        
        try:
            rp_weights = optimizer.optimize(covariance_matrix)
            risk_contributions = optimizer.calculate_risk_contributions(
                rp_weights, covariance_matrix
            )
            
            results = {
                'risk_parity_weights': rp_weights,
                'risk_contributions': risk_contributions,
                'optimization_success': True
            }
            
        except Exception as e:
            logger.error(f"Risk parity optimization failed: {e}")
            results = {'optimization_success': False, 'error': str(e)}
        
        return {'rp_results': results}
    
    def _black_litterman_optimization(self,
                                    expected_returns: np.ndarray,
                                    covariance_matrix: np.ndarray,
                                    market_weights: Optional[np.ndarray] = None,
                                    **kwargs) -> Dict[str, Any]:
        """Perform Black-Litterman optimization."""
        logger.info("Running Black-Litterman optimization")
        
        try:
            optimizer = BlackLittermanOptimizer()
            
            if market_weights is None:
                # Use equal weights as market proxy
                market_weights = np.ones(len(expected_returns)) / len(expected_returns)
            
            # Simple Black-Litterman without views (just prior adjustment)
            bl_expected_returns, bl_covariance = optimizer.calculate_posterior(
                expected_returns, covariance_matrix, market_weights
            )
            
            # Optimize with Black-Litterman inputs
            mv_optimizer = MeanVarianceOptimizer()
            bl_weights = mv_optimizer.max_sharpe_portfolio(
                bl_expected_returns, bl_covariance
            )
            
            results = {
                'bl_weights': bl_weights,
                'bl_expected_returns': bl_expected_returns,
                'bl_covariance': bl_covariance,
                'optimization_success': True
            }
            
        except Exception as e:
            logger.error(f"Black-Litterman optimization failed: {e}")
            results = {'optimization_success': False, 'error': str(e)}
        
        return {'bl_results': results}
    
    def _evaluate_portfolios(self,
                           mv_results: Dict[str, Any],
                           rp_results: Dict[str, Any],
                           bl_results: Optional[Dict[str, Any]] = None,
                           expected_returns: Optional[np.ndarray] = None,
                           covariance_matrix: Optional[np.ndarray] = None,
                           clean_returns: Optional[Returns] = None,
                           **kwargs) -> Dict[str, Any]:
        """Evaluate and compare different portfolio strategies."""
        logger.info("Evaluating portfolios")
        
        portfolios = {}
        
        # Add successful optimizations
        if mv_results.get('optimization_success', False):
            portfolios['max_sharpe'] = mv_results['max_sharpe_weights']
            portfolios['min_variance'] = mv_results['min_variance_weights']
        
        if rp_results.get('optimization_success', False):
            portfolios['risk_parity'] = rp_results['risk_parity_weights']
        
        if bl_results and bl_results.get('optimization_success', False):
            portfolios['black_litterman'] = bl_results['bl_weights']
        
        # Equal weight benchmark
        if expected_returns is not None:
            portfolios['equal_weight'] = np.ones(len(expected_returns)) / len(expected_returns)
        
        # Evaluate each portfolio
        comparison = {}
        
        for name, weights in portfolios.items():
            metrics = {}
            
            if expected_returns is not None and covariance_matrix is not None:
                # Ex-ante metrics
                portfolio_return = np.dot(weights, expected_returns)
                portfolio_risk = np.sqrt(weights @ covariance_matrix @ weights)
                sharpe_ratio = (portfolio_return - 0.02/252) / portfolio_risk if portfolio_risk > 0 else 0
                
                metrics.update({
                    'expected_return': float(portfolio_return * 252),  # Annualized
                    'expected_risk': float(portfolio_risk * np.sqrt(252)),  # Annualized
                    'expected_sharpe': float(sharpe_ratio * np.sqrt(252))
                })
            
            if clean_returns is not None:
                # Ex-post metrics (backtest)
                portfolio_returns = (clean_returns * weights).sum(axis=1)
                
                realized_return = portfolio_returns.mean() * 252
                realized_risk = portfolio_returns.std() * np.sqrt(252)
                realized_sharpe = calculate_sharpe_ratio(portfolio_returns)
                max_drawdown = calculate_maximum_drawdown(portfolio_returns)
                
                metrics.update({
                    'realized_return': float(realized_return),
                    'realized_risk': float(realized_risk),
                    'realized_sharpe': float(realized_sharpe),
                    'max_drawdown': float(max_drawdown)
                })
            
            comparison[name] = {
                'weights': weights,
                'metrics': metrics
            }
        
        return {'portfolio_comparison': comparison}


# Utility functions
def create_classical_risk_pipeline(config: Dict[str, Any] = None) -> ClassicalRiskAnalysisPipeline:
    """Create classical risk analysis pipeline."""
    if config:
        pipeline_config = PipelineConfig(**config)
    else:
        pipeline_config = None
    
    return ClassicalRiskAnalysisPipeline(pipeline_config)


def create_classical_portfolio_pipeline(config: Dict[str, Any] = None) -> ClassicalPortfolioOptimizationPipeline:
    """Create classical portfolio optimization pipeline."""
    if config:
        pipeline_config = PipelineConfig(**config)
    else:
        pipeline_config = None
    
    return ClassicalPortfolioOptimizationPipeline(pipeline_config)


def run_classical_analysis(returns: Returns,
                         analysis_type: str = "comprehensive",
                         **kwargs) -> PipelineResult:
    """
    Run classical financial analysis.
    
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
        pipeline = create_classical_risk_pipeline()
        return pipeline.execute(inputs)
    
    elif analysis_type == "portfolio":
        pipeline = create_classical_portfolio_pipeline()
        return pipeline.execute(inputs)
    
    elif analysis_type == "comprehensive":
        # Run both risk and portfolio analysis
        risk_pipeline = create_classical_risk_pipeline()
        portfolio_pipeline = create_classical_portfolio_pipeline()
        
        risk_result = risk_pipeline.execute(inputs)
        portfolio_result = portfolio_pipeline.execute(inputs)
        
        # Combine results (simplified)
        from .base import PipelineResult, PipelineStatus
        
        combined_results = {}
        combined_results.update(risk_result.results)
        combined_results.update(portfolio_result.results)
        
        return PipelineResult(
            pipeline_name="comprehensive_classical_analysis",
            status=PipelineStatus.COMPLETED if risk_result.success and portfolio_result.success else PipelineStatus.FAILED,
            execution_time=risk_result.execution_time + portfolio_result.execution_time,
            results=combined_results,
            errors=risk_result.errors + portfolio_result.errors,
            step_results={**risk_result.step_results, **portfolio_result.step_results},
            step_timings={**risk_result.step_timings, **portfolio_result.step_timings}
        )
    
    else:
        raise InvalidParameterError(f"Unknown analysis type: {analysis_type}")
