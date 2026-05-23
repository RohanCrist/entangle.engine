"""Comparison pipeline for classical vs quantum financial analysis."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from .base import BasePipeline, PipelineConfig, PipelineStep, PipelineResult, PipelineStatus
from .classical_pipeline import ClassicalRiskAnalysisPipeline, ClassicalPortfolioOptimizationPipeline
from .quantum_pipeline import QuantumRiskAnalysisPipeline, QuantumPortfolioOptimizationPipeline
from ..core.types import Returns, Prices, Weights
from ..core.exceptions import InvalidParameterError, PipelineExecutionError

logger = logging.getLogger(__name__)


@dataclass
class ComparisonMetrics:
    """Metrics for comparing classical vs quantum results."""
    
    classical_value: float
    quantum_value: float
    absolute_difference: float
    relative_difference: float
    quantum_advantage: bool
    confidence_interval: Optional[Tuple[float, float]] = None
    statistical_significance: Optional[float] = None


@dataclass
class ComparisonResult:
    """Result from classical vs quantum comparison."""
    
    method_name: str
    classical_result: Any
    quantum_result: Any
    comparison_metrics: ComparisonMetrics
    execution_times: Dict[str, float]
    success: bool
    metadata: Dict[str, Any] = None


class ClassicalQuantumComparisonPipeline(BasePipeline):
    """Pipeline for comparing classical and quantum financial methods."""
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """Initialize comparison pipeline."""
        if config is None:
            config = PipelineConfig(
                name="classical_quantum_comparison",
                description="Compare classical and quantum financial analysis methods",
                parallel_execution=True
            )
        super().__init__(config)
    
    def define_steps(self) -> None:
        """Define comparison pipeline steps."""
        
        # Data preparation
        self.add_step(PipelineStep(
            name="prepare_comparison_data",
            function=self._prepare_comparison_data,
            outputs=["prepared_inputs"]
        ))
        
        # Classical analysis
        self.add_step(PipelineStep(
            name="run_classical_analysis",
            function=self._run_classical_analysis,
            dependencies=["prepare_comparison_data"],
            outputs=["classical_results", "classical_execution_time"]
        ))
        
        # Quantum analysis
        self.add_step(PipelineStep(
            name="run_quantum_analysis",
            function=self._run_quantum_analysis,
            dependencies=["prepare_comparison_data"],
            outputs=["quantum_results", "quantum_execution_time"]
        ))
        
        # Risk comparison
        self.add_step(PipelineStep(
            name="compare_risk_metrics",
            function=self._compare_risk_metrics,
            dependencies=["run_classical_analysis", "run_quantum_analysis"],
            outputs=["risk_comparison"]
        ))
        
        # Portfolio comparison
        self.add_step(PipelineStep(
            name="compare_portfolio_methods",
            function=self._compare_portfolio_methods,
            dependencies=["run_classical_analysis", "run_quantum_analysis"],
            outputs=["portfolio_comparison"],
            optional=True
        ))
        
        # Performance analysis
        self.add_step(PipelineStep(
            name="analyze_performance",
            function=self._analyze_performance,
            dependencies=["compare_risk_metrics"],
            outputs=["performance_analysis"]
        ))
        
        # Generate comparison report
        self.add_step(PipelineStep(
            name="generate_comparison_report",
            function=self._generate_comparison_report,
            dependencies=["compare_risk_metrics", "compare_portfolio_methods", "analyze_performance"],
            outputs=["comparison_report"]
        ))
    
    def validate_inputs(self, inputs: Dict[str, Any]) -> bool:
        """Validate comparison inputs."""
        if 'returns' not in inputs and 'prices' not in inputs:
            logger.error("Either returns or prices must be provided")
            return False
        
        # Check analysis types
        analysis_types = inputs.get('analysis_types', ['risk'])
        valid_types = ['risk', 'portfolio', 'comprehensive']
        
        if not all(atype in valid_types for atype in analysis_types):
            logger.error(f"Invalid analysis types. Must be one of: {valid_types}")
            return False
        
        return True
    
    def _prepare_comparison_data(self, **kwargs) -> Dict[str, Any]:
        """Prepare data for comparison analysis."""
        logger.info("Preparing comparison data")
        
        returns = kwargs.get('returns')
        prices = kwargs.get('prices')
        
        # Convert prices to returns if needed
        if returns is None and prices is not None:
            returns = prices.pct_change().dropna()
        
        if returns is None:
            raise InvalidParameterError("No return data available")
        
        # Clean data
        clean_returns = returns.dropna()
        
        # Prepare inputs for both pipelines
        prepared_inputs = {
            'returns': clean_returns,
            'analysis_types': kwargs.get('analysis_types', ['risk']),
            'confidence_levels': kwargs.get('confidence_levels', [0.95, 0.99]),
            'num_qubits': kwargs.get('num_qubits', 4),
            'shots': kwargs.get('shots', 1000),
            'risk_aversion': kwargs.get('risk_aversion', 1.0),
            'mitigation_enabled': kwargs.get('mitigation_enabled', True)
        }
        
        return {'prepared_inputs': prepared_inputs}
    
    def _run_classical_analysis(self, prepared_inputs: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Run classical analysis."""
        logger.info("Running classical analysis")
        
        start_time = time.time()
        
        analysis_types = prepared_inputs['analysis_types']
        results = {}
        
        for analysis_type in analysis_types:
            try:
                if analysis_type in ['risk', 'comprehensive']:
                    # Risk analysis
                    risk_pipeline = ClassicalRiskAnalysisPipeline()
                    risk_result = risk_pipeline.execute(prepared_inputs)
                    results['risk'] = risk_result
                
                if analysis_type in ['portfolio', 'comprehensive']:
                    # Portfolio analysis
                    portfolio_pipeline = ClassicalPortfolioOptimizationPipeline()
                    portfolio_result = portfolio_pipeline.execute(prepared_inputs)
                    results['portfolio'] = portfolio_result
                    
            except Exception as e:
                logger.error(f"Classical {analysis_type} analysis failed: {e}")
                results[analysis_type] = {'success': False, 'error': str(e)}
        
        execution_time = time.time() - start_time
        
        return {
            'classical_results': results,
            'classical_execution_time': execution_time
        }
    
    def _run_quantum_analysis(self, prepared_inputs: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Run quantum analysis."""
        logger.info("Running quantum analysis")
        
        start_time = time.time()
        
        analysis_types = prepared_inputs['analysis_types']
        results = {}
        
        for analysis_type in analysis_types:
            try:
                if analysis_type in ['risk', 'comprehensive']:
                    # Quantum risk analysis
                    risk_pipeline = QuantumRiskAnalysisPipeline()
                    risk_result = risk_pipeline.execute(prepared_inputs)
                    results['risk'] = risk_result
                
                if analysis_type in ['portfolio', 'comprehensive']:
                    # Quantum portfolio analysis
                    portfolio_pipeline = QuantumPortfolioOptimizationPipeline()
                    portfolio_result = portfolio_pipeline.execute(prepared_inputs)
                    results['portfolio'] = portfolio_result
                    
            except Exception as e:
                logger.error(f"Quantum {analysis_type} analysis failed: {e}")
                results[analysis_type] = {'success': False, 'error': str(e)}
        
        execution_time = time.time() - start_time
        
        return {
            'quantum_results': results,
            'quantum_execution_time': execution_time
        }
    
    def _compare_risk_metrics(self,
                             classical_results: Dict[str, Any],
                             quantum_results: Dict[str, Any],
                             classical_execution_time: float,
                             quantum_execution_time: float,
                             **kwargs) -> Dict[str, Any]:
        """Compare risk metrics between classical and quantum methods."""
        logger.info("Comparing risk metrics")
        
        risk_comparisons = {}
        
        # Extract risk results
        classical_risk = classical_results.get('risk', {})
        quantum_risk = quantum_results.get('risk', {})
        
        if not classical_risk.get('success', False) or not quantum_risk.get('success', False):
            logger.warning("Risk analysis failed for one or both methods")
            return {'risk_comparison': {'success': False, 'error': 'Risk analysis failed'}}
        
        # Compare VaR estimates
        classical_var = classical_risk.get('results', {}).get('var_estimates', {})
        quantum_var = quantum_risk.get('results', {}).get('quantum_var_results', {})
        
        var_comparisons = self._compare_var_estimates(classical_var, quantum_var)
        risk_comparisons['var'] = var_comparisons
        
        # Compare CVaR estimates
        classical_cvar = classical_risk.get('results', {}).get('cvar_estimates', {})
        quantum_cvar = quantum_risk.get('results', {}).get('quantum_cvar_results', {})
        
        cvar_comparisons = self._compare_cvar_estimates(classical_cvar, quantum_cvar)
        risk_comparisons['cvar'] = cvar_comparisons
        
        # Execution time comparison
        time_comparison = {
            'classical_time': classical_execution_time,
            'quantum_time': quantum_execution_time,
            'speedup_factor': classical_execution_time / max(quantum_execution_time, 1e-6),
            'quantum_faster': quantum_execution_time < classical_execution_time
        }
        risk_comparisons['execution_times'] = time_comparison
        
        return {'risk_comparison': risk_comparisons}
    
    def _compare_var_estimates(self, 
                              classical_var: Dict[str, Any],
                              quantum_var: Dict[str, Any]) -> Dict[str, ComparisonResult]:
        """Compare VaR estimates."""
        comparisons = {}
        
        # Extract assets present in both results
        classical_assets = set(classical_var.keys()) if isinstance(classical_var, dict) else set()
        quantum_assets = set(quantum_var.keys()) if isinstance(quantum_var, dict) else set()
        common_assets = classical_assets.intersection(quantum_assets)
        
        for asset in common_assets:
            asset_comparisons = {}
            classical_asset_var = classical_var[asset]
            quantum_asset_var = quantum_var[asset]
            
            # Compare different confidence levels and methods
            for key in classical_asset_var.keys():
                if key in quantum_asset_var:
                    classical_val = classical_asset_var[key]
                    quantum_val = quantum_asset_var[key]
                    
                    if isinstance(quantum_val, dict):
                        quantum_estimate = quantum_val.get('estimate')
                        if quantum_estimate is not None:
                            comparison = self._calculate_comparison_metrics(
                                classical_val, quantum_estimate
                            )
                            asset_comparisons[key] = ComparisonResult(
                                method_name=f"var_{key}",
                                classical_result=classical_val,
                                quantum_result=quantum_estimate,
                                comparison_metrics=comparison,
                                execution_times={},
                                success=True
                            )
            
            comparisons[asset] = asset_comparisons
        
        return comparisons
    
    def _compare_cvar_estimates(self,
                               classical_cvar: Dict[str, Any],
                               quantum_cvar: Dict[str, Any]) -> Dict[str, ComparisonResult]:
        """Compare CVaR estimates."""
        comparisons = {}
        
        # Similar logic to VaR comparison
        classical_assets = set(classical_cvar.keys()) if isinstance(classical_cvar, dict) else set()
        quantum_assets = set(quantum_cvar.keys()) if isinstance(quantum_cvar, dict) else set()
        common_assets = classical_assets.intersection(quantum_assets)
        
        for asset in common_assets:
            asset_comparisons = {}
            classical_asset_cvar = classical_cvar[asset]
            quantum_asset_cvar = quantum_cvar[asset]
            
            for key in classical_asset_cvar.keys():
                if key in quantum_asset_cvar:
                    classical_val = classical_asset_cvar[key]
                    quantum_val = quantum_asset_cvar[key]
                    
                    if isinstance(quantum_val, dict):
                        quantum_estimate = quantum_val.get('estimate')
                        if quantum_estimate is not None:
                            comparison = self._calculate_comparison_metrics(
                                classical_val, quantum_estimate
                            )
                            asset_comparisons[key] = ComparisonResult(
                                method_name=f"cvar_{key}",
                                classical_result=classical_val,
                                quantum_result=quantum_estimate,
                                comparison_metrics=comparison,
                                execution_times={},
                                success=True
                            )
            
            comparisons[asset] = asset_comparisons
        
        return comparisons
    
    def _compare_portfolio_methods(self,
                                  classical_results: Dict[str, Any],
                                  quantum_results: Dict[str, Any],
                                  **kwargs) -> Dict[str, Any]:
        """Compare portfolio optimization methods."""
        logger.info("Comparing portfolio methods")
        
        portfolio_comparisons = {}
        
        # Extract portfolio results
        classical_portfolio = classical_results.get('portfolio', {})
        quantum_portfolio = quantum_results.get('portfolio', {})
        
        if not classical_portfolio.get('success', False) or not quantum_portfolio.get('success', False):
            logger.warning("Portfolio analysis failed for one or both methods")
            return {'portfolio_comparison': {'success': False, 'error': 'Portfolio analysis failed'}}
        
        # Compare portfolio strategies
        classical_portfolios = classical_portfolio.get('results', {}).get('portfolio_comparison', {})
        quantum_portfolios = quantum_portfolio.get('results', {}).get('quantum_portfolio_comparison', {})
        
        # Compare optimization methods
        comparison_methods = ['qaoa', 'vqe']  # Quantum methods
        classical_methods = ['max_sharpe', 'min_variance', 'risk_parity']  # Classical methods
        
        for q_method in comparison_methods:
            if q_method in quantum_portfolios:
                quantum_portfolio_data = quantum_portfolios[q_method]
                
                # Find best matching classical method for comparison
                best_classical_match = None
                best_metric_diff = float('inf')
                
                for c_method in classical_methods:
                    if c_method in classical_portfolios:
                        classical_portfolio_data = classical_portfolios[c_method]
                        
                        # Compare based on Sharpe ratio or return/risk metrics
                        q_metrics = quantum_portfolio_data.get('metrics', {})
                        c_metrics = classical_portfolio_data.get('metrics', {})
                        
                        if 'expected_sharpe' in q_metrics and 'expected_sharpe' in c_metrics:
                            metric_diff = abs(q_metrics['expected_sharpe'] - c_metrics['expected_sharpe'])
                            if metric_diff < best_metric_diff:
                                best_metric_diff = metric_diff
                                best_classical_match = c_method
                
                if best_classical_match:
                    classical_data = classical_portfolios[best_classical_match]
                    comparison = self._compare_portfolios(classical_data, quantum_portfolio_data)
                    portfolio_comparisons[f'{q_method}_vs_{best_classical_match}'] = comparison
        
        return {'portfolio_comparison': portfolio_comparisons}
    
    def _compare_portfolios(self, classical_portfolio: Dict[str, Any], quantum_portfolio: Dict[str, Any]) -> ComparisonResult:
        """Compare individual portfolio strategies."""
        classical_metrics = classical_portfolio.get('metrics', {})
        quantum_metrics = quantum_portfolio.get('metrics', {})
        
        # Compare expected returns
        classical_return = classical_metrics.get('expected_return', 0)
        quantum_return = quantum_metrics.get('expected_return', 0)
        
        return_comparison = self._calculate_comparison_metrics(classical_return, quantum_return)
        
        # Compare risk metrics
        classical_risk = classical_metrics.get('expected_risk', 0)
        quantum_risk = quantum_metrics.get('expected_risk', 0)
        
        risk_comparison = self._calculate_comparison_metrics(classical_risk, quantum_risk)
        
        return ComparisonResult(
            method_name="portfolio_optimization",
            classical_result=classical_portfolio,
            quantum_result=quantum_portfolio,
            comparison_metrics=return_comparison,  # Primary metric
            execution_times={},
            success=True,
            metadata={
                'return_comparison': return_comparison,
                'risk_comparison': risk_comparison
            }
        )
    
    def _calculate_comparison_metrics(self, classical_value: float, quantum_value: float) -> ComparisonMetrics:
        """Calculate comparison metrics between classical and quantum values."""
        abs_diff = abs(quantum_value - classical_value)
        rel_diff = abs_diff / max(abs(classical_value), 1e-10) if classical_value != 0 else float('inf')
        
        # Simple quantum advantage check (could be more sophisticated)
        quantum_advantage = abs_diff < 0.05 * abs(classical_value)  # Within 5% considered equivalent
        
        return ComparisonMetrics(
            classical_value=classical_value,
            quantum_value=quantum_value,
            absolute_difference=abs_diff,
            relative_difference=rel_diff,
            quantum_advantage=quantum_advantage
        )
    
    def _analyze_performance(self, risk_comparison: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """Analyze overall performance comparison."""
        logger.info("Analyzing performance comparison")
        
        analysis = {}
        
        # Execution time analysis
        execution_times = risk_comparison.get('execution_times', {})
        analysis['execution_times'] = execution_times
        
        # Accuracy analysis
        var_comparisons = risk_comparison.get('var', {})
        accuracy_metrics = self._calculate_accuracy_metrics(var_comparisons)
        analysis['accuracy'] = accuracy_metrics
        
        # Summary statistics
        analysis['summary'] = {
            'quantum_faster': execution_times.get('quantum_faster', False),
            'speedup_factor': execution_times.get('speedup_factor', 1.0),
            'average_accuracy': accuracy_metrics.get('average_relative_error', float('inf')),
            'quantum_competitive': accuracy_metrics.get('competitive_results', 0) > 0
        }
        
        return {'performance_analysis': analysis}
    
    def _calculate_accuracy_metrics(self, var_comparisons: Dict[str, Any]) -> Dict[str, float]:
        """Calculate accuracy metrics from VaR comparisons."""
        relative_errors = []
        competitive_count = 0
        total_count = 0
        
        for asset, asset_comparisons in var_comparisons.items():
            if isinstance(asset_comparisons, dict):
                for method, comparison_result in asset_comparisons.items():
                    if isinstance(comparison_result, ComparisonResult) and comparison_result.success:
                        rel_error = comparison_result.comparison_metrics.relative_difference
                        relative_errors.append(rel_error)
                        
                        if rel_error < 0.1:  # Within 10% considered competitive
                            competitive_count += 1
                        
                        total_count += 1
        
        return {
            'average_relative_error': np.mean(relative_errors) if relative_errors else float('inf'),
            'median_relative_error': np.median(relative_errors) if relative_errors else float('inf'),
            'max_relative_error': np.max(relative_errors) if relative_errors else float('inf'),
            'competitive_results': competitive_count,
            'total_results': total_count,
            'competitive_percentage': competitive_count / max(total_count, 1) * 100
        }
    
    def _generate_comparison_report(self,
                                   risk_comparison: Dict[str, Any],
                                   portfolio_comparison: Optional[Dict[str, Any]] = None,
                                   performance_analysis: Optional[Dict[str, Any]] = None,
                                   **kwargs) -> Dict[str, Any]:
        """Generate comprehensive comparison report."""
        logger.info("Generating comparison report")
        
        report = {
            'executive_summary': self._create_executive_summary(
                risk_comparison, portfolio_comparison, performance_analysis
            ),
            'detailed_analysis': {
                'risk_metrics': risk_comparison,
                'portfolio_optimization': portfolio_comparison,
                'performance_metrics': performance_analysis
            },
            'recommendations': self._generate_recommendations(performance_analysis)
        }
        
        return {'comparison_report': report}
    
    def _create_executive_summary(self,
                                 risk_comparison: Dict[str, Any],
                                 portfolio_comparison: Optional[Dict[str, Any]],
                                 performance_analysis: Optional[Dict[str, Any]]) -> Dict[str, str]:
        """Create executive summary of comparison."""
        summary = {}
        
        if performance_analysis:
            perf_summary = performance_analysis.get('summary', {})
            
            # Performance summary
            if perf_summary.get('quantum_faster', False):
                speedup = perf_summary.get('speedup_factor', 1.0)
                summary['execution_time'] = f"Quantum methods are {speedup:.2f}x faster than classical methods"
            else:
                summary['execution_time'] = "Classical methods are faster for this problem size"
            
            # Accuracy summary
            avg_accuracy = perf_summary.get('average_accuracy', float('inf'))
            competitive_pct = performance_analysis.get('accuracy', {}).get('competitive_percentage', 0)
            
            if competitive_pct > 80:
                summary['accuracy'] = f"Quantum methods achieve competitive accuracy ({competitive_pct:.1f}% of results within 10%)"
            elif competitive_pct > 50:
                summary['accuracy'] = f"Quantum methods show moderate accuracy ({competitive_pct:.1f}% competitive)"
            else:
                summary['accuracy'] = "Quantum methods need improvement in accuracy"
            
            # Overall assessment
            if perf_summary.get('quantum_faster', False) and competitive_pct > 70:
                summary['overall'] = "Quantum advantage demonstrated for this problem"
            elif competitive_pct > 80:
                summary['overall'] = "Quantum methods are competitive, with potential for improvement"
            else:
                summary['overall'] = "Classical methods currently outperform quantum approaches"
        
        return summary
    
    def _generate_recommendations(self, performance_analysis: Optional[Dict[str, Any]]) -> List[str]:
        """Generate recommendations based on comparison results."""
        recommendations = []
        
        if performance_analysis:
            summary = performance_analysis.get('summary', {})
            
            if summary.get('quantum_faster', False):
                recommendations.append("Consider quantum methods for time-critical applications")
            else:
                recommendations.append("Optimize quantum circuits to improve execution speed")
            
            if summary.get('quantum_competitive', False):
                recommendations.append("Quantum methods show promise and merit further investigation")
            else:
                recommendations.append("Focus on improving quantum algorithm accuracy and error mitigation")
            
            competitive_pct = performance_analysis.get('accuracy', {}).get('competitive_percentage', 0)
            if competitive_pct < 50:
                recommendations.append("Increase circuit depth or improve state preparation for better accuracy")
                recommendations.append("Implement advanced error mitigation techniques")
            
            recommendations.append("Consider hybrid classical-quantum approaches to leverage strengths of both")
        
        return recommendations


# Utility functions
def create_comparison_pipeline(config: Dict[str, Any] = None) -> ClassicalQuantumComparisonPipeline:
    """Create comparison pipeline."""
    if config:
        pipeline_config = PipelineConfig(**config)
    else:
        pipeline_config = None
    
    return ClassicalQuantumComparisonPipeline(pipeline_config)


def run_comparison_analysis(returns: Returns,
                          analysis_types: List[str] = None,
                          **kwargs) -> PipelineResult:
    """
    Run comprehensive comparison analysis.
    
    Args:
        returns: Return data
        analysis_types: Types of analysis to compare
        **kwargs: Additional parameters
        
    Returns:
        Comparison pipeline result
    """
    if analysis_types is None:
        analysis_types = ['risk']
    
    inputs = {
        'returns': returns,
        'analysis_types': analysis_types
    }
    inputs.update(kwargs)
    
    pipeline = create_comparison_pipeline()
    return pipeline.execute(inputs)


def benchmark_quantum_advantage(returns: Returns,
                               num_trials: int = 5,
                               **kwargs) -> Dict[str, Any]:
    """
    Benchmark quantum advantage across multiple trials.
    
    Args:
        returns: Return data
        num_trials: Number of benchmark trials
        **kwargs: Additional parameters
        
    Returns:
        Benchmark results
    """
    results = []
    
    for trial in range(num_trials):
        logger.info(f"Running benchmark trial {trial + 1}/{num_trials}")
        
        # Add some randomization to parameters
        trial_kwargs = kwargs.copy()
        trial_kwargs['num_qubits'] = np.random.choice([3, 4, 5])
        trial_kwargs['shots'] = np.random.choice([500, 1000, 2000])
        
        try:
            result = run_comparison_analysis(returns, **trial_kwargs)
            if result.success:
                results.append(result.results.get('comparison_report', {}))
        except Exception as e:
            logger.warning(f"Trial {trial + 1} failed: {e}")
    
    # Aggregate results
    if not results:
        return {'error': 'All benchmark trials failed'}
    
    # Calculate aggregate metrics
    aggregate = {
        'num_successful_trials': len(results),
        'num_total_trials': num_trials,
        'success_rate': len(results) / num_trials * 100
    }
    
    # Aggregate performance metrics
    quantum_faster_count = 0
    competitive_percentages = []
    
    for result in results:
        perf_analysis = result.get('detailed_analysis', {}).get('performance_metrics', {})
        if perf_analysis:
            summary = perf_analysis.get('summary', {})
            if summary.get('quantum_faster', False):
                quantum_faster_count += 1
            
            accuracy = perf_analysis.get('accuracy', {})
            comp_pct = accuracy.get('competitive_percentage', 0)
            competitive_percentages.append(comp_pct)
    
    aggregate.update({
        'quantum_faster_percentage': quantum_faster_count / len(results) * 100,
        'average_competitive_percentage': np.mean(competitive_percentages) if competitive_percentages else 0,
        'std_competitive_percentage': np.std(competitive_percentages) if competitive_percentages else 0
    })
    
    return {
        'aggregate_metrics': aggregate,
        'individual_results': results
    }
