"""Experiment runner for systematic quantum finance research."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Callable, Tuple
from dataclasses import dataclass, field
import logging
import time
import json
from pathlib import Path
from itertools import product
import matplotlib.pyplot as plt
import seaborn as sns

from .base import PipelineConfig, PipelineResult
from .batch_processor import BatchProcessor, DatasetBatchProcessor, BatchJobResult
from .comparison_pipeline import run_comparison_analysis, benchmark_quantum_advantage
from ..core.types import Returns
from ..core.exceptions import InvalidParameterError

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for quantum finance experiments."""
    
    name: str
    description: str
    datasets: Dict[str, Returns]
    parameter_grid: Dict[str, List[Any]] = field(default_factory=dict)
    analysis_types: List[str] = field(default_factory=lambda: ["risk"])
    num_trials: int = 1
    output_dir: Path = field(default_factory=lambda: Path("experiments"))
    save_results: bool = True
    generate_plots: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExperimentResult:
    """Result from experiment execution."""
    
    experiment_name: str
    config: ExperimentConfig
    results: Dict[str, Any]
    summary_statistics: Dict[str, float]
    execution_time: float
    success: bool
    timestamp: float = field(default_factory=time.time)
    output_files: List[Path] = field(default_factory=list)


class ExperimentRunner:
    """Runner for systematic quantum finance experiments."""
    
    def __init__(self, 
                 max_workers: int = None,
                 output_base_dir: Path = None):
        """
        Initialize experiment runner.
        
        Args:
            max_workers: Maximum number of workers for parallel execution
            output_base_dir: Base directory for experiment outputs
        """
        self.max_workers = max_workers
        self.output_base_dir = Path(output_base_dir) if output_base_dir else Path("experiments")
        self.output_base_dir.mkdir(parents=True, exist_ok=True)
        
        # Experiment tracking
        self.experiments: Dict[str, ExperimentResult] = {}
        
        logger.info(f"Initialized experiment runner with output dir: {self.output_base_dir}")
    
    def run_experiment(self, config: ExperimentConfig) -> ExperimentResult:
        """
        Run a complete experiment.
        
        Args:
            config: Experiment configuration
            
        Returns:
            Experiment result
        """
        logger.info(f"Starting experiment: {config.name}")
        start_time = time.time()
        
        # Create experiment output directory
        exp_output_dir = self.output_base_dir / config.name
        exp_output_dir.mkdir(parents=True, exist_ok=True)
        
        try:
            # Save experiment config
            if config.save_results:
                config_file = exp_output_dir / "config.json"
                self._save_config(config, config_file)
            
            # Run experiment based on type
            if config.parameter_grid:
                results = self._run_parameter_sweep_experiment(config, exp_output_dir)
            else:
                results = self._run_standard_experiment(config, exp_output_dir)
            
            # Calculate summary statistics
            summary_stats = self._calculate_summary_statistics(results)
            
            # Generate visualizations
            if config.generate_plots:
                self._generate_experiment_plots(results, summary_stats, exp_output_dir)
            
            execution_time = time.time() - start_time
            
            # Create experiment result
            exp_result = ExperimentResult(
                experiment_name=config.name,
                config=config,
                results=results,
                summary_statistics=summary_stats,
                execution_time=execution_time,
                success=True,
                output_files=list(exp_output_dir.glob("*"))
            )
            
            # Save experiment result
            if config.save_results:
                self._save_experiment_result(exp_result, exp_output_dir)
            
            # Track experiment
            self.experiments[config.name] = exp_result
            
            logger.info(f"Experiment {config.name} completed successfully in {execution_time:.2f}s")
            
            return exp_result
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Experiment {config.name} failed: {e}")
            
            return ExperimentResult(
                experiment_name=config.name,
                config=config,
                results={},
                summary_statistics={},
                execution_time=execution_time,
                success=False
            )
    
    def _run_standard_experiment(self, 
                                config: ExperimentConfig,
                                output_dir: Path) -> Dict[str, Any]:
        """Run standard experiment without parameter sweep."""
        results = {}
        
        # Process each dataset
        for dataset_name, returns in config.datasets.items():
            logger.info(f"Processing dataset: {dataset_name}")
            
            dataset_results = []
            
            # Run multiple trials
            for trial in range(config.num_trials):
                logger.debug(f"Running trial {trial + 1}/{config.num_trials}")
                
                try:
                    trial_result = run_comparison_analysis(
                        returns=returns,
                        analysis_types=config.analysis_types
                    )
                    
                    dataset_results.append({
                        'trial': trial,
                        'success': trial_result.success,
                        'results': trial_result.results if trial_result.success else None,
                        'execution_time': trial_result.execution_time,
                        'errors': trial_result.errors
                    })
                    
                except Exception as e:
                    logger.warning(f"Trial {trial} failed for {dataset_name}: {e}")
                    dataset_results.append({
                        'trial': trial,
                        'success': False,
                        'error': str(e)
                    })
            
            results[dataset_name] = dataset_results
        
        return results
    
    def _run_parameter_sweep_experiment(self,
                                       config: ExperimentConfig,
                                       output_dir: Path) -> Dict[str, Any]:
        """Run parameter sweep experiment."""
        logger.info("Running parameter sweep experiment")
        
        # Create batch processor
        processor = DatasetBatchProcessor(
            datasets=config.datasets,
            max_workers=self.max_workers,
            output_dir=output_dir / "batch_results"
        )
        
        # Generate parameter combinations
        param_names = list(config.parameter_grid.keys())
        param_values = list(config.parameter_grid.values())
        
        sweep_results = {}
        
        for param_combo in product(*param_values):
            params = dict(zip(param_names, param_combo))
            param_key = "_".join(f"{k}_{v}" for k, v in params.items())
            
            logger.info(f"Processing parameter combination: {params}")
            
            # Clear previous jobs
            processor.pending_jobs.clear()
            
            # Add jobs for each dataset with current parameters
            for dataset_name, returns in config.datasets.items():
                job_id = f"sweep_{dataset_name}_{param_key}"
                processor.add_comparison_job(
                    job_id=job_id,
                    returns=returns,
                    analysis_types=config.analysis_types,
                    **params
                )
            
            # Process batch
            batch_results = processor.process_batch(timeout=3600)  # 1 hour timeout
            
            # Organize results
            combo_results = {}
            for job_id, job_result in batch_results.items():
                dataset_name = job_id.split('_')[1]  # Extract dataset name
                combo_results[dataset_name] = job_result
            
            sweep_results[param_key] = {
                'parameters': params,
                'results': combo_results
            }
        
        return sweep_results
    
    def _calculate_summary_statistics(self, results: Dict[str, Any]) -> Dict[str, float]:
        """Calculate summary statistics from experiment results."""
        stats = {}
        
        # Collect metrics across all results
        execution_times = []
        success_rates = []
        quantum_advantages = []
        accuracy_metrics = []
        
        def extract_metrics(data):
            """Recursively extract metrics from nested results."""
            if isinstance(data, dict):
                if 'execution_time' in data:
                    execution_times.append(data['execution_time'])
                
                if 'success' in data:
                    success_rates.append(1.0 if data['success'] else 0.0)
                
                # Extract quantum advantage metrics
                if 'results' in data and isinstance(data['results'], dict):
                    comparison_report = data['results'].get('comparison_report', {})
                    if comparison_report:
                        exec_summary = comparison_report.get('executive_summary', {})
                        if 'overall' in exec_summary:
                            # Simple heuristic for quantum advantage
                            overall = exec_summary['overall'].lower()
                            if 'quantum advantage' in overall or 'quantum methods are competitive' in overall:
                                quantum_advantages.append(1.0)
                            else:
                                quantum_advantages.append(0.0)
                        
                        # Extract accuracy metrics
                        detailed = comparison_report.get('detailed_analysis', {})
                        perf_metrics = detailed.get('performance_metrics', {})
                        accuracy = perf_metrics.get('accuracy', {})
                        competitive_pct = accuracy.get('competitive_percentage', 0)
                        accuracy_metrics.append(competitive_pct)
                
                # Recursively process nested dictionaries
                for value in data.values():
                    if isinstance(value, (dict, list)):
                        extract_metrics(value)
            
            elif isinstance(data, list):
                for item in data:
                    extract_metrics(item)
        
        extract_metrics(results)
        
        # Calculate statistics
        if execution_times:
            stats['avg_execution_time'] = np.mean(execution_times)
            stats['total_execution_time'] = np.sum(execution_times)
            stats['min_execution_time'] = np.min(execution_times)
            stats['max_execution_time'] = np.max(execution_times)
        
        if success_rates:
            stats['success_rate'] = np.mean(success_rates) * 100
        
        if quantum_advantages:
            stats['quantum_advantage_rate'] = np.mean(quantum_advantages) * 100
        
        if accuracy_metrics:
            stats['avg_accuracy'] = np.mean(accuracy_metrics)
            stats['median_accuracy'] = np.median(accuracy_metrics)
            stats['accuracy_std'] = np.std(accuracy_metrics)
        
        # Dataset and trial counts
        stats['num_datasets'] = len(self._count_datasets(results))
        stats['num_trials'] = self._count_trials(results)
        
        return stats
    
    def _count_datasets(self, results: Dict[str, Any]) -> set:
        """Count unique datasets in results."""
        datasets = set()
        
        def extract_datasets(data, path=""):
            if isinstance(data, dict):
                for key, value in data.items():
                    new_path = f"{path}.{key}" if path else key
                    if isinstance(value, (dict, list)):
                        extract_datasets(value, new_path)
                    else:
                        # Heuristic to identify dataset names
                        if 'dataset' in key.lower() or any(word in key for word in ['returns', 'data']):
                            datasets.add(key)
            elif isinstance(data, list):
                for item in data:
                    extract_datasets(item, path)
        
        extract_datasets(results)
        return datasets
    
    def _count_trials(self, results: Dict[str, Any]) -> int:
        """Count total number of trials."""
        trial_count = 0
        
        def count_trials(data):
            nonlocal trial_count
            if isinstance(data, dict):
                if 'trial' in data:
                    trial_count += 1
                for value in data.values():
                    if isinstance(value, (dict, list)):
                        count_trials(value)
            elif isinstance(data, list):
                for item in data:
                    count_trials(item)
        
        count_trials(results)
        return max(trial_count, 1)
    
    def _generate_experiment_plots(self,
                                  results: Dict[str, Any],
                                  summary_stats: Dict[str, float],
                                  output_dir: Path) -> None:
        """Generate visualization plots for experiment results."""
        plots_dir = output_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        try:
            # Summary statistics plot
            self._plot_summary_statistics(summary_stats, plots_dir / "summary_stats.png")
            
            # Execution time analysis
            exec_times = self._extract_execution_times(results)
            if exec_times:
                self._plot_execution_times(exec_times, plots_dir / "execution_times.png")
            
            # Accuracy comparison
            accuracy_data = self._extract_accuracy_data(results)
            if accuracy_data:
                self._plot_accuracy_comparison(accuracy_data, plots_dir / "accuracy_comparison.png")
            
            # Parameter sweep visualization (if applicable)
            if self._is_parameter_sweep(results):
                self._plot_parameter_sweep(results, plots_dir / "parameter_sweep.png")
            
        except Exception as e:
            logger.warning(f"Failed to generate some plots: {e}")
    
    def _plot_summary_statistics(self, stats: Dict[str, float], output_file: Path) -> None:
        """Plot summary statistics."""
        if not stats:
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle("Experiment Summary Statistics")
        
        # Success rate
        if 'success_rate' in stats:
            axes[0, 0].bar(['Success Rate'], [stats['success_rate']])
            axes[0, 0].set_ylabel('Percentage')
            axes[0, 0].set_ylim(0, 100)
        
        # Quantum advantage rate
        if 'quantum_advantage_rate' in stats:
            axes[0, 1].bar(['Quantum Advantage'], [stats['quantum_advantage_rate']])
            axes[0, 1].set_ylabel('Percentage')
            axes[0, 1].set_ylim(0, 100)
        
        # Execution times
        time_metrics = ['avg_execution_time', 'min_execution_time', 'max_execution_time']
        time_values = [stats.get(metric, 0) for metric in time_metrics]
        if any(time_values):
            axes[1, 0].bar(['Avg', 'Min', 'Max'], time_values)
            axes[1, 0].set_ylabel('Time (seconds)')
            axes[1, 0].set_title('Execution Times')
        
        # Accuracy metrics
        acc_metrics = ['avg_accuracy', 'median_accuracy']
        acc_values = [stats.get(metric, 0) for metric in acc_metrics]
        if any(acc_values):
            axes[1, 1].bar(['Average', 'Median'], acc_values)
            axes[1, 1].set_ylabel('Accuracy (%)')
            axes[1, 1].set_title('Accuracy Metrics')
        
        plt.tight_layout()
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _extract_execution_times(self, results: Dict[str, Any]) -> List[float]:
        """Extract execution times from results."""
        times = []
        
        def extract_times(data):
            if isinstance(data, dict):
                if 'execution_time' in data and isinstance(data['execution_time'], (int, float)):
                    times.append(data['execution_time'])
                for value in data.values():
                    if isinstance(value, (dict, list)):
                        extract_times(value)
            elif isinstance(data, list):
                for item in data:
                    extract_times(item)
        
        extract_times(results)
        return times
    
    def _extract_accuracy_data(self, results: Dict[str, Any]) -> Dict[str, List[float]]:
        """Extract accuracy data from results."""
        # Placeholder implementation
        return {}
    
    def _plot_execution_times(self, times: List[float], output_file: Path) -> None:
        """Plot execution time distribution."""
        if not times:
            return
        
        plt.figure(figsize=(10, 6))
        plt.hist(times, bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('Execution Time (seconds)')
        plt.ylabel('Frequency')
        plt.title('Distribution of Execution Times')
        plt.grid(True, alpha=0.3)
        
        # Add statistics
        plt.axvline(np.mean(times), color='red', linestyle='--', label=f'Mean: {np.mean(times):.2f}s')
        plt.axvline(np.median(times), color='green', linestyle='--', label=f'Median: {np.median(times):.2f}s')
        plt.legend()
        
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_accuracy_comparison(self, accuracy_data: Dict[str, List[float]], output_file: Path) -> None:
        """Plot accuracy comparison."""
        # Placeholder implementation
        pass
    
    def _is_parameter_sweep(self, results: Dict[str, Any]) -> bool:
        """Check if results are from parameter sweep."""
        # Simple heuristic: check if any key contains parameter-like patterns
        for key in results.keys():
            if '_' in key and any(char.isdigit() for char in key):
                return True
        return False
    
    def _plot_parameter_sweep(self, results: Dict[str, Any], output_file: Path) -> None:
        """Plot parameter sweep results."""
        # Placeholder implementation for parameter sweep visualization
        pass
    
    def _save_config(self, config: ExperimentConfig, config_file: Path) -> None:
        """Save experiment configuration."""
        config_dict = {
            'name': config.name,
            'description': config.description,
            'parameter_grid': config.parameter_grid,
            'analysis_types': config.analysis_types,
            'num_trials': config.num_trials,
            'metadata': config.metadata,
            'datasets': list(config.datasets.keys())  # Don't save actual data
        }
        
        with open(config_file, 'w') as f:
            json.dump(config_dict, f, indent=2, default=str)
    
    def _save_experiment_result(self, result: ExperimentResult, output_dir: Path) -> None:
        """Save experiment result."""
        result_file = output_dir / "experiment_result.json"
        
        # Create serializable version of result
        result_dict = {
            'experiment_name': result.experiment_name,
            'summary_statistics': result.summary_statistics,
            'execution_time': result.execution_time,
            'success': result.success,
            'timestamp': result.timestamp,
            'output_files': [str(f) for f in result.output_files]
        }
        
        with open(result_file, 'w') as f:
            json.dump(result_dict, f, indent=2, default=str)
    
    def get_experiment_summary(self) -> pd.DataFrame:
        """Get summary of all experiments as DataFrame."""
        if not self.experiments:
            return pd.DataFrame()
        
        summary_data = []
        for name, result in self.experiments.items():
            summary_data.append({
                'experiment_name': name,
                'success': result.success,
                'execution_time': result.execution_time,
                'timestamp': result.timestamp,
                **result.summary_statistics
            })
        
        return pd.DataFrame(summary_data)


# Utility functions
def create_experiment_config(name: str,
                           datasets: Dict[str, Returns],
                           **kwargs) -> ExperimentConfig:
    """Create experiment configuration."""
    return ExperimentConfig(
        name=name,
        datasets=datasets,
        description=kwargs.get('description', ''),
        parameter_grid=kwargs.get('parameter_grid', {}),
        analysis_types=kwargs.get('analysis_types', ['risk']),
        num_trials=kwargs.get('num_trials', 1),
        output_dir=Path(kwargs.get('output_dir', 'experiments')),
        save_results=kwargs.get('save_results', True),
        generate_plots=kwargs.get('generate_plots', True),
        metadata=kwargs.get('metadata', {})
    )


def run_quantum_advantage_study(datasets: Dict[str, Returns],
                               parameter_grid: Dict[str, List[Any]] = None,
                               output_dir: Path = None) -> ExperimentResult:
    """
    Run comprehensive quantum advantage study.
    
    Args:
        datasets: Dictionary of datasets to analyze
        parameter_grid: Parameter combinations to test
        output_dir: Output directory for results
        
    Returns:
        Experiment result
    """
    if parameter_grid is None:
        parameter_grid = {
            'num_qubits': [3, 4, 5],
            'shots': [500, 1000, 2000],
            'mitigation_enabled': [True, False]
        }
    
    config = create_experiment_config(
        name="quantum_advantage_study",
        datasets=datasets,
        description="Comprehensive study of quantum advantage in financial analysis",
        parameter_grid=parameter_grid,
        analysis_types=['risk', 'portfolio'],
        num_trials=3,
        output_dir=output_dir or Path("quantum_advantage_study")
    )
    
    runner = ExperimentRunner()
    return runner.run_experiment(config)


def run_scalability_study(datasets: Dict[str, Returns],
                         qubit_range: List[int] = None,
                         shot_range: List[int] = None) -> ExperimentResult:
    """
    Run quantum algorithm scalability study.
    
    Args:
        datasets: Dictionary of datasets
        qubit_range: Range of qubit counts to test
        shot_range: Range of shot counts to test
        
    Returns:
        Experiment result
    """
    if qubit_range is None:
        qubit_range = [2, 3, 4, 5, 6]
    
    if shot_range is None:
        shot_range = [100, 500, 1000, 2000, 5000]
    
    parameter_grid = {
        'num_qubits': qubit_range,
        'shots': shot_range
    }
    
    config = create_experiment_config(
        name="scalability_study",
        datasets=datasets,
        description="Study of quantum algorithm scalability",
        parameter_grid=parameter_grid,
        analysis_types=['quantum'],
        num_trials=5
    )
    
    runner = ExperimentRunner()
    return runner.run_experiment(config)
