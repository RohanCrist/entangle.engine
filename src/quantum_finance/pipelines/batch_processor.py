"""Batch processing pipeline for large-scale quantum finance computations."""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Callable, Iterator
from dataclasses import dataclass, field
import logging
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
import pickle
import json

from .base import BasePipeline, PipelineConfig, PipelineStep, PipelineResult, PipelineStatus
from .classical_pipeline import run_classical_analysis
from .quantum_pipeline import run_quantum_analysis
from .comparison_pipeline import run_comparison_analysis
from ..core.types import Returns, Prices
from ..core.exceptions import InvalidParameterError, PipelineExecutionError

logger = logging.getLogger(__name__)


@dataclass
class BatchJobSpec:
    """Specification for a batch job."""
    
    job_id: str
    job_type: str  # 'classical', 'quantum', 'comparison'
    input_data: Dict[str, Any]
    parameters: Dict[str, Any] = field(default_factory=dict)
    priority: int = 0
    timeout: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BatchJobResult:
    """Result from batch job execution."""
    
    job_id: str
    job_type: str
    status: PipelineStatus
    result: Optional[PipelineResult] = None
    execution_time: float = 0.0
    error_message: Optional[str] = None
    worker_id: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


class BatchProcessor:
    """Batch processor for large-scale financial computations."""
    
    def __init__(self,
                 max_workers: int = None,
                 worker_type: str = "thread",
                 batch_size: int = 10,
                 output_dir: Optional[Path] = None,
                 cache_results: bool = True):
        """
        Initialize batch processor.
        
        Args:
            max_workers: Maximum number of workers
            worker_type: Worker type ('thread', 'process')
            batch_size: Number of jobs per batch
            output_dir: Directory for saving results
            cache_results: Whether to cache intermediate results
        """
        self.max_workers = max_workers or mp.cpu_count()
        self.worker_type = worker_type
        self.batch_size = batch_size
        self.output_dir = Path(output_dir) if output_dir else Path("batch_results")
        self.cache_results = cache_results
        
        # Job management
        self.pending_jobs: List[BatchJobSpec] = []
        self.running_jobs: Dict[str, BatchJobSpec] = {}
        self.completed_jobs: Dict[str, BatchJobResult] = {}
        self.failed_jobs: Dict[str, BatchJobResult] = {}
        
        # Ensure output directory exists
        if self.cache_results:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized batch processor with {self.max_workers} workers")
    
    def add_job(self, job_spec: BatchJobSpec) -> None:
        """Add a job to the batch queue."""
        self.pending_jobs.append(job_spec)
        logger.debug(f"Added job {job_spec.job_id} to queue")
    
    def add_classical_job(self,
                         job_id: str,
                         returns: Returns,
                         analysis_type: str = "comprehensive",
                         priority: int = 0,
                         **kwargs) -> None:
        """Add a classical analysis job."""
        job_spec = BatchJobSpec(
            job_id=job_id,
            job_type="classical",
            input_data={"returns": returns},
            parameters={
                "analysis_type": analysis_type,
                **kwargs
            },
            priority=priority
        )
        self.add_job(job_spec)
    
    def add_quantum_job(self,
                       job_id: str,
                       returns: Returns,
                       analysis_type: str = "comprehensive",
                       num_qubits: int = 4,
                       shots: int = 1000,
                       priority: int = 0,
                       **kwargs) -> None:
        """Add a quantum analysis job."""
        job_spec = BatchJobSpec(
            job_id=job_id,
            job_type="quantum",
            input_data={"returns": returns},
            parameters={
                "analysis_type": analysis_type,
                "num_qubits": num_qubits,
                "shots": shots,
                **kwargs
            },
            priority=priority
        )
        self.add_job(job_spec)
    
    def add_comparison_job(self,
                          job_id: str,
                          returns: Returns,
                          analysis_types: List[str] = None,
                          priority: int = 0,
                          **kwargs) -> None:
        """Add a comparison analysis job."""
        job_spec = BatchJobSpec(
            job_id=job_id,
            job_type="comparison",
            input_data={"returns": returns},
            parameters={
                "analysis_types": analysis_types or ["risk"],
                **kwargs
            },
            priority=priority
        )
        self.add_job(job_spec)
    
    def process_batch(self, timeout: Optional[float] = None) -> Dict[str, BatchJobResult]:
        """Process all pending jobs in batches."""
        logger.info(f"Processing {len(self.pending_jobs)} pending jobs")
        
        if not self.pending_jobs:
            return {}
        
        # Sort jobs by priority
        self.pending_jobs.sort(key=lambda job: job.priority, reverse=True)
        
        # Process in batches
        all_results = {}
        
        for i in range(0, len(self.pending_jobs), self.batch_size):
            batch_jobs = self.pending_jobs[i:i + self.batch_size]
            logger.info(f"Processing batch {i//self.batch_size + 1} with {len(batch_jobs)} jobs")
            
            batch_results = self._process_job_batch(batch_jobs, timeout)
            all_results.update(batch_results)
        
        # Clear processed jobs
        self.pending_jobs.clear()
        
        # Save results if caching enabled
        if self.cache_results:
            self._save_batch_results(all_results)
        
        return all_results
    
    def _process_job_batch(self, 
                          batch_jobs: List[BatchJobSpec],
                          timeout: Optional[float] = None) -> Dict[str, BatchJobResult]:
        """Process a single batch of jobs."""
        batch_results = {}
        
        # Choose executor based on worker type
        if self.worker_type == "process":
            executor_class = ProcessPoolExecutor
        else:
            executor_class = ThreadPoolExecutor
        
        with executor_class(max_workers=self.max_workers) as executor:
            # Submit jobs
            future_to_job = {}
            for job in batch_jobs:
                future = executor.submit(self._execute_job, job)
                future_to_job[future] = job
                self.running_jobs[job.job_id] = job
            
            # Collect results
            for future in as_completed(future_to_job, timeout=timeout):
                job = future_to_job[future]
                
                try:
                    result = future.result()
                    batch_results[job.job_id] = result
                    
                    if result.status == PipelineStatus.COMPLETED:
                        self.completed_jobs[job.job_id] = result
                        logger.info(f"Job {job.job_id} completed successfully")
                    else:
                        self.failed_jobs[job.job_id] = result
                        logger.error(f"Job {job.job_id} failed: {result.error_message}")
                
                except Exception as e:
                    error_result = BatchJobResult(
                        job_id=job.job_id,
                        job_type=job.job_type,
                        status=PipelineStatus.FAILED,
                        error_message=str(e)
                    )
                    batch_results[job.job_id] = error_result
                    self.failed_jobs[job.job_id] = error_result
                    logger.error(f"Job {job.job_id} execution failed: {e}")
                
                # Remove from running jobs
                if job.job_id in self.running_jobs:
                    del self.running_jobs[job.job_id]
        
        return batch_results
    
    def _execute_job(self, job: BatchJobSpec) -> BatchJobResult:
        """Execute a single job."""
        start_time = time.time()
        worker_id = f"{mp.current_process().name}_{id(job)}"
        
        logger.debug(f"Executing job {job.job_id} on worker {worker_id}")
        
        try:
            # Execute based on job type
            if job.job_type == "classical":
                result = self._execute_classical_job(job)
            elif job.job_type == "quantum":
                result = self._execute_quantum_job(job)
            elif job.job_type == "comparison":
                result = self._execute_comparison_job(job)
            else:
                raise ValueError(f"Unknown job type: {job.job_type}")
            
            execution_time = time.time() - start_time
            
            return BatchJobResult(
                job_id=job.job_id,
                job_type=job.job_type,
                status=PipelineStatus.COMPLETED if result.success else PipelineStatus.FAILED,
                result=result,
                execution_time=execution_time,
                worker_id=worker_id
            )
        
        except Exception as e:
            execution_time = time.time() - start_time
            
            return BatchJobResult(
                job_id=job.job_id,
                job_type=job.job_type,
                status=PipelineStatus.FAILED,
                execution_time=execution_time,
                error_message=str(e),
                worker_id=worker_id
            )
    
    def _execute_classical_job(self, job: BatchJobSpec) -> PipelineResult:
        """Execute classical analysis job."""
        returns = job.input_data["returns"]
        analysis_type = job.parameters.get("analysis_type", "comprehensive")
        
        # Remove analysis_type from parameters to avoid duplication
        params = {k: v for k, v in job.parameters.items() if k != "analysis_type"}
        
        return run_classical_analysis(returns, analysis_type, **params)
    
    def _execute_quantum_job(self, job: BatchJobSpec) -> PipelineResult:
        """Execute quantum analysis job."""
        returns = job.input_data["returns"]
        analysis_type = job.parameters.get("analysis_type", "comprehensive")
        
        # Remove analysis_type from parameters
        params = {k: v for k, v in job.parameters.items() if k != "analysis_type"}
        
        return run_quantum_analysis(returns, analysis_type, **params)
    
    def _execute_comparison_job(self, job: BatchJobSpec) -> PipelineResult:
        """Execute comparison analysis job."""
        returns = job.input_data["returns"]
        analysis_types = job.parameters.get("analysis_types", ["risk"])
        
        # Remove analysis_types from parameters
        params = {k: v for k, v in job.parameters.items() if k != "analysis_types"}
        
        return run_comparison_analysis(returns, analysis_types, **params)
    
    def _save_batch_results(self, results: Dict[str, BatchJobResult]) -> None:
        """Save batch results to disk."""
        timestamp = int(time.time())
        results_file = self.output_dir / f"batch_results_{timestamp}.pkl"
        
        try:
            with open(results_file, 'wb') as f:
                pickle.dump(results, f)
            
            # Also save summary as JSON
            summary_file = self.output_dir / f"batch_summary_{timestamp}.json"
            summary = self._create_batch_summary(results)
            
            with open(summary_file, 'w') as f:
                json.dump(summary, f, indent=2, default=str)
            
            logger.info(f"Saved batch results to {results_file}")
            
        except Exception as e:
            logger.error(f"Failed to save batch results: {e}")
    
    def _create_batch_summary(self, results: Dict[str, BatchJobResult]) -> Dict[str, Any]:
        """Create summary of batch results."""
        total_jobs = len(results)
        successful_jobs = sum(1 for r in results.values() if r.status == PipelineStatus.COMPLETED)
        failed_jobs = total_jobs - successful_jobs
        
        execution_times = [r.execution_time for r in results.values()]
        
        job_types = {}
        for result in results.values():
            job_types[result.job_type] = job_types.get(result.job_type, 0) + 1
        
        return {
            "total_jobs": total_jobs,
            "successful_jobs": successful_jobs,
            "failed_jobs": failed_jobs,
            "success_rate": successful_jobs / total_jobs * 100 if total_jobs > 0 else 0,
            "job_types": job_types,
            "execution_times": {
                "total": sum(execution_times),
                "average": np.mean(execution_times) if execution_times else 0,
                "min": min(execution_times) if execution_times else 0,
                "max": max(execution_times) if execution_times else 0
            },
            "timestamp": time.time()
        }
    
    def get_status(self) -> Dict[str, Any]:
        """Get current batch processor status."""
        return {
            "pending_jobs": len(self.pending_jobs),
            "running_jobs": len(self.running_jobs),
            "completed_jobs": len(self.completed_jobs),
            "failed_jobs": len(self.failed_jobs),
            "max_workers": self.max_workers,
            "worker_type": self.worker_type,
            "batch_size": self.batch_size
        }
    
    def clear_results(self) -> None:
        """Clear all stored results."""
        self.completed_jobs.clear()
        self.failed_jobs.clear()
        logger.info("Cleared all stored results")
    
    def load_results(self, results_file: Path) -> Dict[str, BatchJobResult]:
        """Load batch results from file."""
        try:
            with open(results_file, 'rb') as f:
                results = pickle.load(f)
            
            logger.info(f"Loaded {len(results)} results from {results_file}")
            return results
            
        except Exception as e:
            logger.error(f"Failed to load results from {results_file}: {e}")
            return {}


class DatasetBatchProcessor(BatchProcessor):
    """Specialized batch processor for processing multiple datasets."""
    
    def __init__(self, datasets: Dict[str, Returns], **kwargs):
        """
        Initialize dataset batch processor.
        
        Args:
            datasets: Dictionary mapping dataset names to return data
            **kwargs: Additional batch processor parameters
        """
        super().__init__(**kwargs)
        self.datasets = datasets
    
    def add_dataset_jobs(self,
                        job_type: str = "comparison",
                        analysis_types: List[str] = None,
                        **kwargs) -> None:
        """Add jobs for all datasets."""
        if analysis_types is None:
            analysis_types = ["risk"]
        
        for dataset_name, returns in self.datasets.items():
            job_id = f"{job_type}_{dataset_name}"
            
            if job_type == "classical":
                self.add_classical_job(job_id, returns, **kwargs)
            elif job_type == "quantum":
                self.add_quantum_job(job_id, returns, **kwargs)
            elif job_type == "comparison":
                self.add_comparison_job(job_id, returns, analysis_types, **kwargs)
    
    def process_datasets(self, **kwargs) -> Dict[str, Dict[str, BatchJobResult]]:
        """Process all datasets and return results organized by dataset."""
        all_results = self.process_batch(**kwargs)
        
        # Organize results by dataset
        dataset_results = {}
        for job_id, result in all_results.items():
            # Extract dataset name from job_id
            parts = job_id.split('_', 1)
            if len(parts) >= 2:
                job_type, dataset_name = parts[0], parts[1]
                if dataset_name not in dataset_results:
                    dataset_results[dataset_name] = {}
                dataset_results[dataset_name][job_type] = result
        
        return dataset_results


# Utility functions
def create_batch_processor(config: Dict[str, Any] = None) -> BatchProcessor:
    """Create batch processor with configuration."""
    if config is None:
        config = {}
    
    return BatchProcessor(**config)


def process_multiple_datasets(datasets: Dict[str, Returns],
                             job_type: str = "comparison",
                             **kwargs) -> Dict[str, Dict[str, BatchJobResult]]:
    """
    Process multiple datasets with batch processing.
    
    Args:
        datasets: Dictionary of datasets
        job_type: Type of analysis job
        **kwargs: Additional parameters
        
    Returns:
        Results organized by dataset
    """
    processor = DatasetBatchProcessor(datasets, **kwargs)
    processor.add_dataset_jobs(job_type, **kwargs)
    return processor.process_datasets()


def create_parameter_sweep_jobs(returns: Returns,
                               parameter_grid: Dict[str, List[Any]],
                               job_type: str = "quantum") -> List[BatchJobSpec]:
    """
    Create batch jobs for parameter sweep analysis.
    
    Args:
        returns: Return data
        parameter_grid: Grid of parameters to sweep
        job_type: Type of analysis job
        
    Returns:
        List of batch job specifications
    """
    import itertools
    
    jobs = []
    
    # Generate all parameter combinations
    param_names = list(parameter_grid.keys())
    param_values = list(parameter_grid.values())
    
    for i, param_combo in enumerate(itertools.product(*param_values)):
        params = dict(zip(param_names, param_combo))
        job_id = f"{job_type}_sweep_{i}"
        
        job_spec = BatchJobSpec(
            job_id=job_id,
            job_type=job_type,
            input_data={"returns": returns},
            parameters=params,
            metadata={"parameter_sweep": True, "sweep_index": i}
        )
        
        jobs.append(job_spec)
    
    return jobs
