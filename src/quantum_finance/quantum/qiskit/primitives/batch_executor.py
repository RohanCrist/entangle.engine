"""Batch execution utilities for efficient quantum computation."""

import time
import logging
from typing import List, Dict, Any, Optional, Union, Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from dataclasses import dataclass
from queue import Queue

from qiskit import QuantumCircuit
from qiskit.providers import Backend, Job

from ..interfaces.base import QuantumResult, QuantumBackendType
from ..interfaces.sampler import SamplingResult
from ..interfaces.estimator import EstimationResult, Observable
from .sampler_impl import QiskitSamplerImpl
from .estimator_impl import QiskitEstimatorImpl
from ....core.exceptions import QuantumExecutionError

logger = logging.getLogger(__name__)


@dataclass
class BatchJob:
    """Container for batch job information."""
    job_id: str
    job_type: str  # 'sampling' or 'estimation'
    circuits: List[QuantumCircuit]
    observables: Optional[List[Observable]] = None
    shots: int = 1000
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class BatchResult:
    """Container for batch execution results."""
    job_id: str
    results: List[Union[SamplingResult, EstimationResult]]
    total_execution_time: float
    success: bool
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class BatchExecutor:
    """Batch executor for efficient quantum computation."""
    
    def __init__(self, 
                 backend: Optional[Backend] = None,
                 max_workers: int = 4,
                 max_batch_size: int = 20,
                 queue_timeout: float = 300.0):
        """
        Initialize batch executor.
        
        Args:
            backend: Qiskit backend
            max_workers: Maximum number of worker threads
            max_batch_size: Maximum circuits per batch
            queue_timeout: Timeout for job queue (seconds)
        """
        self.backend = backend
        self.max_workers = max_workers
        self.max_batch_size = max_batch_size
        self.queue_timeout = queue_timeout
        
        # Job management
        self._job_queue = Queue()
        self._active_jobs = {}
        self._completed_jobs = {}
        self._job_counter = 0
        self._lock = threading.Lock()
        
        # Primitives
        self._sampler = QiskitSamplerImpl(backend)
        self._estimator = QiskitEstimatorImpl(backend)
        
        # Thread pool
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._running = False
    
    def start(self) -> None:
        """Start the batch executor."""
        if not self._running:
            self._running = True
            logger.info("Batch executor started")
    
    def stop(self) -> None:
        """Stop the batch executor."""
        if self._running:
            self._running = False
            self._executor.shutdown(wait=True)
            logger.info("Batch executor stopped")
    
    def submit_sampling_batch(self,
                             circuits: List[QuantumCircuit],
                             shots: int = 1000,
                             priority: int = 0) -> str:
        """
        Submit batch of circuits for sampling.
        
        Args:
            circuits: List of quantum circuits
            shots: Number of shots per circuit
            priority: Job priority (higher = more priority)
            
        Returns:
            Job ID
        """
        with self._lock:
            job_id = f"sampling_batch_{self._job_counter}"
            self._job_counter += 1
        
        batch_job = BatchJob(
            job_id=job_id,
            job_type='sampling',
            circuits=circuits,
            shots=shots,
            metadata={'priority': priority, 'submitted_at': time.time()}
        )
        
        # Submit to queue
        self._job_queue.put(batch_job)
        
        # Execute asynchronously
        future = self._executor.submit(self._execute_sampling_batch, batch_job)
        
        with self._lock:
            self._active_jobs[job_id] = {
                'future': future,
                'job': batch_job,
                'status': 'submitted'
            }
        
        logger.info(f"Submitted sampling batch {job_id} with {len(circuits)} circuits")
        return job_id
    
    def submit_estimation_batch(self,
                               circuits: List[QuantumCircuit],
                               observables: List[Observable],
                               shots: int = 1000,
                               priority: int = 0) -> str:
        """
        Submit batch of circuits and observables for estimation.
        
        Args:
            circuits: List of quantum circuits
            observables: List of observables to measure
            shots: Number of shots per estimation
            priority: Job priority
            
        Returns:
            Job ID
        """
        if len(circuits) != len(observables):
            raise ValueError("Number of circuits must match number of observables")
        
        with self._lock:
            job_id = f"estimation_batch_{self._job_counter}"
            self._job_counter += 1
        
        batch_job = BatchJob(
            job_id=job_id,
            job_type='estimation',
            circuits=circuits,
            observables=observables,
            shots=shots,
            metadata={'priority': priority, 'submitted_at': time.time()}
        )
        
        # Submit to queue
        self._job_queue.put(batch_job)
        
        # Execute asynchronously
        future = self._executor.submit(self._execute_estimation_batch, batch_job)
        
        with self._lock:
            self._active_jobs[job_id] = {
                'future': future,
                'job': batch_job,
                'status': 'submitted'
            }
        
        logger.info(f"Submitted estimation batch {job_id} with {len(circuits)} circuits")
        return job_id
    
    def get_job_status(self, job_id: str) -> str:
        """
        Get status of submitted job.
        
        Args:
            job_id: Job identifier
            
        Returns:
            Job status ('submitted', 'running', 'completed', 'failed', 'not_found')
        """
        with self._lock:
            if job_id in self._active_jobs:
                future = self._active_jobs[job_id]['future']
                if future.done():
                    if future.exception() is None:
                        return 'completed'
                    else:
                        return 'failed'
                else:
                    return self._active_jobs[job_id]['status']
            elif job_id in self._completed_jobs:
                return 'completed'
            else:
                return 'not_found'
    
    def get_results(self, job_id: str, timeout: Optional[float] = None) -> BatchResult:
        """
        Get results for completed job.
        
        Args:
            job_id: Job identifier
            timeout: Timeout in seconds
            
        Returns:
            Batch results
            
        Raises:
            QuantumExecutionError: If job failed or timed out
        """
        with self._lock:
            if job_id in self._completed_jobs:
                return self._completed_jobs[job_id]
            elif job_id in self._active_jobs:
                future = self._active_jobs[job_id]['future']
            else:
                raise QuantumExecutionError(f"Job {job_id} not found")
        
        try:
            # Wait for completion
            result = future.result(timeout=timeout)
            
            with self._lock:
                # Move to completed jobs
                self._completed_jobs[job_id] = result
                del self._active_jobs[job_id]
            
            return result
            
        except Exception as e:
            logger.error(f"Job {job_id} failed: {e}")
            raise QuantumExecutionError(f"Job {job_id} failed: {str(e)}")
    
    def cancel_job(self, job_id: str) -> bool:
        """
        Cancel submitted job.
        
        Args:
            job_id: Job identifier
            
        Returns:
            True if cancelled successfully
        """
        with self._lock:
            if job_id in self._active_jobs:
                future = self._active_jobs[job_id]['future']
                cancelled = future.cancel()
                
                if cancelled:
                    del self._active_jobs[job_id]
                    logger.info(f"Cancelled job {job_id}")
                
                return cancelled
        
        return False
    
    def _execute_sampling_batch(self, batch_job: BatchJob) -> BatchResult:
        """Execute sampling batch job."""
        start_time = time.time()
        
        try:
            with self._lock:
                if batch_job.job_id in self._active_jobs:
                    self._active_jobs[batch_job.job_id]['status'] = 'running'
            
            # Split into sub-batches if needed
            circuits = batch_job.circuits
            all_results = []
            
            for i in range(0, len(circuits), self.max_batch_size):
                sub_batch = circuits[i:i + self.max_batch_size]
                
                # Execute sub-batch
                sub_results = []
                for circuit in sub_batch:
                    result = self._sampler.sample_circuit(circuit, batch_job.shots)
                    sub_results.append(result)
                
                all_results.extend(sub_results)
            
            execution_time = time.time() - start_time
            
            return BatchResult(
                job_id=batch_job.job_id,
                results=all_results,
                total_execution_time=execution_time,
                success=True,
                metadata={
                    'batch_size': len(circuits),
                    'shots_per_circuit': batch_job.shots,
                    'backend': self.backend.name if self.backend else 'unknown'
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Sampling batch {batch_job.job_id} failed: {e}")
            
            return BatchResult(
                job_id=batch_job.job_id,
                results=[],
                total_execution_time=execution_time,
                success=False,
                metadata={'error': str(e)}
            )
    
    def _execute_estimation_batch(self, batch_job: BatchJob) -> BatchResult:
        """Execute estimation batch job."""
        start_time = time.time()
        
        try:
            with self._lock:
                if batch_job.job_id in self._active_jobs:
                    self._active_jobs[batch_job.job_id]['status'] = 'running'
            
            circuits = batch_job.circuits
            observables = batch_job.observables
            all_results = []
            
            # Process circuit-observable pairs
            for circuit, observable in zip(circuits, observables):
                result = self._estimator.estimate_expectation(
                    circuit, observable, batch_job.shots
                )
                all_results.append(result)
            
            execution_time = time.time() - start_time
            
            return BatchResult(
                job_id=batch_job.job_id,
                results=all_results,
                total_execution_time=execution_time,
                success=True,
                metadata={
                    'batch_size': len(circuits),
                    'shots_per_estimation': batch_job.shots,
                    'backend': self.backend.name if self.backend else 'unknown'
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Estimation batch {batch_job.job_id} failed: {e}")
            
            return BatchResult(
                job_id=batch_job.job_id,
                results=[],
                total_execution_time=execution_time,
                success=False,
                metadata={'error': str(e)}
            )
    
    def get_queue_status(self) -> Dict[str, Any]:
        """Get current queue status."""
        with self._lock:
            return {
                'queue_size': self._job_queue.qsize(),
                'active_jobs': len(self._active_jobs),
                'completed_jobs': len(self._completed_jobs),
                'running': self._running,
                'max_workers': self.max_workers,
                'max_batch_size': self.max_batch_size
            }
    
    def clear_completed_jobs(self) -> int:
        """Clear completed jobs from memory."""
        with self._lock:
            count = len(self._completed_jobs)
            self._completed_jobs.clear()
            logger.info(f"Cleared {count} completed jobs")
            return count


class AdaptiveBatchExecutor(BatchExecutor):
    """Adaptive batch executor that optimizes batch sizes based on performance."""
    
    def __init__(self, 
                 backend: Optional[Backend] = None,
                 max_workers: int = 4,
                 initial_batch_size: int = 10,
                 queue_timeout: float = 300.0):
        """
        Initialize adaptive batch executor.
        
        Args:
            backend: Qiskit backend
            max_workers: Maximum number of worker threads
            initial_batch_size: Initial batch size
            queue_timeout: Timeout for job queue
        """
        super().__init__(backend, max_workers, initial_batch_size, queue_timeout)
        
        # Adaptive parameters
        self._performance_history = []
        self._optimal_batch_size = initial_batch_size
        self._adaptation_enabled = True
    
    def _execute_sampling_batch(self, batch_job: BatchJob) -> BatchResult:
        """Execute sampling batch with performance tracking."""
        start_time = time.time()
        result = super()._execute_sampling_batch(batch_job)
        
        if self._adaptation_enabled and result.success:
            # Track performance
            circuits_per_second = len(batch_job.circuits) / result.total_execution_time
            
            self._performance_history.append({
                'batch_size': len(batch_job.circuits),
                'execution_time': result.total_execution_time,
                'throughput': circuits_per_second,
                'timestamp': time.time()
            })
            
            # Adapt batch size
            self._adapt_batch_size()
        
        return result
    
    def _adapt_batch_size(self) -> None:
        """Adapt batch size based on performance history."""
        if len(self._performance_history) < 3:
            return
        
        # Analyze recent performance
        recent_performance = self._performance_history[-5:]  # Last 5 batches
        
        avg_throughput = sum(p['throughput'] for p in recent_performance) / len(recent_performance)
        
        # Simple adaptation: increase batch size if throughput is good
        if avg_throughput > 10:  # circuits per second
            self._optimal_batch_size = min(self._optimal_batch_size + 2, 50)
        elif avg_throughput < 2:
            self._optimal_batch_size = max(self._optimal_batch_size - 2, 5)
        
        self.max_batch_size = self._optimal_batch_size
        
        logger.debug(f"Adapted batch size to {self._optimal_batch_size} (throughput: {avg_throughput:.2f})")


# Factory functions
def create_batch_executor(backend: Optional[Backend] = None,
                         max_workers: int = 4,
                         adaptive: bool = False) -> BatchExecutor:
    """
    Create batch executor.
    
    Args:
        backend: Qiskit backend
        max_workers: Maximum worker threads
        adaptive: Whether to use adaptive batch sizing
        
    Returns:
        Batch executor instance
    """
    if adaptive:
        return AdaptiveBatchExecutor(backend, max_workers)
    else:
        return BatchExecutor(backend, max_workers)


def execute_circuits_parallel(circuits: List[QuantumCircuit],
                             backend: Optional[Backend] = None,
                             shots: int = 1000,
                             max_workers: int = 4) -> List[SamplingResult]:
    """
    Execute circuits in parallel using batch executor.
    
    Args:
        circuits: List of quantum circuits
        backend: Qiskit backend
        shots: Number of shots per circuit
        max_workers: Maximum parallel workers
        
    Returns:
        List of sampling results
    """
    executor = BatchExecutor(backend, max_workers)
    executor.start()
    
    try:
        job_id = executor.submit_sampling_batch(circuits, shots)
        result = executor.get_results(job_id, timeout=600)  # 10 minute timeout
        
        if not result.success:
            raise QuantumExecutionError("Parallel execution failed")
        
        return result.results
        
    finally:
        executor.stop()
