"""Base pipeline architecture for quantum finance computations."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Any, Union, Callable
from dataclasses import dataclass, field
import logging
import time
import traceback
from enum import Enum

from ..core.exceptions import PipelineExecutionError, InvalidParameterError
from ..core.utils import timing_decorator
from ..core.types import Returns, Prices, Weights

logger = logging.getLogger(__name__)


class PipelineStatus(Enum):
    """Pipeline execution status."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class PipelineStep:
    """Individual pipeline step definition."""
    
    name: str
    function: Callable
    inputs: Dict[str, Any] = field(default_factory=dict)
    outputs: List[str] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    optional: bool = False
    timeout: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PipelineResult:
    """Result from pipeline execution."""
    
    pipeline_name: str
    status: PipelineStatus
    execution_time: float
    results: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    step_results: Dict[str, Any] = field(default_factory=dict)
    step_timings: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def success(self) -> bool:
        """Check if pipeline completed successfully."""
        return self.status == PipelineStatus.COMPLETED


@dataclass
class PipelineConfig:
    """Pipeline configuration."""
    
    name: str
    description: str = ""
    parallel_execution: bool = False
    fail_on_error: bool = True
    max_retries: int = 0
    retry_delay: float = 1.0
    timeout: Optional[float] = None
    cache_results: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class BasePipeline(ABC):
    """Base class for all quantum finance pipelines."""
    
    def __init__(self, config: PipelineConfig):
        """
        Initialize pipeline.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.steps: Dict[str, PipelineStep] = {}
        self.execution_order: List[str] = []
        self.results_cache: Dict[str, Any] = {}
        
        # Execution state
        self._status = PipelineStatus.PENDING
        self._start_time: Optional[float] = None
        self._end_time: Optional[float] = None
        self._current_step: Optional[str] = None
        
    @abstractmethod
    def define_steps(self) -> None:
        """Define pipeline steps. Must be implemented by subclasses."""
        pass
    
    @abstractmethod
    def validate_inputs(self, inputs: Dict[str, Any]) -> bool:
        """Validate pipeline inputs."""
        pass
    
    def add_step(self, step: PipelineStep) -> None:
        """Add a step to the pipeline."""
        if step.name in self.steps:
            raise InvalidParameterError(f"Step {step.name} already exists")
        
        self.steps[step.name] = step
        logger.debug(f"Added step '{step.name}' to pipeline '{self.config.name}'")
    
    def remove_step(self, step_name: str) -> None:
        """Remove a step from the pipeline."""
        if step_name in self.steps:
            del self.steps[step_name]
            if step_name in self.execution_order:
                self.execution_order.remove(step_name)
            logger.debug(f"Removed step '{step_name}' from pipeline")
    
    def get_execution_order(self) -> List[str]:
        """Determine optimal execution order based on dependencies."""
        if self.execution_order:
            return self.execution_order
        
        # Topological sort based on dependencies
        visited = set()
        temp_visited = set()
        order = []
        
        def visit(step_name: str):
            if step_name in temp_visited:
                raise PipelineExecutionError(f"Circular dependency detected involving {step_name}")
            
            if step_name not in visited:
                temp_visited.add(step_name)
                
                step = self.steps.get(step_name)
                if step:
                    for dep in step.dependencies:
                        if dep in self.steps:
                            visit(dep)
                
                temp_visited.remove(step_name)
                visited.add(step_name)
                order.append(step_name)
        
        for step_name in self.steps:
            if step_name not in visited:
                visit(step_name)
        
        self.execution_order = order
        return order
    
    @timing_decorator
    def execute(self, inputs: Dict[str, Any]) -> PipelineResult:
        """
        Execute the pipeline.
        
        Args:
            inputs: Input data for pipeline
            
        Returns:
            Pipeline execution result
        """
        self._start_time = time.time()
        self._status = PipelineStatus.RUNNING
        
        try:
            # Initialize pipeline
            self.define_steps()
            
            # Validate inputs
            if not self.validate_inputs(inputs):
                raise InvalidParameterError("Invalid pipeline inputs")
            
            # Get execution order
            execution_order = self.get_execution_order()
            
            logger.info(f"Starting pipeline '{self.config.name}' with {len(execution_order)} steps")
            
            # Execute steps
            context = inputs.copy()
            step_results = {}
            step_timings = {}
            errors = []
            
            for step_name in execution_order:
                if step_name not in self.steps:
                    continue
                
                step = self.steps[step_name]
                self._current_step = step_name
                
                try:
                    step_start = time.time()
                    logger.debug(f"Executing step '{step_name}'")
                    
                    # Execute step with retry logic
                    result = self._execute_step_with_retry(step, context)
                    
                    step_end = time.time()
                    step_timings[step_name] = step_end - step_start
                    
                    # Store result
                    step_results[step_name] = result
                    
                    # Update context with outputs
                    if isinstance(result, dict):
                        context.update(result)
                    elif step.outputs:
                        if len(step.outputs) == 1:
                            context[step.outputs[0]] = result
                        else:
                            logger.warning(f"Step '{step_name}' produced single result but specified multiple outputs")
                    
                    logger.debug(f"Step '{step_name}' completed successfully")
                    
                except Exception as e:
                    step_end = time.time()
                    step_timings[step_name] = step_end - step_start
                    
                    error_msg = f"Step '{step_name}' failed: {str(e)}"
                    logger.error(error_msg)
                    errors.append(error_msg)
                    
                    if not step.optional and self.config.fail_on_error:
                        raise PipelineExecutionError(error_msg)
            
            # Pipeline completed
            self._status = PipelineStatus.COMPLETED
            self._end_time = time.time()
            
            execution_time = self._end_time - self._start_time
            
            logger.info(f"Pipeline '{self.config.name}' completed in {execution_time:.2f}s")
            
            return PipelineResult(
                pipeline_name=self.config.name,
                status=self._status,
                execution_time=execution_time,
                results=context,
                errors=errors,
                step_results=step_results,
                step_timings=step_timings,
                metadata={
                    'steps_executed': len(execution_order),
                    'total_steps': len(self.steps),
                    'execution_order': execution_order
                }
            )
            
        except Exception as e:
            self._status = PipelineStatus.FAILED
            self._end_time = time.time()
            
            execution_time = self._end_time - self._start_time if self._start_time else 0
            
            error_msg = f"Pipeline '{self.config.name}' failed: {str(e)}"
            logger.error(error_msg)
            logger.debug(traceback.format_exc())
            
            return PipelineResult(
                pipeline_name=self.config.name,
                status=self._status,
                execution_time=execution_time,
                results={},
                errors=[error_msg],
                step_results={},
                step_timings={},
                metadata={'error': str(e)}
            )
    
    def _execute_step_with_retry(self, step: PipelineStep, context: Dict[str, Any]) -> Any:
        """Execute step with retry logic."""
        last_exception = None
        
        for attempt in range(self.config.max_retries + 1):
            try:
                # Prepare step inputs
                step_inputs = {}
                
                # Add explicit inputs from step definition
                step_inputs.update(step.inputs)
                
                # Add required inputs from context
                for dep in step.dependencies:
                    if dep in context:
                        step_inputs[dep] = context[dep]
                
                # Execute step function
                if step.timeout:
                    # TODO: Implement timeout logic
                    result = step.function(**step_inputs)
                else:
                    result = step.function(**step_inputs)
                
                # Cache result if enabled
                if self.config.cache_results:
                    self.results_cache[step.name] = result
                
                return result
                
            except Exception as e:
                last_exception = e
                
                if attempt < self.config.max_retries:
                    logger.warning(f"Step '{step.name}' failed (attempt {attempt + 1}), retrying in {self.config.retry_delay}s")
                    time.sleep(self.config.retry_delay)
                else:
                    logger.error(f"Step '{step.name}' failed after {attempt + 1} attempts")
        
        raise last_exception
    
    @property
    def status(self) -> PipelineStatus:
        """Get current pipeline status."""
        return self._status
    
    @property
    def current_step(self) -> Optional[str]:
        """Get currently executing step."""
        return self._current_step
    
    def cancel(self) -> None:
        """Cancel pipeline execution."""
        if self._status == PipelineStatus.RUNNING:
            self._status = PipelineStatus.CANCELLED
            logger.info(f"Pipeline '{self.config.name}' cancelled")
    
    def reset(self) -> None:
        """Reset pipeline to initial state."""
        self._status = PipelineStatus.PENDING
        self._start_time = None
        self._end_time = None
        self._current_step = None
        self.results_cache.clear()
        logger.debug(f"Pipeline '{self.config.name}' reset")


class PipelineBuilder:
    """Builder for constructing pipelines."""
    
    def __init__(self, name: str):
        """Initialize pipeline builder."""
        self.name = name
        self.description = ""
        self.steps: List[PipelineStep] = []
        self.config_params: Dict[str, Any] = {}
    
    def set_description(self, description: str) -> 'PipelineBuilder':
        """Set pipeline description."""
        self.description = description
        return self
    
    def add_step(self,
                name: str,
                function: Callable,
                inputs: Optional[Dict[str, Any]] = None,
                outputs: Optional[List[str]] = None,
                dependencies: Optional[List[str]] = None,
                optional: bool = False,
                **kwargs) -> 'PipelineBuilder':
        """Add a step to the pipeline."""
        step = PipelineStep(
            name=name,
            function=function,
            inputs=inputs or {},
            outputs=outputs or [],
            dependencies=dependencies or [],
            optional=optional,
            **kwargs
        )
        self.steps.append(step)
        return self
    
    def set_config(self, **kwargs) -> 'PipelineBuilder':
        """Set configuration parameters."""
        self.config_params.update(kwargs)
        return self
    
    def build(self, pipeline_class=None) -> BasePipeline:
        """Build the pipeline."""
        if pipeline_class is None:
            pipeline_class = GenericPipeline
        
        config = PipelineConfig(
            name=self.name,
            description=self.description,
            **self.config_params
        )
        
        pipeline = pipeline_class(config)
        
        # Add steps
        for step in self.steps:
            pipeline.add_step(step)
        
        return pipeline


class GenericPipeline(BasePipeline):
    """Generic pipeline implementation."""
    
    def define_steps(self) -> None:
        """Steps are defined externally via builder."""
        pass
    
    def validate_inputs(self, inputs: Dict[str, Any]) -> bool:
        """Basic input validation."""
        return isinstance(inputs, dict)


# Utility functions
def create_pipeline_config(name: str, **kwargs) -> PipelineConfig:
    """Create pipeline configuration with defaults."""
    return PipelineConfig(
        name=name,
        description=kwargs.get('description', ''),
        parallel_execution=kwargs.get('parallel_execution', False),
        fail_on_error=kwargs.get('fail_on_error', True),
        max_retries=kwargs.get('max_retries', 0),
        retry_delay=kwargs.get('retry_delay', 1.0),
        timeout=kwargs.get('timeout'),
        cache_results=kwargs.get('cache_results', False),
        metadata=kwargs.get('metadata', {})
    )


def pipeline_step(name: str,
                 inputs: Optional[Dict[str, Any]] = None,
                 outputs: Optional[List[str]] = None,
                 dependencies: Optional[List[str]] = None,
                 optional: bool = False):
    """Decorator for creating pipeline steps."""
    def decorator(func: Callable):
        func._pipeline_step = PipelineStep(
            name=name,
            function=func,
            inputs=inputs or {},
            outputs=outputs or [],
            dependencies=dependencies or [],
            optional=optional
        )
        return func
    return decorator
