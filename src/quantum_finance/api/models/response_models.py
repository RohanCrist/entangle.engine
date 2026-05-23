"""Pydantic models for API responses."""

from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional, Union
from datetime import datetime

# Base response model
class BaseResponse(BaseModel):
    """Base response model with common fields."""
    success: bool = Field(..., description="Whether the operation was successful")
    message: Optional[str] = Field(None, description="Optional message")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Response timestamp")
    execution_time: Optional[float] = Field(None, description="Execution time in seconds")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")

class ErrorResponse(BaseModel):
    """Error response model."""
    success: bool = Field(False, description="Always false for errors")
    error: Dict[str, Any] = Field(..., description="Error details")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Error timestamp")

# Risk analysis responses
class RiskAnalysisResponse(BaseResponse):
    """Response model for risk analysis."""
    var_results: Dict[str, Dict[str, float]] = Field(..., description="VaR results by asset and confidence level")
    cvar_results: Dict[str, Dict[str, float]] = Field(..., description="CVaR results by asset and confidence level")
    volatility: Dict[str, float] = Field(..., description="Volatility by asset")
    max_drawdown: Dict[str, float] = Field(..., description="Maximum drawdown by asset")
    correlation_matrix: Dict[str, Dict[str, float]] = Field({}, description="Asset correlation matrix")
    method: str = Field(..., description="Analysis method used")
    confidence_levels: List[float] = Field(..., description="Confidence levels analyzed")

class VaRResponse(BaseResponse):
    """Response model for VaR calculation."""
    var_results: Dict[str, Dict[str, float]] = Field(..., description="VaR results")
    method: str = Field(..., description="Calculation method")
    confidence_levels: List[float] = Field(..., description="Confidence levels")
    time_horizon: int = Field(..., description="Time horizon in days")

class DrawdownResponse(BaseResponse):
    """Response model for drawdown analysis."""
    drawdown_results: Dict[str, Dict[str, float]] = Field(..., description="Drawdown analysis results")

class CorrelationResponse(BaseResponse):
    """Response model for correlation analysis."""
    correlation_matrix: Dict[str, Dict[str, float]] = Field(..., description="Correlation matrix")
    correlation_stats: Dict[str, float] = Field(..., description="Correlation statistics")
    rolling_correlations: Dict[str, Dict[str, float]] = Field({}, description="Rolling correlation analysis")
    pca_results: Dict[str, Any] = Field({}, description="Principal component analysis results")

# Portfolio optimization responses
class PortfolioOptimizationResponse(BaseResponse):
    """Response model for portfolio optimization."""
    optimal_weights: Dict[str, float] = Field(..., description="Optimal portfolio weights")
    performance_metrics: Dict[str, float] = Field(..., description="Portfolio performance metrics")
    method: str = Field(..., description="Optimization method used")
    risk_aversion: float = Field(..., description="Risk aversion parameter")

class EfficientFrontierPoint(BaseModel):
    """Single point on the efficient frontier."""
    expected_return: float = Field(..., description="Expected return")
    risk: float = Field(..., description="Portfolio risk (volatility)")
    sharpe_ratio: float = Field(..., description="Sharpe ratio")
    weights: Dict[str, float] = Field(..., description="Portfolio weights")

class EfficientFrontierResponse(BaseResponse):
    """Response model for efficient frontier calculation."""
    frontier_points: List[EfficientFrontierPoint] = Field(..., description="Efficient frontier points")
    max_sharpe_portfolio: EfficientFrontierPoint = Field(..., description="Maximum Sharpe ratio portfolio")
    min_variance_portfolio: EfficientFrontierPoint = Field(..., description="Minimum variance portfolio")
    risk_free_rate: float = Field(..., description="Risk-free rate used")

class RiskParityResponse(BaseResponse):
    """Response model for risk parity optimization."""
    optimal_weights: Dict[str, float] = Field(..., description="Risk parity weights")
    risk_contributions: Dict[str, float] = Field(..., description="Risk contributions by asset")
    performance_metrics: Dict[str, float] = Field(..., description="Performance metrics")
    method: str = Field(..., description="Risk parity method used")

class BacktestResponse(BaseResponse):
    """Response model for portfolio backtesting."""
    performance_metrics: Dict[str, float] = Field(..., description="Backtest performance metrics")
    benchmark_metrics: Dict[str, float] = Field({}, description="Benchmark comparison metrics")
    time_series: Dict[str, List[Union[str, float]]] = Field(..., description="Time series data")
    rebalancing_frequency: str = Field(..., description="Rebalancing frequency")
    transaction_costs: float = Field(..., description="Transaction costs applied")

# Quantum computing responses
class QuantumRiskResponse(BaseResponse):
    """Response model for quantum risk analysis."""
    algorithm_used: str = Field(..., description="Quantum algorithm used")
    quantum_var_results: Dict[str, Dict[str, Dict[str, Union[float, bool]]]] = Field(..., description="Quantum VaR results")
    quantum_cvar_results: Dict[str, Dict[str, Dict[str, Union[float, bool]]]] = Field(..., description="Quantum CVaR results")
    quantum_monte_carlo: Dict[str, Dict[str, float]] = Field({}, description="Quantum Monte Carlo results")
    circuit_metrics: Dict[str, Union[int, bool]] = Field(..., description="Quantum circuit metrics")
    confidence_levels: List[float] = Field(..., description="Confidence levels analyzed")

class QuantumPortfolioResponse(BaseResponse):
    """Response model for quantum portfolio optimization."""
    optimal_weights: Dict[str, float] = Field(..., description="Optimal quantum portfolio weights")
    performance_metrics: Dict[str, float] = Field(..., description="Portfolio performance metrics")
    algorithm_metrics: Dict[str, Union[str, int, bool, None]] = Field(..., description="Quantum algorithm metrics")
    convergence_data: Dict[str, List[Any]] = Field(..., description="Optimization convergence data")

class QuantumAlgorithmResponse(BaseResponse):
    """Response model for quantum algorithm execution."""
    algorithm_result: Dict[str, Any] = Field(..., description="Algorithm-specific results")
    quantum_metrics: Dict[str, Union[str, int, float, None]] = Field(..., description="Quantum execution metrics")
    convergence_info: Dict[str, Any] = Field(..., description="Convergence information")

class QuantumComparisonResponse(BaseResponse):
    """Response model for quantum vs classical comparison."""
    problem_type: str = Field(..., description="Problem type compared")
    classical_results: Dict[str, Any] = Field(..., description="Classical algorithm results")
    quantum_results: Dict[str, Any] = Field(..., description="Quantum algorithm results")
    performance_comparison: Dict[str, Dict[str, Union[str, float, bool]]] = Field(..., description="Performance comparison metrics")
    quantum_advantage_assessment: Dict[str, Any] = Field(..., description="Quantum advantage analysis")

# Data management responses
class DataUploadResponse(BaseResponse):
    """Response model for data upload."""
    dataset_id: str = Field(..., description="Unique dataset identifier")
    dataset_name: str = Field(..., description="Dataset name")
    data_summary: Dict[str, Any] = Field(..., description="Data summary statistics")
    validation_results: Dict[str, Any] = Field(..., description="Data validation results")

class DataInfoResponse(BaseResponse):
    """Response model for dataset information."""
    dataset_id: str = Field(..., description="Dataset identifier")
    metadata: Dict[str, Any] = Field(..., description="Dataset metadata")
    asset_statistics: Dict[str, Dict[str, float]] = Field(..., description="Per-asset statistics")
    data_quality: Dict[str, float] = Field(..., description="Data quality metrics")
    correlation_matrix: Dict[str, Dict[str, float]] = Field({}, description="Asset correlation matrix")
    sample_data: List[Dict[str, Any]] = Field(..., description="Sample data rows")

class DataValidationResponse(BaseResponse):
    """Response model for data validation."""
    dataset_id: str = Field(..., description="Dataset identifier")
    validation_results: Dict[str, Any] = Field(..., description="Detailed validation results")
    quality_score: float = Field(..., description="Overall data quality score")
    recommendations: List[str] = Field(..., description="Data improvement recommendations")
    validation_config: Dict[str, Any] = Field(..., description="Validation configuration used")

class DataProcessingResponse(BaseResponse):
    """Response model for data processing."""
    original_dataset_id: str = Field(..., description="Original dataset identifier")
    processed_dataset_id: Optional[str] = Field(None, description="Processed dataset identifier (if saved)")
    processing_metrics: Dict[str, Union[int, float]] = Field(..., description="Processing metrics")
    processing_log: List[str] = Field(..., description="Processing operations log")
    sample_processed_data: List[Dict[str, Any]] = Field(..., description="Sample of processed data")

class DataGenerationResponse(BaseResponse):
    """Response model for synthetic data generation."""
    dataset_id: Optional[str] = Field(None, description="Generated dataset identifier (if saved)")
    generation_method: str = Field(..., description="Data generation method used")
    generation_stats: Dict[str, Any] = Field(..., description="Generation statistics")
    sample_data: List[Dict[str, Any]] = Field(..., description="Sample generated data")
    data_preview: List[Dict[str, Any]] = Field(..., description="Data preview (last few rows)")

# Status and system responses
class HealthResponse(BaseModel):
    """Health check response model."""
    status: str = Field(..., description="System status")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Health check timestamp")
    uptime: float = Field(..., description="System uptime in seconds")
    components: Dict[str, str] = Field(..., description="Component health status")
    request_count: int = Field(..., description="Total request count")
    active_connections: int = Field(..., description="Active connections")

class MetricsResponse(BaseModel):
    """Metrics response model."""
    api_metrics: Dict[str, Union[float, int]] = Field(..., description="API performance metrics")
    quantum_metrics: Dict[str, Any] = Field(..., description="Quantum backend metrics")
    cache_metrics: Dict[str, Any] = Field(..., description="Cache metrics")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Metrics timestamp")

class StatusResponse(BaseModel):
    """System status response model."""
    api_status: str = Field(..., description="API status")
    version: str = Field(..., description="API version")
    uptime: float = Field(..., description="System uptime")
    quantum_backends: Dict[str, Dict[str, str]] = Field(..., description="Available quantum backends")
    features: Dict[str, bool] = Field(..., description="Available features")

# List and pagination responses
class PaginationInfo(BaseModel):
    """Pagination information."""
    page: int = Field(..., description="Current page number")
    limit: int = Field(..., description="Items per page")
    total_items: int = Field(..., description="Total number of items")
    total_pages: int = Field(..., description="Total number of pages")
    has_next: bool = Field(..., description="Whether there is a next page")
    has_prev: bool = Field(..., description="Whether there is a previous page")

class DatasetListItem(BaseModel):
    """Dataset list item model."""
    dataset_id: str = Field(..., description="Dataset identifier")
    dataset_name: str = Field(..., description="Dataset name")
    description: str = Field(..., description="Dataset description")
    upload_date: str = Field(..., description="Upload timestamp")
    num_rows: int = Field(..., description="Number of data rows")
    num_columns: int = Field(..., description="Number of columns")
    date_range: Dict[str, str] = Field(..., description="Data date range")
    assets: List[str] = Field(..., description="Asset list")
    data_quality: float = Field(..., description="Data quality score")
    file_size: int = Field(..., description="File size in bytes")

class DatasetListResponse(BaseModel):
    """Dataset list response model."""
    datasets: List[DatasetListItem] = Field(..., description="List of datasets")
    pagination: PaginationInfo = Field(..., description="Pagination information")
    summary: Dict[str, Union[int, float]] = Field(..., description="Summary statistics")

# Backend and algorithm information responses
class BackendInfo(BaseModel):
    """Quantum backend information."""
    name: str = Field(..., description="Backend name")
    type: str = Field(..., description="Backend type")
    num_qubits: int = Field(..., description="Number of qubits")
    coupling_map: Optional[List[List[int]]] = Field(None, description="Qubit coupling map")
    basis_gates: List[str] = Field(..., description="Supported basis gates")
    max_shots: int = Field(..., description="Maximum shots per job")
    status: str = Field(..., description="Backend status")
    gate_errors: Optional[Dict[str, float]] = Field(None, description="Gate error rates")
    readout_errors: Optional[List[float]] = Field(None, description="Readout error rates")

class BackendsResponse(BaseModel):
    """Quantum backends response model."""
    available_backends: Dict[str, BackendInfo] = Field(..., description="Available quantum backends")
    total_backends: int = Field(..., description="Total number of backends")
    recommended_backend: Optional[str] = Field(None, description="Recommended backend")
    user_tier: str = Field(..., description="User subscription tier")
    quantum_access_level: str = Field(..., description="Quantum access level")

class AlgorithmInfo(BaseModel):
    """Quantum algorithm information."""
    name: str = Field(..., description="Algorithm name")
    description: str = Field(..., description="Algorithm description")
    use_cases: List[str] = Field(..., description="Applicable use cases")
    complexity: str = Field(..., description="Computational complexity")
    required_qubits: str = Field(..., description="Required qubit range")
    suitable_for: List[str] = Field(..., description="Suitable problem types")
    available: bool = Field(..., description="Whether algorithm is available to user")

class AlgorithmsResponse(BaseModel):
    """Quantum algorithms response model."""
    algorithms: Dict[str, AlgorithmInfo] = Field(..., description="Available algorithms")
    total_algorithms: int = Field(..., description="Total available algorithms")
    user_tier: str = Field(..., description="User subscription tier")
    upgrade_info: Optional[Dict[str, Any]] = Field(None, description="Upgrade information")

# Response wrapper for consistent API responses
class APIResponse(BaseModel):
    """Generic API response wrapper."""
    success: bool = Field(..., description="Operation success status")
    data: Optional[Any] = Field(None, description="Response data")
    error: Optional[Dict[str, Any]] = Field(None, description="Error information")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Response timestamp")

# Configuration for all response models
class Config:
    """Pydantic configuration for response models."""
    allow_population_by_field_name = True
    json_encoders = {
        datetime: lambda v: v.isoformat(),
    }
    schema_extra = {
        "example": {
            "success": True,
            "message": "Operation completed successfully",
            "timestamp": "2025-10-12T19:30:00Z",
            "execution_time": 1.234
        }
    }

# Apply configuration to all response models
for model_name in list(globals().keys()):
    model = globals()[model_name]
    if (isinstance(model, type) and 
        issubclass(model, BaseModel) and 
        model != BaseModel and
        hasattr(model, '__config__')):
        model.__config__ = type('Config', (model.__config__, Config), {})
