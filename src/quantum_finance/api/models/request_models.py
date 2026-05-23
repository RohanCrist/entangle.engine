"""Pydantic models for API requests."""

from pydantic import BaseModel, Field, validator
from typing import List, Dict, Any, Optional, Union
from datetime import datetime
from enum import Enum

# Enums for validation
class AnalysisMethod(str, Enum):
    HISTORICAL = "historical"
    PARAMETRIC = "parametric"
    MONTE_CARLO = "monte_carlo"
    QUANTUM = "quantum"

class OptimizationMethod(str, Enum):
    MEAN_VARIANCE = "mean_variance"
    RISK_PARITY = "risk_parity"
    BLACK_LITTERMAN = "black_litterman"
    QUANTUM = "quantum"

class QuantumAlgorithm(str, Enum):
    VQE = "vqe"
    QAOA = "qaoa"
    AMPLITUDE_ESTIMATION = "amplitude_estimation"
    GROVER = "grover"
    QUANTUM_MONTE_CARLO = "qmc"

class DataProcessingOperation(str, Enum):
    FILL_MISSING = "fill_missing"
    REMOVE_OUTLIERS = "remove_outliers"
    TRANSFORM = "transform"
    FILTER = "filter"
    RESAMPLE = "resample"

# Base models
class QuantumParams(BaseModel):
    """Quantum algorithm parameters."""
    num_qubits: int = Field(4, ge=2, le=20, description="Number of qubits")
    shots: int = Field(1000, ge=100, le=100000, description="Number of quantum measurements")
    layers: int = Field(1, ge=1, le=10, description="Number of variational layers")
    mitigation_enabled: bool = Field(True, description="Enable error mitigation")
    ansatz_type: str = Field("hardware_efficient", description="Variational ansatz type")
    evaluation_qubits: int = Field(3, ge=1, le=10, description="Number of evaluation qubits for amplitude estimation")

class PortfolioConstraints(BaseModel):
    """Portfolio optimization constraints."""
    budget: Optional[int] = Field(None, ge=1, description="Budget constraint (number of assets)")
    max_weight: float = Field(1.0, ge=0, le=1, description="Maximum weight per asset")
    min_weight: float = Field(0.0, ge=0, le=1, description="Minimum weight per asset")
    sector_constraints: Optional[Dict[str, int]] = Field(None, description="Sector-wise constraints")
    turnover_limit: Optional[float] = Field(None, ge=0, le=1, description="Maximum turnover")

# Risk analysis models
class RiskAnalysisRequest(BaseModel):
    """Request model for risk analysis."""
    returns_data: Dict[str, Dict[str, float]] = Field(..., description="Historical return data with date keys")
    assets: Optional[List[str]] = Field(None, description="Specific assets to analyze")
    confidence_levels: List[float] = Field([0.95, 0.99], description="Confidence levels for risk metrics")
    method: AnalysisMethod = Field(AnalysisMethod.HISTORICAL, description="Analysis method")
    quantum_params: Optional[QuantumParams] = Field(None, description="Quantum parameters (if method=quantum)")
    risk_free_rate: float = Field(0.02, ge=0, le=0.2, description="Risk-free rate")
    
    @validator('confidence_levels')
    def validate_confidence_levels(cls, v):
        for level in v:
            if not 0.5 <= level <= 0.999:
                raise ValueError("Confidence levels must be between 0.5 and 0.999")
        return v
    
    @validator('returns_data')
    def validate_returns_data(cls, v):
        if not v:
            raise ValueError("Returns data cannot be empty")
        return v

class VaRRequest(BaseModel):
    """Request model for VaR calculation."""
    returns_data: Dict[str, Dict[str, float]] = Field(..., description="Historical return data")
    assets: Optional[List[str]] = Field(None, description="Assets to analyze")
    confidence_levels: List[float] = Field([0.95, 0.99], description="Confidence levels")
    method: AnalysisMethod = Field(AnalysisMethod.HISTORICAL, description="Calculation method")
    time_horizon: int = Field(1, ge=1, le=252, description="Time horizon in days")
    
    @validator('confidence_levels')
    def validate_confidence_levels(cls, v):
        for level in v:
            if not 0.5 <= level <= 0.999:
                raise ValueError("Confidence levels must be between 0.5 and 0.999")
        return v

class DrawdownRequest(BaseModel):
    """Request model for drawdown analysis."""
    returns_data: Dict[str, Dict[str, float]] = Field(..., description="Historical return data")
    assets: Optional[List[str]] = Field(None, description="Assets to analyze")

class CorrelationRequest(BaseModel):
    """Request model for correlation analysis."""
    returns_data: Dict[str, Dict[str, float]] = Field(..., description="Historical return data")
    assets: Optional[List[str]] = Field(None, description="Assets to include")
    rolling_window: Optional[int] = Field(None, ge=10, le=252, description="Rolling correlation window")
    include_pca: bool = Field(False, description="Include principal component analysis")

# Portfolio optimization models
class PortfolioOptimizationRequest(BaseModel):
    """Request model for portfolio optimization."""
    returns_data: Dict[str, Dict[str, float]] = Field(..., description="Historical return data")
    method: OptimizationMethod = Field(OptimizationMethod.MEAN_VARIANCE, description="Optimization method")
    risk_aversion: float = Field(1.0, gt=0, description="Risk aversion parameter")
    constraints: Optional[PortfolioConstraints] = Field(None, description="Portfolio constraints")
    quantum_params: Optional[QuantumParams] = Field(None, description="Quantum parameters (if method=quantum)")
    target_return: Optional[float] = Field(None, description="Target return constraint")
    
    @validator('returns_data')
    def validate_returns_data(cls, v):
        if not v:
            raise ValueError("Returns data cannot be empty")
        return v

class EfficientFrontierRequest(BaseModel):
    """Request model for efficient frontier calculation."""
    returns_data: Dict[str, Dict[str, float]] = Field(..., description="Historical return data")
    num_points: int = Field(50, ge=10, le=200, description="Number of frontier points")
    risk_free_rate: float = Field(0.02, ge=0, le=0.2, description="Risk-free rate")
    constraints: Optional[PortfolioConstraints] = Field(None, description="Portfolio constraints")

class RiskParityRequest(BaseModel):
    """Request model for risk parity optimization."""
    returns_data: Dict[str, Dict[str, float]] = Field(..., description="Historical return data")
    method: str = Field("equal_risk", description="Risk parity method")
    risk_budget: Optional[Dict[str, float]] = Field(None, description="Custom risk budgets")
    
    @validator('method')
    def validate_method(cls, v):
        if v not in ["equal_risk", "custom_budget"]:
            raise ValueError("Method must be 'equal_risk' or 'custom_budget'")
        return v

class BacktestRequest(BaseModel):
    """Request model for portfolio backtesting."""
    returns_data: Dict[str, Dict[str, float]] = Field(..., description="Historical return data")
    portfolio_weights: Dict[str, float] = Field(..., description="Portfolio weights to backtest")
    rebalancing_frequency: str = Field("monthly", description="Rebalancing frequency")
    transaction_costs: float = Field(0.001, ge=0, le=0.1, description="Transaction cost percentage")
    benchmark_weights: Optional[Dict[str, float]] = Field(None, description="Benchmark portfolio weights")
    
    @validator('rebalancing_frequency')
    def validate_rebalancing_frequency(cls, v):
        if v not in ["never", "daily", "weekly", "monthly", "quarterly"]:
            raise ValueError("Invalid rebalancing frequency")
        return v
    
    @validator('portfolio_weights')
    def validate_portfolio_weights(cls, v):
        total_weight = sum(v.values())
        if not 0.95 <= total_weight <= 1.05:  # Allow small tolerance
            raise ValueError("Portfolio weights must sum to approximately 1.0")
        return v

# Quantum computing models
class QuantumRiskRequest(BaseModel):
    """Request model for quantum risk analysis."""
    returns_data: Dict[str, Dict[str, float]] = Field(..., description="Historical return data")
    assets: Optional[List[str]] = Field(None, description="Assets to analyze")
    algorithm: QuantumAlgorithm = Field(QuantumAlgorithm.AMPLITUDE_ESTIMATION, description="Quantum algorithm")
    num_qubits: int = Field(4, ge=2, le=20, description="Number of qubits")
    shots: int = Field(1000, ge=100, le=100000, description="Number of shots")
    confidence_levels: List[float] = Field([0.95, 0.99], description="Confidence levels")
    mitigation_enabled: bool = Field(True, description="Enable error mitigation")

class QuantumPortfolioRequest(BaseModel):
    """Request model for quantum portfolio optimization."""
    returns_data: Dict[str, Dict[str, float]] = Field(..., description="Historical return data")
    algorithm: QuantumAlgorithm = Field(QuantumAlgorithm.QAOA, description="Quantum algorithm")
    optimization_type: str = Field("mean_variance", description="Optimization objective")
    num_qubits: int = Field(4, ge=2, le=20, description="Number of qubits")
    layers: int = Field(1, ge=1, le=10, description="Number of layers")
    shots: int = Field(1000, ge=100, le=100000, description="Number of shots")
    risk_aversion: float = Field(1.0, gt=0, description="Risk aversion parameter")
    constraints: Optional[PortfolioConstraints] = Field(None, description="Portfolio constraints")
    ansatz_type: str = Field("hardware_efficient", description="Ansatz type for VQE")
    max_iterations: int = Field(100, ge=10, le=1000, description="Maximum optimization iterations")

class QuantumAlgorithmRequest(BaseModel):
    """Request model for direct quantum algorithm execution."""
    algorithm: QuantumAlgorithm = Field(..., description="Quantum algorithm to run")
    problem_data: Dict[str, Any] = Field(..., description="Problem-specific data")
    quantum_params: QuantumParams = Field(..., description="Quantum circuit parameters")
    classical_optimizer: str = Field("COBYLA", description="Classical optimizer")
    convergence_criteria: Dict[str, Any] = Field(
        {"max_iterations": 100, "tolerance": 1e-6},
        description="Convergence criteria"
    )

class QuantumComparisonRequest(BaseModel):
    """Request model for quantum vs classical comparison."""
    problem_type: str = Field(..., description="Type of problem to compare")
    returns_data: Dict[str, Dict[str, float]] = Field(..., description="Historical return data")
    quantum_params: QuantumParams = Field(..., description="Quantum algorithm parameters")
    classical_params: Dict[str, Any] = Field({}, description="Classical algorithm parameters")
    comparison_metrics: List[str] = Field(
        ["accuracy", "speed", "scalability"],
        description="Metrics to compare"
    )
    
    @validator('problem_type')
    def validate_problem_type(cls, v):
        if v not in ["risk_analysis", "portfolio_optimization"]:
            raise ValueError("Problem type must be 'risk_analysis' or 'portfolio_optimization'")
        return v

# Data management models
class DataValidationRequest(BaseModel):
    """Request model for data validation."""
    validation_config: Dict[str, Any] = Field(
        {"check_missing": True, "check_outliers": True, "check_stationarity": True},
        description="Validation configuration"
    )
    outlier_method: str = Field("zscore", description="Outlier detection method")
    missing_threshold: float = Field(0.1, ge=0, le=1, description="Missing data threshold")
    
    @validator('outlier_method')
    def validate_outlier_method(cls, v):
        if v not in ["zscore", "iqr", "isolation_forest"]:
            raise ValueError("Invalid outlier detection method")
        return v

class ProcessingOperation(BaseModel):
    """Individual data processing operation."""
    type: DataProcessingOperation = Field(..., description="Operation type")
    method: str = Field(..., description="Specific method")
    parameters: Dict[str, Any] = Field({}, description="Operation parameters")

class DataProcessingRequest(BaseModel):
    """Request model for data processing."""
    operations: List[ProcessingOperation] = Field(..., description="Processing operations to apply")
    save_as: Optional[str] = Field(None, description="Name for processed dataset")
    
    @validator('operations')
    def validate_operations(cls, v):
        if not v:
            raise ValueError("At least one operation must be specified")
        return v

class DataGenerationRequest(BaseModel):
    """Request model for synthetic data generation."""
    num_assets: int = Field(5, ge=1, le=50, description="Number of assets")
    num_days: int = Field(252, ge=50, le=5000, description="Number of trading days")
    method: str = Field("random_walk", description="Generation method")
    parameters: Dict[str, Any] = Field({}, description="Method-specific parameters")
    asset_names: Optional[List[str]] = Field(None, description="Custom asset names")
    correlation_matrix: Optional[List[List[float]]] = Field(None, description="Correlation structure")
    random_seed: Optional[int] = Field(None, description="Random seed for reproducibility")
    save_dataset: bool = Field(True, description="Save generated dataset")
    
    @validator('method')
    def validate_method(cls, v):
        if v not in ["random_walk", "garch", "factor_model", "copula"]:
            raise ValueError("Invalid generation method")
        return v
    
    @validator('correlation_matrix')
    def validate_correlation_matrix(cls, v, values):
        if v is not None:
            n_assets = values.get('num_assets', 5)
            if len(v) != n_assets or any(len(row) != n_assets for row in v):
                raise ValueError("Correlation matrix dimensions must match number of assets")
        return v

# Base validation model
class BaseRequest(BaseModel):
    """Base request model with common validation."""
    
    class Config:
        extra = "forbid"  # Prevent additional fields
        validate_assignment = True  # Validate on assignment
        use_enum_values = True  # Use enum values in serialization
