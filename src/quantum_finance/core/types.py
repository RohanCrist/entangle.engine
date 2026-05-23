"""Core data types and structures for quantum finance."""

from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Dict, List, Optional, Union, Any
from enum import Enum
import pandas as pd
import numpy as np
from pydantic import BaseModel, validator

# Type aliases for clarity
Asset = str
Price = float
Return = float
Weight = float

# Pandas type aliases
Prices = pd.DataFrame  # Columns: assets, Index: dates, Values: prices
Returns = pd.DataFrame  # Columns: assets, Index: dates, Values: returns
Weights = pd.Series  # Index: assets, Values: weights


class RiskMeasure(Enum):
    """Supported risk measures."""
    VAR = "var"  # Value at Risk
    CVAR = "cvar"  # Conditional Value at Risk
    VOLATILITY = "volatility"
    SHARPE = "sharpe"
    SORTINO = "sortino"
    MAX_DRAWDOWN = "max_drawdown"


class OptimizationObjective(Enum):
    """Portfolio optimization objectives."""
    MAX_SHARPE = "max_sharpe"
    MIN_VARIANCE = "min_variance"
    MAX_RETURN = "max_return"
    RISK_PARITY = "risk_parity"
    MAX_DIVERSIFICATION = "max_diversification"


class QuantumBackendType(Enum):
    """Types of quantum backends."""
    SIMULATOR = "simulator"
    HARDWARE = "hardware"
    RUNTIME = "runtime"


@dataclass
class AssetInfo:
    """Information about a financial asset."""
    symbol: str
    name: Optional[str] = None
    sector: Optional[str] = None
    market_cap: Optional[float] = None
    currency: str = "USD"
    exchange: Optional[str] = None

    def __str__(self) -> str:
        return f"{self.symbol} ({self.name or 'Unknown'})"


@dataclass 
class TimeRange:
    """Date range for financial data."""
    start: Union[str, date, datetime]
    end: Union[str, date, datetime]

    def __post_init__(self):
        """Convert string dates to datetime objects."""
        if isinstance(self.start, str):
            self.start = pd.to_datetime(self.start).date()
        if isinstance(self.end, str):
            self.end = pd.to_datetime(self.end).date()


@dataclass
class RiskConfig:
    """Configuration for risk analysis."""
    confidence_level: float = 0.95
    time_horizon_days: int = 1
    monte_carlo_simulations: int = 10000
    bootstrap_samples: int = 1000
    var_method: str = "historical"  # historical, parametric, monte_carlo
    distribution: str = "normal"  # normal, t, skewed_t

    def __post_init__(self):
        """Validate configuration parameters."""
        if not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be between 0 and 1")
        if self.time_horizon_days <= 0:
            raise ValueError("time_horizon_days must be positive")
        if self.monte_carlo_simulations <= 0:
            raise ValueError("monte_carlo_simulations must be positive")


@dataclass
class PortfolioConstraints:
    """Portfolio optimization constraints."""
    min_weight: float = 0.0
    max_weight: float = 1.0
    max_leverage: float = 1.0
    sector_limits: Optional[Dict[str, float]] = None
    turnover_limit: Optional[float] = None
    tracking_error_limit: Optional[float] = None

    def __post_init__(self):
        """Validate constraints."""
        if self.min_weight < 0:
            raise ValueError("min_weight cannot be negative")
        if self.max_weight > 1:
            raise ValueError("max_weight cannot exceed 1")
        if self.min_weight > self.max_weight:
            raise ValueError("min_weight cannot exceed max_weight")


@dataclass
class PortfolioConfig:
    """Configuration for portfolio optimization."""
    objective: OptimizationObjective = OptimizationObjective.MAX_SHARPE
    constraints: PortfolioConstraints = field(default_factory=PortfolioConstraints)
    risk_free_rate: float = 0.02
    target_return: Optional[float] = None
    target_volatility: Optional[float] = None
    rebalance_frequency: str = "monthly"  # daily, weekly, monthly, quarterly

    def __post_init__(self):
        """Validate portfolio configuration."""
        if self.risk_free_rate < 0:
            raise ValueError("risk_free_rate cannot be negative")
        if self.target_return is not None and self.target_return < 0:
            raise ValueError("target_return cannot be negative")
        if self.target_volatility is not None and self.target_volatility <= 0:
            raise ValueError("target_volatility must be positive")


@dataclass
class QuantumConfig:
    """Configuration for quantum computing settings."""
    backend_name: str = "aer_simulator"
    backend_type: QuantumBackendType = QuantumBackendType.SIMULATOR
    shots: int = 1000
    optimization_level: int = 1
    resilience_level: int = 0
    max_execution_time: Optional[int] = None
    error_mitigation: bool = False
    noise_model: Optional[str] = None

    # Quantum algorithm specific
    max_iterations: int = 100
    convergence_threshold: float = 1e-6

    def __post_init__(self):
        """Validate quantum configuration."""
        if self.shots <= 0:
            raise ValueError("shots must be positive")
        if not 0 <= self.optimization_level <= 3:
            raise ValueError("optimization_level must be 0, 1, 2, or 3")
        if not 0 <= self.resilience_level <= 2:
            raise ValueError("resilience_level must be 0, 1, or 2")


class MarketData(BaseModel):
    """Market data container with validation."""
    prices: pd.DataFrame
    returns: Optional[pd.DataFrame] = None
    volumes: Optional[pd.DataFrame] = None
    assets: List[str]
    date_range: TimeRange
    frequency: str = "daily"

    class Config:
        arbitrary_types_allowed = True
        
    @validator('assets')
    def validate_assets(cls, v, values):
        """Ensure assets list matches price columns."""
        if 'prices' in values and not set(v).issubset(values['prices'].columns):
            raise ValueError("Assets list doesn't match price columns")
        return v
    
    @property
    def start_date(self) -> date:
        """Get start date."""
        return self.date_range.start
        
    @property  
    def end_date(self) -> date:
        """Get end date."""
        return self.date_range.end
    
    @property
    def n_assets(self) -> int:
        """Number of assets."""
        return len(self.assets)
    
    @property
    def n_periods(self) -> int:
        """Number of time periods."""
        return len(self.prices)


@dataclass
class ExperimentResult:
    """Container for experiment results."""
    experiment_id: str
    timestamp: datetime
    config: Dict[str, Any]
    classical_results: Optional[Dict[str, float]] = None
    quantum_results: Optional[Dict[str, float]] = None
    execution_time: Optional[float] = None
    backend_info: Optional[Dict[str, Any]] = None
    error_info: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            'experiment_id': self.experiment_id,
            'timestamp': self.timestamp.isoformat(),
            'config': self.config,
            'classical_results': self.classical_results,
            'quantum_results': self.quantum_results,
            'execution_time': self.execution_time,
            'backend_info': self.backend_info,
            'error_info': self.error_info,
        }


@dataclass
class PerformanceMetrics:
    """Performance metrics for portfolio or strategy."""
    total_return: float
    annualized_return: float
    volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    var_95: float
    cvar_95: float
    calmar_ratio: float
    information_ratio: Optional[float] = None
    tracking_error: Optional[float] = None

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return {
            'total_return': self.total_return,
            'annualized_return': self.annualized_return,
            'volatility': self.volatility,
            'sharpe_ratio': self.sharpe_ratio,
            'sortino_ratio': self.sortino_ratio,
            'max_drawdown': self.max_drawdown,
            'var_95': self.var_95,
            'cvar_95': self.cvar_95,
            'calmar_ratio': self.calmar_ratio,
            'information_ratio': self.information_ratio,
            'tracking_error': self.tracking_error,
        }


# Utility functions for type conversion
def ensure_returns(data: Union[Prices, Returns]) -> Returns:
    """Convert prices to returns if needed."""
    if data.pct_change().dropna().shape[0] > 0:
        # Likely already returns if values are small
        if data.abs().max().max() < 1.0:
            return data
    # Convert prices to returns
    return data.pct_change().dropna()


def ensure_weights(weights: Union[List[float], np.ndarray, pd.Series], 
                  assets: List[str]) -> pd.Series:
    """Convert weights to pandas Series with asset index."""
    if isinstance(weights, pd.Series):
        return weights
    elif isinstance(weights, (list, np.ndarray)):
        return pd.Series(weights, index=assets)
    else:
        raise ValueError("Weights must be list, array, or Series")


def validate_portfolio_weights(weights: Union[Weights, np.ndarray, List[float]]) -> bool:
    """Validate that portfolio weights sum to 1 and are non-negative."""
    if isinstance(weights, pd.Series):
        weights_array = weights.values
    else:
        weights_array = np.array(weights)
    
    # Check non-negative
    if (weights_array < 0).any():
        return False
    
    # Check sum to 1 (within tolerance)
    if not np.isclose(weights_array.sum(), 1.0, atol=1e-6):
        return False
        
    return True

