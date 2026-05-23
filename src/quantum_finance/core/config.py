"""Configuration management for quantum finance application."""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, field
from pydantic import BaseSettings, validator

from .types import RiskConfig, PortfolioConfig, QuantumConfig
from .constants import (
    DEFAULT_CONFIDENCE_LEVELS, DEFAULT_VAR_CONFIDENCE, 
    DEFAULT_TIME_HORIZON, DEFAULT_QUANTUM_BACKEND, DEFAULT_SHOTS
)


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # Environment
    environment: str = "development"
    debug: bool = False
    log_level: str = "INFO"
    
    # IBM Quantum
    ibm_quantum_token: Optional[str] = None
    ibm_quantum_channel: str = "ibm_quantum"
    ibm_quantum_instance: str = "ibm-q/open/main"
    
    # Financial Data APIs
    alpha_vantage_api_key: Optional[str] = None
    fred_api_key: Optional[str] = None
    
    # Database
    database_url: str = "sqlite:///quantum_finance.db"
    
    # Cache
    cache_enabled: bool = True
    cache_ttl: int = 3600
    cache_dir: str = ".cache"
    
    # API
    api_host: str = "localhost"
    api_port: int = 8000
    api_reload: bool = True
    secret_key: str = "dev-secret-key-change-in-production"
    
    # Quantum defaults
    default_backend: str = DEFAULT_QUANTUM_BACKEND
    default_shots: int = DEFAULT_SHOTS
    optimization_level: int = 1
    error_mitigation: bool = False
    
    # Risk analysis defaults
    default_confidence_level: float = DEFAULT_VAR_CONFIDENCE
    default_monte_carlo_simulations: int = 10000
    default_start_date: str = "2020-01-01"
    
    # Visualization
    plot_style: str = "seaborn"
    figure_dpi: int = 300
    figure_size_width: int = 12
    figure_size_height: int = 8
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
    
    @validator('log_level')
    def validate_log_level(cls, v):
        """Validate log level."""
        valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if v.upper() not in valid_levels:
            raise ValueError(f'log_level must be one of {valid_levels}')
        return v.upper()
    
    @validator('default_confidence_level')
    def validate_confidence_level(cls, v):
        """Validate confidence level."""
        if not 0 < v < 1:
            raise ValueError('confidence_level must be between 0 and 1')
        return v


@dataclass
class Config:
    """Main configuration class combining all settings."""
    
    # Core settings
    settings: Settings = field(default_factory=Settings)
    
    # Risk configuration
    risk: RiskConfig = field(default_factory=RiskConfig)
    
    # Portfolio configuration  
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    
    # Quantum configuration
    quantum: QuantumConfig = field(default_factory=QuantumConfig)
    
    # File paths
    config_dir: Path = field(default_factory=lambda: Path("configs"))
    data_dir: Path = field(default_factory=lambda: Path("data"))
    results_dir: Path = field(default_factory=lambda: Path("results"))
    
    @classmethod
    def from_yaml(cls, config_path: Union[str, Path]) -> 'Config':
        """Load configuration from YAML file."""
        config_path = Path(config_path)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f)
        
        # Extract sections
        settings_data = config_data.get('settings', {})
        risk_data = config_data.get('risk', {})
        portfolio_data = config_data.get('portfolio', {})
        quantum_data = config_data.get('quantum', {})
        
        # Create configuration objects
        settings = Settings(**settings_data)
        risk_config = RiskConfig(**risk_data)
        portfolio_config = PortfolioConfig(**portfolio_data)
        quantum_config = QuantumConfig(**quantum_data)
        
        return cls(
            settings=settings,
            risk=risk_config,
            portfolio=portfolio_config,
            quantum=quantum_config,
        )
    
    @classmethod
    def from_env(cls) -> 'Config':
        """Load configuration from environment variables and defaults."""
        settings = Settings()
        
        # Create risk config from settings
        risk_config = RiskConfig(
            confidence_level=settings.default_confidence_level,
            monte_carlo_simulations=settings.default_monte_carlo_simulations,
        )
        
        # Create quantum config from settings
        quantum_config = QuantumConfig(
            backend_name=settings.default_backend,
            shots=settings.default_shots,
            optimization_level=settings.optimization_level,
            error_mitigation=settings.error_mitigation,
        )
        
        return cls(
            settings=settings,
            risk=risk_config,
            quantum=quantum_config,
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            'settings': self.settings.dict(),
            'risk': {
                'confidence_level': self.risk.confidence_level,
                'time_horizon_days': self.risk.time_horizon_days,
                'monte_carlo_simulations': self.risk.monte_carlo_simulations,
                'var_method': self.risk.var_method,
            },
            'portfolio': {
                'objective': self.portfolio.objective.value,
                'risk_free_rate': self.portfolio.risk_free_rate,
                'rebalance_frequency': self.portfolio.rebalance_frequency,
            },
            'quantum': {
                'backend_name': self.quantum.backend_name,
                'backend_type': self.quantum.backend_type.value,
                'shots': self.quantum.shots,
                'optimization_level': self.quantum.optimization_level,
            }
        }
    
    def save_yaml(self, config_path: Union[str, Path]) -> None:
        """Save configuration to YAML file."""
        config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, indent=2)
    
    def get_data_path(self, filename: str, subdirectory: str = "raw") -> Path:
        """Get path to data file."""
        return self.data_dir / subdirectory / filename
    
    def get_results_path(self, filename: str, subdirectory: str = "experiments") -> Path:
        """Get path to results file."""
        return self.results_dir / subdirectory / filename
    
    def setup_directories(self) -> None:
        """Create necessary directories."""
        directories = [
            self.data_dir / "raw",
            self.data_dir / "processed", 
            self.data_dir / "external",
            self.data_dir / "interim",
            self.results_dir / "experiments",
            self.results_dir / "reports",
            self.results_dir / "figures",
            self.results_dir / "logs",
            Path(self.settings.cache_dir),
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


# Global configuration instance
_config: Optional[Config] = None


def get_config() -> Config:
    """Get global configuration instance."""
    global _config
    
    if _config is None:
        # Try to load from default config file
        default_config_path = Path("configs/default.yaml")
        
        if default_config_path.exists():
            _config = Config.from_yaml(default_config_path)
        else:
            # Load from environment variables
            _config = Config.from_env()
        
        # Setup directories
        _config.setup_directories()
    
    return _config


def set_config(config: Config) -> None:
    """Set global configuration instance."""
    global _config
    _config = config


def load_config(config_path: Union[str, Path]) -> Config:
    """Load and set configuration from file."""
    config = Config.from_yaml(config_path)
    set_config(config)
    return config


# Convenience functions
def get_settings() -> Settings:
    """Get application settings."""
    return get_config().settings


def get_risk_config() -> RiskConfig:
    """Get risk analysis configuration.""" 
    return get_config().risk


def get_portfolio_config() -> PortfolioConfig:
    """Get portfolio configuration."""
    return get_config().portfolio


def get_quantum_config() -> QuantumConfig:
    """Get quantum computing configuration."""
    return get_config().quantum
