"""Monte Carlo simulation methods for financial risk analysis."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any, Tuple
from scipy import stats
import warnings

from ...core.types import Returns, Prices
from ...core.constants import TRADING_DAYS_PER_YEAR
from ...core.exceptions import RiskCalculationError, InvalidParameterError
from ...core.utils import validate_input, timing_decorator


class MonteCarloSimulator:
    """Monte Carlo simulator for financial risk analysis."""
    
    def __init__(self, 
                 n_simulations: int = 10000,
                 random_seed: Optional[int] = None):
        """
        Initialize Monte Carlo simulator.
        
        Args:
            n_simulations: Number of simulation paths
            random_seed: Random seed for reproducibility
        """
        self.n_simulations = n_simulations
        self.random_seed = random_seed
        
        if random_seed is not None:
            np.random.seed(random_seed)
    
    @validate_input
    @timing_decorator
    def simulate_returns(self,
                        returns: Returns,
                        time_horizon: int = 1,
                        method: str = "parametric") -> np.ndarray:
        """
        Simulate future returns using various methods.
        
        Args:
            returns: Historical return data
            time_horizon: Number of periods to simulate
            method: Simulation method ('parametric', 'bootstrap', 'empirical')
            
        Returns:
            Array of simulated returns [n_simulations, time_horizon, n_assets]
        """
        if returns.empty:
            raise InvalidParameterError("Returns data cannot be empty")
        
        n_assets = len(returns.columns)
        
        if method == "parametric":
            return self._simulate_parametric(returns, time_horizon, n_assets)
        elif method == "bootstrap":
            return self._simulate_bootstrap(returns, time_horizon, n_assets)
        elif method == "empirical":
            return self._simulate_empirical(returns, time_horizon, n_assets)
        else:
            raise InvalidParameterError("Invalid simulation method")
    
    def _simulate_parametric(self, 
                           returns: Returns,
                           time_horizon: int,
                           n_assets: int) -> np.ndarray:
        """Simulate returns using parametric (normal) distribution."""
        # Calculate mean and covariance
        mean_returns = returns.mean().values
        cov_matrix = returns.cov().values
        
        # Generate random samples
        simulated_returns = np.random.multivariate_normal(
            mean_returns,
            cov_matrix,
            size=(self.n_simulations, time_horizon)
        )
        
        return simulated_returns
    
    def _simulate_bootstrap(self,
                          returns: Returns,
                          time_horizon: int,
                          n_assets: int) -> np.ndarray:
        """Simulate returns using bootstrap resampling."""
        historical_returns = returns.values
        n_periods = len(historical_returns)
        
        # Bootstrap sample indices
        bootstrap_indices = np.random.choice(
            n_periods,
            size=(self.n_simulations, time_horizon),
            replace=True
        )
        
        # Get bootstrap samples
        simulated_returns = historical_returns[bootstrap_indices]
        
        return simulated_returns
    
    def _simulate_empirical(self,
                          returns: Returns,
                          time_horizon: int,
                          n_assets: int) -> np.ndarray:
        """Simulate returns using empirical distribution."""
        # For simplicity, use bootstrap method
        # In practice, this could use kernel density estimation
        return self._simulate_bootstrap(returns, time_horizon, n_assets)
    
    @validate_input
    def calculate_var(self,
                     returns: Returns,
                     confidence_levels: Union[float, List[float]] = 0.95,
                     time_horizon: int = 1) -> Dict[str, float]:
        """
        Calculate Value at Risk using Monte Carlo simulation.
        
        Args:
            returns: Historical return data
            confidence_levels: Confidence level(s) for VaR
            time_horizon: Time horizon in periods
            
        Returns:
            Dictionary with VaR values
        """
        if isinstance(confidence_levels, float):
            confidence_levels = [confidence_levels]
        
        # Simulate returns
        simulated_returns = self.simulate_returns(returns, time_horizon)
        
        # Calculate portfolio returns for each simulation
        # Assuming equal weights for simplicity
        n_assets = simulated_returns.shape[2]
        weights = np.ones(n_assets) / n_assets
        
        # Calculate portfolio returns
        portfolio_returns = np.sum(
            simulated_returns * weights.reshape(1, 1, -1),
            axis=2
        )
        
        # Calculate cumulative returns over time horizon
        cumulative_returns = np.sum(portfolio_returns, axis=1)
        
        # Calculate VaR for each confidence level
        var_results = {}
        for confidence in confidence_levels:
            percentile = (1 - confidence) * 100
            var_value = np.percentile(cumulative_returns, percentile)
            var_results[f'var_{confidence}'] = -var_value  # VaR is positive loss
        
        return var_results
    
    @validate_input
    def calculate_cvar(self,
                      returns: Returns,
                      confidence_levels: Union[float, List[float]] = 0.95,
                      time_horizon: int = 1) -> Dict[str, float]:
        """
        Calculate Conditional Value at Risk (Expected Shortfall).
        
        Args:
            returns: Historical return data
            confidence_levels: Confidence level(s) for CVaR
            time_horizon: Time horizon in periods
            
        Returns:
            Dictionary with CVaR values
        """
        if isinstance(confidence_levels, float):
            confidence_levels = [confidence_levels]
        
        # Simulate returns
        simulated_returns = self.simulate_returns(returns, time_horizon)
        
        # Calculate portfolio returns
        n_assets = simulated_returns.shape[2]
        weights = np.ones(n_assets) / n_assets
        
        portfolio_returns = np.sum(
            simulated_returns * weights.reshape(1, 1, -1),
            axis=2
        )
        
        cumulative_returns = np.sum(portfolio_returns, axis=1)
        
        # Calculate CVaR for each confidence level
        cvar_results = {}
        for confidence in confidence_levels:
            percentile = (1 - confidence) * 100
            var_threshold = np.percentile(cumulative_returns, percentile)
            
            # CVaR is the mean of losses beyond VaR
            tail_losses = cumulative_returns[cumulative_returns <= var_threshold]
            cvar_value = np.mean(tail_losses) if len(tail_losses) > 0 else var_threshold
            
            cvar_results[f'cvar_{confidence}'] = -cvar_value
        
        return cvar_results
    
    def simulate_portfolio_paths(self,
                               returns: Returns,
                               weights: np.ndarray,
                               initial_value: float = 1.0,
                               time_horizon: int = 252) -> np.ndarray:
        """
        Simulate portfolio value paths.
        
        Args:
            returns: Historical return data
            weights: Portfolio weights
            initial_value: Initial portfolio value
            time_horizon: Number of periods to simulate
            
        Returns:
            Array of portfolio value paths [n_simulations, time_horizon+1]
        """
        # Simulate returns
        simulated_returns = self.simulate_returns(returns, time_horizon)
        
        # Calculate portfolio returns
        portfolio_returns = np.sum(
            simulated_returns * weights.reshape(1, 1, -1),
            axis=2
        )
        
        # Calculate cumulative portfolio values
        portfolio_values = np.zeros((self.n_simulations, time_horizon + 1))
        portfolio_values[:, 0] = initial_value
        
        for t in range(time_horizon):
            portfolio_values[:, t + 1] = portfolio_values[:, t] * (1 + portfolio_returns[:, t])
        
        return portfolio_values
    
    def calculate_portfolio_statistics(self,
                                     portfolio_paths: np.ndarray) -> Dict[str, float]:
        """
        Calculate statistics from portfolio simulation paths.
        
        Args:
            portfolio_paths: Portfolio value paths
            
        Returns:
            Dictionary with portfolio statistics
        """
        final_values = portfolio_paths[:, -1]
        
        # Calculate returns
        total_returns = (final_values / portfolio_paths[:, 0]) - 1
        
        # Calculate statistics
        stats_dict = {
            'mean_final_value': np.mean(final_values),
            'std_final_value': np.std(final_values),
            'mean_return': np.mean(total_returns),
            'std_return': np.std(total_returns),
            'min_return': np.min(total_returns),
            'max_return': np.max(total_returns),
            'probability_loss': np.mean(total_returns < 0),
            'probability_positive': np.mean(total_returns > 0),
            'percentile_5': np.percentile(total_returns, 5),
            'percentile_95': np.percentile(total_returns, 95),
            'skewness': stats.skew(total_returns),
            'kurtosis': stats.kurtosis(total_returns)
        }
        
        return stats_dict


def monte_carlo_var(returns: Returns,
                   confidence_level: float = 0.95,
                   n_simulations: int = 10000,
                   time_horizon: int = 1,
                   random_seed: Optional[int] = None) -> float:
    """
    Calculate VaR using Monte Carlo simulation.
    
    Args:
        returns: Historical return data
        confidence_level: Confidence level for VaR
        n_simulations: Number of simulations
        time_horizon: Time horizon in periods
        random_seed: Random seed for reproducibility
        
    Returns:
        VaR value
    """
    simulator = MonteCarloSimulator(n_simulations, random_seed)
    var_results = simulator.calculate_var(returns, confidence_level, time_horizon)
    return var_results[f'var_{confidence_level}']


def monte_carlo_cvar(returns: Returns,
                    confidence_level: float = 0.95,
                    n_simulations: int = 10000,
                    time_horizon: int = 1,
                    random_seed: Optional[int] = None) -> float:
    """
    Calculate CVaR using Monte Carlo simulation.
    
    Args:
        returns: Historical return data
        confidence_level: Confidence level for CVaR
        n_simulations: Number of simulations
        time_horizon: Time horizon in periods
        random_seed: Random seed for reproducibility
        
    Returns:
        CVaR value
    """
    simulator = MonteCarloSimulator(n_simulations, random_seed)
    cvar_results = simulator.calculate_cvar(returns, confidence_level, time_horizon)
    return cvar_results[f'cvar_{confidence_level}']


def simulate_portfolio_performance(returns: Returns,
                                 weights: np.ndarray,
                                 n_simulations: int = 10000,
                                 time_horizon: int = 252,
                                 initial_value: float = 100000) -> Dict[str, Any]:
    """
    Simulate complete portfolio performance analysis.
    
    Args:
        returns: Historical return data
        weights: Portfolio weights
        n_simulations: Number of simulations
        time_horizon: Time horizon in periods
        initial_value: Initial portfolio value
        
    Returns:
        Dictionary with comprehensive performance statistics
    """
    simulator = MonteCarloSimulator(n_simulations)
    
    # Simulate portfolio paths
    portfolio_paths = simulator.simulate_portfolio_paths(
        returns, weights, initial_value, time_horizon
    )
    
    # Calculate statistics
    stats = simulator.calculate_portfolio_statistics(portfolio_paths)
    
    # Add additional metrics
    final_values = portfolio_paths[:, -1]
    
    # Risk metrics
    var_95 = np.percentile(final_values, 5)
    cvar_95 = np.mean(final_values[final_values <= var_95])
    
    # Drawdown analysis
    max_drawdowns = []
    for path in portfolio_paths:
        running_max = np.maximum.accumulate(path)
        drawdowns = (path - running_max) / running_max
        max_drawdowns.append(np.min(drawdowns))
    
    stats.update({
        'var_95_value': var_95,
        'cvar_95_value': cvar_95,
        'mean_max_drawdown': np.mean(max_drawdowns),
        'worst_max_drawdown': np.min(max_drawdowns),
        'portfolio_paths': portfolio_paths,  # Include paths for plotting
        'simulation_params': {
            'n_simulations': n_simulations,
            'time_horizon': time_horizon,
            'initial_value': initial_value
        }
    })
    
    return stats
