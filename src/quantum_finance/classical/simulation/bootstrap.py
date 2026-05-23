"""Bootstrap methods for statistical inference in finance."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any, Callable
from scipy import stats
import warnings

from ...core.types import Returns, Prices
from ...core.constants import TRADING_DAYS_PER_YEAR
from ...core.exceptions import RiskCalculationError, InvalidParameterError
from ...core.utils import validate_input, timing_decorator


class BootstrapSampler:
    """Bootstrap sampler for financial time series."""
    
    def __init__(self, 
                 n_bootstrap_samples: int = 1000,
                 random_seed: Optional[int] = None):
        """
        Initialize bootstrap sampler.
        
        Args:
            n_bootstrap_samples: Number of bootstrap samples
            random_seed: Random seed for reproducibility
        """
        self.n_bootstrap_samples = n_bootstrap_samples
        self.random_seed = random_seed
        
        if random_seed is not None:
            np.random.seed(random_seed)
    
    @validate_input
    def simple_bootstrap(self, data: Union[pd.Series, np.ndarray]) -> np.ndarray:
        """
        Perform simple bootstrap resampling.
        
        Args:
            data: Data to bootstrap
            
        Returns:
            Bootstrap samples
        """
        if isinstance(data, pd.Series):
            data = data.values
        
        n_observations = len(data)
        
        # Generate bootstrap samples
        bootstrap_samples = np.zeros((self.n_bootstrap_samples, n_observations))
        
        for i in range(self.n_bootstrap_samples):
            bootstrap_indices = np.random.choice(
                n_observations,
                size=n_observations,
                replace=True
            )
            bootstrap_samples[i] = data[bootstrap_indices]
        
        return bootstrap_samples
    
    @validate_input
    def block_bootstrap(self,
                       data: Union[pd.Series, np.ndarray],
                       block_size: int = 10) -> np.ndarray:
        """
        Perform block bootstrap for time series data.
        
        Args:
            data: Time series data to bootstrap
            block_size: Size of each block
            
        Returns:
            Bootstrap samples
        """
        if isinstance(data, pd.Series):
            data = data.values
        
        n_observations = len(data)
        
        if block_size >= n_observations:
            raise InvalidParameterError("Block size must be smaller than data length")
        
        bootstrap_samples = np.zeros((self.n_bootstrap_samples, n_observations))
        
        for i in range(self.n_bootstrap_samples):
            # Number of blocks needed
            n_blocks = int(np.ceil(n_observations / block_size))
            
            # Sample starting positions for blocks
            block_starts = np.random.choice(
                n_observations - block_size + 1,
                size=n_blocks,
                replace=True
            )
            
            # Create bootstrap sample
            bootstrap_sample = []
            for start in block_starts:
                block = data[start:start + block_size]
                bootstrap_sample.extend(block)
            
            # Trim to original length
            bootstrap_samples[i] = bootstrap_sample[:n_observations]
        
        return bootstrap_samples
    
    @validate_input
    def stationary_bootstrap(self,
                           data: Union[pd.Series, np.ndarray],
                           expected_block_size: float = 10.0) -> np.ndarray:
        """
        Perform stationary bootstrap with random block sizes.
        
        Args:
            data: Time series data to bootstrap
            expected_block_size: Expected block size (geometric distribution parameter)
            
        Returns:
            Bootstrap samples
        """
        if isinstance(data, pd.Series):
            data = data.values
        
        n_observations = len(data)
        p = 1.0 / expected_block_size  # Probability parameter
        
        bootstrap_samples = np.zeros((self.n_bootstrap_samples, n_observations))
        
        for i in range(self.n_bootstrap_samples):
            bootstrap_sample = []
            
            while len(bootstrap_sample) < n_observations:
                # Random starting position
                start = np.random.randint(0, n_observations)
                
                # Random block size (geometric distribution)
                block_size = np.random.geometric(p)
                
                # Extract block (with wraparound)
                for j in range(block_size):
                    if len(bootstrap_sample) >= n_observations:
                        break
                    idx = (start + j) % n_observations
                    bootstrap_sample.append(data[idx])
            
            bootstrap_samples[i] = bootstrap_sample[:n_observations]
        
        return bootstrap_samples
    
    def bootstrap_statistic(self,
                          data: Union[pd.Series, np.ndarray],
                          statistic_func: Callable,
                          method: str = "simple",
                          **kwargs) -> np.ndarray:
        """
        Calculate bootstrap distribution of a statistic.
        
        Args:
            data: Data to bootstrap
            statistic_func: Function to calculate statistic
            method: Bootstrap method ('simple', 'block', 'stationary')
            **kwargs: Additional arguments for bootstrap method
            
        Returns:
            Bootstrap distribution of the statistic
        """
        # Generate bootstrap samples
        if method == "simple":
            bootstrap_samples = self.simple_bootstrap(data)
        elif method == "block":
            block_size = kwargs.get('block_size', 10)
            bootstrap_samples = self.block_bootstrap(data, block_size)
        elif method == "stationary":
            expected_block_size = kwargs.get('expected_block_size', 10.0)
            bootstrap_samples = self.stationary_bootstrap(data, expected_block_size)
        else:
            raise InvalidParameterError("Invalid bootstrap method")
        
        # Calculate statistic for each bootstrap sample
        bootstrap_statistics = np.zeros(self.n_bootstrap_samples)
        
        for i in range(self.n_bootstrap_samples):
            try:
                bootstrap_statistics[i] = statistic_func(bootstrap_samples[i])
            except Exception:
                bootstrap_statistics[i] = np.nan
        
        # Remove NaN values
        bootstrap_statistics = bootstrap_statistics[~np.isnan(bootstrap_statistics)]
        
        return bootstrap_statistics


def bootstrap_confidence_interval(data: Union[pd.Series, np.ndarray],
                                statistic_func: Callable,
                                confidence_level: float = 0.95,
                                n_bootstrap: int = 1000,
                                method: str = "percentile") -> Dict[str, float]:
    """
    Calculate bootstrap confidence interval for a statistic.
    
    Args:
        data: Data to bootstrap
        statistic_func: Function to calculate statistic
        confidence_level: Confidence level for interval
        n_bootstrap: Number of bootstrap samples
        method: CI method ('percentile', 'bias_corrected')
        
    Returns:
        Dictionary with confidence interval bounds
    """
    sampler = BootstrapSampler(n_bootstrap)
    
    # Calculate original statistic
    original_stat = statistic_func(data)
    
    # Bootstrap distribution
    bootstrap_stats = sampler.bootstrap_statistic(data, statistic_func)
    
    if len(bootstrap_stats) == 0:
        raise RiskCalculationError("No valid bootstrap statistics calculated")
    
    alpha = 1 - confidence_level
    
    if method == "percentile":
        # Simple percentile method
        lower = np.percentile(bootstrap_stats, 100 * alpha / 2)
        upper = np.percentile(bootstrap_stats, 100 * (1 - alpha / 2))
        
    elif method == "bias_corrected":
        # Bias-corrected percentile method
        bias_correction = stats.norm.ppf(
            np.mean(bootstrap_stats < original_stat)
        )
        
        alpha_1 = alpha / 2
        alpha_2 = 1 - alpha / 2
        
        # Adjust percentiles for bias correction
        adj_alpha_1 = stats.norm.cdf(2 * bias_correction + stats.norm.ppf(alpha_1))
        adj_alpha_2 = stats.norm.cdf(2 * bias_correction + stats.norm.ppf(alpha_2))
        
        lower = np.percentile(bootstrap_stats, 100 * adj_alpha_1)
        upper = np.percentile(bootstrap_stats, 100 * adj_alpha_2)
        
    else:
        raise InvalidParameterError("Invalid CI method")
    
    return {
        'original_statistic': original_stat,
        'lower_bound': lower,
        'upper_bound': upper,
        'confidence_level': confidence_level,
        'bootstrap_mean': np.mean(bootstrap_stats),
        'bootstrap_std': np.std(bootstrap_stats)
    }


def bootstrap_var(returns: Returns,
                 confidence_level: float = 0.95,
                 n_bootstrap: int = 1000,
                 method: str = "simple") -> Dict[str, float]:
    """
    Calculate bootstrap confidence interval for VaR.
    
    Args:
        returns: Historical return data
        confidence_level: Confidence level for VaR
        n_bootstrap: Number of bootstrap samples
        method: Bootstrap method
        
    Returns:
        Dictionary with VaR estimates and confidence intervals
    """
    if returns.empty:
        raise InvalidParameterError("Returns data cannot be empty")
    
    # Assume equal-weighted portfolio for simplicity
    portfolio_returns = returns.mean(axis=1)
    
    def var_statistic(data):
        percentile = (1 - confidence_level) * 100
        return -np.percentile(data, percentile)
    
    # Calculate bootstrap confidence interval
    ci_results = bootstrap_confidence_interval(
        portfolio_returns,
        var_statistic,
        confidence_level=0.95,  # CI confidence level
        n_bootstrap=n_bootstrap,
        method="percentile"
    )
    
    return {
        'var_estimate': ci_results['original_statistic'],
        'var_lower_bound': ci_results['lower_bound'],
        'var_upper_bound': ci_results['upper_bound'],
        'bootstrap_mean': ci_results['bootstrap_mean'],
        'bootstrap_std': ci_results['bootstrap_std']
    }


def bootstrap_correlation_matrix(returns: Returns,
                               n_bootstrap: int = 1000,
                               confidence_level: float = 0.95) -> Dict[str, Any]:
    """
    Bootstrap confidence intervals for correlation matrix elements.
    
    Args:
        returns: Historical return data
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level for intervals
        
    Returns:
        Dictionary with correlation estimates and confidence intervals
    """
    n_assets = len(returns.columns)
    asset_names = returns.columns.tolist()
    
    # Original correlation matrix
    original_corr = returns.corr()
    
    # Bootstrap correlation matrices
    sampler = BootstrapSampler(n_bootstrap)
    bootstrap_samples = sampler.simple_bootstrap(returns.values)
    
    bootstrap_corrs = []
    for sample in bootstrap_samples:
        sample_df = pd.DataFrame(sample, columns=asset_names)
        bootstrap_corrs.append(sample_df.corr().values)
    
    bootstrap_corrs = np.array(bootstrap_corrs)
    
    # Calculate confidence intervals for each correlation
    alpha = 1 - confidence_level
    lower_corr = np.percentile(bootstrap_corrs, 100 * alpha / 2, axis=0)
    upper_corr = np.percentile(bootstrap_corrs, 100 * (1 - alpha / 2), axis=0)
    
    # Create DataFrames
    lower_corr_df = pd.DataFrame(lower_corr, index=asset_names, columns=asset_names)
    upper_corr_df = pd.DataFrame(upper_corr, index=asset_names, columns=asset_names)
    
    return {
        'original_correlation': original_corr,
        'lower_bound_correlation': lower_corr_df,
        'upper_bound_correlation': upper_corr_df,
        'bootstrap_mean_correlation': pd.DataFrame(
            np.mean(bootstrap_corrs, axis=0),
            index=asset_names,
            columns=asset_names
        ),
        'bootstrap_std_correlation': pd.DataFrame(
            np.std(bootstrap_corrs, axis=0),
            index=asset_names,
            columns=asset_names
        )
    }


def bootstrap_sharpe_ratio(returns: Returns,
                         risk_free_rate: float = 0.02,
                         n_bootstrap: int = 1000,
                         confidence_level: float = 0.95) -> Dict[str, float]:
    """
    Bootstrap confidence interval for Sharpe ratio.
    
    Args:
        returns: Historical return data
        risk_free_rate: Risk-free rate (annualized)
        n_bootstrap: Number of bootstrap samples
        confidence_level: Confidence level for interval
        
    Returns:
        Dictionary with Sharpe ratio estimates and confidence intervals
    """
    # Convert risk-free rate to period rate
    period_rf_rate = risk_free_rate / TRADING_DAYS_PER_YEAR
    
    # Portfolio returns (equal-weighted)
    portfolio_returns = returns.mean(axis=1)
    
    def sharpe_statistic(data):
        excess_returns = data - period_rf_rate
        if np.std(excess_returns) == 0:
            return 0
        return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(TRADING_DAYS_PER_YEAR)
    
    ci_results = bootstrap_confidence_interval(
        portfolio_returns,
        sharpe_statistic,
        confidence_level=confidence_level,
        n_bootstrap=n_bootstrap
    )
    
    return {
        'sharpe_ratio': ci_results['original_statistic'],
        'sharpe_lower_bound': ci_results['lower_bound'],
        'sharpe_upper_bound': ci_results['upper_bound'],
        'bootstrap_mean': ci_results['bootstrap_mean'],
        'bootstrap_std': ci_results['bootstrap_std']
    }
