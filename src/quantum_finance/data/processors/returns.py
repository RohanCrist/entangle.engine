"""Return calculation and processing utilities."""

import pandas as pd
import numpy as np
from typing import Union, Optional, List
from scipy import stats

from ...core.types import Prices, Returns
from ...core.constants import TRADING_DAYS_PER_YEAR
from ...core.exceptions import DataValidationError


def calculate_returns(prices: Prices, 
                     method: str = "log",
                     periods: int = 1) -> Returns:
    """
    Calculate returns from price data.
    
    Args:
        prices: DataFrame with price data
        method: 'log' for log returns, 'simple' for simple returns
        periods: Number of periods for return calculation
        
    Returns:
        DataFrame with return data
    """
    if prices.empty:
        raise DataValidationError("Price data cannot be empty")
    
    if method == "log":
        returns = np.log(prices / prices.shift(periods))
    elif method == "simple":
        returns = prices.pct_change(periods=periods)
    else:
        raise ValueError("method must be 'log' or 'simple'")
    
    return returns.dropna()


def calculate_cumulative_returns(returns: Returns, 
                               starting_value: float = 1.0) -> pd.DataFrame:
    """
    Calculate cumulative returns from return series.
    
    Args:
        returns: DataFrame with return data
        starting_value: Starting portfolio value
        
    Returns:
        DataFrame with cumulative returns
    """
    if returns.empty:
        raise DataValidationError("Returns data cannot be empty")
    
    # Calculate cumulative returns
    cumulative = (1 + returns).cumprod() * starting_value
    
    return cumulative


def calculate_rolling_returns(returns: Returns,
                            window: int,
                            method: str = "sum") -> pd.DataFrame:
    """
    Calculate rolling returns.
    
    Args:
        returns: DataFrame with return data
        window: Rolling window size
        method: 'sum' for additive, 'compound' for multiplicative
        
    Returns:
        DataFrame with rolling returns
    """
    if method == "sum":
        return returns.rolling(window=window).sum()
    elif method == "compound":
        return (1 + returns).rolling(window=window).apply(np.prod, raw=True) - 1
    else:
        raise ValueError("method must be 'sum' or 'compound'")


def annualize_returns(returns: Union[pd.Series, pd.DataFrame],
                     periods_per_year: int = TRADING_DAYS_PER_YEAR) -> Union[pd.Series, pd.DataFrame]:
    """
    Annualize returns.
    
    Args:
        returns: Return data
        periods_per_year: Number of periods per year
        
    Returns:
        Annualized returns
    """
    return returns.mean() * periods_per_year


def calculate_return_statistics(returns: Returns) -> pd.DataFrame:
    """
    Calculate comprehensive return statistics.
    
    Args:
        returns: DataFrame with return data
        
    Returns:
        DataFrame with statistics for each asset
    """
    stats_dict = {}
    
    for column in returns.columns:
        series = returns[column].dropna()
        
        if len(series) == 0:
            continue
        
        stats_dict[column] = {
            'mean': series.mean(),
            'std': series.std(),
            'skewness': stats.skew(series),
            'kurtosis': stats.kurtosis(series),
            'min': series.min(),
            'max': series.max(),
            'median': series.median(),
            'count': len(series),
            'annualized_mean': series.mean() * TRADING_DAYS_PER_YEAR,
            'annualized_std': series.std() * np.sqrt(TRADING_DAYS_PER_YEAR),
            'sharpe_ratio': (series.mean() * TRADING_DAYS_PER_YEAR) / (series.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
        }
    
    return pd.DataFrame(stats_dict).T


def calculate_drawdowns(returns: Returns) -> pd.DataFrame:
    """
    Calculate drawdowns from returns.
    
    Args:
        returns: DataFrame with return data
        
    Returns:
        DataFrame with drawdown data
    """
    # Calculate cumulative returns
    cumulative = calculate_cumulative_returns(returns)
    
    # Calculate running maximum
    running_max = cumulative.expanding().max()
    
    # Calculate drawdowns
    drawdowns = (cumulative - running_max) / running_max
    
    return drawdowns


def calculate_maximum_drawdown(returns: Returns) -> pd.Series:
    """
    Calculate maximum drawdown for each asset.
    
    Args:
        returns: DataFrame with return data
        
    Returns:
        Series with maximum drawdown for each asset
    """
    drawdowns = calculate_drawdowns(returns)
    return drawdowns.min()


def calculate_return_correlations(returns: Returns,
                                method: str = "pearson") -> pd.DataFrame:
    """
    Calculate correlation matrix of returns.
    
    Args:
        returns: DataFrame with return data
        method: Correlation method ('pearson', 'spearman', 'kendall')
        
    Returns:
        Correlation matrix
    """
    return returns.corr(method=method)


def calculate_rolling_correlations(returns: Returns,
                                 window: int,
                                 method: str = "pearson") -> Dict[str, pd.DataFrame]:
    """
    Calculate rolling correlations between assets.
    
    Args:
        returns: DataFrame with return data
        window: Rolling window size
        method: Correlation method
        
    Returns:
        Dictionary of rolling correlation matrices
    """
    rolling_corrs = {}
    
    for i in range(window, len(returns) + 1):
        window_data = returns.iloc[i-window:i]
        date = returns.index[i-1]
        rolling_corrs[date] = window_data.corr(method=method)
    
    return rolling_corrs


def calculate_beta(asset_returns: pd.Series,
                  market_returns: pd.Series) -> float:
    """
    Calculate beta coefficient.
    
    Args:
        asset_returns: Asset return series
        market_returns: Market return series
        
    Returns:
        Beta coefficient
    """
    # Align series
    aligned_data = pd.DataFrame({
        'asset': asset_returns,
        'market': market_returns
    }).dropna()
    
    if len(aligned_data) < 2:
        return np.nan
    
    # Calculate beta using covariance
    covariance = aligned_data['asset'].cov(aligned_data['market'])
    market_variance = aligned_data['market'].var()
    
    if market_variance == 0:
        return np.nan
    
    return covariance / market_variance


def calculate_alpha(asset_returns: pd.Series,
                   market_returns: pd.Series,
                   risk_free_rate: float = 0.02) -> float:
    """
    Calculate alpha coefficient.
    
    Args:
        asset_returns: Asset return series
        market_returns: Market return series
        risk_free_rate: Risk-free rate (annualized)
        
    Returns:
        Alpha coefficient
    """
    # Convert risk-free rate to period rate
    period_rf_rate = risk_free_rate / TRADING_DAYS_PER_YEAR
    
    # Align series
    aligned_data = pd.DataFrame({
        'asset': asset_returns,
        'market': market_returns
    }).dropna()
    
    if len(aligned_data) < 2:
        return np.nan
    
    # Calculate beta
    beta = calculate_beta(aligned_data['asset'], aligned_data['market'])
    
    if np.isnan(beta):
        return np.nan
    
    # Calculate alpha
    asset_excess_return = aligned_data['asset'].mean() - period_rf_rate
    market_excess_return = aligned_data['market'].mean() - period_rf_rate
    
    alpha = asset_excess_return - beta * market_excess_return
    
    # Annualize alpha
    return alpha * TRADING_DAYS_PER_YEAR


def winsorize_returns(returns: Returns,
                     lower_percentile: float = 0.01,
                     upper_percentile: float = 0.99) -> Returns:
    """
    Winsorize returns to handle outliers.
    
    Args:
        returns: DataFrame with return data
        lower_percentile: Lower percentile for winsorization
        upper_percentile: Upper percentile for winsorization
        
    Returns:
        Winsorized returns
    """
    winsorized_returns = returns.copy()
    
    for column in returns.columns:
        series = returns[column].dropna()
        
        if len(series) == 0:
            continue
        
        lower_bound = series.quantile(lower_percentile)
        upper_bound = series.quantile(upper_percentile)
        
        winsorized_returns[column] = winsorized_returns[column].clip(
            lower=lower_bound, upper=upper_bound
        )
    
    return winsorized_returns
