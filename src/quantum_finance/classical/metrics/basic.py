"""Basic financial metrics and statistics."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any
from scipy import stats

from ...core.types import Returns, Prices
from ...core.constants import TRADING_DAYS_PER_YEAR
from ...core.exceptions import RiskCalculationError, InvalidParameterError
from ...core.utils import validate_input, timing_decorator


@validate_input
def calculate_return_statistics(returns: Returns) -> pd.DataFrame:
    """
    Calculate comprehensive return statistics.
    
    Args:
        returns: DataFrame with return data
        
    Returns:
        DataFrame with statistics for each asset
    """
    if returns.empty:
        raise InvalidParameterError("Returns data cannot be empty")
    
    stats_dict = {}
    
    for column in returns.columns:
        series = returns[column].dropna()
        
        if len(series) == 0:
            continue
        
        stats_dict[column] = {
            # Basic moments
            'count': len(series),
            'mean': series.mean(),
            'std': series.std(),
            'var': series.var(),
            'min': series.min(),
            'max': series.max(),
            'median': series.median(),
            
            # Higher moments
            'skewness': stats.skew(series),
            'kurtosis': stats.kurtosis(series),
            'excess_kurtosis': stats.kurtosis(series, fisher=True),
            
            # Percentiles
            'percentile_1': series.quantile(0.01),
            'percentile_5': series.quantile(0.05),
            'percentile_25': series.quantile(0.25),
            'percentile_75': series.quantile(0.75),
            'percentile_95': series.quantile(0.95),
            'percentile_99': series.quantile(0.99),
            
            # Annualized metrics
            'annualized_mean': series.mean() * TRADING_DAYS_PER_YEAR,
            'annualized_std': series.std() * np.sqrt(TRADING_DAYS_PER_YEAR),
            'annualized_var': series.var() * TRADING_DAYS_PER_YEAR,
            
            # Risk metrics
            'downside_deviation': downside_deviation(series),
            'positive_periods': (series > 0).sum(),
            'negative_periods': (series < 0).sum(),
            'zero_periods': (series == 0).sum(),
            
            # Win/Loss ratios
            'win_ratio': (series > 0).mean(),
            'loss_ratio': (series < 0).mean(),
            'avg_win': series[series > 0].mean() if (series > 0).any() else 0,
            'avg_loss': series[series < 0].mean() if (series < 0).any() else 0,
        }
        
        # Win/Loss ratio
        avg_loss = abs(stats_dict[column]['avg_loss'])
        if avg_loss > 0:
            stats_dict[column]['win_loss_ratio'] = stats_dict[column]['avg_win'] / avg_loss
        else:
            stats_dict[column]['win_loss_ratio'] = np.inf
    
    return pd.DataFrame(stats_dict).T


@validate_input
def calculate_correlation_matrix(returns: Returns, 
                               method: str = "pearson") -> pd.DataFrame:
    """
    Calculate correlation matrix.
    
    Args:
        returns: DataFrame with return data
        method: Correlation method ('pearson', 'spearman', 'kendall')
        
    Returns:
        Correlation matrix
    """
    if returns.empty:
        raise InvalidParameterError("Returns data cannot be empty")
    
    return returns.corr(method=method)


@validate_input
def calculate_rolling_statistics(returns: Returns,
                               window: int,
                               statistics: List[str] = None) -> Dict[str, pd.DataFrame]:
    """
    Calculate rolling statistics.
    
    Args:
        returns: DataFrame with return data
        window: Rolling window size
        statistics: List of statistics to calculate
        
    Returns:
        Dictionary of DataFrames with rolling statistics
    """
    if statistics is None:
        statistics = ['mean', 'std', 'var', 'skew', 'kurt']
    
    results = {}
    
    for stat in statistics:
        if stat == 'mean':
            results['rolling_mean'] = returns.rolling(window).mean()
        elif stat == 'std':
            results['rolling_std'] = returns.rolling(window).std()
        elif stat == 'var':
            results['rolling_var'] = returns.rolling(window).var()
        elif stat == 'skew':
            results['rolling_skew'] = returns.rolling(window).skew()
        elif stat == 'kurt':
            results['rolling_kurt'] = returns.rolling(window).kurt()
        elif stat == 'min':
            results['rolling_min'] = returns.rolling(window).min()
        elif stat == 'max':
            results['rolling_max'] = returns.rolling(window).max()
        elif stat == 'median':
            results['rolling_median'] = returns.rolling(window).median()
    
    return results


def downside_deviation(returns: pd.Series, 
                      target_return: float = 0.0) -> float:
    """
    Calculate downside deviation.
    
    Args:
        returns: Return series
        target_return: Target return threshold
        
    Returns:
        Downside deviation
    """
    downside_returns = returns[returns < target_return]
    if len(downside_returns) == 0:
        return 0.0
    
    return np.sqrt(((downside_returns - target_return) ** 2).mean())


def upside_deviation(returns: pd.Series, 
                    target_return: float = 0.0) -> float:
    """
    Calculate upside deviation.
    
    Args:
        returns: Return series
        target_return: Target return threshold
        
    Returns:
        Upside deviation
    """
    upside_returns = returns[returns > target_return]
    if len(upside_returns) == 0:
        return 0.0
    
    return np.sqrt(((upside_returns - target_return) ** 2).mean())


def calculate_beta(asset_returns: pd.Series,
                  market_returns: pd.Series,
                  risk_free_rate: float = 0.02) -> float:
    """
    Calculate beta coefficient.
    
    Args:
        asset_returns: Asset return series
        market_returns: Market return series
        risk_free_rate: Risk-free rate (annualized)
        
    Returns:
        Beta coefficient
    """
    # Convert to period risk-free rate
    period_rf = risk_free_rate / TRADING_DAYS_PER_YEAR
    
    # Calculate excess returns
    asset_excess = asset_returns - period_rf
    market_excess = market_returns - period_rf
    
    # Align series
    aligned = pd.DataFrame({'asset': asset_excess, 'market': market_excess}).dropna()
    
    if len(aligned) < 2:
        return np.nan
    
    # Calculate beta
    covariance = aligned['asset'].cov(aligned['market'])
    market_variance = aligned['market'].var()
    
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
        Alpha coefficient (annualized)
    """
    # Calculate beta
    beta = calculate_beta(asset_returns, market_returns, risk_free_rate)
    
    if np.isnan(beta):
        return np.nan
    
    # Convert to period risk-free rate
    period_rf = risk_free_rate / TRADING_DAYS_PER_YEAR
    
    # Calculate excess returns
    asset_excess = asset_returns - period_rf
    market_excess = market_returns - period_rf
    
    # Align series
    aligned = pd.DataFrame({'asset': asset_excess, 'market': market_excess}).dropna()
    
    if len(aligned) < 2:
        return np.nan
    
    # Calculate alpha
    asset_excess_mean = aligned['asset'].mean()
    market_excess_mean = aligned['market'].mean()
    
    alpha = asset_excess_mean - beta * market_excess_mean
    
    # Annualize alpha
    return alpha * TRADING_DAYS_PER_YEAR


def calculate_r_squared(asset_returns: pd.Series,
                       market_returns: pd.Series) -> float:
    """
    Calculate R-squared coefficient.
    
    Args:
        asset_returns: Asset return series
        market_returns: Market return series
        
    Returns:
        R-squared coefficient
    """
    # Align series
    aligned = pd.DataFrame({'asset': asset_returns, 'market': market_returns}).dropna()
    
    if len(aligned) < 2:
        return np.nan
    
    # Calculate correlation and square it
    correlation = aligned['asset'].corr(aligned['market'])
    
    if np.isnan(correlation):
        return np.nan
    
    return correlation ** 2


def calculate_tracking_error(portfolio_returns: pd.Series,
                           benchmark_returns: pd.Series) -> float:
    """
    Calculate tracking error.
    
    Args:
        portfolio_returns: Portfolio return series
        benchmark_returns: Benchmark return series
        
    Returns:
        Tracking error (annualized)
    """
    # Calculate active returns
    active_returns = portfolio_returns - benchmark_returns
    active_returns = active_returns.dropna()
    
    if len(active_returns) == 0:
        return np.nan
    
    # Calculate tracking error
    tracking_error = active_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    
    return tracking_error


def calculate_information_ratio(portfolio_returns: pd.Series,
                              benchmark_returns: pd.Series) -> float:
    """
    Calculate information ratio.
    
    Args:
        portfolio_returns: Portfolio return series
        benchmark_returns: Benchmark return series
        
    Returns:
        Information ratio
    """
    # Calculate active returns
    active_returns = portfolio_returns - benchmark_returns
    active_returns = active_returns.dropna()
    
    if len(active_returns) == 0:
        return np.nan
    
    # Calculate information ratio
    active_mean = active_returns.mean() * TRADING_DAYS_PER_YEAR
    tracking_error = active_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    
    if tracking_error == 0:
        return np.inf if active_mean > 0 else -np.inf if active_mean < 0 else np.nan
    
    return active_mean / tracking_error


def calculate_treynor_ratio(returns: pd.Series,
                          market_returns: pd.Series,
                          risk_free_rate: float = 0.02) -> float:
    """
    Calculate Treynor ratio.
    
    Args:
        returns: Return series
        market_returns: Market return series  
        risk_free_rate: Risk-free rate (annualized)
        
    Returns:
        Treynor ratio
    """
    # Calculate beta
    beta = calculate_beta(returns, market_returns, risk_free_rate)
    
    if np.isnan(beta) or beta == 0:
        return np.nan
    
    # Calculate excess return
    excess_return = returns.mean() * TRADING_DAYS_PER_YEAR - risk_free_rate
    
    return excess_return / beta


def jensen_alpha(portfolio_returns: pd.Series,
                market_returns: pd.Series,
                risk_free_rate: float = 0.02) -> float:
    """
    Calculate Jensen's alpha.
    
    Args:
        portfolio_returns: Portfolio return series
        market_returns: Market return series
        risk_free_rate: Risk-free rate (annualized)
        
    Returns:
        Jensen's alpha
    """
    return calculate_alpha(portfolio_returns, market_returns, risk_free_rate)


@timing_decorator
def calculate_comprehensive_metrics(returns: Returns,
                                  market_returns: Optional[pd.Series] = None,
                                  benchmark_returns: Optional[pd.Series] = None,
                                  risk_free_rate: float = 0.02) -> pd.DataFrame:
    """
    Calculate comprehensive set of financial metrics.
    
    Args:
        returns: DataFrame with return data
        market_returns: Market return series for beta calculations
        benchmark_returns: Benchmark returns for tracking metrics
        risk_free_rate: Risk-free rate (annualized)
        
    Returns:
        DataFrame with comprehensive metrics
    """
    metrics = {}
    
    for column in returns.columns:
        series = returns[column].dropna()
        
        if len(series) == 0:
            continue
        
        # Basic statistics
        basic_stats = calculate_return_statistics(returns[[column]]).loc[column]
        metrics[column] = basic_stats.to_dict()
        
        # Market-based metrics
        if market_returns is not None:
            aligned_market = market_returns.reindex(series.index).dropna()
            if len(aligned_market) > 0:
                metrics[column]['beta'] = calculate_beta(series, aligned_market, risk_free_rate)
                metrics[column]['alpha'] = calculate_alpha(series, aligned_market, risk_free_rate)
                metrics[column]['r_squared'] = calculate_r_squared(series, aligned_market)
                metrics[column]['treynor_ratio'] = calculate_treynor_ratio(series, aligned_market, risk_free_rate)
        
        # Benchmark-based metrics
        if benchmark_returns is not None:
            aligned_benchmark = benchmark_returns.reindex(series.index).dropna()
            if len(aligned_benchmark) > 0:
                metrics[column]['tracking_error'] = calculate_tracking_error(series, aligned_benchmark)
                metrics[column]['information_ratio'] = calculate_information_ratio(series, aligned_benchmark)
    
    return pd.DataFrame(metrics).T


def portfolio_return_attribution(portfolio_returns: pd.Series,
                                factor_returns: pd.DataFrame,
                                factor_loadings: Optional[pd.Series] = None) -> Dict[str, float]:
    """
    Perform return attribution analysis.
    
    Args:
        portfolio_returns: Portfolio return series
        factor_returns: DataFrame with factor returns
        factor_loadings: Factor loadings (estimated if None)
        
    Returns:
        Dictionary with attribution results
    """
    # Align data
    aligned_data = pd.concat([portfolio_returns, factor_returns], axis=1).dropna()
    
    if len(aligned_data) < 10:
        raise RiskCalculationError("Insufficient data for attribution analysis")
    
    portfolio_col = aligned_data.columns[0]
    factor_cols = aligned_data.columns[1:]
    
    # Estimate factor loadings if not provided
    if factor_loadings is None:
        from sklearn.linear_model import LinearRegression
        
        X = aligned_data[factor_cols].values
        y = aligned_data[portfolio_col].values
        
        model = LinearRegression(fit_intercept=True)
        model.fit(X, y)
        
        factor_loadings = pd.Series(model.coef_, index=factor_cols)
        alpha = model.intercept_
    else:
        alpha = 0.0
    
    # Calculate attribution
    factor_contributions = {}
    
    for factor in factor_cols:
        loading = factor_loadings[factor]
        factor_return = aligned_data[factor].mean() * TRADING_DAYS_PER_YEAR
        contribution = loading * factor_return
        factor_contributions[factor] = contribution
    
    # Selection effect (alpha)
    factor_contributions['alpha'] = alpha * TRADING_DAYS_PER_YEAR
    
    return factor_contributions
