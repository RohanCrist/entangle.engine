"""Sharpe ratio and related risk-adjusted return metrics."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any
from scipy import stats

from ...core.types import Returns, Prices
from ...core.constants import TRADING_DAYS_PER_YEAR
from ...core.exceptions import RiskCalculationError, InvalidParameterError
from ...core.utils import validate_input, timing_decorator


@validate_input
def calculate_sharpe_ratio(returns: Union[pd.Series, pd.DataFrame],
                          risk_free_rate: float = 0.02,
                          periods_per_year: int = TRADING_DAYS_PER_YEAR) -> Union[float, pd.Series]:
    """
    Calculate Sharpe ratio.
    
    Args:
        returns: Return data
        risk_free_rate: Risk-free rate (annualized)
        periods_per_year: Number of periods per year
        
    Returns:
        Sharpe ratio value(s)
    """
    if returns.empty:
        raise InvalidParameterError("Returns data cannot be empty")
    
    # Convert risk-free rate to period rate
    period_rf_rate = risk_free_rate / periods_per_year
    
    # Calculate excess returns
    excess_returns = returns - period_rf_rate
    
    # Calculate Sharpe ratio
    if isinstance(returns, pd.DataFrame):
        sharpe_ratios = {}
        for column in returns.columns:
            series = excess_returns[column].dropna()
            if len(series) == 0 or series.std() == 0:
                sharpe_ratios[column] = np.nan
            else:
                sharpe_ratios[column] = series.mean() / series.std() * np.sqrt(periods_per_year)
        
        return pd.Series(sharpe_ratios)
    else:
        clean_returns = excess_returns.dropna()
        if len(clean_returns) == 0 or clean_returns.std() == 0:
            return np.nan
        
        return clean_returns.mean() / clean_returns.std() * np.sqrt(periods_per_year)


@validate_input
def calculate_sortino_ratio(returns: Union[pd.Series, pd.DataFrame],
                           risk_free_rate: float = 0.02,
                           target_return: Optional[float] = None,
                           periods_per_year: int = TRADING_DAYS_PER_YEAR) -> Union[float, pd.Series]:
    """
    Calculate Sortino ratio (downside deviation version of Sharpe ratio).
    
    Args:
        returns: Return data
        risk_free_rate: Risk-free rate (annualized)
        target_return: Target return (uses risk-free rate if None)
        periods_per_year: Number of periods per year
        
    Returns:
        Sortino ratio value(s)
    """
    if returns.empty:
        raise InvalidParameterError("Returns data cannot be empty")
    
    # Use risk-free rate as target if not specified
    if target_return is None:
        target_return = risk_free_rate
    
    # Convert to period rates
    period_rf_rate = risk_free_rate / periods_per_year
    period_target_rate = target_return / periods_per_year
    
    if isinstance(returns, pd.DataFrame):
        sortino_ratios = {}
        for column in returns.columns:
            series = returns[column].dropna()
            if len(series) == 0:
                sortino_ratios[column] = np.nan
                continue
            
            # Calculate excess return and downside deviation
            excess_return = series.mean() - period_rf_rate
            downside_dev = _calculate_downside_deviation(series, period_target_rate)
            
            if downside_dev == 0:
                sortino_ratios[column] = np.inf if excess_return > 0 else -np.inf if excess_return < 0 else np.nan
            else:
                sortino_ratios[column] = excess_return / downside_dev * np.sqrt(periods_per_year)
        
        return pd.Series(sortino_ratios)
    else:
        clean_returns = returns.dropna()
        if len(clean_returns) == 0:
            return np.nan
        
        excess_return = clean_returns.mean() - period_rf_rate
        downside_dev = _calculate_downside_deviation(clean_returns, period_target_rate)
        
        if downside_dev == 0:
            return np.inf if excess_return > 0 else -np.inf if excess_return < 0 else np.nan
        
        return excess_return / downside_dev * np.sqrt(periods_per_year)


def _calculate_downside_deviation(returns: pd.Series, target_return: float) -> float:
    """Calculate downside deviation."""
    downside_returns = returns[returns < target_return]
    if len(downside_returns) == 0:
        return 0.0
    
    return np.sqrt(((downside_returns - target_return) ** 2).mean())


@validate_input
def calculate_calmar_ratio(returns: Union[pd.Series, pd.DataFrame],
                          periods_per_year: int = TRADING_DAYS_PER_YEAR) -> Union[float, pd.Series]:
    """
    Calculate Calmar ratio (annualized return / maximum drawdown).
    
    Args:
        returns: Return data
        periods_per_year: Number of periods per year
        
    Returns:
        Calmar ratio value(s)
    """
    from .drawdown import calculate_maximum_drawdown
    
    if returns.empty:
        raise InvalidParameterError("Returns data cannot be empty")
    
    # Calculate annualized returns
    annualized_returns = returns.mean() * periods_per_year
    
    # Calculate maximum drawdown
    max_drawdowns = calculate_maximum_drawdown(returns)
    
    if isinstance(returns, pd.DataFrame):
        calmar_ratios = {}
        for column in returns.columns:
            ann_ret = annualized_returns[column]
            max_dd = abs(max_drawdowns[column])
            
            if max_dd == 0:
                calmar_ratios[column] = np.inf if ann_ret > 0 else -np.inf if ann_ret < 0 else np.nan
            else:
                calmar_ratios[column] = ann_ret / max_dd
        
        return pd.Series(calmar_ratios)
    else:
        ann_ret = annualized_returns
        max_dd = abs(max_drawdowns)
        
        if max_dd == 0:
            return np.inf if ann_ret > 0 else -np.inf if ann_ret < 0 else np.nan
        
        return ann_ret / max_dd


@validate_input
def calculate_omega_ratio(returns: Union[pd.Series, pd.DataFrame],
                         threshold: float = 0.0,
                         periods_per_year: int = TRADING_DAYS_PER_YEAR) -> Union[float, pd.Series]:
    """
    Calculate Omega ratio.
    
    Args:
        returns: Return data
        threshold: Threshold return (annualized)
        periods_per_year: Number of periods per year
        
    Returns:
        Omega ratio value(s)
    """
    if returns.empty:
        raise InvalidParameterError("Returns data cannot be empty")
    
    # Convert threshold to period rate
    period_threshold = threshold / periods_per_year
    
    if isinstance(returns, pd.DataFrame):
        omega_ratios = {}
        for column in returns.columns:
            series = returns[column].dropna()
            if len(series) == 0:
                omega_ratios[column] = np.nan
                continue
            
            # Calculate gains and losses relative to threshold
            excess_returns = series - period_threshold
            gains = excess_returns[excess_returns > 0].sum()
            losses = abs(excess_returns[excess_returns < 0].sum())
            
            if losses == 0:
                omega_ratios[column] = np.inf if gains > 0 else np.nan
            else:
                omega_ratios[column] = gains / losses
        
        return pd.Series(omega_ratios)
    else:
        clean_returns = returns.dropna()
        if len(clean_returns) == 0:
            return np.nan
        
        excess_returns = clean_returns - period_threshold
        gains = excess_returns[excess_returns > 0].sum()
        losses = abs(excess_returns[excess_returns < 0].sum())
        
        if losses == 0:
            return np.inf if gains > 0 else np.nan
        
        return gains / losses


@validate_input
def calculate_information_ratio(portfolio_returns: pd.Series,
                              benchmark_returns: pd.Series,
                              periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """
    Calculate Information ratio.
    
    Args:
        portfolio_returns: Portfolio return series
        benchmark_returns: Benchmark return series
        periods_per_year: Number of periods per year
        
    Returns:
        Information ratio
    """
    # Calculate active returns
    active_returns = portfolio_returns - benchmark_returns
    active_returns = active_returns.dropna()
    
    if len(active_returns) == 0:
        return np.nan
    
    # Calculate Information ratio
    active_mean = active_returns.mean() * periods_per_year
    tracking_error = active_returns.std() * np.sqrt(periods_per_year)
    
    if tracking_error == 0:
        return np.inf if active_mean > 0 else -np.inf if active_mean < 0 else np.nan
    
    return active_mean / tracking_error


@validate_input 
def calculate_modigliani_ratio(portfolio_returns: pd.Series,
                              benchmark_returns: pd.Series,
                              risk_free_rate: float = 0.02,
                              periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """
    Calculate Modigliani-Modigliani (M²) ratio.
    
    Args:
        portfolio_returns: Portfolio return series
        benchmark_returns: Benchmark return series
        risk_free_rate: Risk-free rate (annualized)
        periods_per_year: Number of periods per year
        
    Returns:
        M² ratio
    """
    # Calculate Sharpe ratios
    port_sharpe = calculate_sharpe_ratio(portfolio_returns, risk_free_rate, periods_per_year)
    bench_sharpe = calculate_sharpe_ratio(benchmark_returns, risk_free_rate, periods_per_year)
    
    # Calculate benchmark volatility
    bench_vol = benchmark_returns.std() * np.sqrt(periods_per_year)
    
    # M² = (Sharpe_portfolio - Sharpe_benchmark) * benchmark_volatility
    return (port_sharpe - bench_sharpe) * bench_vol


@timing_decorator
def calculate_rolling_sharpe(returns: Union[pd.Series, pd.DataFrame],
                           window: int = 252,
                           risk_free_rate: float = 0.02,
                           periods_per_year: int = TRADING_DAYS_PER_YEAR) -> Union[pd.Series, pd.DataFrame]:
    """
    Calculate rolling Sharpe ratio.
    
    Args:
        returns: Return data
        window: Rolling window size
        risk_free_rate: Risk-free rate (annualized)
        periods_per_year: Number of periods per year
        
    Returns:
        Rolling Sharpe ratio
    """
    if window <= 0:
        raise InvalidParameterError("Window size must be positive")
    
    if len(returns) < window:
        raise InvalidParameterError("Data length must be at least window size")
    
    period_rf_rate = risk_free_rate / periods_per_year
    
    def rolling_sharpe_calc(x):
        if len(x) < window or x.std() == 0:
            return np.nan
        excess_ret = x - period_rf_rate
        return excess_ret.mean() / excess_ret.std() * np.sqrt(periods_per_year)
    
    if isinstance(returns, pd.DataFrame):
        rolling_sharpe = returns.rolling(window=window).apply(rolling_sharpe_calc, raw=False)
    else:
        rolling_sharpe = returns.rolling(window=window).apply(rolling_sharpe_calc, raw=False)
    
    return rolling_sharpe


@validate_input
def calculate_risk_adjusted_metrics(returns: Union[pd.Series, pd.DataFrame],
                                  benchmark_returns: Optional[pd.Series] = None,
                                  risk_free_rate: float = 0.02,
                                  periods_per_year: int = TRADING_DAYS_PER_YEAR) -> pd.DataFrame:
    """
    Calculate comprehensive risk-adjusted performance metrics.
    
    Args:
        returns: Return data
        benchmark_returns: Benchmark returns (optional)
        risk_free_rate: Risk-free rate (annualized)
        periods_per_year: Number of periods per year
        
    Returns:
        DataFrame with risk-adjusted metrics
    """
    metrics_dict = {}
    
    # Handle single series vs DataFrame
    if isinstance(returns, pd.Series):
        returns_df = returns.to_frame('series')
    else:
        returns_df = returns
    
    for column in returns_df.columns:
        series = returns_df[column].dropna()
        
        if len(series) == 0:
            continue
        
        metrics = {}
        
        # Basic metrics
        metrics['sharpe_ratio'] = calculate_sharpe_ratio(series, risk_free_rate, periods_per_year)
        metrics['sortino_ratio'] = calculate_sortino_ratio(series, risk_free_rate, periods_per_year=periods_per_year)
        metrics['calmar_ratio'] = calculate_calmar_ratio(series, periods_per_year)
        metrics['omega_ratio'] = calculate_omega_ratio(series, periods_per_year=periods_per_year)
        
        # Benchmark-relative metrics
        if benchmark_returns is not None:
            aligned_benchmark = benchmark_returns.reindex(series.index).dropna()
            if len(aligned_benchmark) > 0:
                metrics['information_ratio'] = calculate_information_ratio(
                    series, aligned_benchmark, periods_per_year
                )
                metrics['modigliani_ratio'] = calculate_modigliani_ratio(
                    series, aligned_benchmark, risk_free_rate, periods_per_year
                )
        
        # Additional risk metrics
        metrics['skewness'] = stats.skew(series)
        metrics['kurtosis'] = stats.kurtosis(series)
        
        # VaR-based Sharpe (using 5% VaR instead of standard deviation)
        var_5 = np.percentile(series, 5)
        if var_5 != 0:
            metrics['var_sharpe_ratio'] = (series.mean() * periods_per_year - risk_free_rate) / abs(var_5)
        else:
            metrics['var_sharpe_ratio'] = np.nan
        
        metrics_dict[column] = metrics
    
    return pd.DataFrame(metrics_dict).T


def sharpe_ratio_confidence_interval(returns: pd.Series,
                                   risk_free_rate: float = 0.02,
                                   confidence_level: float = 0.95,
                                   periods_per_year: int = TRADING_DAYS_PER_YEAR) -> Dict[str, float]:
    """
    Calculate confidence interval for Sharpe ratio.
    
    Args:
        returns: Return series
        risk_free_rate: Risk-free rate (annualized)
        confidence_level: Confidence level
        periods_per_year: Number of periods per year
        
    Returns:
        Dictionary with Sharpe ratio and confidence interval
    """
    clean_returns = returns.dropna()
    
    if len(clean_returns) < 30:
        raise RiskCalculationError("Insufficient data for Sharpe ratio confidence interval")
    
    # Calculate Sharpe ratio
    sharpe = calculate_sharpe_ratio(clean_returns, risk_free_rate, periods_per_year)
    
    # Calculate standard error of Sharpe ratio
    n = len(clean_returns)
    period_rf_rate = risk_free_rate / periods_per_year
    excess_returns = clean_returns - period_rf_rate
    
    # Standard error approximation
    sharpe_std_error = np.sqrt((1 + 0.5 * sharpe**2) / n) * np.sqrt(periods_per_year)
    
    # Confidence interval
    alpha = 1 - confidence_level
    z_score = stats.norm.ppf(1 - alpha/2)
    
    lower_bound = sharpe - z_score * sharpe_std_error
    upper_bound = sharpe + z_score * sharpe_std_error
    
    return {
        'sharpe_ratio': sharpe,
        'standard_error': sharpe_std_error,
        'confidence_level': confidence_level,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound
    }


@timing_decorator
def compare_sharpe_ratios(returns_dict: Dict[str, pd.Series],
                         risk_free_rate: float = 0.02,
                         periods_per_year: int = TRADING_DAYS_PER_YEAR) -> pd.DataFrame:
    """
    Compare Sharpe ratios across multiple return series.
    
    Args:
        returns_dict: Dictionary of return series with labels as keys
        risk_free_rate: Risk-free rate (annualized)
        periods_per_year: Number of periods per year
        
    Returns:
        DataFrame comparing Sharpe ratios and related metrics
    """
    comparison_results = {}
    
    for label, returns in returns_dict.items():
        try:
            clean_returns = returns.dropna()
            
            if len(clean_returns) == 0:
                comparison_results[label] = {
                    'sharpe_ratio': np.nan,
                    'sortino_ratio': np.nan,
                    'calmar_ratio': np.nan,
                    'n_observations': 0
                }
                continue
            
            # Calculate metrics
            sharpe = calculate_sharpe_ratio(clean_returns, risk_free_rate, periods_per_year)
            sortino = calculate_sortino_ratio(clean_returns, risk_free_rate, periods_per_year=periods_per_year)
            calmar = calculate_calmar_ratio(clean_returns, periods_per_year)
            
            # Additional statistics
            annual_return = clean_returns.mean() * periods_per_year
            annual_vol = clean_returns.std() * np.sqrt(periods_per_year)
            
            comparison_results[label] = {
                'sharpe_ratio': sharpe,
                'sortino_ratio': sortino,
                'calmar_ratio': calmar,
                'annual_return': annual_return,
                'annual_volatility': annual_vol,
                'n_observations': len(clean_returns)
            }
            
        except Exception as e:
            comparison_results[label] = {
                'sharpe_ratio': np.nan,
                'error': str(e)
            }
    
    return pd.DataFrame(comparison_results).T


def optimal_sharpe_portfolio_weights(returns: pd.DataFrame,
                                   risk_free_rate: float = 0.02,
                                   periods_per_year: int = TRADING_DAYS_PER_YEAR) -> Dict[str, Any]:
    """
    Calculate portfolio weights that maximize Sharpe ratio.
    
    Args:
        returns: Return data for assets
        risk_free_rate: Risk-free rate (annualized)
        periods_per_year: Number of periods per year
        
    Returns:
        Dictionary with optimal weights and metrics
    """
    from scipy.optimize import minimize
    
    # Calculate expected returns and covariance matrix
    expected_returns = returns.mean() * periods_per_year
    cov_matrix = returns.cov() * periods_per_year
    
    n_assets = len(returns.columns)
    period_rf_rate = risk_free_rate
    
    def negative_sharpe_ratio(weights):
        """Negative Sharpe ratio for minimization."""
        weights = np.array(weights)
        portfolio_return = np.sum(expected_returns.values * weights)
        portfolio_var = np.dot(weights.T, np.dot(cov_matrix.values, weights))
        portfolio_std = np.sqrt(portfolio_var)
        
        if portfolio_std == 0:
            return -np.inf
        
        sharpe = (portfolio_return - period_rf_rate) / portfolio_std
        return -sharpe  # Negative for minimization
    
    # Constraints and bounds
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}  # Weights sum to 1
    ]
    bounds = [(0, 1) for _ in range(n_assets)]  # No short selling
    
    # Initial guess
    x0 = np.ones(n_assets) / n_assets
    
    # Optimize
    result = minimize(
        negative_sharpe_ratio,
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )
    
    if not result.success:
        raise RiskCalculationError("Sharpe ratio optimization failed")
    
    optimal_weights = pd.Series(result.x, index=returns.columns)
    optimal_sharpe = -result.fun
    
    # Calculate portfolio metrics
    portfolio_return = np.sum(expected_returns.values * result.x)
    portfolio_var = np.dot(result.x.T, np.dot(cov_matrix.values, result.x))
    portfolio_vol = np.sqrt(portfolio_var)
    
    return {
        'weights': optimal_weights,
        'sharpe_ratio': optimal_sharpe,
        'expected_return': portfolio_return,
        'volatility': portfolio_vol,
        'optimization_success': result.success
    }
