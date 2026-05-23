"""Drawdown analysis and maximum drawdown calculations."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any, Tuple
from datetime import datetime, timedelta

from ...core.types import Returns, Prices
from ...core.constants import TRADING_DAYS_PER_YEAR
from ...core.exceptions import RiskCalculationError, InvalidParameterError
from ...core.utils import validate_input, timing_decorator


@validate_input
def calculate_drawdowns(returns: Union[Returns, Prices],
                       is_prices: bool = False) -> pd.DataFrame:
    """
    Calculate drawdowns from returns or prices.
    
    Args:
        returns: Return data or price data
        is_prices: True if input is prices, False if returns
        
    Returns:
        DataFrame with drawdown data
    """
    if returns.empty:
        raise InvalidParameterError("Data cannot be empty")
    
    if is_prices:
        # Use prices directly
        cumulative_values = returns.copy()
    else:
        # Calculate cumulative returns from return data
        cumulative_values = (1 + returns).cumprod()
    
    # Calculate running maximum (peak values)
    running_max = cumulative_values.expanding().max()
    
    # Calculate drawdowns
    drawdowns = (cumulative_values - running_max) / running_max
    
    return drawdowns


@validate_input
def calculate_maximum_drawdown(returns: Union[Returns, Prices],
                             is_prices: bool = False) -> Union[pd.Series, float]:
    """
    Calculate maximum drawdown.
    
    Args:
        returns: Return data or price data
        is_prices: True if input is prices, False if returns
        
    Returns:
        Maximum drawdown value(s)
    """
    drawdowns = calculate_drawdowns(returns, is_prices)
    
    if isinstance(drawdowns, pd.DataFrame):
        return drawdowns.min()
    else:
        return drawdowns.min()


@validate_input
def calculate_drawdown_statistics(returns: Union[Returns, Prices],
                                is_prices: bool = False) -> pd.DataFrame:
    """
    Calculate comprehensive drawdown statistics.
    
    Args:
        returns: Return data or price data
        is_prices: True if input is prices, False if returns
        
    Returns:
        DataFrame with drawdown statistics
    """
    if returns.empty:
        raise InvalidParameterError("Data cannot be empty")
    
    drawdowns = calculate_drawdowns(returns, is_prices)
    
    if is_prices:
        cumulative_values = returns.copy()
    else:
        cumulative_values = (1 + returns).cumprod()
    
    stats_dict = {}
    
    for column in drawdowns.columns:
        dd_series = drawdowns[column]
        values_series = cumulative_values[column]
        
        # Basic drawdown statistics
        max_drawdown = dd_series.min()
        avg_drawdown = dd_series[dd_series < 0].mean() if (dd_series < 0).any() else 0
        
        # Drawdown periods analysis
        dd_periods = _identify_drawdown_periods(dd_series)
        
        if dd_periods:
            durations = [period['duration'] for period in dd_periods]
            depths = [period['depth'] for period in dd_periods]
            
            avg_duration = np.mean(durations)
            max_duration = np.max(durations)
            avg_depth = np.mean(depths)
            
            # Recovery statistics
            recoveries = [period['recovery_days'] for period in dd_periods if period['recovery_days'] is not None]
            if recoveries:
                avg_recovery = np.mean(recoveries)
                max_recovery = np.max(recoveries)
            else:
                avg_recovery = np.nan
                max_recovery = np.nan
            
            # Underwater periods (percentage of time in drawdown)
            underwater_periods = (dd_series < 0).sum()
            underwater_percentage = underwater_periods / len(dd_series)
            
        else:
            avg_duration = 0
            max_duration = 0
            avg_depth = 0
            avg_recovery = np.nan
            max_recovery = np.nan
            underwater_percentage = 0
        
        # Calmar ratio (if we have returns data)
        if not is_prices and len(returns) > 0:
            annual_return = returns[column].mean() * TRADING_DAYS_PER_YEAR
            calmar_ratio = annual_return / abs(max_drawdown) if max_drawdown != 0 else np.inf
        else:
            calmar_ratio = np.nan
        
        stats_dict[column] = {
            'max_drawdown': max_drawdown,
            'avg_drawdown': avg_drawdown,
            'num_drawdown_periods': len(dd_periods),
            'avg_drawdown_duration': avg_duration,
            'max_drawdown_duration': max_duration,
            'avg_drawdown_depth': avg_depth,
            'avg_recovery_time': avg_recovery,
            'max_recovery_time': max_recovery,
            'underwater_percentage': underwater_percentage,
            'calmar_ratio': calmar_ratio
        }
    
    return pd.DataFrame(stats_dict).T


def _identify_drawdown_periods(drawdown_series: pd.Series) -> List[Dict[str, Any]]:
    """
    Identify individual drawdown periods.
    
    Args:
        drawdown_series: Series of drawdown values
        
    Returns:
        List of dictionaries with drawdown period information
    """
    periods = []
    in_drawdown = False
    start_idx = None
    min_drawdown = 0
    min_idx = None
    
    for i, dd in enumerate(drawdown_series):
        if dd < 0 and not in_drawdown:
            # Start of new drawdown
            in_drawdown = True
            start_idx = i
            min_drawdown = dd
            min_idx = i
            
        elif dd < 0 and in_drawdown:
            # Continue drawdown
            if dd < min_drawdown:
                min_drawdown = dd
                min_idx = i
                
        elif dd >= 0 and in_drawdown:
            # End of drawdown (recovery)
            end_idx = i
            duration = end_idx - start_idx
            
            # Recovery time (time from trough to recovery)
            recovery_days = end_idx - min_idx if min_idx is not None else None
            
            periods.append({
                'start_date': drawdown_series.index[start_idx],
                'end_date': drawdown_series.index[end_idx],
                'trough_date': drawdown_series.index[min_idx] if min_idx is not None else None,
                'duration': duration,
                'depth': min_drawdown,
                'recovery_days': recovery_days
            })
            
            in_drawdown = False
            start_idx = None
            min_drawdown = 0
            min_idx = None
    
    # Handle case where series ends in drawdown
    if in_drawdown and start_idx is not None:
        duration = len(drawdown_series) - start_idx
        periods.append({
            'start_date': drawdown_series.index[start_idx],
            'end_date': drawdown_series.index[-1],
            'trough_date': drawdown_series.index[min_idx] if min_idx is not None else None,
            'duration': duration,
            'depth': min_drawdown,
            'recovery_days': None  # Still in drawdown
        })
    
    return periods


@validate_input
def calculate_conditional_drawdown_risk(returns: Union[Returns, Prices],
                                      confidence_level: float = 0.95,
                                      is_prices: bool = False) -> Union[pd.Series, float]:
    """
    Calculate Conditional Drawdown at Risk (CDaR).
    
    Args:
        returns: Return data or price data
        confidence_level: Confidence level
        is_prices: True if input is prices, False if returns
        
    Returns:
        CDaR value(s)
    """
    if not 0 < confidence_level < 1:
        raise InvalidParameterError("Confidence level must be between 0 and 1")
    
    drawdowns = calculate_drawdowns(returns, is_prices)
    
    # CDaR is the average of worst (1-confidence_level) proportion of drawdowns
    alpha = 1 - confidence_level
    
    if isinstance(drawdowns, pd.DataFrame):
        cdar_results = {}
        for column in drawdowns.columns:
            dd_series = drawdowns[column]
            # Sort drawdowns from worst to best
            sorted_dd = dd_series.sort_values()
            # Take worst alpha proportion
            n_worst = max(1, int(alpha * len(sorted_dd)))
            worst_drawdowns = sorted_dd.head(n_worst)
            cdar_results[column] = worst_drawdowns.mean()
        
        return pd.Series(cdar_results)
    else:
        sorted_dd = drawdowns.sort_values()
        n_worst = max(1, int(alpha * len(sorted_dd)))
        worst_drawdowns = sorted_dd.head(n_worst)
        return worst_drawdowns.mean()


@timing_decorator
def analyze_drawdown_periods(returns: Union[Returns, Prices],
                           is_prices: bool = False,
                           min_duration: int = 5) -> pd.DataFrame:
    """
    Analyze individual drawdown periods in detail.
    
    Args:
        returns: Return data or price data
        is_prices: True if input is prices, False if returns
        min_duration: Minimum duration to consider a drawdown period
        
    Returns:
        DataFrame with detailed drawdown period analysis
    """
    drawdowns = calculate_drawdowns(returns, is_prices)
    
    if isinstance(drawdowns, pd.Series):
        # Convert to DataFrame for consistent processing
        drawdowns = drawdowns.to_frame('series')
    
    all_periods = []
    
    for column in drawdowns.columns:
        dd_series = drawdowns[column]
        periods = _identify_drawdown_periods(dd_series)
        
        for period in periods:
            if period['duration'] >= min_duration:
                period_info = {
                    'asset': column,
                    'start_date': period['start_date'],
                    'end_date': period['end_date'],
                    'trough_date': period['trough_date'],
                    'duration_days': period['duration'],
                    'depth': period['depth'],
                    'recovery_days': period['recovery_days']
                }
                
                # Calculate additional metrics
                if period['recovery_days'] is not None:
                    period_info['total_period_days'] = period['duration'] + period['recovery_days']
                    period_info['recovery_ratio'] = period['recovery_days'] / period['duration']
                else:
                    period_info['total_period_days'] = period['duration']
                    period_info['recovery_ratio'] = np.nan
                
                all_periods.append(period_info)
    
    if not all_periods:
        # Return empty DataFrame with correct columns
        return pd.DataFrame(columns=[
            'asset', 'start_date', 'end_date', 'trough_date', 
            'duration_days', 'depth', 'recovery_days', 
            'total_period_days', 'recovery_ratio'
        ])
    
    periods_df = pd.DataFrame(all_periods)
    
    # Sort by depth (worst first)
    periods_df = periods_df.sort_values('depth').reset_index(drop=True)
    
    return periods_df


def calculate_pain_index(returns: Union[Returns, Prices],
                        is_prices: bool = False) -> Union[pd.Series, float]:
    """
    Calculate Pain Index (average drawdown over entire period).
    
    Args:
        returns: Return data or price data
        is_prices: True if input is prices, False if returns
        
    Returns:
        Pain Index value(s)
    """
    drawdowns = calculate_drawdowns(returns, is_prices)
    
    # Pain Index is the mean of absolute drawdowns
    if isinstance(drawdowns, pd.DataFrame):
        return drawdowns.abs().mean()
    else:
        return drawdowns.abs().mean()


def calculate_ulcer_index(returns: Union[Returns, Prices],
                         is_prices: bool = False) -> Union[pd.Series, float]:
    """
    Calculate Ulcer Index (RMS of drawdowns).
    
    Args:
        returns: Return data or price data
        is_prices: True if input is prices, False if returns
        
    Returns:
        Ulcer Index value(s)
    """
    drawdowns = calculate_drawdowns(returns, is_prices)
    
    # Ulcer Index is the square root of mean squared drawdowns
    if isinstance(drawdowns, pd.DataFrame):
        return np.sqrt((drawdowns ** 2).mean())
    else:
        return np.sqrt((drawdowns ** 2).mean())


def calculate_martin_ratio(returns: Returns,
                          risk_free_rate: float = 0.02) -> Union[pd.Series, float]:
    """
    Calculate Martin Ratio (excess return / Ulcer Index).
    
    Args:
        returns: Return data
        risk_free_rate: Risk-free rate (annualized)
        
    Returns:
        Martin Ratio value(s)
    """
    # Calculate excess returns
    period_rf_rate = risk_free_rate / TRADING_DAYS_PER_YEAR
    excess_returns = returns - period_rf_rate
    
    # Calculate annualized excess return
    annualized_excess_return = excess_returns.mean() * TRADING_DAYS_PER_YEAR
    
    # Calculate Ulcer Index
    ulcer_index = calculate_ulcer_index(returns)
    
    # Martin Ratio
    if isinstance(returns, pd.DataFrame):
        martin_ratios = {}
        for column in returns.columns:
            ui = ulcer_index[column] if isinstance(ulcer_index, pd.Series) else ulcer_index
            aer = annualized_excess_return[column] if isinstance(annualized_excess_return, pd.Series) else annualized_excess_return
            
            if ui != 0:
                martin_ratios[column] = aer / ui
            else:
                martin_ratios[column] = np.inf if aer > 0 else -np.inf if aer < 0 else np.nan
        
        return pd.Series(martin_ratios)
    else:
        if ulcer_index != 0:
            return annualized_excess_return / ulcer_index
        else:
            return np.inf if annualized_excess_return > 0 else -np.inf if annualized_excess_return < 0 else np.nan


@timing_decorator
def rolling_drawdown_analysis(returns: Union[Returns, Prices],
                            window: int = 252,
                            is_prices: bool = False) -> Dict[str, pd.DataFrame]:
    """
    Calculate rolling drawdown metrics.
    
    Args:
        returns: Return data or price data
        window: Rolling window size
        is_prices: True if input is prices, False if returns
        
    Returns:
        Dictionary with rolling drawdown metrics
    """
    if window <= 0:
        raise InvalidParameterError("Window size must be positive")
    
    if len(returns) < window:
        raise InvalidParameterError("Data length must be at least window size")
    
    results = {
        'max_drawdown': pd.DataFrame(index=returns.index[window-1:], columns=returns.columns),
        'avg_drawdown': pd.DataFrame(index=returns.index[window-1:], columns=returns.columns),
        'pain_index': pd.DataFrame(index=returns.index[window-1:], columns=returns.columns),
        'ulcer_index': pd.DataFrame(index=returns.index[window-1:], columns=returns.columns)
    }
    
    for i in range(window, len(returns) + 1):
        window_data = returns.iloc[i-window:i]
        window_drawdowns = calculate_drawdowns(window_data, is_prices)
        
        # Calculate metrics for this window
        max_dd = window_drawdowns.min()
        avg_dd = window_drawdowns[window_drawdowns < 0].mean()
        pain_idx = window_drawdowns.abs().mean()
        ulcer_idx = np.sqrt((window_drawdowns ** 2).mean())
        
        # Store results
        date = returns.index[i-1]
        results['max_drawdown'].loc[date] = max_dd
        results['avg_drawdown'].loc[date] = avg_dd.fillna(0)  # Fill NaN with 0 for no drawdowns
        results['pain_index'].loc[date] = pain_idx
        results['ulcer_index'].loc[date] = ulcer_idx
    
    return results


def compare_drawdown_metrics(returns_dict: Dict[str, Union[Returns, Prices]],
                           is_prices: bool = False) -> pd.DataFrame:
    """
    Compare drawdown metrics across multiple return series.
    
    Args:
        returns_dict: Dictionary of return series with labels as keys
        is_prices: True if inputs are prices, False if returns
        
    Returns:
        DataFrame comparing drawdown metrics
    """
    comparison_results = {}
    
    for label, returns in returns_dict.items():
        try:
            stats = calculate_drawdown_statistics(returns, is_prices)
            
            if isinstance(stats, pd.DataFrame) and len(stats) == 1:
                # Single series
                comparison_results[label] = stats.iloc[0]
            elif isinstance(stats, pd.Series):
                comparison_results[label] = stats
            else:
                # Multiple series - take mean or create composite metric
                comparison_results[label] = stats.mean()
                
        except Exception as e:
            # Handle errors gracefully
            comparison_results[label] = pd.Series({
                'max_drawdown': np.nan,
                'avg_drawdown': np.nan,
                'error': str(e)
            })
    
    return pd.DataFrame(comparison_results).T
