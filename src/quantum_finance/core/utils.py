"""Utility functions for quantum finance package."""

import time
import functools
import hashlib
import json
import pickle
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union, Tuple
import pandas as pd
import numpy as np
from contextlib import contextmanager
import warnings

from .constants import TRADING_DAYS_PER_YEAR, EPSILON
from .exceptions import InvalidParameterError


def timing_decorator(func: Callable) -> Callable:
    """Decorator to measure function execution time."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Store timing info as function attribute
        if not hasattr(wrapper, 'execution_times'):
            wrapper.execution_times = []
        wrapper.execution_times.append(execution_time)
        wrapper.last_execution_time = execution_time
        
        return result
    return wrapper


def retry_on_failure(max_retries: int = 3, delay: float = 1.0, backoff: float = 2.0):
    """Decorator to retry function on failure with exponential backoff."""
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            current_delay = delay
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries:
                        time.sleep(current_delay)
                        current_delay *= backoff
                    else:
                        raise last_exception
            
            return None
        return wrapper
    return decorator


def validate_input(func: Callable) -> Callable:
    """Decorator to validate function inputs."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        # Basic validation - can be extended based on needs
        for arg in args:
            if isinstance(arg, (pd.DataFrame, pd.Series)) and arg.empty:
                raise InvalidParameterError("Input data cannot be empty")
            if isinstance(arg, (list, tuple)) and len(arg) == 0:
                raise InvalidParameterError("Input list cannot be empty")
        
        return func(*args, **kwargs)
    return wrapper


def handle_warnings(func: Callable) -> Callable:
    """Decorator to handle warnings in functions."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            warnings.simplefilter("ignore", UserWarning)
            return func(*args, **kwargs)
    return wrapper


@contextmanager
def suppress_warnings():
    """Context manager to suppress warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def ensure_directory(path: Union[str, Path]) -> Path:
    """Ensure directory exists, create if it doesn't."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning default if denominator is zero."""
    if abs(denominator) < EPSILON:
        return default
    return numerator / denominator


def normalize_weights(weights: Union[np.ndarray, pd.Series, List[float]]) -> np.ndarray:
    """Normalize weights to sum to 1."""
    weights_array = np.array(weights)
    total = np.sum(weights_array)
    
    if abs(total) < EPSILON:
        # If all weights are zero, return equal weights
        return np.ones(len(weights_array)) / len(weights_array)
    
    return weights_array / total


def annualize_return(returns: float, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualize a return."""
    return (1 + returns) ** periods_per_year - 1


def annualize_volatility(volatility: float, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualize volatility."""
    return volatility * np.sqrt(periods_per_year)


def calculate_returns(prices: pd.DataFrame, method: str = "log") -> pd.DataFrame:
    """
    Calculate returns from prices.
    
    Args:
        prices: DataFrame with prices
        method: 'log' for log returns, 'simple' for simple returns
        
    Returns:
        DataFrame with returns
    """
    if method == "log":
        return np.log(prices / prices.shift(1)).dropna()
    elif method == "simple":
        return prices.pct_change().dropna()
    else:
        raise ValueError("method must be 'log' or 'simple'")


def calculate_portfolio_returns(returns: pd.DataFrame, weights: pd.Series) -> pd.Series:
    """Calculate portfolio returns given individual asset returns and weights."""
    # Align weights with returns columns
    aligned_weights = weights.reindex(returns.columns).fillna(0)
    
    # Normalize weights
    aligned_weights = aligned_weights / aligned_weights.sum()
    
    return returns.dot(aligned_weights)


def calculate_rolling_metrics(
    data: pd.Series, 
    window: int, 
    metrics: List[str] = ['mean', 'std', 'min', 'max']
) -> pd.DataFrame:
    """Calculate rolling metrics for a time series."""
    result = pd.DataFrame(index=data.index)
    
    for metric in metrics:
        if metric == 'mean':
            result[f'rolling_{metric}_{window}'] = data.rolling(window).mean()
        elif metric == 'std':
            result[f'rolling_{metric}_{window}'] = data.rolling(window).std()
        elif metric == 'min':
            result[f'rolling_{metric}_{window}'] = data.rolling(window).min()
        elif metric == 'max':
            result[f'rolling_{metric}_{window}'] = data.rolling(window).max()
        elif metric == 'skew':
            result[f'rolling_{metric}_{window}'] = data.rolling(window).skew()
        elif metric == 'kurt':
            result[f'rolling_{metric}_{window}'] = data.rolling(window).kurt()
    
    return result


def generate_hash(data: Any) -> str:
    """Generate MD5 hash for any data object."""
    if isinstance(data, (pd.DataFrame, pd.Series)):
        data_str = data.to_string()
    elif isinstance(data, dict):
        data_str = json.dumps(data, sort_keys=True)
    elif isinstance(data, (list, tuple)):
        data_str = str(sorted(data) if all(isinstance(x, (int, float, str)) for x in data) else data)
    else:
        data_str = str(data)
    
    return hashlib.md5(data_str.encode()).hexdigest()


def save_object(obj: Any, filepath: Union[str, Path]) -> None:
    """Save object to pickle file."""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    with open(filepath, 'wb') as f:
        pickle.dump(obj, f)


def load_object(filepath: Union[str, Path]) -> Any:
    """Load object from pickle file."""
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")
    
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def format_currency(amount: float, currency: str = "USD") -> str:
    """Format amount as currency string."""
    if currency == "USD":
        return f"${amount:,.2f}"
    elif currency == "EUR":
        return f"€{amount:,.2f}"
    elif currency == "GBP":
        return f"£{amount:,.2f}"
    else:
        return f"{amount:,.2f} {currency}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format value as percentage string."""
    return f"{value * 100:.{decimals}f}%"


def format_large_number(value: float) -> str:
    """Format large numbers with appropriate suffixes."""
    if abs(value) >= 1e12:
        return f"{value / 1e12:.2f}T"
    elif abs(value) >= 1e9:
        return f"{value / 1e9:.2f}B"
    elif abs(value) >= 1e6:
        return f"{value / 1e6:.2f}M"
    elif abs(value) >= 1e3:
        return f"{value / 1e3:.2f}K"
    else:
        return f"{value:.2f}"


def business_days_between(start_date: date, end_date: date) -> int:
    """Calculate number of business days between two dates."""
    return len(pd.bdate_range(start_date, end_date))


def add_business_days(start_date: date, days: int) -> date:
    """Add business days to a date."""
    business_dates = pd.bdate_range(start_date, periods=days + 1)
    return business_dates[-1].date()


def get_latest_business_day(reference_date: Optional[date] = None) -> date:
    """Get the latest business day on or before the reference date."""
    if reference_date is None:
        reference_date = date.today()
    
    # Go back until we find a business day
    while reference_date.weekday() >= 5:  # Saturday = 5, Sunday = 6
        reference_date -= timedelta(days=1)
    
    return reference_date


def validate_date_range(start_date: date, end_date: date, min_days: int = 1) -> None:
    """Validate that date range is valid and sufficient."""
    if start_date >= end_date:
        raise InvalidParameterError("start_date must be before end_date")
    
    days_diff = (end_date - start_date).days
    if days_diff < min_days:
        raise InvalidParameterError(f"Date range must be at least {min_days} days")


def clean_dataframe(
    df: pd.DataFrame, 
    drop_na: bool = True, 
    fill_method: Optional[str] = None,
    remove_outliers: bool = False,
    outlier_threshold: float = 5.0
) -> pd.DataFrame:
    """Clean DataFrame by handling missing values and outliers."""
    df_clean = df.copy()
    
    # Handle missing values
    if drop_na:
        df_clean = df_clean.dropna()
    elif fill_method:
        if fill_method == 'forward':
            df_clean = df_clean.fillna(method='ffill')
        elif fill_method == 'backward':
            df_clean = df_clean.fillna(method='bfill')
        elif fill_method == 'mean':
            df_clean = df_clean.fillna(df_clean.mean())
        elif fill_method == 'median':
            df_clean = df_clean.fillna(df_clean.median())
    
    # Remove outliers
    if remove_outliers:
        for column in df_clean.select_dtypes(include=[np.number]).columns:
            mean = df_clean[column].mean()
            std = df_clean[column].std()
            
            # Remove values beyond threshold standard deviations
            mask = np.abs((df_clean[column] - mean) / std) < outlier_threshold
            df_clean = df_clean[mask]
    
    return df_clean


def memory_usage_mb() -> float:
    """Get current memory usage in MB."""
    import psutil
    import os
    
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024


@contextmanager
def temporary_seed(seed: int):
    """Context manager to temporarily set numpy random seed."""
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def chunked_processing(
    data: List[Any], 
    func: Callable, 
    chunk_size: int = 1000
) -> List[Any]:
    """Process data in chunks to manage memory usage."""
    results = []
    
    for i in range(0, len(data), chunk_size):
        chunk = data[i:i + chunk_size]
        chunk_result = func(chunk)
        results.extend(chunk_result if isinstance(chunk_result, list) else [chunk_result])
    
    return results


def get_system_info() -> Dict[str, Any]:
    """Get system information."""
    import platform
    import psutil
    
    return {
        'platform': platform.platform(),
        'python_version': platform.python_version(),
        'cpu_count': psutil.cpu_count(),
        'memory_total_gb': psutil.virtual_memory().total / (1024**3),
        'memory_available_gb': psutil.virtual_memory().available / (1024**3),
    }
