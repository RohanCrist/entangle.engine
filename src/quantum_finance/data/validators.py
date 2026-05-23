"""Data validation utilities."""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Union
from datetime import datetime, date

from ..core.types import Prices, Returns, AssetInfo
from ..core.constants import MIN_HISTORICAL_DAYS, MAX_MISSING_DATA_RATIO
from ..core.exceptions import DataValidationError


def validate_price_data(prices: Prices, 
                       assets: List[str],
                       min_periods: int = MIN_HISTORICAL_DAYS) -> Dict[str, Any]:
    """
    Validate price data quality and completeness.
    
    Args:
        prices: DataFrame with price data
        assets: List of expected asset symbols
        min_periods: Minimum number of periods required
        
    Returns:
        Dictionary with validation results
        
    Raises:
        DataValidationError: If critical validation fails
    """
    validation_results = {
        'passed': True,
        'warnings': [],
        'errors': [],
        'data_quality': {}
    }
    
    # Check if data is empty
    if prices.empty:
        validation_results['errors'].append("Price data is empty")
        validation_results['passed'] = False
        return validation_results
    
    # Check expected columns
    missing_assets = set(assets) - set(prices.columns)
    if missing_assets:
        validation_results['warnings'].append(f"Missing assets: {list(missing_assets)}")
    
    extra_assets = set(prices.columns) - set(assets)
    if extra_assets:
        validation_results['warnings'].append(f"Extra assets: {list(extra_assets)}")
    
    # Check minimum periods
    if len(prices) < min_periods:
        validation_results['errors'].append(
            f"Insufficient data: {len(prices)} periods < {min_periods} required"
        )
        validation_results['passed'] = False
    
    # Check for missing data
    missing_data_ratio = prices.isnull().sum().sum() / (len(prices) * len(prices.columns))
    validation_results['data_quality']['missing_data_ratio'] = missing_data_ratio
    
    if missing_data_ratio > MAX_MISSING_DATA_RATIO:
        validation_results['errors'].append(
            f"Too much missing data: {missing_data_ratio:.2%} > {MAX_MISSING_DATA_RATIO:.2%}"
        )
        validation_results['passed'] = False
    
    # Check for negative or zero prices
    for column in prices.columns:
        non_positive = (prices[column] <= 0).sum()
        if non_positive > 0:
            validation_results['warnings'].append(
                f"Asset {column}: {non_positive} non-positive prices"
            )
    
    # Check for extreme values
    for column in prices.columns:
        series = prices[column].dropna()
        if len(series) > 0:
            q99 = series.quantile(0.99)
            q01 = series.quantile(0.01)
            
            if q99 / q01 > 1000:  # Extreme price range
                validation_results['warnings'].append(
                    f"Asset {column}: Extreme price range detected"
                )
    
    # Check date index
    if not isinstance(prices.index, pd.DatetimeIndex):
        validation_results['errors'].append("Price data must have datetime index")
        validation_results['passed'] = False
    else:
        # Check for duplicate dates
        duplicate_dates = prices.index.duplicated().sum()
        if duplicate_dates > 0:
            validation_results['warnings'].append(f"{duplicate_dates} duplicate dates found")
        
        # Check date ordering
        if not prices.index.is_monotonic_increasing:
            validation_results['warnings'].append("Dates are not in ascending order")
    
    return validation_results


def validate_return_data(returns: Returns,
                        expected_range: tuple = (-0.5, 0.5)) -> Dict[str, Any]:
    """
    Validate return data.
    
    Args:
        returns: DataFrame with return data
        expected_range: Expected range for returns (min, max)
        
    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'passed': True,
        'warnings': [],
        'errors': [],
        'statistics': {}
    }
    
    if returns.empty:
        validation_results['errors'].append("Return data is empty")
        validation_results['passed'] = False
        return validation_results
    
    for column in returns.columns:
        series = returns[column].dropna()
        
        if len(series) == 0:
            validation_results['warnings'].append(f"No valid returns for {column}")
            continue
        
        # Check for extreme returns
        min_return = series.min()
        max_return = series.max()
        
        if min_return < expected_range[0]:
            validation_results['warnings'].append(
                f"Asset {column}: Extreme negative return {min_return:.2%}"
            )
        
        if max_return > expected_range[1]:
            validation_results['warnings'].append(
                f"Asset {column}: Extreme positive return {max_return:.2%}"
            )
        
        # Check for infinite or NaN values
        inf_count = np.isinf(series).sum()
        if inf_count > 0:
            validation_results['errors'].append(f"Asset {column}: {inf_count} infinite values")
            validation_results['passed'] = False
        
        # Calculate basic statistics
        validation_results['statistics'][column] = {
            'mean': series.mean(),
            'std': series.std(),
            'min': min_return,
            'max': max_return,
            'skewness': series.skew(),
            'kurtosis': series.kurtosis()
        }
    
    return validation_results


def validate_weights(weights: Union[pd.Series, np.ndarray, List[float]],
                    assets: Optional[List[str]] = None,
                    tolerance: float = 1e-6) -> Dict[str, Any]:
    """
    Validate portfolio weights.
    
    Args:
        weights: Portfolio weights
        assets: List of asset names
        tolerance: Tolerance for weight sum validation
        
    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'passed': True,
        'warnings': [],
        'errors': []
    }
    
    # Convert to numpy array for validation
    if isinstance(weights, pd.Series):
        weight_array = weights.values
        weight_assets = weights.index.tolist()
    elif isinstance(weights, (list, np.ndarray)):
        weight_array = np.array(weights)
        weight_assets = assets or [f"Asset_{i}" for i in range(len(weight_array))]
    else:
        validation_results['errors'].append("Invalid weight type")
        validation_results['passed'] = False
        return validation_results
    
    # Check for NaN or infinite values
    if np.any(np.isnan(weight_array)):
        validation_results['errors'].append("Weights contain NaN values")
        validation_results['passed'] = False
    
    if np.any(np.isinf(weight_array)):
        validation_results['errors'].append("Weights contain infinite values")
        validation_results['passed'] = False
    
    # Check if weights sum to 1
    weight_sum = np.sum(weight_array)
    if abs(weight_sum - 1.0) > tolerance:
        validation_results['errors'].append(
            f"Weights sum to {weight_sum:.6f}, not 1.0 (tolerance: {tolerance})"
        )
        validation_results['passed'] = False
    
    # Check for negative weights (warning, not error)
    negative_weights = weight_array < 0
    if np.any(negative_weights):
        negative_assets = [weight_assets[i] for i in np.where(negative_weights)[0]]
        validation_results['warnings'].append(f"Negative weights for: {negative_assets}")
    
    # Check for zero weights
    zero_weights = np.abs(weight_array) < tolerance
    if np.any(zero_weights):
        zero_assets = [weight_assets[i] for i in np.where(zero_weights)[0]]
        validation_results['warnings'].append(f"Zero weights for: {zero_assets}")
    
    # Check for concentration (single asset > 50%)
    max_weight = np.max(weight_array)
    if max_weight > 0.5:
        max_asset = weight_assets[np.argmax(weight_array)]
        validation_results['warnings'].append(
            f"High concentration: {max_asset} has {max_weight:.2%} weight"
        )
    
    return validation_results


def validate_correlation_matrix(correlation_matrix: pd.DataFrame) -> Dict[str, Any]:
    """
    Validate correlation matrix properties.
    
    Args:
        correlation_matrix: Correlation matrix to validate
        
    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'passed': True,
        'warnings': [],
        'errors': []
    }
    
    # Check if matrix is square
    if correlation_matrix.shape[0] != correlation_matrix.shape[1]:
        validation_results['errors'].append("Correlation matrix is not square")
        validation_results['passed'] = False
        return validation_results
    
    # Check diagonal elements (should be 1)
    diagonal = np.diag(correlation_matrix.values)
    if not np.allclose(diagonal, 1.0, atol=1e-6):
        validation_results['warnings'].append("Diagonal elements are not exactly 1")
    
    # Check symmetry
    if not np.allclose(correlation_matrix.values, correlation_matrix.values.T, atol=1e-6):
        validation_results['errors'].append("Correlation matrix is not symmetric")
        validation_results['passed'] = False
    
    # Check for values outside [-1, 1]
    min_val = correlation_matrix.values.min()
    max_val = correlation_matrix.values.max()
    
    if min_val < -1.0 or max_val > 1.0:
        validation_results['errors'].append(
            f"Correlation values outside [-1, 1]: [{min_val:.3f}, {max_val:.3f}]"
        )
        validation_results['passed'] = False
    
    # Check for NaN or infinite values
    if correlation_matrix.isnull().any().any():
        validation_results['warnings'].append("Correlation matrix contains NaN values")
    
    if np.isinf(correlation_matrix.values).any():
        validation_results['errors'].append("Correlation matrix contains infinite values")
        validation_results['passed'] = False
    
    # Check positive semi-definiteness
    try:
        eigenvalues = np.linalg.eigvals(correlation_matrix.values)
        if np.any(eigenvalues < -1e-8):  # Small tolerance for numerical errors
            validation_results['warnings'].append("Correlation matrix is not positive semi-definite")
    except np.linalg.LinAlgError:
        validation_results['warnings'].append("Could not compute eigenvalues")
    
    return validation_results


def validate_date_range(start_date: Union[str, date, datetime],
                       end_date: Union[str, date, datetime],
                       min_days: int = 1) -> Dict[str, Any]:
    """
    Validate date range parameters.
    
    Args:
        start_date: Start date
        end_date: End date
        min_days: Minimum number of days required
        
    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'passed': True,
        'warnings': [],
        'errors': []
    }
    
    try:
        # Convert to datetime objects
        if isinstance(start_date, str):
            start_dt = pd.to_datetime(start_date)
        else:
            start_dt = pd.to_datetime(start_date)
        
        if isinstance(end_date, str):
            end_dt = pd.to_datetime(end_date)
        else:
            end_dt = pd.to_datetime(end_date)
        
        # Check order
        if start_dt >= end_dt:
            validation_results['errors'].append("Start date must be before end date")
            validation_results['passed'] = False
            return validation_results
        
        # Check minimum duration
        duration = (end_dt - start_dt).days
        if duration < min_days:
            validation_results['errors'].append(
                f"Date range too short: {duration} days < {min_days} required"
            )
            validation_results['passed'] = False
        
        # Check for future dates
        today = pd.Timestamp.now()
        if end_dt > today:
            validation_results['warnings'].append("End date is in the future")
        
        # Check for very old dates
        if start_dt < pd.Timestamp('1900-01-01'):
            validation_results['warnings'].append("Start date is very old (before 1900)")
        
    except Exception as e:
        validation_results['errors'].append(f"Date parsing error: {str(e)}")
        validation_results['passed'] = False
    
    return validation_results
