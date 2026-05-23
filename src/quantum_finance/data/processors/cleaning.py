"""Data cleaning and preprocessing utilities."""

import pandas as pd
import numpy as np
from typing import Union, Optional, List, Dict, Any
from scipy import stats

from ...core.types import Prices, Returns
from ...core.constants import MAX_MISSING_DATA_RATIO, OUTLIER_THRESHOLD_STDEV
from ...core.exceptions import DataValidationError


def remove_outliers(data: pd.DataFrame,
                   method: str = "zscore",
                   threshold: float = OUTLIER_THRESHOLD_STDEV,
                   columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Remove outliers from data.
    
    Args:
        data: DataFrame with data
        method: Outlier detection method ('zscore', 'iqr', 'isolation')
        threshold: Threshold for outlier detection
        columns: Specific columns to clean (None for all)
        
    Returns:
        DataFrame with outliers removed
    """
    cleaned_data = data.copy()
    
    if columns is None:
        columns = data.select_dtypes(include=[np.number]).columns.tolist()
    
    for column in columns:
        if column not in data.columns:
            continue
            
        series = data[column].dropna()
        
        if len(series) == 0:
            continue
        
        if method == "zscore":
            z_scores = np.abs(stats.zscore(series))
            outliers = z_scores > threshold
            
        elif method == "iqr":
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            outliers = (series < lower_bound) | (series > upper_bound)
            
        elif method == "isolation":
            from sklearn.ensemble import IsolationForest
            iso_forest = IsolationForest(contamination=0.1, random_state=42)
            outliers = iso_forest.fit_predict(series.values.reshape(-1, 1)) == -1
            
        else:
            raise ValueError("method must be 'zscore', 'iqr', or 'isolation'")
        
        # Remove outliers
        cleaned_data.loc[series.index[outliers], column] = np.nan
    
    return cleaned_data


def handle_missing_data(data: pd.DataFrame,
                       method: str = "forward_fill",
                       limit: Optional[int] = 5,
                       threshold: Optional[float] = None) -> pd.DataFrame:
    """
    Handle missing data in DataFrame.
    
    Args:
        data: DataFrame with potentially missing data
        method: Method to handle missing data
        limit: Maximum number of consecutive NaNs to fill
        threshold: Maximum ratio of missing data allowed per column
        
    Returns:
        DataFrame with missing data handled
    """
    cleaned_data = data.copy()
    
    # Check missing data ratio
    if threshold is not None:
        missing_ratios = cleaned_data.isnull().sum() / len(cleaned_data)
        columns_to_drop = missing_ratios[missing_ratios > threshold].index
        cleaned_data = cleaned_data.drop(columns=columns_to_drop)
    
    if method == "forward_fill":
        cleaned_data = cleaned_data.fillna(method='ffill', limit=limit)
        
    elif method == "backward_fill":
        cleaned_data = cleaned_data.fillna(method='bfill', limit=limit)
        
    elif method == "interpolate":
        cleaned_data = cleaned_data.interpolate(method='linear', limit=limit)
        
    elif method == "mean":
        for column in cleaned_data.select_dtypes(include=[np.number]).columns:
            mean_value = cleaned_data[column].mean()
            cleaned_data[column] = cleaned_data[column].fillna(mean_value)
            
    elif method == "median":
        for column in cleaned_data.select_dtypes(include=[np.number]).columns:
            median_value = cleaned_data[column].median()
            cleaned_data[column] = cleaned_data[column].fillna(median_value)
            
    elif method == "drop":
        cleaned_data = cleaned_data.dropna()
        
    else:
        raise ValueError("Invalid method for handling missing data")
    
    return cleaned_data


def detect_structural_breaks(data: pd.Series,
                           method: str = "chow",
                           significance_level: float = 0.05) -> List[pd.Timestamp]:
    """
    Detect structural breaks in time series data.
    
    Args:
        data: Time series data
        method: Break detection method ('chow', 'cusum')
        significance_level: Significance level for tests
        
    Returns:
        List of dates where structural breaks are detected
    """
    if len(data) < 30:  # Need sufficient data
        return []
    
    breaks = []
    
    if method == "chow":
        # Simple Chow test implementation
        n = len(data)
        
        # Test potential break points (exclude first and last 20% of data)
        start_idx = int(0.2 * n)
        end_idx = int(0.8 * n)
        
        for break_point in range(start_idx, end_idx):
            # Split data
            data1 = data.iloc[:break_point]
            data2 = data.iloc[break_point:]
            
            if len(data1) < 10 or len(data2) < 10:
                continue
            
            # Calculate F-statistic (simplified)
            var1 = data1.var()
            var2 = data2.var()
            var_combined = data.var()
            
            if var1 > 0 and var2 > 0 and var_combined > 0:
                f_stat = ((var_combined - (var1 + var2)) / 2) / ((var1 + var2) / (n - 4))
                
                # Simple threshold check (proper F-test would be more complex)
                if f_stat > 2.0:  # Simplified threshold
                    breaks.append(data.index[break_point])
                    
    elif method == "cusum":
        # CUSUM test for structural breaks
        centered_data = data - data.mean()
        cusum = centered_data.cumsum()
        
        # Detect significant deviations
        std_cusum = cusum.std()
        threshold = 2 * std_cusum  # Simplified threshold
        
        for i, value in enumerate(cusum):
            if abs(value) > threshold:
                breaks.append(data.index[i])
    
    return breaks


def smooth_data(data: pd.DataFrame,
               method: str = "moving_average",
               window: int = 5,
               **kwargs) -> pd.DataFrame:
    """
    Smooth data using various methods.
    
    Args:
        data: DataFrame to smooth
        method: Smoothing method
        window: Window size for smoothing
        **kwargs: Additional parameters for smoothing methods
        
    Returns:
        Smoothed DataFrame
    """
    if method == "moving_average":
        return data.rolling(window=window, **kwargs).mean()
        
    elif method == "exponential":
        alpha = kwargs.get('alpha', 0.3)
        return data.ewm(alpha=alpha, **kwargs).mean()
        
    elif method == "savgol":
        from scipy.signal import savgol_filter
        smoothed_data = data.copy()
        
        for column in data.select_dtypes(include=[np.number]).columns:
            if len(data[column].dropna()) > window:
                smoothed_data[column] = savgol_filter(
                    data[column].fillna(method='ffill'), 
                    window, 
                    kwargs.get('polyorder', 3)
                )
        
        return smoothed_data
        
    else:
        raise ValueError("Invalid smoothing method")


def remove_duplicates(data: pd.DataFrame,
                     subset: Optional[List[str]] = None,
                     keep: str = "first") -> pd.DataFrame:
    """
    Remove duplicate rows from DataFrame.
    
    Args:
        data: DataFrame to clean
        subset: Columns to consider for identifying duplicates
        keep: Which duplicate to keep ('first', 'last', False)
        
    Returns:
        DataFrame with duplicates removed
    """
    return data.drop_duplicates(subset=subset, keep=keep)


def validate_data_quality(data: pd.DataFrame,
                         min_observations: int = 100,
                         max_missing_ratio: float = MAX_MISSING_DATA_RATIO) -> Dict[str, Any]:
    """
    Validate data quality and return quality metrics.
    
    Args:
        data: DataFrame to validate
        min_observations: Minimum number of observations required
        max_missing_ratio: Maximum allowed missing data ratio
        
    Returns:
        Dictionary with quality metrics and warnings
    """
    quality_report = {
        'total_observations': len(data),
        'total_columns': len(data.columns),
        'missing_data_ratio': data.isnull().sum().sum() / (len(data) * len(data.columns)),
        'columns_with_missing_data': data.columns[data.isnull().any()].tolist(),
        'duplicate_rows': data.duplicated().sum(),
        'warnings': [],
        'passed_validation': True
    }
    
    # Check minimum observations
    if len(data) < min_observations:
        quality_report['warnings'].append(f"Insufficient data: {len(data)} < {min_observations}")
        quality_report['passed_validation'] = False
    
    # Check missing data ratio
    if quality_report['missing_data_ratio'] > max_missing_ratio:
        quality_report['warnings'].append(f"Too much missing data: {quality_report['missing_data_ratio']:.2%}")
        quality_report['passed_validation'] = False
    
    # Check for columns with all missing data
    all_missing_columns = data.columns[data.isnull().all()].tolist()
    if all_missing_columns:
        quality_report['warnings'].append(f"Columns with all missing data: {all_missing_columns}")
        quality_report['passed_validation'] = False
    
    # Check for constant columns
    constant_columns = []
    for column in data.select_dtypes(include=[np.number]).columns:
        if data[column].nunique() <= 1:
            constant_columns.append(column)
    
    if constant_columns:
        quality_report['warnings'].append(f"Constant columns: {constant_columns}")
    
    quality_report['constant_columns'] = constant_columns
    
    return quality_report


def resample_data(data: pd.DataFrame,
                 frequency: str,
                 aggregation_method: str = "last") -> pd.DataFrame:
    """
    Resample time series data to different frequency.
    
    Args:
        data: DataFrame with datetime index
        frequency: Target frequency ('D', 'W', 'M', 'Q', 'Y')
        aggregation_method: How to aggregate ('last', 'first', 'mean', 'sum')
        
    Returns:
        Resampled DataFrame
    """
    if not isinstance(data.index, pd.DatetimeIndex):
        raise DataValidationError("Data must have datetime index for resampling")
    
    if aggregation_method == "last":
        return data.resample(frequency).last()
    elif aggregation_method == "first":
        return data.resample(frequency).first()
    elif aggregation_method == "mean":
        return data.resample(frequency).mean()
    elif aggregation_method == "sum":
        return data.resample(frequency).sum()
    else:
        raise ValueError("Invalid aggregation method")
