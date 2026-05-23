"""Data normalization and scaling utilities."""

import pandas as pd
import numpy as np
from typing import Union, Optional, Tuple, Dict, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA

from ...core.types import Returns, Prices
from ...core.exceptions import DataValidationError


class DataNormalizer:
    """Class for normalizing financial data."""
    
    def __init__(self, method: str = "standardize"):
        """
        Initialize normalizer.
        
        Args:
            method: Normalization method ('standardize', 'minmax', 'robust', 'log')
        """
        self.method = method
        self.scaler = None
        self.is_fitted = False
        
        if method == "standardize":
            self.scaler = StandardScaler()
        elif method == "minmax":
            self.scaler = MinMaxScaler()
        elif method == "robust":
            self.scaler = RobustScaler()
        elif method not in ["log", "percent", "rank"]:
            raise ValueError("Invalid normalization method")
    
    def fit(self, data: pd.DataFrame) -> 'DataNormalizer':
        """
        Fit normalizer to data.
        
        Args:
            data: DataFrame to fit normalizer on
            
        Returns:
            Self for method chaining
        """
        if data.empty:
            raise DataValidationError("Cannot fit normalizer on empty data")
        
        if self.scaler is not None:
            # Remove any infinite or NaN values for fitting
            clean_data = data.replace([np.inf, -np.inf], np.nan).dropna()
            
            if clean_data.empty:
                raise DataValidationError("No valid data for fitting normalizer")
            
            self.scaler.fit(clean_data)
        
        self.is_fitted = True
        return self
    
    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Transform data using fitted normalizer.
        
        Args:
            data: DataFrame to transform
            
        Returns:
            Normalized DataFrame
        """
        if data.empty:
            return data
        
        if self.method in ["standardize", "minmax", "robust"] and not self.is_fitted:
            raise ValueError("Normalizer must be fitted before transform")
        
        if self.method == "log":
            # Log normalization (add small constant to avoid log(0))
            return np.log(data + 1e-8)
            
        elif self.method == "percent":
            # Convert to percentage changes
            return data.pct_change().dropna()
            
        elif self.method == "rank":
            # Rank normalization
            return data.rank(axis=0, pct=True)
            
        else:
            # Sklearn scalers
            normalized_values = self.scaler.transform(data.fillna(0))
            return pd.DataFrame(
                normalized_values,
                index=data.index,
                columns=data.columns
            )
    
    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Fit normalizer and transform data in one step.
        
        Args:
            data: DataFrame to fit and transform
            
        Returns:
            Normalized DataFrame
        """
        return self.fit(data).transform(data)
    
    def inverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Inverse transform normalized data back to original scale.
        
        Args:
            data: Normalized DataFrame
            
        Returns:
            DataFrame in original scale
        """
        if self.method == "log":
            return np.exp(data) - 1e-8
            
        elif self.method in ["percent", "rank"]:
            raise ValueError(f"Inverse transform not available for {self.method}")
            
        else:
            if not self.is_fitted:
                raise ValueError("Normalizer must be fitted before inverse transform")
            
            original_values = self.scaler.inverse_transform(data)
            return pd.DataFrame(
                original_values,
                index=data.index,
                columns=data.columns
            )


def normalize_returns(returns: Returns,
                     method: str = "standardize",
                     window: Optional[int] = None) -> Returns:
    """
    Normalize return data.
    
    Args:
        returns: DataFrame with return data
        method: Normalization method
        window: Rolling window for normalization (None for global)
        
    Returns:
        Normalized returns
    """
    if window is None:
        # Global normalization
        normalizer = DataNormalizer(method=method)
        return normalizer.fit_transform(returns)
    else:
        # Rolling normalization
        normalized_returns = pd.DataFrame(index=returns.index, columns=returns.columns)
        
        for i in range(window, len(returns)):
            window_data = returns.iloc[i-window:i]
            normalizer = DataNormalizer(method=method)
            normalizer.fit(window_data)
            
            # Transform current observation
            current_return = returns.iloc[[i]]
            normalized_current = normalizer.transform(current_return)
            normalized_returns.iloc[i] = normalized_current.iloc[0]
        
        return normalized_returns.dropna()


def calculate_correlation_matrix(returns: Returns,
                               method: str = "pearson") -> pd.DataFrame:
    """
    Calculate correlation matrix with various methods.
    
    Args:
        returns: DataFrame with return data
        method: Correlation method ('pearson', 'spearman', 'kendall')
        
    Returns:
        Correlation matrix
    """
    return returns.corr(method=method)


def apply_pca(data: pd.DataFrame,
             n_components: Optional[int] = None,
             explained_variance_threshold: float = 0.95) -> Tuple[pd.DataFrame, PCA, pd.DataFrame]:
    """
    Apply Principal Component Analysis to data.
    
    Args:
        data: DataFrame to apply PCA on
        n_components: Number of components (None for automatic)
        explained_variance_threshold: Minimum explained variance ratio
        
    Returns:
        Tuple of (transformed_data, pca_model, loadings)
    """
    # Handle missing values
    clean_data = data.fillna(data.mean())
    
    if n_components is None:
        # Determine number of components automatically
        pca_temp = PCA()
        pca_temp.fit(clean_data)
        
        cumsum_variance = np.cumsum(pca_temp.explained_variance_ratio_)
        n_components = np.argmax(cumsum_variance >= explained_variance_threshold) + 1
    
    # Apply PCA
    pca = PCA(n_components=n_components)
    transformed_data = pca.fit_transform(clean_data)
    
    # Create DataFrame for transformed data
    component_names = [f'PC{i+1}' for i in range(n_components)]
    transformed_df = pd.DataFrame(
        transformed_data,
        index=data.index,
        columns=component_names
    )
    
    # Create loadings DataFrame
    loadings_df = pd.DataFrame(
        pca.components_.T,
        index=data.columns,
        columns=component_names
    )
    
    return transformed_df, pca, loadings_df


def winsorize_data(data: pd.DataFrame,
                  lower_percentile: float = 0.05,
                  upper_percentile: float = 0.95) -> pd.DataFrame:
    """
    Winsorize data to handle extreme outliers.
    
    Args:
        data: DataFrame to winsorize
        lower_percentile: Lower percentile for clipping
        upper_percentile: Upper percentile for clipping
        
    Returns:
        Winsorized DataFrame
    """
    winsorized_data = data.copy()
    
    for column in data.select_dtypes(include=[np.number]).columns:
        lower_bound = data[column].quantile(lower_percentile)
        upper_bound = data[column].quantile(upper_percentile)
        
        winsorized_data[column] = winsorized_data[column].clip(
            lower=lower_bound,
            upper=upper_bound
        )
    
    return winsorized_data


def calculate_rolling_statistics(data: pd.DataFrame,
                               window: int,
                               statistics: list = ['mean', 'std']) -> pd.DataFrame:
    """
    Calculate rolling statistics for normalization.
    
    Args:
        data: DataFrame to calculate statistics for
        window: Rolling window size
        statistics: List of statistics to calculate
        
    Returns:
        DataFrame with rolling statistics
    """
    results = {}
    
    for stat in statistics:
        if stat == 'mean':
            results[f'rolling_mean_{window}'] = data.rolling(window).mean()
        elif stat == 'std':
            results[f'rolling_std_{window}'] = data.rolling(window).std()
        elif stat == 'var':
            results[f'rolling_var_{window}'] = data.rolling(window).var()
        elif stat == 'skew':
            results[f'rolling_skew_{window}'] = data.rolling(window).skew()
        elif stat == 'kurt':
            results[f'rolling_kurt_{window}'] = data.rolling(window).kurt()
    
    return pd.concat(results, axis=1)


def normalize_by_volatility(returns: Returns,
                           window: int = 252) -> Returns:
    """
    Normalize returns by rolling volatility.
    
    Args:
        returns: DataFrame with return data
        window: Window for volatility calculation
        
    Returns:
        Volatility-normalized returns
    """
    rolling_vol = returns.rolling(window).std()
    
    # Avoid division by zero
    rolling_vol = rolling_vol.replace(0, np.nan)
    
    normalized_returns = returns / rolling_vol
    
    return normalized_returns.dropna()
