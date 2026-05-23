"""Feature engineering utilities for financial data."""

import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional, Union
from scipy import stats
import talib

from ...core.types import Prices, Returns
from ...core.constants import TRADING_DAYS_PER_YEAR
from ...core.exceptions import DataValidationError


def create_technical_indicators(prices: Prices,
                              indicators: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Create technical indicators from price data.
    
    Args:
        prices: DataFrame with price data (assumes OHLCV format or just Close)
        indicators: List of indicators to create (None for all common ones)
        
    Returns:
        DataFrame with technical indicators
    """
    if indicators is None:
        indicators = ['sma', 'ema', 'rsi', 'macd', 'bollinger', 'atr']
    
    features = pd.DataFrame(index=prices.index)
    
    for column in prices.columns:
        price_series = prices[column].dropna()
        
        if len(price_series) < 50:  # Need sufficient data
            continue
        
        col_prefix = f"{column}_"
        
        # Simple Moving Averages
        if 'sma' in indicators:
            features[f'{col_prefix}sma_20'] = price_series.rolling(20).mean()
            features[f'{col_prefix}sma_50'] = price_series.rolling(50).mean()
            features[f'{col_prefix}sma_200'] = price_series.rolling(200).mean()
        
        # Exponential Moving Averages
        if 'ema' in indicators:
            features[f'{col_prefix}ema_12'] = price_series.ewm(span=12).mean()
            features[f'{col_prefix}ema_26'] = price_series.ewm(span=26).mean()
        
        # RSI (Relative Strength Index)
        if 'rsi' in indicators:
            try:
                rsi = talib.RSI(price_series.values, timeperiod=14)
                features[f'{col_prefix}rsi'] = rsi
            except:
                # Fallback RSI calculation
                delta = price_series.diff()
                gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
                loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
                rs = gain / loss
                features[f'{col_prefix}rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        if 'macd' in indicators:
            try:
                macd, macdsignal, macdhist = talib.MACD(price_series.values)
                features[f'{col_prefix}macd'] = macd
                features[f'{col_prefix}macd_signal'] = macdsignal
                features[f'{col_prefix}macd_hist'] = macdhist
            except:
                # Fallback MACD calculation
                ema12 = price_series.ewm(span=12).mean()
                ema26 = price_series.ewm(span=26).mean()
                macd = ema12 - ema26
                signal = macd.ewm(span=9).mean()
                features[f'{col_prefix}macd'] = macd
                features[f'{col_prefix}macd_signal'] = signal
                features[f'{col_prefix}macd_hist'] = macd - signal
        
        # Bollinger Bands
        if 'bollinger' in indicators:
            sma20 = price_series.rolling(20).mean()
            std20 = price_series.rolling(20).std()
            features[f'{col_prefix}bb_upper'] = sma20 + (2 * std20)
            features[f'{col_prefix}bb_lower'] = sma20 - (2 * std20)
            features[f'{col_prefix}bb_width'] = (features[f'{col_prefix}bb_upper'] - 
                                               features[f'{col_prefix}bb_lower']) / sma20
    
    return features


def create_return_features(returns: Returns,
                          windows: List[int] = [5, 10, 20, 60]) -> pd.DataFrame:
    """
    Create return-based features.
    
    Args:
        returns: DataFrame with return data
        windows: List of window sizes for rolling features
        
    Returns:
        DataFrame with return features
    """
    features = pd.DataFrame(index=returns.index)
    
    for column in returns.columns:
        return_series = returns[column].dropna()
        col_prefix = f"{column}_"
        
        # Cumulative returns
        features[f'{col_prefix}cumret'] = (1 + return_series).cumprod() - 1
        
        # Rolling statistics
        for window in windows:
            if len(return_series) > window:
                features[f'{col_prefix}mean_{window}'] = return_series.rolling(window).mean()
                features[f'{col_prefix}std_{window}'] = return_series.rolling(window).std()
                features[f'{col_prefix}skew_{window}'] = return_series.rolling(window).skew()
                features[f'{col_prefix}kurt_{window}'] = return_series.rolling(window).kurt()
                features[f'{col_prefix}min_{window}'] = return_series.rolling(window).min()
                features[f'{col_prefix}max_{window}'] = return_series.rolling(window).max()
        
        # Momentum features
        for lag in [1, 5, 10, 20]:
            if len(return_series) > lag:
                features[f'{col_prefix}momentum_{lag}'] = return_series.shift(lag)
        
        # Volatility clustering features
        features[f'{col_prefix}abs_return'] = return_series.abs()
        features[f'{col_prefix}squared_return'] = return_series ** 2
    
    return features


def create_volatility_features(returns: Returns,
                             windows: List[int] = [10, 20, 60, 252]) -> pd.DataFrame:
    """
    Create volatility-based features.
    
    Args:
        returns: DataFrame with return data
        windows: List of window sizes
        
    Returns:
        DataFrame with volatility features
    """
    features = pd.DataFrame(index=returns.index)
    
    for column in returns.columns:
        return_series = returns[column].dropna()
        col_prefix = f"{column}_"
        
        # Rolling volatility
        for window in windows:
            if len(return_series) > window:
                vol = return_series.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
                features[f'{col_prefix}vol_{window}'] = vol
        
        # GARCH-like features
        features[f'{col_prefix}squared_return'] = return_series ** 2
        
        # Volatility of volatility
        if len(return_series) > 60:
            rolling_vol = return_series.rolling(20).std()
            features[f'{col_prefix}vol_of_vol'] = rolling_vol.rolling(20).std()
        
        # Realized volatility (for intraday if available)
        features[f'{col_prefix}realized_vol'] = return_series.abs().rolling(20).mean()
    
    return features


def create_correlation_features(returns: Returns,
                              window: int = 60) -> pd.DataFrame:
    """
    Create correlation-based features.
    
    Args:
        returns: DataFrame with return data
        window: Rolling window for correlation calculation
        
    Returns:
        DataFrame with correlation features
    """
    features = pd.DataFrame(index=returns.index)
    
    if len(returns.columns) < 2:
        return features
    
    # Rolling correlations between assets
    for i, col1 in enumerate(returns.columns):
        for j, col2 in enumerate(returns.columns[i+1:], i+1):
            corr = returns[col1].rolling(window).corr(returns[col2])
            features[f'corr_{col1}_{col2}'] = corr
    
    # Average correlation with market (if more than 2 assets)
    if len(returns.columns) > 2:
        for column in returns.columns:
            other_columns = [col for col in returns.columns if col != column]
            avg_corr = returns[column].rolling(window).corr(
                returns[other_columns].mean(axis=1)
            )
            features[f'{column}_avg_corr'] = avg_corr
    
    return features


def create_regime_features(returns: Returns,
                         threshold: float = 0.02) -> pd.DataFrame:
    """
    Create regime-based features (bull/bear market indicators).
    
    Args:
        returns: DataFrame with return data
        threshold: Threshold for regime classification
        
    Returns:
        DataFrame with regime features
    """
    features = pd.DataFrame(index=returns.index)
    
    for column in returns.columns:
        return_series = returns[column].dropna()
        col_prefix = f"{column}_"
        
        # Bull/Bear regime based on rolling mean
        rolling_mean = return_series.rolling(20).mean()
        features[f'{col_prefix}bull_regime'] = (rolling_mean > threshold).astype(int)
        features[f'{col_prefix}bear_regime'] = (rolling_mean < -threshold).astype(int)
        
        # High/Low volatility regime
        rolling_vol = return_series.rolling(20).std()
        vol_median = rolling_vol.rolling(252).median()
        features[f'{col_prefix}high_vol_regime'] = (rolling_vol > vol_median).astype(int)
        
        # Drawdown-based regime
        cumret = (1 + return_series).cumprod()
        running_max = cumret.expanding().max()
        drawdown = (cumret - running_max) / running_max
        features[f'{col_prefix}drawdown_regime'] = (drawdown < -0.1).astype(int)
    
    return features


def create_macro_features(macro_data: pd.DataFrame,
                         target_index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Create macroeconomic features aligned with target index.
    
    Args:
        macro_data: DataFrame with macroeconomic data
        target_index: Target datetime index to align with
        
    Returns:
        DataFrame with aligned macro features
    """
    # Reindex macro data to match target frequency
    aligned_macro = macro_data.reindex(target_index, method='ffill')
    
    features = pd.DataFrame(index=target_index)
    
    for column in aligned_macro.columns:
        series = aligned_macro[column].dropna()
        col_prefix = f"macro_{column}_"
        
        if len(series) == 0:
            continue
        
        # Level
        features[f'{col_prefix}level'] = series
        
        # Changes
        features[f'{col_prefix}change'] = series.diff()
        features[f'{col_prefix}pct_change'] = series.pct_change()
        
        # Moving averages
        features[f'{col_prefix}ma_12'] = series.rolling(12).mean()
        features[f'{col_prefix}ma_24'] = series.rolling(24).mean()
        
        # Relative to moving average
        ma_12 = series.rolling(12).mean()
        features[f'{col_prefix}rel_ma'] = series / ma_12 - 1
    
    return features


def create_interaction_features(features: pd.DataFrame,
                              max_interactions: int = 10) -> pd.DataFrame:
    """
    Create interaction features between existing features.
    
    Args:
        features: DataFrame with base features
        max_interactions: Maximum number of interaction features to create
        
    Returns:
        DataFrame with interaction features
    """
    interaction_features = pd.DataFrame(index=features.index)
    
    # Select numeric columns only
    numeric_columns = features.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_columns) < 2:
        return interaction_features
    
    # Create interactions between highly correlated features
    corr_matrix = features[numeric_columns].corr().abs()
    
    # Find pairs with high correlation
    high_corr_pairs = []
    for i, col1 in enumerate(numeric_columns):
        for j, col2 in enumerate(numeric_columns[i+1:], i+1):
            corr_val = corr_matrix.loc[col1, col2]
            if 0.3 < corr_val < 0.9:  # Moderate to high correlation
                high_corr_pairs.append((col1, col2, corr_val))
    
    # Sort by correlation and take top pairs
    high_corr_pairs.sort(key=lambda x: x[2], reverse=True)
    high_corr_pairs = high_corr_pairs[:max_interactions]
    
    # Create interaction features
    for col1, col2, _ in high_corr_pairs:
        # Product interaction
        interaction_features[f'{col1}_x_{col2}'] = features[col1] * features[col2]
        
        # Ratio interaction (avoid division by zero)
        denominator = features[col2].replace(0, np.nan)
        interaction_features[f'{col1}_div_{col2}'] = features[col1] / denominator
    
    return interaction_features


def select_features(features: pd.DataFrame,
                   target: pd.Series,
                   method: str = "correlation",
                   k: int = 20) -> List[str]:
    """
    Select top k features based on relationship with target.
    
    Args:
        features: DataFrame with features
        target: Target series
        method: Selection method ('correlation', 'mutual_info')
        k: Number of features to select
        
    Returns:
        List of selected feature names
    """
    # Align features and target
    aligned_data = pd.concat([features, target], axis=1).dropna()
    
    if aligned_data.empty:
        return []
    
    X = aligned_data.iloc[:, :-1]  # Features
    y = aligned_data.iloc[:, -1]   # Target
    
    if method == "correlation":
        # Calculate correlation with target
        correlations = X.corrwith(y).abs().sort_values(ascending=False)
        selected_features = correlations.head(k).index.tolist()
        
    elif method == "mutual_info":
        from sklearn.feature_selection import mutual_info_regression
        
        # Calculate mutual information
        mi_scores = mutual_info_regression(X.fillna(0), y)
        mi_df = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)
        selected_features = mi_df.head(k).index.tolist()
        
    else:
        raise ValueError("Invalid feature selection method")
    
    return selected_features
