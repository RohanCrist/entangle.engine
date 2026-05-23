"""Yahoo Finance data loader implementation."""

import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Union, Optional
from datetime import datetime, date
from pathlib import Path

from .base import BaseDataLoader
from ...core.types import Prices, TimeRange, AssetInfo
from ...core.config import get_config
from ...core.exceptions import DataLoadError


class YahooFinanceLoader(BaseDataLoader):
    """Data loader for Yahoo Finance using yfinance library."""
    
    def __init__(self, cache_enabled: bool = True):
        """
        Initialize Yahoo Finance loader.
        
        Args:
            cache_enabled: Whether to enable caching of downloaded data
        """
        super().__init__()
        self.cache_enabled = cache_enabled
        self.config = get_config()
        
        # Setup cache directory
        if self.cache_enabled:
            self.cache_dir = Path(self.config.settings.cache_dir) / "yahoo_finance"
            self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def load_prices(self, 
                   assets: List[str], 
                   start_date: Union[str, date, datetime],
                   end_date: Union[str, date, datetime],
                   price_type: str = "Adj Close") -> Prices:
        """
        Load price data for given assets from Yahoo Finance.
        
        Args:
            assets: List of asset symbols (e.g., ['AAPL', 'GOOGL'])
            start_date: Start date for data
            end_date: End date for data  
            price_type: Type of price data (Open, High, Low, Close, Adj Close, Volume)
            
        Returns:
            DataFrame with dates as index and assets as columns
            
        Raises:
            DataLoadError: If data cannot be loaded
        """
        try:
            # Normalize dates
            start_date, end_date = self._normalize_dates(start_date, end_date)
            
            # Convert dates to string format for yfinance
            start_str = start_date.strftime('%Y-%m-%d')
            end_str = end_date.strftime('%Y-%m-%d')
            
            # Check cache first
            cache_key = f"{'-'.join(assets)}_{start_str}_{end_str}_{price_type}"
            cached_data = self._load_from_cache(cache_key)
            if cached_data is not None:
                return cached_data
            
            # Download data from Yahoo Finance
            if len(assets) == 1:
                # Single asset
                ticker = yf.Ticker(assets[0])
                data = ticker.history(start=start_str, end=end_str)
                prices = pd.DataFrame({assets[0]: data[price_type]})
            else:
                # Multiple assets
                tickers = ' '.join(assets)
                data = yf.download(tickers, start=start_str, end=end_str, 
                                 group_by='ticker', auto_adjust=True, 
                                 prepost=True, threads=True)
                
                if len(assets) == 1:
                    # Handle single asset edge case
                    prices = pd.DataFrame({assets[0]: data[price_type]})
                else:
                    # Extract price type for each asset
                    prices_list = []
                    for asset in assets:
                        try:
                            if price_type in data[asset].columns:
                                prices_list.append(data[asset][price_type])
                            else:
                                # Fallback to Close if Adj Close not available
                                prices_list.append(data[asset]['Close'])
                        except (KeyError, IndexError):
                            # Asset not found, fill with NaN
                            dates = data.index if hasattr(data, 'index') else pd.date_range(start_str, end_str)
                            prices_list.append(pd.Series(np.nan, index=dates, name=asset))
                    
                    prices = pd.concat(prices_list, axis=1)
                    prices.columns = assets
            
            # Clean and validate data
            prices = self._clean_price_data(prices)
            
            # Cache the data
            if self.cache_enabled:
                self._save_to_cache(cache_key, prices)
            
            return prices
            
        except Exception as e:
            raise DataLoadError(f"Failed to load data from Yahoo Finance: {str(e)}")
    
    def get_asset_info(self, symbol: str) -> AssetInfo:
        """
        Get detailed information about an asset.
        
        Args:
            symbol: Asset symbol (e.g., 'AAPL')
            
        Returns:
            AssetInfo object with asset details
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            return AssetInfo(
                symbol=symbol,
                name=info.get('longName', info.get('shortName')),
                sector=info.get('sector'),
                market_cap=info.get('marketCap'),
                currency=info.get('currency', 'USD'),
                exchange=info.get('exchange')
            )
            
        except Exception:
            # Return minimal info if detailed info fails
            return AssetInfo(symbol=symbol)
    
    def get_available_data_range(self, symbol: str) -> TimeRange:
        """
        Get the available date range for a symbol.
        
        Args:
            symbol: Asset symbol
            
        Returns:
            TimeRange with start and end dates
        """
        try:
            ticker = yf.Ticker(symbol)
            
            # Get maximum available history
            data = ticker.history(period="max")
            
            if data.empty:
                raise DataLoadError(f"No data available for symbol: {symbol}")
            
            return TimeRange(
                start=data.index[0].date(),
                end=data.index[-1].date()
            )
            
        except Exception as e:
            raise DataLoadError(f"Failed to get data range for {symbol}: {str(e)}")
    
    def _clean_price_data(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Clean and preprocess price data."""
        # Remove any completely empty rows or columns
        prices = prices.dropna(how='all').dropna(axis=1, how='all')
        
        # Forward fill missing values (up to 5 consecutive days)
        prices = prices.fillna(method='ffill', limit=5)
        
        # Remove any remaining rows with NaN values
        prices = prices.dropna()
        
        # Ensure prices are positive
        prices = prices[prices > 0]
        
        # Sort by date
        prices = prices.sort_index()
        
        return prices
    
    def _get_cache_path(self, cache_key: str) -> Path:
        """Get cache file path for a given cache key."""
        return self.cache_dir / f"{cache_key}.pkl"
    
    def _load_from_cache(self, cache_key: str) -> Optional[pd.DataFrame]:
        """Load data from cache if available and not expired."""
        if not self.cache_enabled:
            return None
            
        cache_path = self._get_cache_path(cache_key)
        
        if not cache_path.exists():
            return None
        
        # Check if cache is expired
        cache_ttl = self.config.settings.cache_ttl
        cache_age = datetime.now().timestamp() - cache_path.stat().st_mtime
        
        if cache_age > cache_ttl:
            cache_path.unlink()
            return None
        
        try:
            cached_data = pd.read_pickle(cache_path)
            return cached_data
        except Exception:
            cache_path.unlink()
            return None
    
    def _save_to_cache(self, cache_key: str, data: pd.DataFrame) -> None:
        """Save data to cache."""
        if not self.cache_enabled:
            return
            
        cache_path = self._get_cache_path(cache_key)
        
        try:
            data.to_pickle(cache_path)
        except Exception:
            pass
