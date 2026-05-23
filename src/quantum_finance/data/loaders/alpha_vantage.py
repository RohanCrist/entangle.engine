"""Alpha Vantage data loader implementation."""

import requests
import pandas as pd
import numpy as np
from typing import List, Union, Optional, Dict, Any
from datetime import datetime, date, timedelta
import time

from .base import BaseDataLoader
from ...core.types import Prices, AssetInfo
from ...core.config import get_config
from ...core.exceptions import DataLoadError, ConfigurationError


class AlphaVantageLoader(BaseDataLoader):
    """Data loader for Alpha Vantage API."""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize Alpha Vantage loader.
        
        Args:
            api_key: Alpha Vantage API key
        """
        super().__init__()
        self.config = get_config()
        
        # Get API key from parameter or config
        self.api_key = api_key or self.config.settings.alpha_vantage_api_key
        
        if not self.api_key:
            raise ConfigurationError("Alpha Vantage API key not provided")
        
        self.base_url = "https://www.alphavantage.co/query"
        self.rate_limit_delay = 12  # seconds between requests (5 calls per minute)
        self._last_request_time = 0
    
    def load_prices(self, 
                   assets: List[str], 
                   start_date: Union[str, date, datetime],
                   end_date: Union[str, date, datetime],
                   output_size: str = "full",
                   **kwargs) -> Prices:
        """
        Load price data from Alpha Vantage.
        
        Args:
            assets: List of asset symbols
            start_date: Start date for data
            end_date: End date for data
            output_size: 'compact' (last 100 points) or 'full' (all available)
            
        Returns:
            DataFrame with dates as index and assets as columns
        """
        try:
            # Normalize dates
            start_date, end_date = self._normalize_dates(start_date, end_date)
            
            price_data = {}
            
            for asset in assets:
                # Rate limiting
                self._wait_for_rate_limit()
                
                # Load data for individual asset
                asset_prices = self._load_single_asset(asset, output_size)
                
                if asset_prices is not None:
                    # Filter by date range
                    mask = (asset_prices.index >= pd.Timestamp(start_date)) & \
                           (asset_prices.index <= pd.Timestamp(end_date))
                    filtered_prices = asset_prices[mask]
                    
                    if not filtered_prices.empty:
                        price_data[asset] = filtered_prices
            
            if not price_data:
                raise DataLoadError("No data could be loaded for any assets")
            
            # Combine into single DataFrame
            prices = pd.DataFrame(price_data)
            
            return self._clean_price_data(prices)
            
        except Exception as e:
            raise DataLoadError(f"Failed to load data from Alpha Vantage: {str(e)}")
    
    def _load_single_asset(self, symbol: str, output_size: str = "full") -> Optional[pd.Series]:
        """Load data for a single asset."""
        params = {
            'function': 'TIME_SERIES_DAILY_ADJUSTED',
            'symbol': symbol,
            'outputsize': output_size,
            'apikey': self.api_key
        }
        
        try:
            response = requests.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            # Check for error messages
            if 'Error Message' in data:
                raise DataLoadError(f"Alpha Vantage error: {data['Error Message']}")
            
            if 'Note' in data:
                raise DataLoadError(f"Alpha Vantage note: {data['Note']}")
            
            # Extract time series data
            time_series_key = 'Time Series (Daily)'
            if time_series_key not in data:
                return None
            
            time_series = data[time_series_key]
            
            # Convert to DataFrame
            df = pd.DataFrame.from_dict(time_series, orient='index')
            df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            
            # Use adjusted close price
            price_column = '5. adjusted close'
            if price_column in df.columns:
                prices = pd.to_numeric(df[price_column], errors='coerce')
                prices.name = symbol
                return prices
            
            return None
            
        except requests.RequestException as e:
            raise DataLoadError(f"Network error loading {symbol}: {str(e)}")
        except Exception as e:
            raise DataLoadError(f"Error parsing data for {symbol}: {str(e)}")
    
    def get_asset_info(self, symbol: str) -> AssetInfo:
        """
        Get asset information from Alpha Vantage.
        
        Args:
            symbol: Asset symbol
            
        Returns:
            AssetInfo object
        """
        # Rate limiting
        self._wait_for_rate_limit()
        
        params = {
            'function': 'OVERVIEW',
            'symbol': symbol,
            'apikey': self.api_key
        }
        
        try:
            response = requests.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if 'Symbol' in data:
                return AssetInfo(
                    symbol=symbol,
                    name=data.get('Name'),
                    sector=data.get('Sector'),
                    market_cap=self._parse_number(data.get('MarketCapitalization')),
                    currency='USD',  # Alpha Vantage primarily USD
                    exchange=data.get('Exchange')
                )
            else:
                # Return basic info if overview not available
                return AssetInfo(symbol=symbol)
                
        except Exception:
            return AssetInfo(symbol=symbol)
    
    def get_forex_rates(self, 
                       from_currency: str,
                       to_currency: str,
                       start_date: Union[str, date, datetime],
                       end_date: Union[str, date, datetime]) -> pd.Series:
        """
        Get forex exchange rates.
        
        Args:
            from_currency: Source currency (e.g., 'USD')
            to_currency: Target currency (e.g., 'EUR')
            start_date: Start date
            end_date: End date
            
        Returns:
            Series with exchange rates
        """
        # Rate limiting
        self._wait_for_rate_limit()
        
        params = {
            'function': 'FX_DAILY',
            'from_symbol': from_currency,
            'to_symbol': to_currency,
            'apikey': self.api_key
        }
        
        try:
            response = requests.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            time_series_key = 'Time Series (FX Daily)'
            if time_series_key not in data:
                raise DataLoadError("No forex data available")
            
            time_series = data[time_series_key]
            
            # Convert to Series
            rates = {}
            for date_str, values in time_series.items():
                rates[pd.to_datetime(date_str)] = float(values['4. close'])
            
            rates_series = pd.Series(rates)
            rates_series = rates_series.sort_index()
            
            # Filter by date range
            start_date, end_date = self._normalize_dates(start_date, end_date)
            mask = (rates_series.index >= pd.Timestamp(start_date)) & \
                   (rates_series.index <= pd.Timestamp(end_date))
            
            return rates_series[mask]
            
        except Exception as e:
            raise DataLoadError(f"Failed to load forex data: {str(e)}")
    
    def _wait_for_rate_limit(self) -> None:
        """Wait to respect rate limits."""
        current_time = time.time()
        time_since_last = current_time - self._last_request_time
        
        if time_since_last < self.rate_limit_delay:
            sleep_time = self.rate_limit_delay - time_since_last
            time.sleep(sleep_time)
        
        self._last_request_time = time.time()
    
    def _parse_number(self, value: Optional[str]) -> Optional[float]:
        """Parse number from string, handling 'None' and empty values."""
        if not value or value == 'None':
            return None
        
        try:
            # Remove common suffixes like 'M', 'B', 'T'
            value = str(value).replace(',', '')
            
            if value.endswith('M'):
                return float(value[:-1]) * 1e6
            elif value.endswith('B'):
                return float(value[:-1]) * 1e9
            elif value.endswith('T'):
                return float(value[:-1]) * 1e12
            else:
                return float(value)
        except (ValueError, TypeError):
            return None
    
    def _clean_price_data(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Clean price data."""
        # Remove NaN values
        prices = prices.dropna()
        
        # Ensure positive prices
        prices = prices[prices > 0]
        
        # Sort by date
        prices = prices.sort_index()
        
        return prices
