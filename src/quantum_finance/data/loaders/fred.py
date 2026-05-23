"""FRED (Federal Reserve Economic Data) loader implementation."""

import requests
import pandas as pd
import numpy as np
from typing import List, Union, Optional, Dict, Any
from datetime import datetime, date
import time

from .base import BaseDataLoader
from ...core.types import Prices, AssetInfo
from ...core.config import get_config
from ...core.exceptions import DataLoadError, ConfigurationError


class FREDLoader(BaseDataLoader):
    """Data loader for FRED economic data."""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize FRED loader.
        
        Args:
            api_key: FRED API key
        """
        super().__init__()
        self.config = get_config()
        
        # Get API key from parameter or config
        self.api_key = api_key or self.config.settings.fred_api_key
        
        if not self.api_key:
            raise ConfigurationError("FRED API key not provided")
        
        self.base_url = "https://api.stlouisfed.org/fred"
        self.rate_limit_delay = 1  # FRED allows higher rate limits
        self._last_request_time = 0
    
    def load_prices(self, 
                   assets: List[str], 
                   start_date: Union[str, date, datetime],
                   end_date: Union[str, date, datetime],
                   frequency: str = 'daily',
                   **kwargs) -> Prices:
        """
        Load economic series data from FRED.
        
        Args:
            assets: List of FRED series IDs
            start_date: Start date for data
            end_date: End date for data
            frequency: Data frequency ('daily', 'weekly', 'monthly', 'quarterly', 'annual')
            
        Returns:
            DataFrame with dates as index and series as columns
        """
        try:
            # Normalize dates
            start_date, end_date = self._normalize_dates(start_date, end_date)
            
            series_data = {}
            
            for series_id in assets:
                # Rate limiting
                self._wait_for_rate_limit()
                
                # Load data for individual series
                series = self._load_single_series(
                    series_id, start_date, end_date, frequency
                )
                
                if series is not None and not series.empty:
                    series_data[series_id] = series
            
            if not series_data:
                raise DataLoadError("No data could be loaded for any series")
            
            # Combine into single DataFrame
            data = pd.DataFrame(series_data)
            
            return self._clean_economic_data(data)
            
        except Exception as e:
            raise DataLoadError(f"Failed to load data from FRED: {str(e)}")
    
    def _load_single_series(self,
                           series_id: str,
                           start_date: date,
                           end_date: date,
                           frequency: str = 'daily') -> Optional[pd.Series]:
        """Load data for a single FRED series."""
        params = {
            'series_id': series_id,
            'api_key': self.api_key,
            'file_type': 'json',
            'observation_start': start_date.strftime('%Y-%m-%d'),
            'observation_end': end_date.strftime('%Y-%m-%d'),
            'frequency': frequency[0].lower(),  # 'd', 'w', 'm', 'q', 'a'
        }
        
        url = f"{self.base_url}/series/observations"
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if 'observations' not in data:
                return None
            
            observations = data['observations']
            
            # Convert to Series
            dates = []
            values = []
            
            for obs in observations:
                try:
                    date_val = pd.to_datetime(obs['date'])
                    value_str = obs['value']
                    
                    # Skip missing values marked as '.'
                    if value_str != '.':
                        value = float(value_str)
                        dates.append(date_val)
                        values.append(value)
                except (ValueError, KeyError):
                    continue
            
            if not dates:
                return None
            
            series = pd.Series(values, index=dates)
            series.name = series_id
            series = series.sort_index()
            
            return series
            
        except requests.RequestException as e:
            raise DataLoadError(f"Network error loading {series_id}: {str(e)}")
        except Exception as e:
            raise DataLoadError(f"Error parsing data for {series_id}: {str(e)}")
    
    def get_asset_info(self, series_id: str) -> AssetInfo:
        """
        Get information about a FRED series.
        
        Args:
            series_id: FRED series ID
            
        Returns:
            AssetInfo object with series information
        """
        # Rate limiting
        self._wait_for_rate_limit()
        
        params = {
            'series_id': series_id,
            'api_key': self.api_key,
            'file_type': 'json'
        }
        
        url = f"{self.base_url}/series"
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if 'seriess' in data and data['seriess']:
                series_info = data['seriess'][0]
                
                return AssetInfo(
                    symbol=series_id,
                    name=series_info.get('title'),
                    sector='Economic Data',
                    currency='USD',  # Most FRED data is USD-denominated
                    exchange='FRED'
                )
            else:
                return AssetInfo(symbol=series_id, name='Unknown FRED Series')
                
        except Exception:
            return AssetInfo(symbol=series_id)
    
    def search_series(self, search_text: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Search for FRED series by text.
        
        Args:
            search_text: Text to search for
            limit: Maximum number of results
            
        Returns:
            List of series information dictionaries
        """
        # Rate limiting
        self._wait_for_rate_limit()
        
        params = {
            'search_text': search_text,
            'api_key': self.api_key,
            'file_type': 'json',
            'limit': limit
        }
        
        url = f"{self.base_url}/series/search"
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if 'seriess' in data:
                return data['seriess']
            else:
                return []
                
        except Exception as e:
            raise DataLoadError(f"Failed to search FRED series: {str(e)}")
    
    def get_categories(self) -> List[Dict[str, Any]]:
        """
        Get FRED data categories.
        
        Returns:
            List of category information
        """
        # Rate limiting
        self._wait_for_rate_limit()
        
        params = {
            'api_key': self.api_key,
            'file_type': 'json'
        }
        
        url = f"{self.base_url}/category"
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            
            if 'categories' in data:
                return data['categories']
            else:
                return []
                
        except Exception as e:
            raise DataLoadError(f"Failed to get FRED categories: {str(e)}")
    
    def _wait_for_rate_limit(self) -> None:
        """Wait to respect rate limits."""
        current_time = time.time()
        time_since_last = current_time - self._last_request_time
        
        if time_since_last < self.rate_limit_delay:
            sleep_time = self.rate_limit_delay - time_since_last
            time.sleep(sleep_time)
        
        self._last_request_time = time.time()
    
    def _clean_economic_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Clean economic data."""
        # Remove NaN values
        data = data.dropna()
        
        # Sort by date
        data = data.sort_index()
        
        return data
