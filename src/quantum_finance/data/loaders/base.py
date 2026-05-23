"""Base data loader interface."""

from abc import ABC, abstractmethod
from typing import List, Union, Optional, Dict, Any
from datetime import datetime, date
import pandas as pd
import numpy as np

from ...core.types import Prices, Returns, TimeRange, AssetInfo
from ...core.exceptions import DataLoadError, InvalidParameterError


class BaseDataLoader(ABC):
    """Abstract base class for data loaders."""
    
    def __init__(self):
        """Initialize base data loader."""
        self.source_name = self.__class__.__name__
        self._cache = {}
    
    @abstractmethod
    def load_prices(self, 
                   assets: List[str], 
                   start_date: Union[str, date, datetime],
                   end_date: Union[str, date, datetime],
                   **kwargs) -> Prices:
        """
        Load price data for given assets.
        
        Args:
            assets: List of asset symbols
            start_date: Start date for data
            end_date: End date for data
            **kwargs: Additional parameters specific to data source
            
        Returns:
            DataFrame with dates as index and assets as columns
        """
        pass
    
    @abstractmethod
    def get_asset_info(self, symbol: str) -> AssetInfo:
        """
        Get information about an asset.
        
        Args:
            symbol: Asset symbol
            
        Returns:
            AssetInfo object
        """
        pass
    
    def load_returns(self, 
                    assets: List[str], 
                    start_date: Union[str, date, datetime],
                    end_date: Union[str, date, datetime],
                    return_type: str = "log",
                    **kwargs) -> Returns:
        """
        Load return data for given assets.
        
        Args:
            assets: List of asset symbols
            start_date: Start date for data
            end_date: End date for data
            return_type: Type of returns ('simple' or 'log')
            **kwargs: Additional parameters
            
        Returns:
            DataFrame with dates as index and assets as columns
        """
        # Load prices first
        prices = self.load_prices(assets, start_date, end_date, **kwargs)
        
        # Calculate returns
        if return_type == "log":
            returns = np.log(prices / prices.shift(1)).dropna()
        elif return_type == "simple":
            returns = prices.pct_change().dropna()
        else:
            raise InvalidParameterError("return_type must be 'simple' or 'log'")
        
        return returns
    
    def validate_symbols(self, symbols: List[str]) -> List[str]:
        """
        Validate that symbols are available from this data source.
        
        Args:
            symbols: List of asset symbols to validate
            
        Returns:
            List of valid symbols
        """
        valid_symbols = []
        for symbol in symbols:
            try:
                info = self.get_asset_info(symbol)
                if info.symbol:
                    valid_symbols.append(symbol)
            except Exception:
                continue
        
        return valid_symbols
    
    def get_metadata(self) -> Dict[str, Any]:
        """
        Get metadata about this data source.
        
        Returns:
            Dictionary with metadata information
        """
        return {
            "source_name": self.source_name,
            "description": self.__doc__ or "No description available",
            "capabilities": self._get_capabilities()
        }
    
    def _get_capabilities(self) -> List[str]:
        """Get list of capabilities supported by this loader."""
        capabilities = ["load_prices", "load_returns"]
        
        # Check if additional methods are implemented
        if hasattr(self, 'get_fundamentals'):
            capabilities.append("fundamentals")
        if hasattr(self, 'get_options_data'):
            capabilities.append("options")
        if hasattr(self, 'get_earnings'):
            capabilities.append("earnings")
            
        return capabilities
    
    def _validate_date_range(self, start_date: date, end_date: date) -> None:
        """Validate date range."""
        if start_date >= end_date:
            raise InvalidParameterError("start_date must be before end_date")
        
        if (end_date - start_date).days < 1:
            raise InvalidParameterError("Date range must be at least 1 day")
    
    def _normalize_dates(self, 
                        start_date: Union[str, date, datetime],
                        end_date: Union[str, date, datetime]) -> tuple[date, date]:
        """Normalize dates to date objects."""
        if isinstance(start_date, str):
            start_date = pd.to_datetime(start_date).date()
        elif isinstance(start_date, datetime):
            start_date = start_date.date()
            
        if isinstance(end_date, str):
            end_date = pd.to_datetime(end_date).date()
        elif isinstance(end_date, datetime):
            end_date = end_date.date()
        
        self._validate_date_range(start_date, end_date)
        return start_date, end_date
