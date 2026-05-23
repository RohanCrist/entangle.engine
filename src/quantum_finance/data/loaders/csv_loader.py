"""CSV file data loader implementation."""

import pandas as pd
import numpy as np
from typing import List, Union, Optional, Dict, Any
from datetime import datetime, date
from pathlib import Path

from .base import BaseDataLoader
from ...core.types import Prices, AssetInfo
from ...core.exceptions import DataLoadError, DataValidationError


class CSVLoader(BaseDataLoader):
    """Data loader for CSV files."""
    
    def __init__(self, data_directory: Union[str, Path] = "data/raw"):
        """
        Initialize CSV loader.
        
        Args:
            data_directory: Directory containing CSV files
        """
        super().__init__()
        self.data_directory = Path(data_directory)
        self.data_directory.mkdir(parents=True, exist_ok=True)
        
        # Asset info cache
        self.asset_info_cache = {}
    
    def load_prices(self, 
                   assets: List[str], 
                   start_date: Union[str, date, datetime],
                   end_date: Union[str, date, datetime],
                   filename: Optional[str] = None,
                   date_column: str = "Date",
                   price_column: str = "Close",
                   **kwargs) -> Prices:
        """
        Load price data from CSV files.
        
        Args:
            assets: List of asset symbols
            start_date: Start date for data
            end_date: End date for data
            filename: Specific CSV filename to load from
            date_column: Name of the date column
            price_column: Name of the price column
            **kwargs: Additional pandas.read_csv parameters
            
        Returns:
            DataFrame with dates as index and assets as columns
        """
        try:
            # Normalize dates
            start_date, end_date = self._normalize_dates(start_date, end_date)
            
            if filename:
                # Load from single file
                return self._load_from_single_file(
                    filename, assets, start_date, end_date, 
                    date_column, price_column, **kwargs
                )
            else:
                # Load from multiple files (one per asset)
                return self._load_from_multiple_files(
                    assets, start_date, end_date,
                    date_column, price_column, **kwargs
                )
                
        except Exception as e:
            raise DataLoadError(f"Failed to load CSV data: {str(e)}")
    
    def _load_from_single_file(self,
                              filename: str,
                              assets: List[str],
                              start_date: date,
                              end_date: date,
                              date_column: str,
                              price_column: str,
                              **kwargs) -> Prices:
        """Load data from a single CSV file containing multiple assets."""
        file_path = self.data_directory / filename
        
        if not file_path.exists():
            raise DataLoadError(f"CSV file not found: {file_path}")
        
        # Load CSV
        df = pd.read_csv(file_path, **kwargs)
        
        # Validate required columns
        if date_column not in df.columns:
            raise DataValidationError(f"Date column '{date_column}' not found in CSV")
        
        # Parse dates
        df[date_column] = pd.to_datetime(df[date_column])
        df = df.set_index(date_column)
        
        # Filter by date range
        df = df.loc[start_date:end_date]
        
        # Extract price columns for requested assets
        price_columns = []
        for asset in assets:
            # Look for columns that might contain the asset symbol
            matching_cols = [col for col in df.columns if asset in col and price_column in col]
            if matching_cols:
                price_columns.append(matching_cols[0])
            elif asset in df.columns:
                price_columns.append(asset)
            else:
                raise DataValidationError(f"Asset '{asset}' not found in CSV")
        
        # Create price DataFrame
        prices = df[price_columns].copy()
        prices.columns = assets
        
        return self._clean_price_data(prices)
    
    def _load_from_multiple_files(self,
                                 assets: List[str],
                                 start_date: date,
                                 end_date: date,
                                 date_column: str,
                                 price_column: str,
                                 **kwargs) -> Prices:
        """Load data from multiple CSV files (one per asset)."""
        price_data = {}
        
        for asset in assets:
            # Try different filename patterns
            possible_filenames = [
                f"{asset}.csv",
                f"{asset}_prices.csv",
                f"{asset.lower()}.csv",
                f"{asset}_historical_data.csv"
            ]
            
            file_found = False
            for filename in possible_filenames:
                file_path = self.data_directory / filename
                
                if file_path.exists():
                    try:
                        # Load individual asset data
                        df = pd.read_csv(file_path, **kwargs)
                        
                        # Validate columns
                        if date_column not in df.columns:
                            continue
                        if price_column not in df.columns:
                            continue
                        
                        # Parse dates and set index
                        df[date_column] = pd.to_datetime(df[date_column])
                        df = df.set_index(date_column)
                        
                        # Filter by date range
                        df = df.loc[start_date:end_date]
                        
                        # Extract price data
                        price_data[asset] = df[price_column]
                        file_found = True
                        break
                        
                    except Exception:
                        continue
            
            if not file_found:
                raise DataLoadError(f"No valid CSV file found for asset '{asset}'")
        
        # Combine into single DataFrame
        prices = pd.DataFrame(price_data)
        
        return self._clean_price_data(prices)
    
    def get_asset_info(self, symbol: str) -> AssetInfo:
        """
        Get asset information from CSV metadata file or return basic info.
        
        Args:
            symbol: Asset symbol
            
        Returns:
            AssetInfo object
        """
        if symbol in self.asset_info_cache:
            return self.asset_info_cache[symbol]
        
        # Try to load from metadata file
        metadata_file = self.data_directory / "asset_metadata.csv"
        
        if metadata_file.exists():
            try:
                metadata = pd.read_csv(metadata_file)
                
                if 'symbol' in metadata.columns:
                    asset_row = metadata[metadata['symbol'] == symbol]
                    
                    if not asset_row.empty:
                        row = asset_row.iloc[0]
                        info = AssetInfo(
                            symbol=symbol,
                            name=row.get('name'),
                            sector=row.get('sector'),
                            market_cap=row.get('market_cap'),
                            currency=row.get('currency', 'USD'),
                            exchange=row.get('exchange')
                        )
                        
                        self.asset_info_cache[symbol] = info
                        return info
                        
            except Exception:
                pass
        
        # Return basic info if metadata not available
        info = AssetInfo(symbol=symbol)
        self.asset_info_cache[symbol] = info
        return info
    
    def list_available_assets(self) -> List[str]:
        """
        List all available assets in the data directory.
        
        Returns:
            List of asset symbols
        """
        assets = []
        
        # Look for individual asset files
        for csv_file in self.data_directory.glob("*.csv"):
            if csv_file.name == "asset_metadata.csv":
                continue
                
            # Extract asset symbol from filename
            asset_symbol = csv_file.stem
            
            # Remove common suffixes
            suffixes = ["_prices", "_historical_data", "_data"]
            for suffix in suffixes:
                if asset_symbol.endswith(suffix):
                    asset_symbol = asset_symbol[:-len(suffix)]
                    break
            
            assets.append(asset_symbol.upper())
        
        return sorted(list(set(assets)))
    
    def _clean_price_data(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Clean and validate price data."""
        # Remove rows with all NaN values
        prices = prices.dropna(how='all')
        
        # Forward fill missing values (limited)
        prices = prices.fillna(method='ffill', limit=5)
        
        # Remove remaining NaN values
        prices = prices.dropna()
        
        # Ensure prices are positive
        prices = prices[prices > 0]
        
        # Sort by date
        prices = prices.sort_index()
        
        return prices
    
    def save_prices(self, 
                   prices: pd.DataFrame,
                   filename: str,
                   date_column: str = "Date",
                   **kwargs) -> None:
        """
        Save price data to CSV file.
        
        Args:
            prices: DataFrame with price data
            filename: Output filename
            date_column: Name for the date column
            **kwargs: Additional pandas.to_csv parameters
        """
        file_path = self.data_directory / filename
        
        # Prepare data for saving
        df = prices.copy()
        df.index.name = date_column
        
        # Save to CSV
        df.to_csv(file_path, **kwargs)
