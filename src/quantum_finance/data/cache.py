"""Data caching utilities."""

import pickle
import hashlib
import json
from pathlib import Path
from typing import Any, Optional, Dict, Union
from datetime import datetime, timedelta
import pandas as pd

from ..core.config import get_config
from ..core.exceptions import DataLoadError


class DataCache:
    """Simple file-based cache for financial data."""
    
    def __init__(self, cache_dir: Optional[Union[str, Path]] = None, ttl: int = 3600):
        """
        Initialize data cache.
        
        Args:
            cache_dir: Directory for cache files
            ttl: Time to live in seconds
        """
        if cache_dir is None:
            config = get_config()
            cache_dir = config.settings.cache_dir
        
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl
        
        # Create cache metadata file
        self.metadata_file = self.cache_dir / "cache_metadata.json"
        self.metadata = self._load_metadata()
    
    def _load_metadata(self) -> Dict[str, Any]:
        """Load cache metadata."""
        if self.metadata_file.exists():
            try:
                with open(self.metadata_file, 'r') as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}
    
    def _save_metadata(self) -> None:
        """Save cache metadata."""
        try:
            with open(self.metadata_file, 'w') as f:
                json.dump(self.metadata, f, indent=2, default=str)
        except Exception:
            pass
    
    def _generate_key(self, data: Any) -> str:
        """Generate cache key from data."""
        if isinstance(data, (str, int, float)):
            key_string = str(data)
        elif isinstance(data, (list, tuple)):
            key_string = str(sorted(data) if all(isinstance(x, (str, int, float)) for x in data) else data)
        elif isinstance(data, dict):
            key_string = json.dumps(data, sort_keys=True, default=str)
        else:
            key_string = str(data)
        
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _get_cache_path(self, key: str) -> Path:
        """Get cache file path for key."""
        return self.cache_dir / f"{key}.pkl"
    
    def get(self, key: str) -> Optional[Any]:
        """
        Get data from cache.
        
        Args:
            key: Cache key
            
        Returns:
            Cached data or None if not found/expired
        """
        cache_path = self._get_cache_path(key)
        
        if not cache_path.exists():
            return None
        
        # Check if expired
        if key in self.metadata:
            cached_time = datetime.fromisoformat(self.metadata[key]['timestamp'])
            if datetime.now() - cached_time > timedelta(seconds=self.ttl):
                # Remove expired cache
                self.delete(key)
                return None
        
        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except Exception:
            # Remove corrupted cache
            self.delete(key)
            return None
    
    def set(self, key: str, data: Any, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Store data in cache.
        
        Args:
            key: Cache key
            data: Data to cache
            metadata: Optional metadata
        """
        cache_path = self._get_cache_path(key)
        
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(data, f)
            
            # Update metadata
            self.metadata[key] = {
                'timestamp': datetime.now().isoformat(),
                'size': cache_path.stat().st_size,
                'metadata': metadata or {}
            }
            
            self._save_metadata()
            
        except Exception as e:
            raise DataLoadError(f"Failed to cache data: {str(e)}")
    
    def delete(self, key: str) -> None:
        """
        Delete data from cache.
        
        Args:
            key: Cache key to delete
        """
        cache_path = self._get_cache_path(key)
        
        if cache_path.exists():
            cache_path.unlink()
        
        if key in self.metadata:
            del self.metadata[key]
            self._save_metadata()
    
    def clear(self) -> None:
        """Clear all cached data."""
        for cache_file in self.cache_dir.glob("*.pkl"):
            cache_file.unlink()
        
        self.metadata.clear()
        self._save_metadata()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_size = sum(
            self.metadata[key].get('size', 0) 
            for key in self.metadata
        )
        
        return {
            'total_items': len(self.metadata),
            'total_size_mb': total_size / (1024 * 1024),
            'cache_dir': str(self.cache_dir),
            'ttl_hours': self.ttl / 3600
        }
    
    def cleanup_expired(self) -> int:
        """
        Clean up expired cache entries.
        
        Returns:
            Number of entries cleaned up
        """
        expired_keys = []
        current_time = datetime.now()
        
        for key, meta in self.metadata.items():
            cached_time = datetime.fromisoformat(meta['timestamp'])
            if current_time - cached_time > timedelta(seconds=self.ttl):
                expired_keys.append(key)
        
        for key in expired_keys:
            self.delete(key)
        
        return len(expired_keys)


# Global cache instance
_cache = None


def get_cache() -> DataCache:
    """Get global cache instance."""
    global _cache
    if _cache is None:
        _cache = DataCache()
    return _cache


def cache_data(key: str, data: Any, ttl: Optional[int] = None) -> None:
    """
    Cache data with given key.
    
    Args:
        key: Cache key
        data: Data to cache
        ttl: Time to live (uses default if None)
    """
    cache = get_cache()
    if ttl is not None:
        # Create temporary cache with custom TTL
        temp_cache = DataCache(ttl=ttl)
        temp_cache.set(key, data)
    else:
        cache.set(key, data)


def get_cached_data(key: str) -> Optional[Any]:
    """
    Get cached data by key.
    
    Args:
        key: Cache key
        
    Returns:
        Cached data or None
    """
    cache = get_cache()
    return cache.get(key)


def clear_cache() -> None:
    """Clear all cached data."""
    cache = get_cache()
    cache.clear()


def cache_dataframe(df: pd.DataFrame, 
                   cache_key: str,
                   ttl: Optional[int] = None) -> None:
    """
    Cache DataFrame with compression.
    
    Args:
        df: DataFrame to cache
        cache_key: Cache key
        ttl: Time to live
    """
    cache_data(cache_key, df, ttl)


def get_cached_dataframe(cache_key: str) -> Optional[pd.DataFrame]:
    """
    Get cached DataFrame.
    
    Args:
        cache_key: Cache key
        
    Returns:
        Cached DataFrame or None
    """
    return get_cached_data(cache_key)
