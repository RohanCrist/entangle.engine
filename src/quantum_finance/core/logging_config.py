"""Logging configuration for quantum finance package."""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import json
from datetime import datetime

from .constants import DEFAULT_CACHE_TTL


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_entry = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry['exception'] = self.formatException(record.exc_info)
        
        # Add extra fields if present
        if hasattr(record, 'extra_fields'):
            log_entry.update(record.extra_fields)
        
        return json.dumps(log_entry)


class QuantumFinanceFilter(logging.Filter):
    """Custom filter for quantum finance logs."""
    
    def filter(self, record: logging.LogRecord) -> bool:
        """Filter log records."""
        # Add quantum finance context to all records
        if not hasattr(record, 'component'):
            if 'quantum' in record.name:
                record.component = 'quantum'
            elif 'classical' in record.name:
                record.component = 'classical'
            elif 'data' in record.name:
                record.component = 'data'
            elif 'api' in record.name:
                record.component = 'api'
            else:
                record.component = 'core'
        
        return True


def setup_logging(
    log_level: str = "INFO",
    log_dir: Optional[Path] = None,
    use_json_format: bool = False,
    enable_file_logging: bool = True,
    max_file_size: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5
) -> None:
    """
    Setup logging configuration.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files
        use_json_format: Whether to use JSON formatting
        enable_file_logging: Whether to enable file logging
        max_file_size: Maximum size of log files in bytes
        backup_count: Number of backup log files to keep
    """
    # Create log directory if specified
    if log_dir:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
    else:
        log_dir = Path("results") / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level.upper()))
    
    # Clear any existing handlers
    root_logger.handlers.clear()
    
    # Setup formatters
    if use_json_format:
        formatter = JSONFormatter()
    else:
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(module)s - %(funcName)s - %(lineno)d - %(message)s'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    console_handler.addFilter(QuantumFinanceFilter())
    root_logger.addHandler(console_handler)
    
    # File handler for general logs
    if enable_file_logging:
        file_handler = logging.handlers.RotatingFileHandler(
            log_dir / "quantum_finance.log",
            maxBytes=max_file_size,
            backupCount=backup_count
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(detailed_formatter)
        file_handler.addFilter(QuantumFinanceFilter())
        root_logger.addHandler(file_handler)
        
        # Error-only file handler
        error_handler = logging.handlers.RotatingFileHandler(
            log_dir / "errors.log",
            maxBytes=max_file_size,
            backupCount=backup_count
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(detailed_formatter)
        error_handler.addFilter(QuantumFinanceFilter())
        root_logger.addHandler(error_handler)
    
    # Configure specific loggers
    configure_package_loggers(log_level)
    
    # Log startup message
    logger = logging.getLogger(__name__)
    logger.info("Logging system initialized", extra={
        'extra_fields': {
            'log_level': log_level,
            'log_dir': str(log_dir),
            'json_format': use_json_format,
            'file_logging': enable_file_logging
        }
    })


def configure_package_loggers(log_level: str = "INFO") -> None:
    """Configure loggers for different package components."""
    
    # Quantum finance package logger
    qf_logger = logging.getLogger('quantum_finance')
    qf_logger.setLevel(getattr(logging, log_level.upper()))
    
    # Component-specific loggers
    loggers_config = {
        'quantum_finance.core': logging.INFO,
        'quantum_finance.data': logging.INFO,
        'quantum_finance.classical': logging.INFO,
        'quantum_finance.quantum': logging.INFO,
        'quantum_finance.pipelines': logging.INFO,
        'quantum_finance.api': logging.INFO,
        'quantum_finance.visualization': logging.WARNING,
    }
    
    for logger_name, level in loggers_config.items():
        logger = logging.getLogger(logger_name)
        logger.setLevel(level)
    
    # Third-party loggers - reduce verbosity
    third_party_loggers = {
        'qiskit': logging.WARNING,
        'matplotlib': logging.WARNING,
        'urllib3': logging.WARNING,
        'requests': logging.WARNING,
        'yfinance': logging.WARNING,
    }
    
    for logger_name, level in third_party_loggers.items():
        logger = logging.getLogger(logger_name)
        logger.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with the given name.
    
    Args:
        name: Logger name (typically __name__)
        
    Returns:
        Configured logger instance
    """
    return logging.getLogger(name)


def log_function_call(func):
    """Decorator to log function calls."""
    def wrapper(*args, **kwargs):
        logger = get_logger(func.__module__)
        logger.debug(f"Calling {func.__name__} with args={args}, kwargs={kwargs}")
        
        try:
            result = func(*args, **kwargs)
            logger.debug(f"{func.__name__} completed successfully")
            return result
        except Exception as e:
            logger.error(f"{func.__name__} failed with error: {e}", exc_info=True)
            raise
    
    return wrapper


def log_execution_time(func):
    """Decorator to log function execution time."""
    def wrapper(*args, **kwargs):
        import time
        logger = get_logger(func.__module__)
        
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            execution_time = time.time() - start_time
            logger.info(f"{func.__name__} executed in {execution_time:.4f} seconds")
            return result
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"{func.__name__} failed after {execution_time:.4f} seconds", exc_info=True)
            raise
    
    return wrapper


class LogContext:
    """Context manager for adding extra fields to log records."""
    
    def __init__(self, logger: logging.Logger, **extra_fields):
        """
        Initialize log context.
        
        Args:
            logger: Logger instance
            **extra_fields: Additional fields to add to log records
        """
        self.logger = logger
        self.extra_fields = extra_fields
        self.old_makeRecord = None
    
    def __enter__(self):
        """Enter context."""
        self.old_makeRecord = self.logger.makeRecord
        
        def makeRecord(*args, **kwargs):
            record = self.old_makeRecord(*args, **kwargs)
            if not hasattr(record, 'extra_fields'):
                record.extra_fields = {}
            record.extra_fields.update(self.extra_fields)
            return record
        
        self.logger.makeRecord = makeRecord
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context."""
        self.logger.makeRecord = self.old_makeRecord


# Initialize logging with default configuration
def init_default_logging():
    """Initialize logging with default configuration."""
    try:
        from .config import get_settings
        settings = get_settings()
        setup_logging(
            log_level=settings.log_level,
            use_json_format=settings.environment == "production",
            enable_file_logging=True
        )
    except ImportError:
        # Fallback if config is not available
        setup_logging(log_level="INFO")
