"""Global constants for quantum finance package."""

import numpy as np

# Financial constants
TRADING_DAYS_PER_YEAR = 252
CALENDAR_DAYS_PER_YEAR = 365
HOURS_PER_TRADING_DAY = 6.5  # NYSE market hours
RISK_FREE_RATE_DEFAULT = 0.02  # 2% annual risk-free rate

# Risk analysis constants
DEFAULT_CONFIDENCE_LEVELS = [0.90, 0.95, 0.99]
DEFAULT_VAR_CONFIDENCE = 0.95
DEFAULT_TIME_HORIZON = 1  # days
MAX_MONTE_CARLO_SIMULATIONS = 1_000_000
MIN_MONTE_CARLO_SIMULATIONS = 1_000

# Portfolio optimization constants
MIN_WEIGHT_DEFAULT = 0.0
MAX_WEIGHT_DEFAULT = 1.0
MAX_LEVERAGE_DEFAULT = 1.0
PORTFOLIO_TOLERANCE = 1e-6
MAX_OPTIMIZATION_ITERATIONS = 1000

# Quantum computing constants
DEFAULT_QUANTUM_BACKEND = "aer_simulator"
DEFAULT_SHOTS = 1000
MIN_SHOTS = 100
MAX_SHOTS = 100_000
DEFAULT_OPTIMIZATION_LEVEL = 1
MAX_QUBITS_SIMULATOR = 32
MAX_QUBITS_HARDWARE = 127  # Example hardware limit

# Quantum algorithm constants
DEFAULT_AMPLITUDE_ESTIMATION_EPSILON = 0.01
DEFAULT_VQE_MAX_ITERATIONS = 100
DEFAULT_QAOA_LAYERS = 2
CONVERGENCE_THRESHOLD = 1e-6

# Data validation constants
MIN_HISTORICAL_DAYS = 30
RECOMMENDED_HISTORICAL_DAYS = 252  # 1 year
MAX_MISSING_DATA_RATIO = 0.1  # 10%
OUTLIER_THRESHOLD_STDEV = 5.0

# Cache constants
DEFAULT_CACHE_TTL = 3600  # Seconds
MAX_CACHE_SIZE_MB = 1000  # 1 GB
CACHE_CLEANUP_INTERVAL = 86400  # 24 hours

# API constants
API_VERSION = "v1"
MAX_API_REQUESTS_PER_MINUTE = 60
DEFAULT_API_TIMEOUT = 30  # Seconds
MAX_BATCH_SIZE = 100

# Visualization constants
DEFAULT_FIGURE_SIZE = (12, 8)
DEFAULT_DPI = 300
COLOR_PALETTE = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'
]

# Mathematical constants
EPSILON = np.finfo(float).eps
SQRT_TRADING_DAYS = np.sqrt(TRADING_DAYS_PER_YEAR)
LOG_2 = np.log(2)
PI = np.pi
E = np.e

# Asset classes
ASSET_CLASSES = {
    'EQUITY': 'equity',
    'BOND': 'bond', 
    'COMMODITY': 'commodity',
    'CURRENCY': 'currency',
    'CRYPTO': 'cryptocurrency',
    'REIT': 'real_estate',
    'ETF': 'etf'
}

# Market identifiers
MAJOR_EXCHANGES = {
    'NYSE': 'New York Stock Exchange',
    'NASDAQ': 'NASDAQ',
    'LSE': 'London Stock Exchange',
    'TSE': 'Tokyo Stock Exchange',
    'HKSE': 'Hong Kong Stock Exchange',
    'SSE': 'Shanghai Stock Exchange'
}

# Currency codes (ISO 4217)
MAJOR_CURRENCIES = ['USD', 'EUR', 'GBP', 'JPY', 'CHF', 'CAD', 'AUD', 'CNY']

# Regular expressions for validation (examples)
TICKER_REGEX = r'^[A-Z]{1,5}$'
DATE_REGEX = r'^\d{4}-\d{2}-\d{2}$'

# Error messages
ERROR_MESSAGES = {
    'INSUFFICIENT_DATA': 'Insufficient historical data for analysis',
    'INVALID_WEIGHTS': 'Portfolio weights must sum to 1.0',
    'INVALID_CONFIDENCE': 'Confidence level must be between 0 and 1',
    'QUANTUM_BACKEND_ERROR': 'Quantum backend execution failed',
    'DATA_LOAD_ERROR': 'Failed to load market data',
    'OPTIMIZATION_FAILED': 'Portfolio optimization failed to converge'
}
