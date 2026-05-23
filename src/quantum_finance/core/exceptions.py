"""Custom exceptions for quantum finance package."""


class QuantumFinanceError(Exception):
    """Base exception for quantum finance package."""
    pass


class DataError(QuantumFinanceError):
    """Exception raised for data-related errors."""
    pass


class DataLoadError(DataError):
    """Exception raised when data loading fails."""
    pass


class DataValidationError(DataError):
    """Exception raised when data validation fails."""
    pass


class ConfigurationError(QuantumFinanceError):
    """Exception raised for configuration errors."""
    pass


class QuantumBackendError(QuantumFinanceError):
    """Exception raised for quantum backend errors."""
    pass


class QuantumExecutionError(QuantumBackendError):
    """Exception raised when quantum execution fails."""
    pass


class OptimizationError(QuantumFinanceError):
    """Exception raised for optimization errors."""
    pass


class RiskCalculationError(QuantumFinanceError):
    """Exception raised for risk calculation errors."""
    pass


class InsufficientDataError(DataError):
    """Exception raised when insufficient data is available."""
    pass


class InvalidParameterError(QuantumFinanceError):
    """Exception raised for invalid parameters."""
    pass


class PortfolioError(QuantumFinanceError):
    """Exception raised for portfolio-related errors."""
    pass


class WeightValidationError(PortfolioError):
    """Exception raised when portfolio weights are invalid."""
    pass


class BackendNotAvailableError(QuantumBackendError):
    """Exception raised when quantum backend is not available."""
    pass


class CircuitExecutionError(QuantumExecutionError):
    """Exception raised when quantum circuit execution fails."""
    pass


class AmplitudeEstimationError(QuantumExecutionError):
    """Exception raised for amplitude estimation errors."""
    pass


class VQEOptimizationError(OptimizationError):
    """Exception raised for VQE optimization errors."""
    pass


class QAOAOptimizationError(OptimizationError):
    """Exception raised for QAOA optimization errors."""
    pass

