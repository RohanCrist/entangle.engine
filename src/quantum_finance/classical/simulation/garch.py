"""GARCH models for volatility modeling and simulation."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any, Tuple
from scipy import optimize, stats
import warnings

from ...core.types import Returns
from ...core.constants import TRADING_DAYS_PER_YEAR
from ...core.exceptions import RiskCalculationError, InvalidParameterError
from ...core.utils import validate_input, timing_decorator


class GARCHModel:
    """GARCH(1,1) model for volatility modeling."""
    
    def __init__(self):
        """Initialize GARCH model."""
        self.params = None
        self.fitted = False
        self.log_likelihood = None
        self.residuals = None
        self.conditional_volatility = None
    
    @validate_input
    def fit(self, returns: Union[pd.Series, np.ndarray]) -> 'GARCHModel':
        """
        Fit GARCH(1,1) model to return data.
        
        Args:
            returns: Return time series
            
        Returns:
            Self for method chaining
        """
        if isinstance(returns, pd.Series):
            returns = returns.values
        
        returns = returns[~np.isnan(returns)]
        
        if len(returns) < 50:
            raise InvalidParameterError("Need at least 50 observations for GARCH fitting")
        
        # Initial parameter estimates
        initial_params = self._get_initial_params(returns)
        
        # Optimize log-likelihood
        try:
            result = optimize.minimize(
                self._negative_log_likelihood,
                initial_params,
                args=(returns,),
                method='L-BFGS-B',
                bounds=[(1e-6, 1.0), (0.01, 0.99), (0.01, 0.99)],
                options={'maxiter': 1000}
            )
            
            if result.success:
                self.params = {
                    'omega': result.x[0],
                    'alpha': result.x[1],
                    'beta': result.x[2]
                }
                self.fitted = True
                self.log_likelihood = -result.fun
                
                # Calculate fitted values
                self._calculate_fitted_values(returns)
            else:
                raise RiskCalculationError("GARCH optimization failed to converge")
                
        except Exception as e:
            raise RiskCalculationError(f"GARCH fitting failed: {str(e)}")
        
        return self
    
    def _get_initial_params(self, returns: np.ndarray) -> np.ndarray:
        """Get initial parameter estimates."""
        # Simple initial estimates
        unconditional_var = np.var(returns)
        omega = 0.1 * unconditional_var
        alpha = 0.1
        beta = 0.8
        
        return np.array([omega, alpha, beta])
    
    def _negative_log_likelihood(self, params: np.ndarray, returns: np.ndarray) -> float:
        """Calculate negative log-likelihood for optimization."""
        omega, alpha, beta = params
        
        # Check parameter constraints
        if omega <= 0 or alpha <= 0 or beta <= 0:
            return 1e6
        if alpha + beta >= 1:
            return 1e6
        
        n = len(returns)
        
        # Initialize conditional variance
        sigma2 = np.zeros(n)
        sigma2[0] = np.var(returns)  # Unconditional variance
        
        # Calculate conditional variances
        for t in range(1, n):
            sigma2[t] = omega + alpha * returns[t-1]**2 + beta * sigma2[t-1]
        
        # Avoid numerical issues
        sigma2 = np.maximum(sigma2, 1e-8)
        
        # Calculate log-likelihood
        log_likelihood = -0.5 * np.sum(
            np.log(2 * np.pi) + np.log(sigma2) + returns**2 / sigma2
        )
        
        return -log_likelihood
    
    def _calculate_fitted_values(self, returns: np.ndarray) -> None:
        """Calculate fitted conditional volatilities and residuals."""
        omega, alpha, beta = self.params['omega'], self.params['alpha'], self.params['beta']
        
        n = len(returns)
        sigma2 = np.zeros(n)
        sigma2[0] = np.var(returns)
        
        for t in range(1, n):
            sigma2[t] = omega + alpha * returns[t-1]**2 + beta * sigma2[t-1]
        
        self.conditional_volatility = np.sqrt(sigma2)
        self.residuals = returns / self.conditional_volatility
    
    def predict_volatility(self, horizon: int = 1) -> np.ndarray:
        """
        Predict future volatility.
        
        Args:
            horizon: Number of periods ahead to predict
            
        Returns:
            Array of predicted volatilities
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        
        omega, alpha, beta = self.params['omega'], self.params['alpha'], self.params['beta']
        
        # Current conditional variance
        current_sigma2 = self.conditional_volatility[-1]**2
        
        # Unconditional variance (long-term)
        unconditional_var = omega / (1 - alpha - beta)
        
        predicted_volatilities = np.zeros(horizon)
        
        for h in range(horizon):
            if h == 0:
                # One-step ahead
                predicted_var = omega + (alpha + beta) * current_sigma2
            else:
                # Multi-step ahead
                persistence = (alpha + beta)**h
                predicted_var = unconditional_var + persistence * (current_sigma2 - unconditional_var)
            
            predicted_volatilities[h] = np.sqrt(predicted_var)
        
        return predicted_volatilities
    
    def simulate(self, 
                n_simulations: int = 1000,
                horizon: int = 252,
                random_seed: Optional[int] = None) -> np.ndarray:
        """
        Simulate GARCH process.
        
        Args:
            n_simulations: Number of simulation paths
            horizon: Number of periods to simulate
            random_seed: Random seed for reproducibility
            
        Returns:
            Simulated return paths [n_simulations, horizon]
        """
        if not self.fitted:
            raise ValueError("Model must be fitted before simulation")
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        omega, alpha, beta = self.params['omega'], self.params['alpha'], self.params['beta']
        
        # Initialize arrays
        simulated_returns = np.zeros((n_simulations, horizon))
        
        for sim in range(n_simulations):
            # Initialize with current volatility
            sigma2 = self.conditional_volatility[-1]**2
            
            for t in range(horizon):
                # Generate standardized innovation
                epsilon = np.random.standard_normal()
                
                # Current return
                return_t = np.sqrt(sigma2) * epsilon
                simulated_returns[sim, t] = return_t
                
                # Update volatility for next period
                sigma2 = omega + alpha * return_t**2 + beta * sigma2
        
        return simulated_returns
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information and diagnostics."""
        if not self.fitted:
            return {'fitted': False}
        
        omega, alpha, beta = self.params['omega'], self.params['alpha'], self.params['beta']
        
        return {
            'fitted': True,
            'parameters': self.params,
            'persistence': alpha + beta,
            'unconditional_volatility': np.sqrt(omega / (1 - alpha - beta)),
            'log_likelihood': self.log_likelihood,
            'aic': -2 * self.log_likelihood + 2 * 3,  # 3 parameters
            'bic': -2 * self.log_likelihood + np.log(len(self.residuals)) * 3
        }


def fit_garch_model(returns: Union[pd.Series, np.ndarray]) -> GARCHModel:
    """
    Fit GARCH(1,1) model to returns.
    
    Args:
        returns: Return time series
        
    Returns:
        Fitted GARCH model
    """
    model = GARCHModel()
    return model.fit(returns)


def garch_var_forecast(returns: Union[pd.Series, np.ndarray],
                      confidence_level: float = 0.95,
                      horizon: int = 1) -> Dict[str, float]:
    """
    Calculate VaR forecast using GARCH model.
    
    Args:
        returns: Historical returns
        confidence_level: Confidence level for VaR
        horizon: Forecast horizon
        
    Returns:
        Dictionary with VaR forecast
    """
    # Fit GARCH model
    garch_model = fit_garch_model(returns)
    
    # Predict volatility
    predicted_vol = garch_model.predict_volatility(horizon)
    
    # Calculate VaR assuming normal distribution
    z_score = stats.norm.ppf(1 - confidence_level)
    
    if horizon == 1:
        var_forecast = -z_score * predicted_vol[0]
    else:
        # Multi-period VaR (square root of time scaling)
        aggregated_vol = np.sqrt(np.sum(predicted_vol**2))
        var_forecast = -z_score * aggregated_vol
    
    return {
        'var_forecast': var_forecast,
        'predicted_volatility': predicted_vol,
        'garch_params': garch_model.params,
        'model_info': garch_model.get_model_info()
    }


def garch_simulation_var(returns: Union[pd.Series, np.ndarray],
                        confidence_level: float = 0.95,
                        n_simulations: int = 10000,
                        horizon: int = 1,
                        random_seed: Optional[int] = None) -> Dict[str, float]:
    """
    Calculate VaR using GARCH simulation.
    
    Args:
        returns: Historical returns
        confidence_level: Confidence level for VaR
        n_simulations: Number of simulations
        horizon: Time horizon
        random_seed: Random seed
        
    Returns:
        Dictionary with VaR estimates
    """
    # Fit GARCH model
    garch_model = fit_garch_model(returns)
    
    # Simulate GARCH paths
    simulated_returns = garch_model.simulate(n_simulations, horizon, random_seed)
    
    # Calculate cumulative returns for each path
    if horizon == 1:
        path_returns = simulated_returns[:, 0]
    else:
        path_returns = np.sum(simulated_returns, axis=1)
    
    # Calculate VaR
    percentile = (1 - confidence_level) * 100
    var_estimate = -np.percentile(path_returns, percentile)
    
    return {
        'var_estimate': var_estimate,
        'mean_return': np.mean(path_returns),
        'std_return': np.std(path_returns),
        'skewness': stats.skew(path_returns),
        'kurtosis': stats.kurtosis(path_returns),
        'garch_params': garch_model.params,
        'n_simulations': n_simulations,
        'horizon': horizon
    }


class EGARCHModel:
    """Exponential GARCH model for asymmetric volatility."""
    
    def __init__(self):
        """Initialize EGARCH model."""
        self.params = None
        self.fitted = False
    
    def fit(self, returns: Union[pd.Series, np.ndarray]) -> 'EGARCHModel':
        """
        Fit EGARCH model (simplified implementation).
        
        Args:
            returns: Return time series
            
        Returns:
            Self for method chaining
        """
        # Simplified EGARCH implementation
        # In practice, would use more sophisticated estimation
        if isinstance(returns, pd.Series):
            returns = returns.values
        
        returns = returns[~np.isnan(returns)]
        
        # Use GARCH as approximation for now
        garch_model = GARCHModel()
        garch_model.fit(returns)
        
        # Convert GARCH parameters to EGARCH approximation
        self.params = {
            'omega': np.log(garch_model.params['omega']),
            'alpha': garch_model.params['alpha'],
            'gamma': 0.1,  # Asymmetry parameter
            'beta': garch_model.params['beta']
        }
        
        self.fitted = True
        return self
    
    def predict_volatility(self, horizon: int = 1) -> np.ndarray:
        """Predict volatility using EGARCH."""
        # Simplified prediction
        if not self.fitted:
            raise ValueError("Model must be fitted before prediction")
        
        # Use exponential of log-volatility
        base_vol = np.exp(self.params['omega'])
        return np.full(horizon, base_vol)
