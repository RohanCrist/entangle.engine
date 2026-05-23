"""Value at Risk (VaR) calculation methods."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any
from scipy import stats
from sklearn.mixture import GaussianMixture

from ...core.types import Returns, Prices
from ...core.constants import TRADING_DAYS_PER_YEAR, DEFAULT_VAR_CONFIDENCE
from ...core.exceptions import RiskCalculationError, InvalidParameterError
from ...core.utils import validate_input, timing_decorator


class VaRCalculator:
    """Value at Risk calculator with multiple methods."""
    
    def __init__(self, 
                 confidence_level: float = DEFAULT_VAR_CONFIDENCE,
                 time_horizon: int = 1):
        """
        Initialize VaR calculator.
        
        Args:
            confidence_level: Confidence level (e.g., 0.95 for 95% VaR)
            time_horizon: Time horizon in periods
        """
        if not 0 < confidence_level < 1:
            raise InvalidParameterError("Confidence level must be between 0 and 1")
        
        if time_horizon <= 0:
            raise InvalidParameterError("Time horizon must be positive")
        
        self.confidence_level = confidence_level
        self.time_horizon = time_horizon
        self.alpha = 1 - confidence_level
    
    @validate_input
    @timing_decorator
    def historical_var(self, returns: Union[pd.Series, pd.DataFrame]) -> Union[float, pd.Series]:
        """
        Calculate historical VaR using empirical distribution.
        
        Args:
            returns: Return data
            
        Returns:
            VaR value(s)
        """
        if isinstance(returns, pd.DataFrame):
            var_results = {}
            for column in returns.columns:
                var_results[column] = self._historical_var_single(returns[column])
            return pd.Series(var_results)
        else:
            return self._historical_var_single(returns)
    
    def _historical_var_single(self, returns: pd.Series) -> float:
        """Calculate historical VaR for single series."""
        clean_returns = returns.dropna()
        
        if len(clean_returns) < 50:
            raise RiskCalculationError("Insufficient data for historical VaR (need at least 50 observations)")
        
        # Scale returns for time horizon
        if self.time_horizon > 1:
            # Simple scaling (assumes independence)
            scaled_returns = clean_returns * np.sqrt(self.time_horizon)
        else:
            scaled_returns = clean_returns
        
        # Calculate VaR as negative percentile
        var = -np.percentile(scaled_returns, self.alpha * 100)
        
        return var
    
    @validate_input
    def parametric_var(self, returns: Union[pd.Series, pd.DataFrame],
                      distribution: str = "normal") -> Union[float, pd.Series]:
        """
        Calculate parametric VaR assuming a specific distribution.
        
        Args:
            returns: Return data
            distribution: Distribution to assume ('normal', 't', 'skewed_t')
            
        Returns:
            VaR value(s)
        """
        if isinstance(returns, pd.DataFrame):
            var_results = {}
            for column in returns.columns:
                var_results[column] = self._parametric_var_single(returns[column], distribution)
            return pd.Series(var_results)
        else:
            return self._parametric_var_single(returns, distribution)
    
    def _parametric_var_single(self, returns: pd.Series, distribution: str) -> float:
        """Calculate parametric VaR for single series."""
        clean_returns = returns.dropna()
        
        if len(clean_returns) < 30:
            raise RiskCalculationError("Insufficient data for parametric VaR")
        
        mean = clean_returns.mean()
        std = clean_returns.std()
        
        if distribution == "normal":
            # Normal distribution
            z_score = stats.norm.ppf(self.alpha)
            var = -(mean + z_score * std)
            
        elif distribution == "t":
            # Student's t-distribution
            # Estimate degrees of freedom
            # Simple method: use kurtosis
            kurtosis = stats.kurtosis(clean_returns, fisher=False)
            if kurtosis > 3:
                df = max(4, 6 / (kurtosis - 3) + 4)
            else:
                df = 30  # Default high df (approaches normal)
            
            t_score = stats.t.ppf(self.alpha, df=df)
            var = -(mean + t_score * std)
            
        elif distribution == "skewed_t":
            # Skewed t-distribution (simplified)
            skewness = stats.skew(clean_returns)
            kurtosis = stats.kurtosis(clean_returns, fisher=False)
            
            # Cornish-Fisher expansion
            z_score = stats.norm.ppf(self.alpha)
            cf_adjustment = (
                (z_score**2 - 1) * skewness / 6 +
                (z_score**3 - 3*z_score) * (kurtosis - 3) / 24 -
                (2*z_score**3 - 5*z_score) * skewness**2 / 36
            )
            
            adjusted_z = z_score + cf_adjustment
            var = -(mean + adjusted_z * std)
            
        else:
            raise InvalidParameterError(f"Unknown distribution: {distribution}")
        
        # Scale for time horizon
        if self.time_horizon > 1:
            var = var * np.sqrt(self.time_horizon)
        
        return var
    
    @validate_input
    def monte_carlo_var(self, 
                       returns: Union[pd.Series, pd.DataFrame],
                       n_simulations: int = 10000,
                       method: str = "bootstrap") -> Union[float, pd.Series]:
        """
        Calculate VaR using Monte Carlo simulation.
        
        Args:
            returns: Return data
            n_simulations: Number of simulations
            method: Simulation method ('bootstrap', 'parametric')
            
        Returns:
            VaR value(s)
        """
        if isinstance(returns, pd.DataFrame):
            var_results = {}
            for column in returns.columns:
                var_results[column] = self._monte_carlo_var_single(
                    returns[column], n_simulations, method
                )
            return pd.Series(var_results)
        else:
            return self._monte_carlo_var_single(returns, n_simulations, method)
    
    def _monte_carlo_var_single(self, returns: pd.Series, n_simulations: int, method: str) -> float:
        """Calculate Monte Carlo VaR for single series."""
        clean_returns = returns.dropna()
        
        if len(clean_returns) < 50:
            raise RiskCalculationError("Insufficient data for Monte Carlo VaR")
        
        if method == "bootstrap":
            # Bootstrap resampling
            simulated_returns = np.random.choice(
                clean_returns.values,
                size=(n_simulations, self.time_horizon),
                replace=True
            )
            
        elif method == "parametric":
            # Parametric simulation (normal)
            mean = clean_returns.mean()
            std = clean_returns.std()
            
            simulated_returns = np.random.normal(
                mean,
                std,
                size=(n_simulations, self.time_horizon)
            )
            
        else:
            raise InvalidParameterError(f"Unknown Monte Carlo method: {method}")
        
        # Calculate portfolio returns for each simulation
        if self.time_horizon == 1:
            portfolio_returns = simulated_returns.flatten()
        else:
            portfolio_returns = np.sum(simulated_returns, axis=1)
        
        # Calculate VaR
        var = -np.percentile(portfolio_returns, self.alpha * 100)
        
        return var
    
    def ewma_var(self, returns: pd.Series, lambda_decay: float = 0.94) -> float:
        """
        Calculate VaR using Exponentially Weighted Moving Average.
        
        Args:
            returns: Return series
            lambda_decay: Decay factor for EWMA
            
        Returns:
            VaR value
        """
        clean_returns = returns.dropna()
        
        if len(clean_returns) < 30:
            raise RiskCalculationError("Insufficient data for EWMA VaR")
        
        # Calculate EWMA variance
        weights = np.array([lambda_decay**i for i in range(len(clean_returns))])
        weights = weights[::-1]  # Reverse to give more weight to recent observations
        weights = weights / weights.sum()
        
        # EWMA mean and variance
        ewma_mean = np.sum(weights * clean_returns.values)
        ewma_var = np.sum(weights * (clean_returns.values - ewma_mean)**2)
        ewma_std = np.sqrt(ewma_var)
        
        # Calculate VaR
        z_score = stats.norm.ppf(self.alpha)
        var = -(ewma_mean + z_score * ewma_std)
        
        # Scale for time horizon
        if self.time_horizon > 1:
            var = var * np.sqrt(self.time_horizon)
        
        return var
    
    def mixture_var(self, returns: pd.Series, n_components: int = 2) -> float:
        """
        Calculate VaR using Gaussian Mixture Model.
        
        Args:
            returns: Return series
            n_components: Number of mixture components
            
        Returns:
            VaR value
        """
        clean_returns = returns.dropna().values.reshape(-1, 1)
        
        if len(clean_returns) < 100:
            raise RiskCalculationError("Insufficient data for mixture model VaR")
        
        # Fit Gaussian Mixture Model
        gmm = GaussianMixture(n_components=n_components, random_state=42)
        gmm.fit(clean_returns)
        
        # Generate samples from mixture
        n_samples = 10000
        samples, _ = gmm.sample(n_samples)
        samples = samples.flatten()
        
        # Scale for time horizon
        if self.time_horizon > 1:
            samples = samples * np.sqrt(self.time_horizon)
        
        # Calculate VaR
        var = -np.percentile(samples, self.alpha * 100)
        
        return var


def calculate_var(returns: Union[pd.Series, pd.DataFrame],
                 confidence_level: float = DEFAULT_VAR_CONFIDENCE,
                 time_horizon: int = 1,
                 method: str = "historical") -> Union[float, pd.Series]:
    """
    Calculate Value at Risk using specified method.
    
    Args:
        returns: Return data
        confidence_level: Confidence level
        time_horizon: Time horizon in periods
        method: Calculation method
        
    Returns:
        VaR value(s)
    """
    calculator = VaRCalculator(confidence_level, time_horizon)
    
    if method == "historical":
        return calculator.historical_var(returns)
    elif method == "parametric":
        return calculator.parametric_var(returns)
    elif method == "monte_carlo":
        return calculator.monte_carlo_var(returns)
    elif method == "ewma":
        if isinstance(returns, pd.DataFrame):
            results = {}
            for col in returns.columns:
                results[col] = calculator.ewma_var(returns[col])
            return pd.Series(results)
        else:
            return calculator.ewma_var(returns)
    else:
        raise InvalidParameterError(f"Unknown VaR method: {method}")


def calculate_component_var(returns: pd.DataFrame,
                          weights: pd.Series,
                          confidence_level: float = DEFAULT_VAR_CONFIDENCE,
                          method: str = "historical") -> pd.Series:
    """
    Calculate component VaR for portfolio.
    
    Args:
        returns: Return data for assets
        weights: Portfolio weights
        confidence_level: Confidence level
        method: VaR calculation method
        
    Returns:
        Component VaR for each asset
    """
    if not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise InvalidParameterError("Weights must sum to 1")
    
    # Calculate portfolio returns
    portfolio_returns = (returns * weights).sum(axis=1)
    
    # Calculate portfolio VaR
    portfolio_var = calculate_var(portfolio_returns, confidence_level, method=method)
    
    # Calculate marginal VaR for each asset
    marginal_vars = {}
    epsilon = 0.01  # Small perturbation
    
    for asset in returns.columns:
        # Perturb weight slightly
        perturbed_weights = weights.copy()
        perturbed_weights[asset] += epsilon
        perturbed_weights = perturbed_weights / perturbed_weights.sum()  # Renormalize
        
        # Calculate perturbed portfolio returns
        perturbed_portfolio = (returns * perturbed_weights).sum(axis=1)
        
        # Calculate perturbed VaR
        perturbed_var = calculate_var(perturbed_portfolio, confidence_level, method=method)
        
        # Marginal VaR
        marginal_vars[asset] = (perturbed_var - portfolio_var) / epsilon
    
    marginal_var_series = pd.Series(marginal_vars)
    
    # Component VaR = Weight * Marginal VaR
    component_var = weights * marginal_var_series
    
    return component_var


def calculate_incremental_var(returns: pd.DataFrame,
                            current_weights: pd.Series,
                            new_asset_return: pd.Series,
                            new_weight: float,
                            confidence_level: float = DEFAULT_VAR_CONFIDENCE,
                            method: str = "historical") -> float:
    """
    Calculate incremental VaR from adding new position.
    
    Args:
        returns: Return data for current assets
        current_weights: Current portfolio weights
        new_asset_return: Returns of new asset to add
        new_weight: Weight of new asset
        confidence_level: Confidence level
        method: VaR calculation method
        
    Returns:
        Incremental VaR
    """
    # Calculate current portfolio VaR
    current_portfolio = (returns * current_weights).sum(axis=1)
    current_var = calculate_var(current_portfolio, confidence_level, method=method)
    
    # Create new portfolio with added asset
    adjusted_weights = current_weights * (1 - new_weight)
    
    # Align new asset returns with existing returns
    aligned_data = pd.concat([returns, new_asset_return], axis=1).dropna()
    
    new_returns = aligned_data.iloc[:, :-1]  # Existing assets
    new_asset_aligned = aligned_data.iloc[:, -1]  # New asset
    
    # Calculate new portfolio returns
    new_portfolio = (new_returns * adjusted_weights).sum(axis=1) + new_asset_aligned * new_weight
    
    # Calculate new VaR
    new_var = calculate_var(new_portfolio, confidence_level, method=method)
    
    # Incremental VaR
    incremental_var = new_var - current_var
    
    return incremental_var


def calculate_marginal_var(returns: pd.DataFrame,
                         weights: pd.Series,
                         confidence_level: float = DEFAULT_VAR_CONFIDENCE,
                         method: str = "historical") -> pd.Series:
    """
    Calculate marginal VaR for each asset.
    
    Args:
        returns: Return data
        weights: Portfolio weights
        confidence_level: Confidence level
        method: VaR calculation method
        
    Returns:
        Marginal VaR for each asset
    """
    portfolio_returns = (returns * weights).sum(axis=1)
    portfolio_var = calculate_var(portfolio_returns, confidence_level, method=method)
    
    marginal_vars = {}
    epsilon = 0.01
    
    for asset in returns.columns:
        # Increase weight by epsilon
        perturbed_weights = weights.copy()
        perturbed_weights[asset] += epsilon
        
        # Calculate new portfolio returns and VaR
        perturbed_portfolio = (returns * perturbed_weights).sum(axis=1)
        perturbed_var = calculate_var(perturbed_portfolio, confidence_level, method=method)
        
        # Marginal VaR
        marginal_vars[asset] = (perturbed_var - portfolio_var) / epsilon
    
    return pd.Series(marginal_vars)


def backtest_var(returns: pd.Series,
                var_estimates: pd.Series,
                confidence_level: float = DEFAULT_VAR_CONFIDENCE) -> Dict[str, Any]:
    """
    Backtest VaR estimates.
    
    Args:
        returns: Actual returns
        var_estimates: VaR estimates
        confidence_level: Confidence level
        
    Returns:
        Dictionary with backtest results
    """
    # Align data
    aligned = pd.concat([returns, var_estimates], axis=1).dropna()
    actual_returns = aligned.iloc[:, 0]
    var_values = aligned.iloc[:, 1]
    
    # VaR violations (losses exceeding VaR)
    violations = actual_returns < -var_values
    
    # Calculate metrics
    n_observations = len(actual_returns)
    n_violations = violations.sum()
    violation_rate = n_violations / n_observations
    expected_violations = (1 - confidence_level) * n_observations
    
    # Statistical tests
    # Kupiec test (likelihood ratio test)
    if n_violations > 0:
        lr_stat = 2 * (
            n_violations * np.log(violation_rate / (1 - confidence_level)) +
            (n_observations - n_violations) * np.log((1 - violation_rate) / confidence_level)
        )
        kupiec_pvalue = 1 - stats.chi2.cdf(lr_stat, df=1)
    else:
        lr_stat = np.inf
        kupiec_pvalue = 0.0
    
    return {
        'n_observations': n_observations,
        'n_violations': n_violations,
        'violation_rate': violation_rate,
        'expected_violations': expected_violations,
        'expected_violation_rate': 1 - confidence_level,
        'kupiec_lr_stat': lr_stat,
        'kupiec_pvalue': kupiec_pvalue,
        'violations_series': violations
    }
