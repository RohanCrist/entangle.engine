"""Conditional Value at Risk (CVaR) calculation methods."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any
from scipy import stats, optimize

from ...core.types import Returns, Prices
from ...core.constants import TRADING_DAYS_PER_YEAR, DEFAULT_VAR_CONFIDENCE
from ...core.exceptions import RiskCalculationError, InvalidParameterError
from ...core.utils import validate_input, timing_decorator


class CVaRCalculator:
    """Conditional Value at Risk (Expected Shortfall) calculator."""
    
    def __init__(self, 
                 confidence_level: float = DEFAULT_VAR_CONFIDENCE,
                 time_horizon: int = 1):
        """
        Initialize CVaR calculator.
        
        Args:
            confidence_level: Confidence level (e.g., 0.95 for 95% CVaR)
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
    def historical_cvar(self, returns: Union[pd.Series, pd.DataFrame]) -> Union[float, pd.Series]:
        """
        Calculate historical CVaR using empirical distribution.
        
        Args:
            returns: Return data
            
        Returns:
            CVaR value(s)
        """
        if isinstance(returns, pd.DataFrame):
            cvar_results = {}
            for column in returns.columns:
                cvar_results[column] = self._historical_cvar_single(returns[column])
            return pd.Series(cvar_results)
        else:
            return self._historical_cvar_single(returns)
    
    def _historical_cvar_single(self, returns: pd.Series) -> float:
        """Calculate historical CVaR for single series."""
        clean_returns = returns.dropna()
        
        if len(clean_returns) < 50:
            raise RiskCalculationError("Insufficient data for historical CVaR (need at least 50 observations)")
        
        # Scale returns for time horizon
        if self.time_horizon > 1:
            scaled_returns = clean_returns * np.sqrt(self.time_horizon)
        else:
            scaled_returns = clean_returns
        
        # Calculate VaR threshold
        var_threshold = np.percentile(scaled_returns, self.alpha * 100)
        
        # Calculate CVaR as mean of losses beyond VaR
        tail_losses = scaled_returns[scaled_returns <= var_threshold]
        
        if len(tail_losses) == 0:
            # No losses beyond VaR threshold
            cvar = -var_threshold
        else:
            cvar = -tail_losses.mean()
        
        return cvar
    
    @validate_input
    def parametric_cvar(self, returns: Union[pd.Series, pd.DataFrame],
                       distribution: str = "normal") -> Union[float, pd.Series]:
        """
        Calculate parametric CVaR assuming a specific distribution.
        
        Args:
            returns: Return data
            distribution: Distribution to assume ('normal', 't', 'skewed_t')
            
        Returns:
            CVaR value(s)
        """
        if isinstance(returns, pd.DataFrame):
            cvar_results = {}
            for column in returns.columns:
                cvar_results[column] = self._parametric_cvar_single(returns[column], distribution)
            return pd.Series(cvar_results)
        else:
            return self._parametric_cvar_single(returns, distribution)
    
    def _parametric_cvar_single(self, returns: pd.Series, distribution: str) -> float:
        """Calculate parametric CVaR for single series."""
        clean_returns = returns.dropna()
        
        if len(clean_returns) < 30:
            raise RiskCalculationError("Insufficient data for parametric CVaR")
        
        mean = clean_returns.mean()
        std = clean_returns.std()
        
        if distribution == "normal":
            # Normal distribution CVaR formula
            z_alpha = stats.norm.ppf(self.alpha)
            phi_z_alpha = stats.norm.pdf(z_alpha)
            cvar = -(mean + std * phi_z_alpha / self.alpha)
            
        elif distribution == "t":
            # Student's t-distribution
            # Estimate degrees of freedom
            kurtosis = stats.kurtosis(clean_returns, fisher=False)
            if kurtosis > 3:
                df = max(4, 6 / (kurtosis - 3) + 4)
            else:
                df = 30
            
            # CVaR for t-distribution (approximation)
            t_alpha = stats.t.ppf(self.alpha, df=df)
            t_pdf_alpha = stats.t.pdf(t_alpha, df=df)
            
            # Approximation using normal formula with t-distribution parameters
            cvar = -(mean + std * t_pdf_alpha / self.alpha)
            
        elif distribution == "skewed_t":
            # For skewed distributions, use numerical integration
            cvar = self._numerical_cvar(clean_returns)
            
        else:
            raise InvalidParameterError(f"Unknown distribution: {distribution}")
        
        # Scale for time horizon
        if self.time_horizon > 1:
            cvar = cvar * np.sqrt(self.time_horizon)
        
        return cvar
    
    def _numerical_cvar(self, returns: pd.Series) -> float:
        """Calculate CVaR using numerical integration."""
        from scipy.integrate import quad
        
        # Fit distribution (using skewed t)
        params = stats.skewnorm.fit(returns.values)
        
        # Calculate VaR
        var_threshold = stats.skewnorm.ppf(self.alpha, *params)
        
        # Numerical integration for CVaR
        def integrand(x):
            return x * stats.skewnorm.pdf(x, *params)
        
        integral_result, _ = quad(integrand, -np.inf, var_threshold)
        cvar = -integral_result / self.alpha
        
        return cvar
    
    @validate_input
    def monte_carlo_cvar(self, 
                        returns: Union[pd.Series, pd.DataFrame],
                        n_simulations: int = 10000,
                        method: str = "bootstrap") -> Union[float, pd.Series]:
        """
        Calculate CVaR using Monte Carlo simulation.
        
        Args:
            returns: Return data
            n_simulations: Number of simulations
            method: Simulation method ('bootstrap', 'parametric')
            
        Returns:
            CVaR value(s)
        """
        if isinstance(returns, pd.DataFrame):
            cvar_results = {}
            for column in returns.columns:
                cvar_results[column] = self._monte_carlo_cvar_single(
                    returns[column], n_simulations, method
                )
            return pd.Series(cvar_results)
        else:
            return self._monte_carlo_cvar_single(returns, n_simulations, method)
    
    def _monte_carlo_cvar_single(self, returns: pd.Series, n_simulations: int, method: str) -> float:
        """Calculate Monte Carlo CVaR for single series."""
        clean_returns = returns.dropna()
        
        if len(clean_returns) < 50:
            raise RiskCalculationError("Insufficient data for Monte Carlo CVaR")
        
        if method == "bootstrap":
            # Bootstrap resampling
            simulated_returns = np.random.choice(
                clean_returns.values,
                size=(n_simulations, self.time_horizon),
                replace=True
            )
            
        elif method == "parametric":
            # Parametric simulation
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
        
        # Calculate VaR threshold
        var_threshold = np.percentile(portfolio_returns, self.alpha * 100)
        
        # Calculate CVaR
        tail_losses = portfolio_returns[portfolio_returns <= var_threshold]
        
        if len(tail_losses) == 0:
            cvar = -var_threshold
        else:
            cvar = -tail_losses.mean()
        
        return cvar
    
    def spectral_risk_measure(self, 
                             returns: pd.Series,
                             risk_aversion: float = 2.0) -> float:
        """
        Calculate spectral risk measure (generalization of CVaR).
        
        Args:
            returns: Return series
            risk_aversion: Risk aversion parameter
            
        Returns:
            Spectral risk measure
        """
        clean_returns = returns.dropna()
        
        if len(clean_returns) < 50:
            raise RiskCalculationError("Insufficient data for spectral risk measure")
        
        # Sort returns
        sorted_returns = np.sort(clean_returns.values)
        n = len(sorted_returns)
        
        # Calculate weights based on risk aversion
        quantiles = np.arange(1, n + 1) / (n + 1)
        
        # Exponential weighting (more weight on tail)
        weights = np.exp(-risk_aversion * (1 - quantiles))
        weights = weights / np.sum(weights)
        
        # Calculate spectral risk measure
        spectral_risk = -np.sum(weights * sorted_returns)
        
        return spectral_risk


def calculate_cvar(returns: Union[pd.Series, pd.DataFrame],
                  confidence_level: float = DEFAULT_VAR_CONFIDENCE,
                  time_horizon: int = 1,
                  method: str = "historical") -> Union[float, pd.Series]:
    """
    Calculate Conditional Value at Risk using specified method.
    
    Args:
        returns: Return data
        confidence_level: Confidence level
        time_horizon: Time horizon in periods
        method: Calculation method
        
    Returns:
        CVaR value(s)
    """
    calculator = CVaRCalculator(confidence_level, time_horizon)
    
    if method == "historical":
        return calculator.historical_cvar(returns)
    elif method == "parametric":
        return calculator.parametric_cvar(returns)
    elif method == "monte_carlo":
        return calculator.monte_carlo_cvar(returns)
    else:
        raise InvalidParameterError(f"Unknown CVaR method: {method}")


def calculate_expected_shortfall(returns: Union[pd.Series, pd.DataFrame],
                               confidence_level: float = DEFAULT_VAR_CONFIDENCE,
                               method: str = "historical") -> Union[float, pd.Series]:
    """
    Calculate Expected Shortfall (alternative name for CVaR).
    
    Args:
        returns: Return data
        confidence_level: Confidence level
        method: Calculation method
        
    Returns:
        Expected Shortfall value(s)
    """
    return calculate_cvar(returns, confidence_level, method=method)


def calculate_component_cvar(returns: pd.DataFrame,
                           weights: pd.Series,
                           confidence_level: float = DEFAULT_VAR_CONFIDENCE,
                           method: str = "historical") -> pd.Series:
    """
    Calculate component CVaR for portfolio.
    
    Args:
        returns: Return data for assets
        weights: Portfolio weights
        confidence_level: Confidence level
        method: CVaR calculation method
        
    Returns:
        Component CVaR for each asset
    """
    if not np.isclose(weights.sum(), 1.0, atol=1e-6):
        raise InvalidParameterError("Weights must sum to 1")
    
    # Calculate portfolio returns
    portfolio_returns = (returns * weights).sum(axis=1)
    
    # Calculate portfolio CVaR
    portfolio_cvar = calculate_cvar(portfolio_returns, confidence_level, method=method)
    
    # Calculate marginal CVaR for each asset using finite differences
    marginal_cvars = {}
    epsilon = 0.01
    
    for asset in returns.columns:
        # Perturb weight slightly
        perturbed_weights = weights.copy()
        perturbed_weights[asset] += epsilon
        perturbed_weights = perturbed_weights / perturbed_weights.sum()  # Renormalize
        
        # Calculate perturbed portfolio returns
        perturbed_portfolio = (returns * perturbed_weights).sum(axis=1)
        
        # Calculate perturbed CVaR
        perturbed_cvar = calculate_cvar(perturbed_portfolio, confidence_level, method=method)
        
        # Marginal CVaR
        marginal_cvars[asset] = (perturbed_cvar - portfolio_cvar) / epsilon
    
    marginal_cvar_series = pd.Series(marginal_cvars)
    
    # Component CVaR = Weight * Marginal CVaR
    component_cvar = weights * marginal_cvar_series
    
    return component_cvar


def optimize_cvar_portfolio(returns: pd.DataFrame,
                          confidence_level: float = DEFAULT_VAR_CONFIDENCE,
                          target_return: Optional[float] = None) -> Dict[str, Any]:
    """
    Optimize portfolio to minimize CVaR.
    
    Args:
        returns: Return data for assets
        confidence_level: Confidence level
        target_return: Target portfolio return (optional)
        
    Returns:
        Dictionary with optimization results
    """
    n_assets = len(returns.columns)
    
    # Objective function: minimize CVaR
    def objective(weights):
        weights = np.array(weights)
        portfolio_returns = (returns.values * weights).sum(axis=1)
        
        # Calculate CVaR using historical method
        calculator = CVaRCalculator(confidence_level)
        cvar = calculator._historical_cvar_single(pd.Series(portfolio_returns))
        
        return cvar
    
    # Constraints
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}  # Weights sum to 1
    ]
    
    # Add return constraint if specified
    if target_return is not None:
        expected_returns = returns.mean()
        constraints.append({
            'type': 'eq',
            'fun': lambda w: np.sum(w * expected_returns.values) - target_return
        })
    
    # Bounds (no short selling)
    bounds = [(0, 1) for _ in range(n_assets)]
    
    # Initial guess (equal weights)
    x0 = np.ones(n_assets) / n_assets
    
    # Optimize
    result = optimize.minimize(
        objective,
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )
    
    if not result.success:
        raise RiskCalculationError("CVaR optimization failed to converge")
    
    optimal_weights = pd.Series(result.x, index=returns.columns)
    optimal_cvar = result.fun
    
    # Calculate portfolio metrics
    portfolio_returns = (returns * optimal_weights).sum(axis=1)
    portfolio_return = portfolio_returns.mean() * TRADING_DAYS_PER_YEAR
    portfolio_vol = portfolio_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    
    return {
        'weights': optimal_weights,
        'cvar': optimal_cvar,
        'expected_return': portfolio_return,
        'volatility': portfolio_vol,
        'optimization_success': result.success
    }


def cvar_risk_budgeting(returns: pd.DataFrame,
                       risk_budgets: pd.Series,
                       confidence_level: float = DEFAULT_VAR_CONFIDENCE) -> Dict[str, Any]:
    """
    Optimize portfolio using CVaR risk budgeting.
    
    Args:
        returns: Return data for assets
        risk_budgets: Target risk budgets for each asset (must sum to 1)
        confidence_level: Confidence level
        
    Returns:
        Dictionary with optimization results
    """
    if not np.isclose(risk_budgets.sum(), 1.0, atol=1e-6):
        raise InvalidParameterError("Risk budgets must sum to 1")
    
    n_assets = len(returns.columns)
    
    def objective(weights):
        weights = np.array(weights)
        
        # Calculate component CVaR
        component_cvar = calculate_component_cvar(
            returns, 
            pd.Series(weights, index=returns.columns),
            confidence_level
        )
        
        # Normalize to get risk contributions
        total_cvar = component_cvar.sum()
        if total_cvar == 0:
            return np.inf
        
        risk_contributions = component_cvar / total_cvar
        
        # Minimize squared deviations from target risk budgets
        deviations = risk_contributions.values - risk_budgets.values
        return np.sum(deviations**2)
    
    # Constraints
    constraints = [
        {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
    ]
    
    # Bounds
    bounds = [(0.001, 1) for _ in range(n_assets)]  # Small minimum to avoid numerical issues
    
    # Initial guess
    x0 = np.ones(n_assets) / n_assets
    
    # Optimize
    result = optimize.minimize(
        objective,
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )
    
    if not result.success:
        raise RiskCalculationError("CVaR risk budgeting optimization failed")
    
    optimal_weights = pd.Series(result.x, index=returns.columns)
    
    # Calculate final metrics
    component_cvar = calculate_component_cvar(returns, optimal_weights, confidence_level)
    total_cvar = component_cvar.sum()
    risk_contributions = component_cvar / total_cvar if total_cvar != 0 else component_cvar * 0
    
    portfolio_returns = (returns * optimal_weights).sum(axis=1)
    portfolio_return = portfolio_returns.mean() * TRADING_DAYS_PER_YEAR
    portfolio_vol = portfolio_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    
    return {
        'weights': optimal_weights,
        'component_cvar': component_cvar,
        'risk_contributions': risk_contributions,
        'target_risk_budgets': risk_budgets,
        'total_cvar': total_cvar,
        'expected_return': portfolio_return,
        'volatility': portfolio_vol,
        'optimization_success': result.success
    }


def backtest_cvar(returns: pd.Series,
                 cvar_estimates: pd.Series,
                 confidence_level: float = DEFAULT_VAR_CONFIDENCE) -> Dict[str, Any]:
    """
    Backtest CVaR estimates.
    
    Args:
        returns: Actual returns
        cvar_estimates: CVaR estimates
        confidence_level: Confidence level
        
    Returns:
        Dictionary with backtest results
    """
    # Align data
    aligned = pd.concat([returns, cvar_estimates], axis=1).dropna()
    actual_returns = aligned.iloc[:, 0]
    cvar_values = aligned.iloc[:, 1]
    
    # Calculate VaR threshold for each CVaR estimate
    calculator = CVaRCalculator(confidence_level)
    var_violations = []
    cvar_violations = []
    
    for i, (ret, cvar_est) in enumerate(zip(actual_returns, cvar_values)):
        # Check if return violates CVaR
        if ret < -cvar_est:
            cvar_violations.append(i)
        
        # For comparison, also track VaR violations
        # Approximate VaR from historical data (simplified)
        if i >= 50:  # Need sufficient history
            hist_returns = actual_returns.iloc[:i]
            var_threshold = -np.percentile(hist_returns, (1-confidence_level)*100)
            if ret < var_threshold:
                var_violations.append(i)
    
    n_observations = len(actual_returns)
    n_cvar_violations = len(cvar_violations)
    n_var_violations = len(var_violations)
    
    # Calculate severity of violations
    violations_mask = actual_returns < -cvar_values
    if violations_mask.any():
        violation_severity = (actual_returns[violations_mask] + cvar_values[violations_mask]).mean()
        max_violation = (actual_returns[violations_mask] + cvar_values[violations_mask]).min()
    else:
        violation_severity = 0.0
        max_violation = 0.0
    
    return {
        'n_observations': n_observations,
        'n_cvar_violations': n_cvar_violations,
        'n_var_violations': n_var_violations,
        'cvar_violation_rate': n_cvar_violations / n_observations,
        'var_violation_rate': n_var_violations / max(len(var_violations), 1),
        'expected_violation_rate': 1 - confidence_level,
        'average_violation_severity': violation_severity,
        'maximum_violation': max_violation,
        'cvar_violations_indices': cvar_violations,
        'var_violations_indices': var_violations
    }
