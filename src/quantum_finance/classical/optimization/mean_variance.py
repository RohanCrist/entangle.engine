"""Mean-variance portfolio optimization (Markowitz model)."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any, Tuple
from scipy import optimize
import cvxpy as cp
import warnings

from ...core.types import Returns, Weights
from ...core.constants import TRADING_DAYS_PER_YEAR, PORTFOLIO_TOLERANCE
from ...core.exceptions import OptimizationError, InvalidParameterError
from ...core.utils import validate_input, timing_decorator


class MeanVarianceOptimizer:
    """Mean-variance portfolio optimizer."""
    
    def __init__(self, 
                 risk_free_rate: float = 0.02,
                 allow_short_selling: bool = False):
        """
        Initialize mean-variance optimizer.
        
        Args:
            risk_free_rate: Risk-free rate (annualized)
            allow_short_selling: Whether to allow short selling
        """
        self.risk_free_rate = risk_free_rate
        self.allow_short_selling = allow_short_selling
        self.expected_returns = None
        self.covariance_matrix = None
        self.optimal_weights = None
        self.efficient_frontier = None
    
    @validate_input
    @timing_decorator
    def fit(self, returns: Returns) -> 'MeanVarianceOptimizer':
        """
        Fit optimizer to return data.
        
        Args:
            returns: Historical return data
            
        Returns:
            Self for method chaining
        """
        if returns.empty:
            raise InvalidParameterError("Returns data cannot be empty")
        
        # Calculate expected returns and covariance matrix
        self.expected_returns = returns.mean() * TRADING_DAYS_PER_YEAR
        self.covariance_matrix = returns.cov() * TRADING_DAYS_PER_YEAR
        
        return self
    
    def max_sharpe_portfolio(self, 
                           expected_returns: Optional[pd.Series] = None,
                           covariance_matrix: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Find maximum Sharpe ratio portfolio.
        
        Args:
            expected_returns: Expected returns (uses fitted if None)
            covariance_matrix: Covariance matrix (uses fitted if None)
            
        Returns:
            Dictionary with optimal weights and metrics
        """
        mu = expected_returns if expected_returns is not None else self.expected_returns
        sigma = covariance_matrix if covariance_matrix is not None else self.covariance_matrix
        
        if mu is None or sigma is None:
            raise ValueError("Must fit optimizer or provide expected returns and covariance")
        
        n_assets = len(mu)
        
        # Define optimization variables
        w = cp.Variable(n_assets)
        
        # Portfolio return and risk
        portfolio_return = mu.values @ w
        portfolio_risk = cp.quad_form(w, sigma.values)
        
        # Objective: maximize Sharpe ratio
        # We maximize return - (risk_free_rate * sum(weights)) subject to risk = 1
        # This is equivalent to maximizing Sharpe ratio
        objective = cp.Maximize(portfolio_return - self.risk_free_rate)
        
        constraints = [
            cp.sum(w) == 1,  # Weights sum to 1
            portfolio_risk <= 1  # Risk constraint (will be adjusted)
        ]
        
        if not self.allow_short_selling:
            constraints.append(w >= 0)
        
        # Solve optimization problem using a different approach
        # Maximize (mu - rf*1)^T w subject to w^T Sigma w = 1, sum(w) = 0 (if allowing short selling)
        
        try:
            # Alternative formulation: solve for tangency portfolio
            excess_returns = (mu - self.risk_free_rate).values
            inv_cov = np.linalg.inv(sigma.values)
            
            # Tangency portfolio weights (before normalization)
            tangency_weights = inv_cov @ excess_returns
            
            # Normalize weights to sum to 1
            optimal_weights = tangency_weights / np.sum(tangency_weights)
            
            # If short selling not allowed, use constrained optimization
            if not self.allow_short_selling and np.any(optimal_weights < 0):
                return self._constrained_max_sharpe(mu, sigma)
            
            # Calculate portfolio metrics
            portfolio_return = mu.values @ optimal_weights
            portfolio_variance = optimal_weights @ sigma.values @ optimal_weights
            portfolio_volatility = np.sqrt(portfolio_variance)
            sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_volatility
            
            return {
                'weights': pd.Series(optimal_weights, index=mu.index),
                'expected_return': portfolio_return,
                'volatility': portfolio_volatility,
                'sharpe_ratio': sharpe_ratio,
                'optimization_success': True
            }
            
        except Exception as e:
            raise OptimizationError(f"Max Sharpe optimization failed: {str(e)}")
    
    def _constrained_max_sharpe(self, mu: pd.Series, sigma: pd.DataFrame) -> Dict[str, Any]:
        """Solve constrained max Sharpe problem using CVXPY."""
        n_assets = len(mu)
        
        w = cp.Variable(n_assets)
        portfolio_return = mu.values @ w
        portfolio_risk = cp.quad_form(w, sigma.values)
        
        # Maximize return/risk ratio (approximation)
        # Use log approximation or iterate
        objective = cp.Maximize(portfolio_return)
        
        constraints = [
            cp.sum(w) == 1,
            w >= 0,
            portfolio_risk <= 1  # Will adjust this
        ]
        
        # Solve for multiple risk levels and find max Sharpe
        best_sharpe = -np.inf
        best_result = None
        
        risk_levels = np.linspace(0.01, 1.0, 20)
        
        for risk_level in risk_levels:
            constraints[-1] = portfolio_risk <= risk_level**2
            
            problem = cp.Problem(objective, constraints)
            
            try:
                problem.solve(solver=cp.ECOS)
                
                if problem.status == cp.OPTIMAL:
                    weights = w.value
                    port_return = mu.values @ weights
                    port_vol = np.sqrt(weights @ sigma.values @ weights)
                    sharpe = (port_return - self.risk_free_rate) / port_vol
                    
                    if sharpe > best_sharpe:
                        best_sharpe = sharpe
                        best_result = {
                            'weights': pd.Series(weights, index=mu.index),
                            'expected_return': port_return,
                            'volatility': port_vol,
                            'sharpe_ratio': sharpe,
                            'optimization_success': True
                        }
            except:
                continue
        
        if best_result is None:
            raise OptimizationError("Constrained optimization failed")
        
        return best_result
    
    def min_variance_portfolio(self,
                             covariance_matrix: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Find minimum variance portfolio.
        
        Args:
            covariance_matrix: Covariance matrix (uses fitted if None)
            
        Returns:
            Dictionary with optimal weights and metrics
        """
        sigma = covariance_matrix if covariance_matrix is not None else self.covariance_matrix
        
        if sigma is None:
            raise ValueError("Must fit optimizer or provide covariance matrix")
        
        n_assets = len(sigma)
        
        w = cp.Variable(n_assets)
        
        objective = cp.Minimize(cp.quad_form(w, sigma.values))
        constraints = [cp.sum(w) == 1]
        
        if not self.allow_short_selling:
            constraints.append(w >= 0)
        
        problem = cp.Problem(objective, constraints)
        
        try:
            problem.solve(solver=cp.ECOS)
            
            if problem.status != cp.OPTIMAL:
                raise OptimizationError("Minimum variance optimization failed")
            
            optimal_weights = w.value
            portfolio_variance = optimal_weights @ sigma.values @ optimal_weights
            portfolio_volatility = np.sqrt(portfolio_variance)
            
            if self.expected_returns is not None:
                portfolio_return = self.expected_returns.values @ optimal_weights
                sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_volatility
            else:
                portfolio_return = None
                sharpe_ratio = None
            
            return {
                'weights': pd.Series(optimal_weights, index=sigma.index),
                'volatility': portfolio_volatility,
                'expected_return': portfolio_return,
                'sharpe_ratio': sharpe_ratio,
                'optimization_success': True
            }
            
        except Exception as e:
            raise OptimizationError(f"Minimum variance optimization failed: {str(e)}")
    
    def efficient_portfolio(self,
                          target_return: float,
                          expected_returns: Optional[pd.Series] = None,
                          covariance_matrix: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Find efficient portfolio for target return.
        
        Args:
            target_return: Target portfolio return
            expected_returns: Expected returns (uses fitted if None)
            covariance_matrix: Covariance matrix (uses fitted if None)
            
        Returns:
            Dictionary with optimal weights and metrics
        """
        mu = expected_returns if expected_returns is not None else self.expected_returns
        sigma = covariance_matrix if covariance_matrix is not None else self.covariance_matrix
        
        if mu is None or sigma is None:
            raise ValueError("Must fit optimizer or provide expected returns and covariance")
        
        n_assets = len(mu)
        
        w = cp.Variable(n_assets)
        
        objective = cp.Minimize(cp.quad_form(w, sigma.values))
        constraints = [
            cp.sum(w) == 1,
            mu.values @ w == target_return
        ]
        
        if not self.allow_short_selling:
            constraints.append(w >= 0)
        
        problem = cp.Problem(objective, constraints)
        
        try:
            problem.solve(solver=cp.ECOS)
            
            if problem.status != cp.OPTIMAL:
                raise OptimizationError(f"Efficient portfolio optimization failed for target return {target_return}")
            
            optimal_weights = w.value
            portfolio_variance = optimal_weights @ sigma.values @ optimal_weights
            portfolio_volatility = np.sqrt(portfolio_variance)
            portfolio_return = mu.values @ optimal_weights
            sharpe_ratio = (portfolio_return - self.risk_free_rate) / portfolio_volatility
            
            return {
                'weights': pd.Series(optimal_weights, index=mu.index),
                'expected_return': portfolio_return,
                'volatility': portfolio_volatility,
                'sharpe_ratio': sharpe_ratio,
                'target_return': target_return,
                'optimization_success': True
            }
            
        except Exception as e:
            raise OptimizationError(f"Efficient portfolio optimization failed: {str(e)}")
    
    def generate_efficient_frontier(self,
                                  n_points: int = 50,
                                  min_return: Optional[float] = None,
                                  max_return: Optional[float] = None) -> pd.DataFrame:
        """
        Generate efficient frontier.
        
        Args:
            n_points: Number of points on frontier
            min_return: Minimum return (uses min asset return if None)
            max_return: Maximum return (uses max asset return if None)
            
        Returns:
            DataFrame with efficient frontier points
        """
        if self.expected_returns is None or self.covariance_matrix is None:
            raise ValueError("Must fit optimizer before generating efficient frontier")
        
        if min_return is None:
            min_return = self.expected_returns.min()
        if max_return is None:
            max_return = self.expected_returns.max()
        
        target_returns = np.linspace(min_return, max_return, n_points)
        
        frontier_points = []
        
        for target_return in target_returns:
            try:
                result = self.efficient_portfolio(target_return)
                if result['optimization_success']:
                    frontier_points.append({
                        'target_return': target_return,
                        'expected_return': result['expected_return'],
                        'volatility': result['volatility'],
                        'sharpe_ratio': result['sharpe_ratio']
                    })
            except:
                continue
        
        if not frontier_points:
            raise OptimizationError("Failed to generate efficient frontier")
        
        frontier_df = pd.DataFrame(frontier_points)
        self.efficient_frontier = frontier_df
        
        return frontier_df


def optimize_portfolio(returns: Returns,
                      objective: str = "max_sharpe",
                      risk_free_rate: float = 0.02,
                      target_return: Optional[float] = None,
                      allow_short_selling: bool = False) -> Dict[str, Any]:
    """
    Optimize portfolio using mean-variance optimization.
    
    Args:
        returns: Historical return data
        objective: Optimization objective ('max_sharpe', 'min_variance', 'efficient')
        risk_free_rate: Risk-free rate
        target_return: Target return for efficient portfolio
        allow_short_selling: Whether to allow short selling
        
    Returns:
        Dictionary with optimization results
    """
    optimizer = MeanVarianceOptimizer(risk_free_rate, allow_short_selling)
    optimizer.fit(returns)
    
    if objective == "max_sharpe":
        return optimizer.max_sharpe_portfolio()
    elif objective == "min_variance":
        return optimizer.min_variance_portfolio()
    elif objective == "efficient":
        if target_return is None:
            raise InvalidParameterError("target_return required for efficient portfolio")
        return optimizer.efficient_portfolio(target_return)
    else:
        raise InvalidParameterError("Invalid optimization objective")
