"""Portfolio optimization constraints and utilities."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any, Tuple, Callable
import cvxpy as cp
from dataclasses import dataclass

from ...core.types import Returns, Weights
from ...core.constants import PORTFOLIO_TOLERANCE
from ...core.exceptions import OptimizationError, InvalidParameterError


@dataclass
class PortfolioConstraints:
    """Portfolio optimization constraints."""
    
    # Weight constraints
    min_weights: Optional[Union[float, pd.Series]] = None
    max_weights: Optional[Union[float, pd.Series]] = None
    
    # Sector/group constraints
    sector_min_weights: Optional[Dict[str, float]] = None
    sector_max_weights: Optional[Dict[str, float]] = None
    sector_neutral_weights: Optional[Dict[str, float]] = None
    
    # Portfolio-level constraints
    max_leverage: Optional[float] = None
    target_return: Optional[float] = None
    max_volatility: Optional[float] = None
    min_return: Optional[float] = None
    
    # Turnover constraints
    max_turnover: Optional[float] = None
    current_weights: Optional[pd.Series] = None
    
    # Tracking error constraints
    max_tracking_error: Optional[float] = None
    benchmark_weights: Optional[pd.Series] = None
    
    # Concentration constraints
    max_concentration: Optional[float] = None  # Maximum weight in single asset
    min_diversification: Optional[int] = None  # Minimum number of assets with weight > threshold
    
    # Custom constraints
    custom_constraints: Optional[List[Dict[str, Any]]] = None


class ConstrainedOptimizer:
    """Portfolio optimizer with flexible constraints."""
    
    def __init__(self, constraints: PortfolioConstraints):
        """
        Initialize constrained optimizer.
        
        Args:
            constraints: Portfolio constraints
        """
        self.constraints = constraints
        
    def optimize(self,
                expected_returns: pd.Series,
                covariance_matrix: pd.DataFrame,
                objective: str = "max_sharpe",
                risk_free_rate: float = 0.02) -> Dict[str, Any]:
        """
        Optimize portfolio with constraints.
        
        Args:
            expected_returns: Expected returns for assets
            covariance_matrix: Covariance matrix
            objective: Optimization objective
            risk_free_rate: Risk-free rate
            
        Returns:
            Dictionary with optimization results
        """
        n_assets = len(expected_returns)
        assets = expected_returns.index
        
        # Define optimization variable
        w = cp.Variable(n_assets)
        
        # Define objective
        portfolio_return = expected_returns.values @ w
        portfolio_risk = cp.quad_form(w, covariance_matrix.values)
        
        if objective == "max_sharpe":
            # Maximize Sharpe ratio (approximate using auxiliary variable)
            objective_func = cp.Maximize(portfolio_return - risk_free_rate)
            base_constraints = [portfolio_risk <= 1]  # Normalize risk
        elif objective == "min_variance":
            objective_func = cp.Minimize(portfolio_risk)
            base_constraints = []
        elif objective == "max_return":
            objective_func = cp.Maximize(portfolio_return)
            base_constraints = []
        else:
            raise InvalidParameterError("Invalid optimization objective")
        
        # Basic constraint: weights sum to 1
        constraints = [cp.sum(w) == 1] + base_constraints
        
        # Add portfolio constraints
        constraints.extend(self._build_constraints(w, assets, covariance_matrix))
        
        # Solve optimization problem
        problem = cp.Problem(objective_func, constraints)
        
        try:
            problem.solve(solver=cp.ECOS, verbose=False)
            
            if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                raise OptimizationError(f"Optimization failed with status: {problem.status}")
            
            optimal_weights = w.value
            
            # Handle Sharpe ratio objective
            if objective == "max_sharpe":
                # Normalize weights to sum to 1
                optimal_weights = optimal_weights / np.sum(optimal_weights)
            
            # Calculate portfolio metrics
            port_return = expected_returns.values @ optimal_weights
            port_variance = optimal_weights @ covariance_matrix.values @ optimal_weights
            port_volatility = np.sqrt(port_variance)
            sharpe_ratio = (port_return - risk_free_rate) / port_volatility
            
            return {
                'weights': pd.Series(optimal_weights, index=assets),
                'expected_return': port_return,
                'volatility': port_volatility,
                'sharpe_ratio': sharpe_ratio,
                'optimization_success': True,
                'solver_status': problem.status
            }
            
        except Exception as e:
            raise OptimizationError(f"Constrained optimization failed: {str(e)}")
    
    def _build_constraints(self, 
                          w: cp.Variable, 
                          assets: pd.Index,
                          covariance_matrix: pd.DataFrame) -> List:
        """Build constraint list from PortfolioConstraints."""
        constraints = []
        
        # Weight bounds
        if self.constraints.min_weights is not None:
            if isinstance(self.constraints.min_weights, float):
                constraints.append(w >= self.constraints.min_weights)
            else:
                min_weights_array = self.constraints.min_weights.reindex(assets).fillna(0).values
                constraints.append(w >= min_weights_array)
        
        if self.constraints.max_weights is not None:
            if isinstance(self.constraints.max_weights, float):
                constraints.append(w <= self.constraints.max_weights)
            else:
                max_weights_array = self.constraints.max_weights.reindex(assets).fillna(1).values
                constraints.append(w <= max_weights_array)
        
        # Leverage constraint
        if self.constraints.max_leverage is not None:
            constraints.append(cp.norm(w, 1) <= self.constraints.max_leverage)
        
        # Return constraints
        if self.constraints.target_return is not None:
            portfolio_return = assets.get_indexer(assets) @ w  # This needs expected returns
            # Note: This constraint needs expected returns to be properly implemented
        
        # Volatility constraints
        if self.constraints.max_volatility is not None:
            portfolio_risk = cp.quad_form(w, covariance_matrix.values)
            constraints.append(portfolio_risk <= self.constraints.max_volatility**2)
        
        # Turnover constraints
        if self.constraints.max_turnover is not None and self.constraints.current_weights is not None:
            current_weights_array = self.constraints.current_weights.reindex(assets).fillna(0).values
            turnover = cp.norm(w - current_weights_array, 1)
            constraints.append(turnover <= self.constraints.max_turnover)
        
        # Tracking error constraints
        if (self.constraints.max_tracking_error is not None and 
            self.constraints.benchmark_weights is not None):
            benchmark_array = self.constraints.benchmark_weights.reindex(assets).fillna(0).values
            active_weights = w - benchmark_array
            tracking_error_var = cp.quad_form(active_weights, covariance_matrix.values)
            constraints.append(tracking_error_var <= self.constraints.max_tracking_error**2)
        
        # Concentration constraints
        if self.constraints.max_concentration is not None:
            constraints.append(w <= self.constraints.max_concentration)
        
        # Sector constraints (simplified - would need sector mapping)
        if self.constraints.sector_max_weights is not None:
            # This would require a sector mapping dictionary
            pass
        
        return constraints


def create_long_only_constraints(min_weight: float = 0.0, 
                                max_weight: float = 1.0) -> PortfolioConstraints:
    """Create long-only portfolio constraints."""
    return PortfolioConstraints(
        min_weights=min_weight,
        max_weights=max_weight
    )


def create_market_neutral_constraints(max_leverage: float = 2.0) -> PortfolioConstraints:
    """Create market-neutral portfolio constraints."""
    return PortfolioConstraints(
        max_leverage=max_leverage,
        # Sum of weights = 0 would be added as custom constraint
    )


def create_tracking_constraints(benchmark_weights: pd.Series,
                              max_tracking_error: float = 0.05,
                              max_active_weight: float = 0.1) -> PortfolioConstraints:
    """Create tracking portfolio constraints."""
    return PortfolioConstraints(
        benchmark_weights=benchmark_weights,
        max_tracking_error=max_tracking_error,
        max_weights=benchmark_weights + max_active_weight,
        min_weights=benchmark_weights - max_active_weight
    )


def create_risk_parity_constraints() -> PortfolioConstraints:
    """Create risk parity constraints."""
    return PortfolioConstraints(
        min_weights=0.01,  # Small minimum to avoid numerical issues
        max_weights=0.5    # Prevent excessive concentration
    )


class SectorConstraints:
    """Helper class for sector-based constraints."""
    
    def __init__(self, asset_sectors: Dict[str, str]):
        """
        Initialize sector constraints.
        
        Args:
            asset_sectors: Mapping of asset to sector
        """
        self.asset_sectors = asset_sectors
        self.sectors = list(set(asset_sectors.values()))
    
    def create_sector_neutral_constraints(self, 
                                        benchmark_weights: pd.Series) -> Dict[str, Any]:
        """Create sector-neutral constraints."""
        sector_constraints = {}
        
        for sector in self.sectors:
            sector_assets = [asset for asset, sec in self.asset_sectors.items() if sec == sector]
            benchmark_sector_weight = benchmark_weights[sector_assets].sum()
            
            sector_constraints[sector] = {
                'assets': sector_assets,
                'min_weight': benchmark_sector_weight * 0.8,  # Allow some deviation
                'max_weight': benchmark_sector_weight * 1.2
            }
        
        return sector_constraints
    
    def create_sector_tilt_constraints(self, 
                                     sector_tilts: Dict[str, float]) -> Dict[str, Any]:
        """Create sector tilt constraints."""
        sector_constraints = {}
        
        for sector, tilt in sector_tilts.items():
            sector_assets = [asset for asset, sec in self.asset_sectors.items() if sec == sector]
            
            sector_constraints[sector] = {
                'assets': sector_assets,
                'target_tilt': tilt
            }
        
        return sector_constraints


def optimize_with_constraints(returns: Returns,
                            constraints: PortfolioConstraints,
                            objective: str = "max_sharpe",
                            risk_free_rate: float = 0.02) -> Dict[str, Any]:
    """
    Optimize portfolio with flexible constraints.
    
    Args:
        returns: Historical return data
        constraints: Portfolio constraints
        objective: Optimization objective
        risk_free_rate: Risk-free rate
        
    Returns:
        Dictionary with optimization results
    """
    # Calculate expected returns and covariance
    expected_returns = returns.mean() * 252  # Annualized
    covariance_matrix = returns.cov() * 252  # Annualized
    
    # Create optimizer
    optimizer = ConstrainedOptimizer(constraints)
    
    return optimizer.optimize(expected_returns, covariance_matrix, objective, risk_free_rate)
