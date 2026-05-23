"""Black-Litterman portfolio optimization model."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any, Tuple
from scipy import linalg
import warnings

from ...core.types import Returns, Weights
from ...core.constants import TRADING_DAYS_PER_YEAR, PORTFOLIO_TOLERANCE
from ...core.exceptions import OptimizationError, InvalidParameterError
from ...core.utils import validate_input, timing_decorator


class BlackLittermanOptimizer:
    """Black-Litterman portfolio optimization model."""
    
    def __init__(self, 
                 risk_aversion: float = 3.0,
                 tau: float = 0.05):
        """
        Initialize Black-Litterman optimizer.
        
        Args:
            risk_aversion: Risk aversion parameter (typical range: 1-10)
            tau: Scaling factor for uncertainty of prior (typical range: 0.01-1.0)
        """
        self.risk_aversion = risk_aversion
        self.tau = tau
        
        # Model components
        self.market_caps = None
        self.historical_returns = None
        self.covariance_matrix = None
        self.implied_returns = None
        self.views_matrix = None
        self.views_returns = None
        self.views_uncertainty = None
        
        # Results
        self.bl_returns = None
        self.bl_covariance = None
        self.optimal_weights = None
    
    @validate_input
    def fit(self, 
            returns: Returns,
            market_caps: Optional[pd.Series] = None) -> 'BlackLittermanOptimizer':
        """
        Fit Black-Litterman model to historical data.
        
        Args:
            returns: Historical return data
            market_caps: Market capitalizations (uses equal weights if None)
            
        Returns:
            Self for method chaining
        """
        if returns.empty:
            raise InvalidParameterError("Returns data cannot be empty")
        
        self.historical_returns = returns
        self.covariance_matrix = returns.cov() * TRADING_DAYS_PER_YEAR
        
        # Set market caps (equal weights if not provided)
        if market_caps is None:
            n_assets = len(returns.columns)
            self.market_caps = pd.Series(
                np.ones(n_assets) / n_assets,
                index=returns.columns
            )
        else:
            # Normalize market caps to sum to 1
            self.market_caps = market_caps / market_caps.sum()
        
        # Calculate implied equilibrium returns
        self._calculate_implied_returns()
        
        return self
    
    def _calculate_implied_returns(self) -> None:
        """Calculate implied equilibrium returns from market weights."""
        # Implied returns: Pi = lambda * Sigma * w_market
        # where lambda is risk aversion, Sigma is covariance matrix, w_market is market weights
        
        self.implied_returns = (
            self.risk_aversion * 
            self.covariance_matrix @ self.market_caps
        )
    
    def add_view(self,
                assets: Union[str, List[str]],
                view_return: float,
                confidence: float = 1.0,
                view_type: str = "absolute") -> 'BlackLittermanOptimizer':
        """
        Add investor view to the model.
        
        Args:
            assets: Asset(s) for the view
            view_return: Expected return for the view
            confidence: Confidence in the view (0-1, where 1 is complete confidence)
            view_type: Type of view ('absolute' or 'relative')
            
        Returns:
            Self for method chaining
        """
        if isinstance(assets, str):
            assets = [assets]
        
        # Initialize views matrices if first view
        if self.views_matrix is None:
            n_assets = len(self.historical_returns.columns)
            self.views_matrix = np.zeros((0, n_assets))
            self.views_returns = np.array([])
            self.views_uncertainty = np.zeros((0, 0))
        
        # Create picking vector for this view
        picking_vector = np.zeros(len(self.historical_returns.columns))
        
        if view_type == "absolute":
            # Absolute view: Asset A will return X%
            for asset in assets:
                if asset in self.historical_returns.columns:
                    idx = self.historical_returns.columns.get_loc(asset)
                    picking_vector[idx] = 1.0 / len(assets)  # Equal weight if multiple assets
        elif view_type == "relative":
            # Relative view: Asset A will outperform Asset B by X%
            if len(assets) != 2:
                raise InvalidParameterError("Relative views require exactly 2 assets")
            
            asset_a, asset_b = assets
            if asset_a in self.historical_returns.columns:
                idx_a = self.historical_returns.columns.get_loc(asset_a)
                picking_vector[idx_a] = 1.0
            if asset_b in self.historical_returns.columns:
                idx_b = self.historical_returns.columns.get_loc(asset_b)
                picking_vector[idx_b] = -1.0
        else:
            raise InvalidParameterError("view_type must be 'absolute' or 'relative'")
        
        # Add view to matrices
        self.views_matrix = np.vstack([self.views_matrix, picking_vector])
        self.views_returns = np.append(self.views_returns, view_return)
        
        # Calculate uncertainty for this view
        # Uncertainty is inversely related to confidence
        # Use diagonal uncertainty matrix for simplicity
        view_uncertainty = (1 - confidence) * self.tau * (
            picking_vector @ self.covariance_matrix.values @ picking_vector
        )
        
        # Expand uncertainty matrix
        n_views = len(self.views_returns)
        new_uncertainty = np.zeros((n_views, n_views))
        
        if self.views_uncertainty.size > 0:
            old_size = self.views_uncertainty.shape[0]
            new_uncertainty[:old_size, :old_size] = self.views_uncertainty
        
        new_uncertainty[n_views-1, n_views-1] = view_uncertainty
        self.views_uncertainty = new_uncertainty
        
        return self
    
    def add_multiple_views(self, views: List[Dict[str, Any]]) -> 'BlackLittermanOptimizer':
        """
        Add multiple views at once.
        
        Args:
            views: List of view dictionaries with keys:
                   'assets', 'view_return', 'confidence', 'view_type'
                   
        Returns:
            Self for method chaining
        """
        for view in views:
            self.add_view(
                assets=view['assets'],
                view_return=view['view_return'],
                confidence=view.get('confidence', 1.0),
                view_type=view.get('view_type', 'absolute')
            )
        
        return self
    
    @timing_decorator
    def optimize(self) -> Dict[str, Any]:
        """
        Perform Black-Litterman optimization.
        
        Returns:
            Dictionary with optimization results
        """
        if self.implied_returns is None:
            raise ValueError("Must fit model before optimization")
        
        # Prior parameters
        mu_prior = self.implied_returns.values
        sigma_prior = self.tau * self.covariance_matrix.values
        
        if self.views_matrix is not None and len(self.views_returns) > 0:
            # Incorporate views using Bayesian updating
            
            # Views parameters
            P = self.views_matrix  # Picking matrix
            Q = self.views_returns  # View returns
            Omega = self.views_uncertainty  # View uncertainty
            
            try:
                # Black-Litterman formula
                # M1 = inv(tau * Sigma)
                M1 = linalg.inv(sigma_prior)
                
                # M2 = P' * inv(Omega) * P
                M2 = P.T @ linalg.inv(Omega) @ P
                
                # M3 = inv(tau * Sigma) * Pi + P' * inv(Omega) * Q
                M3 = M1 @ mu_prior + P.T @ linalg.inv(Omega) @ Q
                
                # New expected returns
                self.bl_returns = linalg.inv(M1 + M2) @ M3
                
                # New covariance matrix
                self.bl_covariance = linalg.inv(M1 + M2)
                
            except linalg.LinAlgError as e:
                raise OptimizationError(f"Matrix inversion failed in Black-Litterman: {str(e)}")
        else:
            # No views - use prior
            self.bl_returns = mu_prior
            self.bl_covariance = sigma_prior
        
        # Calculate optimal weights
        try:
            # w* = (1/lambda) * inv(Sigma_BL) * mu_BL
            inv_cov = linalg.inv(self.bl_covariance)
            self.optimal_weights = (1 / self.risk_aversion) * inv_cov @ self.bl_returns
            
            # Normalize weights to sum to 1
            self.optimal_weights = self.optimal_weights / np.sum(self.optimal_weights)
            
        except linalg.LinAlgError as e:
            raise OptimizationError(f"Weight calculation failed: {str(e)}")
        
        # Calculate portfolio metrics
        portfolio_return = self.bl_returns @ self.optimal_weights
        portfolio_variance = self.optimal_weights @ self.bl_covariance @ self.optimal_weights
        portfolio_volatility = np.sqrt(portfolio_variance)
        
        # Convert to pandas Series for weights
        weights_series = pd.Series(
            self.optimal_weights,
            index=self.historical_returns.columns
        )
        
        bl_returns_series = pd.Series(
            self.bl_returns,
            index=self.historical_returns.columns
        )
        
        return {
            'weights': weights_series,
            'bl_expected_returns': bl_returns_series,
            'implied_returns': self.implied_returns,
            'expected_return': portfolio_return,
            'volatility': portfolio_volatility,
            'bl_covariance': pd.DataFrame(
                self.bl_covariance,
                index=self.historical_returns.columns,
                columns=self.historical_returns.columns
            ),
            'optimization_success': True
        }
    
    def get_view_impact(self) -> pd.DataFrame:
        """
        Analyze impact of views on expected returns.
        
        Returns:
            DataFrame showing original vs adjusted expected returns
        """
        if self.bl_returns is None:
            raise ValueError("Must optimize before analyzing view impact")
        
        impact_df = pd.DataFrame({
            'implied_returns': self.implied_returns,
            'bl_returns': pd.Series(self.bl_returns, index=self.implied_returns.index),
        })
        
        impact_df['impact'] = impact_df['bl_returns'] - impact_df['implied_returns']
        impact_df['impact_pct'] = (impact_df['impact'] / impact_df['implied_returns']) * 100
        
        return impact_df
    
    def sensitivity_analysis(self, 
                           tau_range: List[float] = [0.01, 0.05, 0.1, 0.25, 0.5]) -> pd.DataFrame:
        """
        Perform sensitivity analysis on tau parameter.
        
        Args:
            tau_range: Range of tau values to test
            
        Returns:
            DataFrame with sensitivity results
        """
        if self.views_matrix is None:
            raise ValueError("Need views for sensitivity analysis")
        
        original_tau = self.tau
        results = []
        
        for tau in tau_range:
            self.tau = tau
            self._calculate_implied_returns()  # Recalculate with new tau
            
            try:
                result = self.optimize()
                results.append({
                    'tau': tau,
                    'expected_return': result['expected_return'],
                    'volatility': result['volatility'],
                    'max_weight': result['weights'].max(),
                    'min_weight': result['weights'].min(),
                    'weight_concentration': (result['weights']**2).sum()  # Herfindahl index
                })
            except:
                continue
        
        # Restore original tau
        self.tau = original_tau
        self._calculate_implied_returns()
        
        return pd.DataFrame(results)


def black_litterman_optimization(returns: Returns,
                                market_caps: Optional[pd.Series] = None,
                                views: Optional[List[Dict[str, Any]]] = None,
                                risk_aversion: float = 3.0,
                                tau: float = 0.05) -> Dict[str, Any]:
    """
    Perform Black-Litterman portfolio optimization.
    
    Args:
        returns: Historical return data
        market_caps: Market capitalizations
        views: List of investor views
        risk_aversion: Risk aversion parameter
        tau: Scaling factor for prior uncertainty
        
    Returns:
        Dictionary with optimization results
    """
    optimizer = BlackLittermanOptimizer(risk_aversion, tau)
    optimizer.fit(returns, market_caps)
    
    if views:
        optimizer.add_multiple_views(views)
    
    return optimizer.optimize()


# Example view helper functions
def create_absolute_view(asset: str, expected_return: float, confidence: float = 1.0) -> Dict[str, Any]:
    """Create an absolute view dictionary."""
    return {
        'assets': asset,
        'view_return': expected_return,
        'confidence': confidence,
        'view_type': 'absolute'
    }


def create_relative_view(asset_a: str, asset_b: str, 
                        outperformance: float, confidence: float = 1.0) -> Dict[str, Any]:
    """Create a relative view dictionary."""
    return {
        'assets': [asset_a, asset_b],
        'view_return': outperformance,
        'confidence': confidence,
        'view_type': 'relative'
    }
