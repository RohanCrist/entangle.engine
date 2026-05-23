"""Risk parity portfolio optimization methods."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any, Tuple
from scipy import optimize
import warnings

from ...core.types import Returns, Weights
from ...core.constants import TRADING_DAYS_PER_YEAR, PORTFOLIO_TOLERANCE
from ...core.exceptions import OptimizationError, InvalidParameterError
from ...core.utils import validate_input, timing_decorator


class RiskParityOptimizer:
    """Risk parity portfolio optimizer."""
    
    def __init__(self, 
                 method: str = "equal_risk_contribution",
                 target_risk_budgets: Optional[pd.Series] = None):
        """
        Initialize risk parity optimizer.
        
        Args:
            method: Risk parity method ('equal_risk_contribution', 'risk_budgeting')
            target_risk_budgets: Target risk budgets for each asset (sum to 1)
        """
        self.method = method
        self.target_risk_budgets = target_risk_budgets
        
        self.covariance_matrix = None
        self.optimal_weights = None
        self.risk_contributions = None
    
    @validate_input
    def fit(self, returns: Returns) -> 'RiskParityOptimizer':
        """
        Fit risk parity optimizer to return data.
        
        Args:
            returns: Historical return data
            
        Returns:
            Self for method chaining
        """
        if returns.empty:
            raise InvalidParameterError("Returns data cannot be empty")
        
        self.covariance_matrix = returns.cov() * TRADING_DAYS_PER_YEAR
        
        # Set equal risk budgets if not provided
        if self.target_risk_budgets is None:
            n_assets = len(returns.columns)
            self.target_risk_budgets = pd.Series(
                np.ones(n_assets) / n_assets,
                index=returns.columns
            )
        
        return self
    
    @timing_decorator
    def optimize(self) -> Dict[str, Any]:
        """
        Perform risk parity optimization.
        
        Returns:
            Dictionary with optimization results
        """
        if self.covariance_matrix is None:
            raise ValueError("Must fit optimizer before optimization")
        
        n_assets = len(self.covariance_matrix)
        
        if self.method == "equal_risk_contribution":
            return self._optimize_equal_risk_contribution()
        elif self.method == "risk_budgeting":
            return self._optimize_risk_budgeting()
        else:
            raise InvalidParameterError("Invalid risk parity method")
    
    def _optimize_equal_risk_contribution(self) -> Dict[str, Any]:
        """Optimize for equal risk contribution."""
        n_assets = len(self.covariance_matrix)
        
        # Objective function: minimize sum of squared differences in risk contributions
        def objective(weights):
            return self._risk_contribution_objective(weights)
        
        # Constraints
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},  # Weights sum to 1
        ]
        
        # Bounds (no short selling)
        bounds = [(0.001, 1.0) for _ in range(n_assets)]  # Small lower bound to avoid division by zero
        
        # Initial guess (equal weights)
        x0 = np.ones(n_assets) / n_assets
        
        try:
            result = optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 1000, 'ftol': 1e-9}
            )
            
            if not result.success:
                raise OptimizationError("Risk parity optimization failed to converge")
            
            optimal_weights = result.x
            
            # Normalize weights
            optimal_weights = optimal_weights / np.sum(optimal_weights)
            
            return self._calculate_results(optimal_weights)
            
        except Exception as e:
            raise OptimizationError(f"Risk parity optimization failed: {str(e)}")
    
    def _optimize_risk_budgeting(self) -> Dict[str, Any]:
        """Optimize for risk budgeting with target risk budgets."""
        n_assets = len(self.covariance_matrix)
        
        def objective(weights):
            return self._risk_budgeting_objective(weights)
        
        constraints = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},
        ]
        
        bounds = [(0.001, 1.0) for _ in range(n_assets)]
        x0 = np.ones(n_assets) / n_assets
        
        try:
            result = optimize.minimize(
                objective,
                x0,
                method='SLSQP',
                bounds=bounds,
                constraints=constraints,
                options={'maxiter': 1000, 'ftol': 1e-9}
            )
            
            if not result.success:
                raise OptimizationError("Risk budgeting optimization failed to converge")
            
            optimal_weights = result.x
            optimal_weights = optimal_weights / np.sum(optimal_weights)
            
            return self._calculate_results(optimal_weights)
            
        except Exception as e:
            raise OptimizationError(f"Risk budgeting optimization failed: {str(e)}")
    
    def _risk_contribution_objective(self, weights: np.ndarray) -> float:
        """Objective function for equal risk contribution."""
        # Calculate risk contributions
        risk_contributions = self._calculate_risk_contributions(weights)
        
        # Target: equal risk contributions (1/n each)
        n_assets = len(weights)
        target_contribution = 1.0 / n_assets
        
        # Minimize sum of squared deviations from equal risk contribution
        return np.sum((risk_contributions - target_contribution) ** 2)
    
    def _risk_budgeting_objective(self, weights: np.ndarray) -> float:
        """Objective function for risk budgeting."""
        risk_contributions = self._calculate_risk_contributions(weights)
        target_budgets = self.target_risk_budgets.values
        
        # Minimize sum of squared deviations from target risk budgets
        return np.sum((risk_contributions - target_budgets) ** 2)
    
    def _calculate_risk_contributions(self, weights: np.ndarray) -> np.ndarray:
        """Calculate risk contributions for given weights."""
        # Risk contribution: RC_i = w_i * (Sigma * w)_i / (w^T * Sigma * w)
        
        portfolio_variance = weights @ self.covariance_matrix.values @ weights
        
        if portfolio_variance <= 0:
            return np.zeros(len(weights))
        
        marginal_risk = self.covariance_matrix.values @ weights
        risk_contributions = weights * marginal_risk / portfolio_variance
        
        return risk_contributions
    
    def _calculate_results(self, optimal_weights: np.ndarray) -> Dict[str, Any]:
        """Calculate and return optimization results."""
        # Calculate portfolio metrics
        portfolio_variance = optimal_weights @ self.covariance_matrix.values @ optimal_weights
        portfolio_volatility = np.sqrt(portfolio_variance)
        
        # Calculate risk contributions
        risk_contributions = self._calculate_risk_contributions(optimal_weights)
        
        # Store results
        self.optimal_weights = pd.Series(optimal_weights, index=self.covariance_matrix.index)
        self.risk_contributions = pd.Series(risk_contributions, index=self.covariance_matrix.index)
        
        # Calculate risk concentration (Herfindahl index of risk contributions)
        risk_concentration = np.sum(risk_contributions ** 2)
        
        # Calculate effective number of assets (1 / Herfindahl index)
        effective_n_assets = 1.0 / risk_concentration if risk_concentration > 0 else len(optimal_weights)
        
        return {
            'weights': self.optimal_weights,
            'risk_contributions': self.risk_contributions,
            'volatility': portfolio_volatility,
            'risk_concentration': risk_concentration,
            'effective_n_assets': effective_n_assets,
            'optimization_success': True
        }


def calculate_risk_contributions(weights: Union[pd.Series, np.ndarray],
                               covariance_matrix: pd.DataFrame) -> pd.Series:
    """
    Calculate risk contributions for given weights and covariance matrix.
    
    Args:
        weights: Portfolio weights
        covariance_matrix: Asset covariance matrix
        
    Returns:
        Series with risk contributions
    """
    if isinstance(weights, pd.Series):
        weights_array = weights.values
        index = weights.index
    else:
        weights_array = np.array(weights)
        index = covariance_matrix.index
    
    portfolio_variance = weights_array @ covariance_matrix.values @ weights_array
    
    if portfolio_variance <= 0:
        return pd.Series(np.zeros(len(weights_array)), index=index)
    
    marginal_risk = covariance_matrix.values @ weights_array
    risk_contributions = weights_array * marginal_risk / portfolio_variance
    
    return pd.Series(risk_contributions, index=index)


def equal_risk_contribution_portfolio(returns: Returns) -> Dict[str, Any]:
    """
    Create equal risk contribution portfolio.
    
    Args:
        returns: Historical return data
        
    Returns:
        Dictionary with optimization results
    """
    optimizer = RiskParityOptimizer(method="equal_risk_contribution")
    optimizer.fit(returns)
    return optimizer.optimize()


def risk_budgeting_portfolio(returns: Returns,
                           risk_budgets: pd.Series) -> Dict[str, Any]:
    """
    Create risk budgeting portfolio.
    
    Args:
        returns: Historical return data
        risk_budgets: Target risk budgets for each asset
        
    Returns:
        Dictionary with optimization results
    """
    # Validate risk budgets
    if not np.isclose(risk_budgets.sum(), 1.0, atol=PORTFOLIO_TOLERANCE):
        raise InvalidParameterError("Risk budgets must sum to 1")
    
    optimizer = RiskParityOptimizer(
        method="risk_budgeting",
        target_risk_budgets=risk_budgets
    )
    optimizer.fit(returns)
    return optimizer.optimize()


class HierarchicalRiskParity:
    """Hierarchical Risk Parity (HRP) portfolio optimization."""
    
    def __init__(self):
        """Initialize HRP optimizer."""
        self.optimal_weights = None
        self.linkage_matrix = None
        self.clusters = None
    
    @validate_input
    def fit_predict(self, returns: Returns) -> Dict[str, Any]:
        """
        Perform Hierarchical Risk Parity optimization.
        
        Args:
            returns: Historical return data
            
        Returns:
            Dictionary with optimization results
        """
        from scipy.cluster.hierarchy import linkage, dendrogram
        from scipy.spatial.distance import squareform
        
        # Calculate correlation matrix
        correlation_matrix = returns.corr()
        
        # Convert correlation to distance
        distance_matrix = np.sqrt(0.5 * (1 - correlation_matrix))
        
        # Perform hierarchical clustering
        condensed_distances = squareform(distance_matrix.values, checks=False)
        self.linkage_matrix = linkage(condensed_distances, method='single')
        
        # Get clusters
        n_assets = len(returns.columns)
        clusters = self._get_clusters(n_assets)
        
        # Calculate HRP weights
        weights = self._calculate_hrp_weights(returns, clusters)
        
        self.optimal_weights = pd.Series(weights, index=returns.columns)
        
        # Calculate portfolio metrics
        covariance_matrix = returns.cov() * TRADING_DAYS_PER_YEAR
        portfolio_variance = weights @ covariance_matrix.values @ weights
        portfolio_volatility = np.sqrt(portfolio_variance)
        
        # Calculate risk contributions
        risk_contributions = calculate_risk_contributions(weights, covariance_matrix)
        
        return {
            'weights': self.optimal_weights,
            'risk_contributions': risk_contributions,
            'volatility': portfolio_volatility,
            'clusters': clusters,
            'optimization_success': True
        }
    
    def _get_clusters(self, n_assets: int) -> List[List[int]]:
        """Get asset clusters from linkage matrix."""
        from scipy.cluster.hierarchy import fcluster
        
        # Get flat clusters
        cluster_labels = fcluster(self.linkage_matrix, n_assets // 2, criterion='maxclust')
        
        # Group assets by cluster
        clusters = []
        for cluster_id in np.unique(cluster_labels):
            cluster_assets = np.where(cluster_labels == cluster_id)[0].tolist()
            clusters.append(cluster_assets)
        
        return clusters
    
    def _calculate_hrp_weights(self, returns: Returns, clusters: List[List[int]]) -> np.ndarray:
        """Calculate HRP weights using recursive bisection."""
        n_assets = len(returns.columns)
        weights = np.zeros(n_assets)
        
        # Calculate covariance matrix
        covariance_matrix = returns.cov().values * TRADING_DAYS_PER_YEAR
        
        # Recursive function to calculate weights
        def _recursive_bisection(assets_indices: List[int]) -> np.ndarray:
            if len(assets_indices) == 1:
                return np.array([1.0])
            
            # Split assets into two groups
            n_left = len(assets_indices) // 2
            left_indices = assets_indices[:n_left]
            right_indices = assets_indices[n_left:]
            
            # Calculate cluster variances
            left_cov = covariance_matrix[np.ix_(left_indices, left_indices)]
            right_cov = covariance_matrix[np.ix_(right_indices, right_indices)]
            
            # Equal weights within clusters for variance calculation
            left_weights = np.ones(len(left_indices)) / len(left_indices)
            right_weights = np.ones(len(right_indices)) / len(right_indices)
            
            left_var = left_weights @ left_cov @ left_weights
            right_var = right_weights @ right_cov @ right_weights
            
            # Allocate weights inversely proportional to variance
            total_inv_var = (1 / left_var) + (1 / right_var)
            alpha = (1 / left_var) / total_inv_var
            
            # Recursive calls
            left_sub_weights = _recursive_bisection(left_indices)
            right_sub_weights = _recursive_bisection(right_indices)
            
            # Combine weights
            result = np.zeros(len(assets_indices))
            result[:n_left] = alpha * left_sub_weights
            result[n_left:] = (1 - alpha) * right_sub_weights
            
            return result
        
        # Start with all assets
        all_indices = list(range(n_assets))
        weights = _recursive_bisection(all_indices)
        
        return weights


def hierarchical_risk_parity(returns: Returns) -> Dict[str, Any]:
    """
    Create Hierarchical Risk Parity portfolio.
    
    Args:
        returns: Historical return data
        
    Returns:
        Dictionary with optimization results
    """
    hrp = HierarchicalRiskParity()
    return hrp.fit_predict(returns)
