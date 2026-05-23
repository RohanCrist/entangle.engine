"""Copula models for multivariate dependence modeling."""

import numpy as np
import pandas as pd
from typing import Union, Optional, List, Dict, Any, Tuple
from scipy import stats, optimize
import warnings

from ...core.types import Returns
from ...core.exceptions import RiskCalculationError, InvalidParameterError
from ...core.utils import validate_input, timing_decorator


class GaussianCopula:
    """Gaussian copula for modeling dependence structure."""
    
    def __init__(self):
        """Initialize Gaussian copula."""
        self.correlation_matrix = None
        self.fitted = False
        self.marginal_distributions = []
    
    @validate_input
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> 'GaussianCopula':
        """
        Fit Gaussian copula to multivariate data.
        
        Args:
            data: Multivariate data to fit copula to
            
        Returns:
            Self for method chaining
        """
        if isinstance(data, pd.DataFrame):
            data = data.values
        
        n_samples, n_variables = data.shape
        
        if n_samples < 50:
            raise InvalidParameterError("Need at least 50 observations for copula fitting")
        
        # Fit marginal distributions and transform to uniform
        uniform_data = np.zeros_like(data)
        
        for i in range(n_variables):
            # Fit marginal distribution (using empirical CDF)
            sorted_data = np.sort(data[:, i])
            ranks = stats.rankdata(data[:, i], method='average')
            uniform_data[:, i] = ranks / (n_samples + 1)
            
            # Store marginal distribution info
            self.marginal_distributions.append({
                'type': 'empirical',
                'data': sorted_data,
                'n_samples': n_samples
            })
        
        # Transform uniform data to standard normal
        normal_data = stats.norm.ppf(uniform_data)
        
        # Estimate correlation matrix
        self.correlation_matrix = np.corrcoef(normal_data.T)
        
        # Ensure positive semi-definite
        self.correlation_matrix = self._make_psd(self.correlation_matrix)
        
        self.fitted = True
        return self
    
    def _make_psd(self, matrix: np.ndarray) -> np.ndarray:
        """Make matrix positive semi-definite."""
        eigenvals, eigenvecs = np.linalg.eigh(matrix)
        eigenvals = np.maximum(eigenvals, 1e-8)  # Ensure positive eigenvalues
        return eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
    
    def sample(self, n_samples: int, random_seed: Optional[int] = None) -> np.ndarray:
        """
        Generate samples from the fitted copula.
        
        Args:
            n_samples: Number of samples to generate
            random_seed: Random seed for reproducibility
            
        Returns:
            Generated samples
        """
        if not self.fitted:
            raise ValueError("Copula must be fitted before sampling")
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        n_variables = len(self.marginal_distributions)
        
        # Generate correlated normal samples
        normal_samples = np.random.multivariate_normal(
            mean=np.zeros(n_variables),
            cov=self.correlation_matrix,
            size=n_samples
        )
        
        # Transform to uniform
        uniform_samples = stats.norm.cdf(normal_samples)
        
        # Transform to original marginal distributions
        samples = np.zeros_like(uniform_samples)
        
        for i in range(n_variables):
            marginal = self.marginal_distributions[i]
            
            if marginal['type'] == 'empirical':
                # Use empirical quantile function
                quantiles = uniform_samples[:, i]
                sorted_data = marginal['data']
                n_data = marginal['n_samples']
                
                # Linear interpolation for quantiles
                indices = quantiles * (n_data - 1)
                lower_indices = np.floor(indices).astype(int)
                upper_indices = np.ceil(indices).astype(int)
                
                # Handle boundary cases
                lower_indices = np.clip(lower_indices, 0, n_data - 1)
                upper_indices = np.clip(upper_indices, 0, n_data - 1)
                
                weights = indices - lower_indices
                
                samples[:, i] = (
                    (1 - weights) * sorted_data[lower_indices] +
                    weights * sorted_data[upper_indices]
                )
        
        return samples
    
    def pdf(self, data: np.ndarray) -> np.ndarray:
        """
        Calculate probability density function.
        
        Args:
            data: Data points to evaluate
            
        Returns:
            PDF values
        """
        if not self.fitted:
            raise ValueError("Copula must be fitted before PDF calculation")
        
        n_samples, n_variables = data.shape
        
        # Transform data to uniform using fitted marginals
        uniform_data = np.zeros_like(data)
        
        for i in range(n_variables):
            marginal = self.marginal_distributions[i]
            
            if marginal['type'] == 'empirical':
                # Empirical CDF
                sorted_data = marginal['data']
                n_data = marginal['n_samples']
                
                # Calculate empirical CDF values
                for j in range(n_samples):
                    uniform_data[j, i] = np.mean(sorted_data <= data[j, i])
        
        # Transform to normal
        normal_data = stats.norm.ppf(np.clip(uniform_data, 1e-10, 1-1e-10))
        
        # Calculate copula density
        inv_corr = np.linalg.inv(self.correlation_matrix)
        det_corr = np.linalg.det(self.correlation_matrix)
        
        copula_density = np.zeros(n_samples)
        
        for i in range(n_samples):
            z = normal_data[i]
            copula_density[i] = (
                (1 / np.sqrt(det_corr)) *
                np.exp(-0.5 * z.T @ (inv_corr - np.eye(n_variables)) @ z)
            )
        
        return copula_density


class StudentTCopula:
    """Student-t copula for heavy-tailed dependence."""
    
    def __init__(self):
        """Initialize Student-t copula."""
        self.correlation_matrix = None
        self.degrees_of_freedom = None
        self.fitted = False
        self.marginal_distributions = []
    
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> 'StudentTCopula':
        """
        Fit Student-t copula to data.
        
        Args:
            data: Multivariate data
            
        Returns:
            Self for method chaining
        """
        if isinstance(data, pd.DataFrame):
            data = data.values
        
        n_samples, n_variables = data.shape
        
        # Transform to uniform using empirical CDFs
        uniform_data = np.zeros_like(data)
        
        for i in range(n_variables):
            ranks = stats.rankdata(data[:, i], method='average')
            uniform_data[:, i] = ranks / (n_samples + 1)
            
            self.marginal_distributions.append({
                'type': 'empirical',
                'data': np.sort(data[:, i]),
                'n_samples': n_samples
            })
        
        # Transform to t-distribution
        # Initial guess for degrees of freedom
        def objective(nu):
            if nu <= 2:
                return 1e6
            
            t_data = stats.t.ppf(uniform_data, df=nu)
            
            # Estimate correlation matrix
            corr_matrix = np.corrcoef(t_data.T)
            
            # Calculate log-likelihood (simplified)
            try:
                log_likelihood = 0
                for i in range(n_samples):
                    z = t_data[i]
                    log_likelihood += stats.multivariate_t.logpdf(
                        z, df=nu, shape=corr_matrix
                    )
                return -log_likelihood
            except:
                return 1e6
        
        # Optimize degrees of freedom
        result = optimize.minimize_scalar(
            objective,
            bounds=(2.1, 30),
            method='bounded'
        )
        
        self.degrees_of_freedom = result.x
        
        # Final parameter estimation
        t_data = stats.t.ppf(uniform_data, df=self.degrees_of_freedom)
        self.correlation_matrix = np.corrcoef(t_data.T)
        self.correlation_matrix = self._make_psd(self.correlation_matrix)
        
        self.fitted = True
        return self
    
    def _make_psd(self, matrix: np.ndarray) -> np.ndarray:
        """Make matrix positive semi-definite."""
        eigenvals, eigenvecs = np.linalg.eigh(matrix)
        eigenvals = np.maximum(eigenvals, 1e-8)
        return eigenvecs @ np.diag(eigenvals) @ eigenvecs.T
    
    def sample(self, n_samples: int, random_seed: Optional[int] = None) -> np.ndarray:
        """Generate samples from Student-t copula."""
        if not self.fitted:
            raise ValueError("Copula must be fitted before sampling")
        
        if random_seed is not None:
            np.random.seed(random_seed)
        
        n_variables = len(self.marginal_distributions)
        
        # Generate multivariate t samples
        t_samples = stats.multivariate_t.rvs(
            df=self.degrees_of_freedom,
            shape=self.correlation_matrix,
            size=n_samples
        )
        
        # Transform to uniform
        uniform_samples = stats.t.cdf(t_samples, df=self.degrees_of_freedom)
        
        # Transform to original marginals
        samples = np.zeros_like(uniform_samples)
        
        for i in range(n_variables):
            marginal = self.marginal_distributions[i]
            quantiles = uniform_samples[:, i]
            sorted_data = marginal['data']
            n_data = marginal['n_samples']
            
            indices = quantiles * (n_data - 1)
            lower_indices = np.floor(indices).astype(int)
            upper_indices = np.ceil(indices).astype(int)
            
            lower_indices = np.clip(lower_indices, 0, n_data - 1)
            upper_indices = np.clip(upper_indices, 0, n_data - 1)
            
            weights = indices - lower_indices
            
            samples[:, i] = (
                (1 - weights) * sorted_data[lower_indices] +
                weights * sorted_data[upper_indices]
            )
        
        return samples


def fit_copula(data: Union[pd.DataFrame, np.ndarray],
              copula_type: str = "gaussian") -> Union[GaussianCopula, StudentTCopula]:
    """
    Fit copula model to data.
    
    Args:
        data: Multivariate data
        copula_type: Type of copula ('gaussian', 'student_t')
        
    Returns:
        Fitted copula model
    """
    if copula_type == "gaussian":
        copula = GaussianCopula()
    elif copula_type == "student_t":
        copula = StudentTCopula()
    else:
        raise InvalidParameterError("Invalid copula type")
    
    return copula.fit(data)


def copula_simulation_var(returns: Returns,
                         confidence_level: float = 0.95,
                         n_simulations: int = 10000,
                         copula_type: str = "gaussian",
                         time_horizon: int = 1,
                         random_seed: Optional[int] = None) -> Dict[str, float]:
    """
    Calculate VaR using copula simulation.
    
    Args:
        returns: Historical return data
        confidence_level: Confidence level for VaR
        n_simulations: Number of simulations
        copula_type: Type of copula to use
        time_horizon: Time horizon for VaR
        random_seed: Random seed
        
    Returns:
        Dictionary with VaR estimates
    """
    # Fit copula to returns
    copula = fit_copula(returns, copula_type)
    
    # Generate copula samples
    simulated_returns = copula.sample(n_simulations * time_horizon, random_seed)
    
    # Reshape for time horizon
    simulated_returns = simulated_returns.reshape(n_simulations, time_horizon, -1)
    
    # Calculate portfolio returns (equal weights)
    n_assets = simulated_returns.shape[2]
    weights = np.ones(n_assets) / n_assets
    
    portfolio_returns = np.sum(simulated_returns * weights, axis=2)
    
    # Calculate cumulative returns
    cumulative_returns = np.sum(portfolio_returns, axis=1)
    
    # Calculate VaR
    percentile = (1 - confidence_level) * 100
    var_estimate = -np.percentile(cumulative_returns, percentile)
    
    return {
        'var_estimate': var_estimate,
        'mean_return': np.mean(cumulative_returns),
        'std_return': np.std(cumulative_returns),
        'skewness': stats.skew(cumulative_returns),
        'kurtosis': stats.kurtosis(cumulative_returns),
        'copula_type': copula_type,
        'n_simulations': n_simulations,
        'time_horizon': time_horizon
    }
