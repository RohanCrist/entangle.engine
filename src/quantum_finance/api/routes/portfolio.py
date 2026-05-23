"""Portfolio optimization API routes."""

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import logging
from datetime import datetime

from ..models.request_models import (
    PortfolioOptimizationRequest,
    EfficientFrontierRequest,
    RiskParityRequest,
    BacktestRequest
)
from ..models.response_models import (
    PortfolioOptimizationResponse,
    EfficientFrontierResponse,
    RiskParityResponse,
    BacktestResponse
)
from ..dependencies import (
    get_current_user,
    check_feature_access,
    validate_portfolio_params
)

# Import pipeline functions
try:
    from ...pipelines.classical_pipeline import run_classical_analysis
    from ...pipelines.quantum_pipeline import run_quantum_analysis
    PIPELINES_AVAILABLE = True
except ImportError:
    PIPELINES_AVAILABLE = False

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/optimize", response_model=PortfolioOptimizationResponse)
async def optimize_portfolio(
    request: PortfolioOptimizationRequest,
    background_tasks: BackgroundTasks,
    user: Dict[str, Any] = Depends(check_feature_access("portfolio_optimization")),
    portfolio_params: Dict[str, Any] = Depends(validate_portfolio_params)
):
    """
    Perform portfolio optimization using various methods.
    
    This endpoint supports multiple optimization approaches:
    - **Mean-Variance Optimization**: Classic Markowitz approach
    - **Risk Parity**: Equal risk contribution approach
    - **Black-Litterman**: Bayesian approach with market views
    - **Quantum Optimization**: VQE/QAOA-based optimization (premium)
    
    **Parameters:**
    - **returns_data**: Historical return data
    - **method**: Optimization method
    - **risk_aversion**: Risk aversion parameter for mean-variance
    - **constraints**: Portfolio constraints (weights, turnover, etc.)
    - **quantum_params**: Quantum algorithm parameters (if applicable)
    
    **Returns:**
    Optimal portfolio weights and performance metrics.
    """
    try:
        logger.info(f"Portfolio optimization requested by user {user['user_id']}")
        
        if not PIPELINES_AVAILABLE:
            raise HTTPException(
                status_code=503,
                detail="Portfolio optimization pipelines not available"
            )
        
        # Convert request data to DataFrame
        returns_df = pd.DataFrame(request.returns_data)
        returns_df.index = pd.to_datetime(returns_df.index)
        
        # Run optimization based on method
        if request.method == "quantum":
            if "quantum_computing" not in user["features"]:
                raise HTTPException(
                    status_code=403,
                    detail="Quantum optimization requires premium subscription"
                )
            
            result = run_quantum_analysis(
                returns_df,
                analysis_type="portfolio",
                risk_aversion=request.risk_aversion,
                num_qubits=request.quantum_params.num_qubits if request.quantum_params else 4,
                shots=request.quantum_params.shots if request.quantum_params else 1000
            )
        else:
            result = run_classical_analysis(
                returns_df,
                analysis_type="portfolio",
                risk_aversion=request.risk_aversion
            )
        
        if not result.success:
            raise HTTPException(
                status_code=422,
                detail=f"Portfolio optimization failed: {'; '.join(result.errors)}"
            )
        
        # Extract optimization results
        optimization_results = result.results
        
        # Format portfolio weights
        optimal_weights = {}
        performance_metrics = {}
        
        if 'portfolio_comparison' in optimization_results:
            portfolio_data = optimization_results['portfolio_comparison']
            
            # Get the best portfolio based on Sharpe ratio
            best_portfolio = None
            best_sharpe = -float('inf')
            
            for portfolio_name, portfolio_info in portfolio_data.items():
                if isinstance(portfolio_info, dict) and 'metrics' in portfolio_info:
                    metrics = portfolio_info['metrics']
                    sharpe = metrics.get('expected_sharpe', -float('inf'))
                    
                    if sharpe > best_sharpe:
                        best_sharpe = sharpe
                        best_portfolio = portfolio_name
                        optimal_weights = dict(zip(returns_df.columns, portfolio_info['weights']))
                        performance_metrics = {
                            "expected_return": metrics.get('expected_return', 0),
                            "expected_risk": metrics.get('expected_risk', 0),
                            "sharpe_ratio": metrics.get('expected_sharpe', 0)
                        }
        
        # Calculate additional metrics
        if optimal_weights:
            weights_array = np.array(list(optimal_weights.values()))
            
            # Portfolio concentration
            concentration_metrics = {
                "herfindahl_index": float(np.sum(weights_array ** 2)),
                "effective_assets": float(1 / np.sum(weights_array ** 2)),
                "max_weight": float(np.max(weights_array)),
                "min_weight": float(np.min(weights_array)),
                "weight_std": float(np.std(weights_array))
            }
            
            performance_metrics.update(concentration_metrics)
        
        # Log successful optimization
        background_tasks.add_task(
            log_optimization_completion,
            user['user_id'],
            request.method,
            len(returns_df.columns),
            best_sharpe
        )
        
        return PortfolioOptimizationResponse(
            success=True,
            optimal_weights=optimal_weights,
            performance_metrics=performance_metrics,
            method=request.method,
            risk_aversion=request.risk_aversion,
            execution_time=result.execution_time,
            metadata={
                "assets_count": len(returns_df.columns),
                "optimization_date": datetime.utcnow().isoformat(),
                "best_portfolio_type": best_portfolio if 'best_portfolio' in locals() else None
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Portfolio optimization error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Portfolio optimization failed: {str(e)}"
        )

@router.post("/efficient-frontier", response_model=EfficientFrontierResponse)
async def calculate_efficient_frontier(
    request: EfficientFrontierRequest,
    user: Dict[str, Any] = Depends(check_feature_access("portfolio_optimization"))
):
    """
    Calculate the efficient frontier for given assets.
    
    The efficient frontier shows the set of optimal portfolios offering
    the highest expected return for each level of risk.
    
    **Parameters:**
    - **returns_data**: Historical return data
    - **num_points**: Number of points to calculate on the frontier
    - **risk_free_rate**: Risk-free rate for Sharpe ratio calculation
    - **constraints**: Portfolio constraints
    
    **Returns:**
    Efficient frontier points with risk, return, and weight data.
    """
    try:
        logger.info(f"Efficient frontier requested by user {user['user_id']}")
        
        # Convert to DataFrame
        returns_df = pd.DataFrame(request.returns_data)
        returns_df.index = pd.to_datetime(returns_df.index)
        
        # Calculate expected returns and covariance
        expected_returns = returns_df.mean() * 252  # Annualized
        cov_matrix = returns_df.cov() * 252  # Annualized
        
        # Calculate efficient frontier points
        frontier_points = []
        
        # Range of target returns
        min_return = expected_returns.min()
        max_return = expected_returns.max()
        target_returns = np.linspace(min_return, max_return, request.num_points)
        
        for target_return in target_returns:
            try:
                # Solve for minimum variance portfolio with target return
                weights = solve_minimum_variance_portfolio(
                    expected_returns.values,
                    cov_matrix.values,
                    target_return,
                    request.constraints
                )
                
                if weights is not None:
                    # Calculate portfolio metrics
                    portfolio_return = float(np.dot(weights, expected_returns))
                    portfolio_risk = float(np.sqrt(weights @ cov_matrix @ weights))
                    sharpe_ratio = float((portfolio_return - request.risk_free_rate) / portfolio_risk)
                    
                    frontier_points.append({
                        "expected_return": portfolio_return,
                        "risk": portfolio_risk,
                        "sharpe_ratio": sharpe_ratio,
                        "weights": dict(zip(returns_df.columns, weights.tolist()))
                    })
                    
            except Exception as e:
                logger.warning(f"Failed to calculate frontier point for return {target_return}: {e}")
                continue
        
        if not frontier_points:
            raise HTTPException(
                status_code=422,
                detail="Failed to calculate efficient frontier points"
            )
        
        # Find maximum Sharpe ratio portfolio
        max_sharpe_point = max(frontier_points, key=lambda x: x["sharpe_ratio"])
        
        # Find minimum variance portfolio
        min_variance_point = min(frontier_points, key=lambda x: x["risk"])
        
        return EfficientFrontierResponse(
            success=True,
            frontier_points=frontier_points,
            max_sharpe_portfolio=max_sharpe_point,
            min_variance_portfolio=min_variance_point,
            risk_free_rate=request.risk_free_rate,
            metadata={
                "num_points_calculated": len(frontier_points),
                "assets_count": len(returns_df.columns),
                "calculation_date": datetime.utcnow().isoformat()
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Efficient frontier error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Efficient frontier calculation failed: {str(e)}"
        )

@router.post("/risk-parity", response_model=RiskParityResponse)
async def optimize_risk_parity(
    request: RiskParityRequest,
    user: Dict[str, Any] = Depends(check_feature_access("portfolio_optimization"))
):
    """
    Optimize portfolio using risk parity approach.
    
    Risk parity aims to allocate risk equally across all assets,
    rather than allocating capital equally.
    
    **Parameters:**
    - **returns_data**: Historical return data
    - **risk_budget**: Custom risk budgets for each asset (optional)
    - **method**: Risk parity method ('equal_risk' or 'custom_budget')
    
    **Returns:**
    Risk parity portfolio weights and risk contribution analysis.
    """
    try:
        logger.info(f"Risk parity optimization requested by user {user['user_id']}")
        
        # Convert to DataFrame
        returns_df = pd.DataFrame(request.returns_data)
        returns_df.index = pd.to_datetime(returns_df.index)
        
        # Calculate covariance matrix
        cov_matrix = returns_df.cov() * 252  # Annualized
        
        # Calculate risk parity weights
        if request.method == "equal_risk":
            weights = calculate_equal_risk_portfolio(cov_matrix.values)
        elif request.method == "custom_budget" and request.risk_budget:
            risk_budgets = np.array([request.risk_budget.get(asset, 1.0) for asset in returns_df.columns])
            risk_budgets = risk_budgets / risk_budgets.sum()  # Normalize
            weights = calculate_custom_risk_budget_portfolio(cov_matrix.values, risk_budgets)
        else:
            weights = calculate_equal_risk_portfolio(cov_matrix.values)
        
        if weights is None:
            raise HTTPException(
                status_code=422,
                detail="Risk parity optimization failed to converge"
            )
        
        # Calculate risk contributions
        portfolio_variance = weights @ cov_matrix @ weights
        marginal_risk = cov_matrix @ weights
        risk_contributions = weights * marginal_risk / portfolio_variance
        
        # Format results
        optimal_weights = dict(zip(returns_df.columns, weights.tolist()))
        risk_contributions_dict = dict(zip(returns_df.columns, risk_contributions.tolist()))
        
        # Calculate portfolio metrics
        expected_returns = returns_df.mean() * 252
        portfolio_return = float(np.dot(weights, expected_returns))
        portfolio_risk = float(np.sqrt(portfolio_variance))
        
        performance_metrics = {
            "expected_return": portfolio_return,
            "expected_risk": portfolio_risk,
            "sharpe_ratio": float(portfolio_return / portfolio_risk) if portfolio_risk > 0 else 0.0,
            "risk_concentration": float(np.sum(risk_contributions ** 2))  # Herfindahl index of risk
        }
        
        return RiskParityResponse(
            success=True,
            optimal_weights=optimal_weights,
            risk_contributions=risk_contributions_dict,
            performance_metrics=performance_metrics,
            method=request.method,
            metadata={
                "assets_count": len(returns_df.columns),
                "optimization_date": datetime.utcnow().isoformat(),
                "target_risk_budget": request.risk_budget
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Risk parity optimization error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Risk parity optimization failed: {str(e)}"
        )

@router.post("/backtest", response_model=BacktestResponse)
async def backtest_portfolio(
    request: BacktestRequest,
    user: Dict[str, Any] = Depends(check_feature_access("portfolio_optimization"))
):
    """
    Backtest portfolio strategy over historical data.
    
    **Parameters:**
    - **returns_data**: Historical return data
    - **portfolio_weights**: Portfolio weights to backtest
    - **rebalancing_frequency**: How often to rebalance ('daily', 'weekly', 'monthly')
    - **transaction_costs**: Transaction cost percentage
    - **benchmark_weights**: Benchmark portfolio weights (optional)
    
    **Returns:**
    Backtest results including performance metrics and time series data.
    """
    try:
        logger.info(f"Portfolio backtest requested by user {user['user_id']}")
        
        # Convert to DataFrame
        returns_df = pd.DataFrame(request.returns_data)
        returns_df.index = pd.to_datetime(returns_df.index)
        
        # Validate portfolio weights
        if set(request.portfolio_weights.keys()) != set(returns_df.columns):
            raise HTTPException(
                status_code=400,
                detail="Portfolio weights must match assets in returns data"
            )
        
        weights = np.array([request.portfolio_weights[col] for col in returns_df.columns])
        
        # Calculate portfolio returns
        portfolio_returns = (returns_df * weights).sum(axis=1)
        
        # Apply transaction costs if rebalancing
        if request.rebalancing_frequency != "never" and request.transaction_costs > 0:
            portfolio_returns = apply_transaction_costs(
                portfolio_returns,
                request.rebalancing_frequency,
                request.transaction_costs
            )
        
        # Calculate performance metrics
        cumulative_returns = (1 + portfolio_returns).cumprod()
        
        # Annualized metrics
        total_return = float(cumulative_returns.iloc[-1] - 1)
        annualized_return = float((cumulative_returns.iloc[-1] ** (252 / len(portfolio_returns))) - 1)
        annualized_volatility = float(portfolio_returns.std() * np.sqrt(252))
        sharpe_ratio = float(annualized_return / annualized_volatility) if annualized_volatility > 0 else 0
        
        # Drawdown analysis
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        max_drawdown = float(drawdown.min())
        
        # Benchmark comparison
        benchmark_metrics = {}
        if request.benchmark_weights:
            benchmark_weights = np.array([request.benchmark_weights[col] for col in returns_df.columns])
            benchmark_returns = (returns_df * benchmark_weights).sum(axis=1)
            benchmark_cumulative = (1 + benchmark_returns).cumprod()
            
            benchmark_total_return = float(benchmark_cumulative.iloc[-1] - 1)
            benchmark_annualized_return = float((benchmark_cumulative.iloc[-1] ** (252 / len(benchmark_returns))) - 1)
            benchmark_volatility = float(benchmark_returns.std() * np.sqrt(252))
            
            benchmark_metrics = {
                "total_return": benchmark_total_return,
                "annualized_return": benchmark_annualized_return,
                "annualized_volatility": benchmark_volatility,
                "sharpe_ratio": float(benchmark_annualized_return / benchmark_volatility) if benchmark_volatility > 0 else 0,
                "excess_return": annualized_return - benchmark_annualized_return,
                "tracking_error": float((portfolio_returns - benchmark_returns).std() * np.sqrt(252)),
                "information_ratio": float((annualized_return - benchmark_annualized_return) / 
                                         ((portfolio_returns - benchmark_returns).std() * np.sqrt(252)))
                                         if (portfolio_returns - benchmark_returns).std() > 0 else 0
            }
        
        performance_metrics = {
            "total_return": total_return,
            "annualized_return": annualized_return,
            "annualized_volatility": annualized_volatility,
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown": max_drawdown,
            "calmar_ratio": float(annualized_return / abs(max_drawdown)) if max_drawdown != 0 else 0,
            "sortino_ratio": calculate_sortino_ratio(portfolio_returns),
            "win_rate": float((portfolio_returns > 0).sum() / len(portfolio_returns))
        }
        
        # Time series data
        time_series = {
            "dates": [date.isoformat() for date in cumulative_returns.index],
            "cumulative_returns": cumulative_returns.tolist(),
            "drawdown": drawdown.tolist(),
            "daily_returns": portfolio_returns.tolist()
        }
        
        return BacktestResponse(
            success=True,
            performance_metrics=performance_metrics,
            benchmark_metrics=benchmark_metrics,
            time_series=time_series,
            rebalancing_frequency=request.rebalancing_frequency,
            transaction_costs=request.transaction_costs,
            metadata={
                "backtest_period": {
                    "start": returns_df.index.min().isoformat(),
                    "end": returns_df.index.max().isoformat(),
                    "days": len(returns_df)
                },
                "backtest_date": datetime.utcnow().isoformat()
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Portfolio backtest error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Portfolio backtest failed: {str(e)}"
        )

# Helper functions
def solve_minimum_variance_portfolio(expected_returns, cov_matrix, target_return, constraints):
    """Solve minimum variance portfolio optimization."""
    try:
        from scipy.optimize import minimize
        
        n = len(expected_returns)
        
        # Objective function: minimize portfolio variance
        def objective(weights):
            return weights @ cov_matrix @ weights
        
        # Constraints
        cons = [
            {'type': 'eq', 'fun': lambda w: np.sum(w) - 1},  # Weights sum to 1
            {'type': 'eq', 'fun': lambda w: np.dot(w, expected_returns) - target_return}  # Target return
        ]
        
        # Bounds
        bounds = [(0, 1) for _ in range(n)]  # Long-only
        
        # Initial guess
        x0 = np.ones(n) / n
        
        result = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=cons)
        
        if result.success:
            return result.x
        else:
            return None
            
    except Exception:
        return None

def calculate_equal_risk_portfolio(cov_matrix):
    """Calculate equal risk contribution portfolio."""
    try:
        from scipy.optimize import minimize
        
        n = cov_matrix.shape[0]
        
        def risk_budget_objective(weights):
            weights = weights / np.sum(weights)  # Normalize
            portfolio_var = weights @ cov_matrix @ weights
            marginal_contrib = cov_matrix @ weights
            contrib = weights * marginal_contrib / portfolio_var
            
            # Target equal risk contribution
            target = np.ones(n) / n
            return np.sum((contrib - target) ** 2)
        
        # Constraints and bounds
        cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0.001, 1) for _ in range(n)]  # Avoid zero weights
        
        # Initial guess
        x0 = np.ones(n) / n
        
        result = minimize(risk_budget_objective, x0, method='SLSQP', bounds=bounds, constraints=cons)
        
        if result.success:
            return result.x / np.sum(result.x)  # Normalize
        else:
            return None
            
    except Exception:
        return None

def calculate_custom_risk_budget_portfolio(cov_matrix, risk_budgets):
    """Calculate portfolio with custom risk budgets."""
    try:
        from scipy.optimize import minimize
        
        n = cov_matrix.shape[0]
        
        def risk_budget_objective(weights):
            weights = weights / np.sum(weights)
            portfolio_var = weights @ cov_matrix @ weights
            marginal_contrib = cov_matrix @ weights
            contrib = weights * marginal_contrib / portfolio_var
            
            return np.sum((contrib - risk_budgets) ** 2)
        
        cons = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(0.001, 1) for _ in range(n)]
        
        x0 = risk_budgets  # Start with risk budgets as initial guess
        
        result = minimize(risk_budget_objective, x0, method='SLSQP', bounds=bounds, constraints=cons)
        
        if result.success:
            return result.x / np.sum(result.x)
        else:
            return None
            
    except Exception:
        return None

def apply_transaction_costs(returns, frequency, cost_rate):
    """Apply transaction costs based on rebalancing frequency."""
    # Simplified transaction cost model
    if frequency == "daily":
        cost_frequency = 1
    elif frequency == "weekly":
        cost_frequency = 5
    elif frequency == "monthly":
        cost_frequency = 21
    else:
        return returns
    
    adjusted_returns = returns.copy()
    
    # Apply costs at rebalancing intervals
    for i in range(cost_frequency, len(returns), cost_frequency):
        adjusted_returns.iloc[i] -= cost_rate
    
    return adjusted_returns

def calculate_sortino_ratio(returns, target_return=0):
    """Calculate Sortino ratio."""
    excess_returns = returns - target_return
    downside_returns = excess_returns[excess_returns < 0]
    
    if len(downside_returns) == 0:
        return float('inf')
    
    downside_deviation = np.sqrt((downside_returns ** 2).mean())
    
    if downside_deviation == 0:
        return float('inf')
    
    return float((excess_returns.mean() * 252) / (downside_deviation * np.sqrt(252)))

# Background task
async def log_optimization_completion(user_id: str, method: str, num_assets: int, sharpe_ratio: float):
    """Log optimization completion."""
    logger.info(
        f"Portfolio optimization completed - User: {user_id}, Method: {method}, "
        f"Assets: {num_assets}, Sharpe: {sharpe_ratio:.3f}"
    )
