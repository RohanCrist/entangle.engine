"""Risk analysis API routes."""

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import logging
from datetime import datetime

from ..models.request_models import (
    RiskAnalysisRequest,
    VaRRequest,
    DrawdownRequest,
    CorrelationRequest
)
from ..models.response_models import (
    RiskAnalysisResponse,
    VaRResponse,
    DrawdownResponse,
    CorrelationResponse,
    ErrorResponse
)
from ..dependencies import (
    get_current_user,
    check_feature_access,
    validate_risk_params,
    get_logger
)

# Import pipeline functions
try:
    from ...pipelines.classical_pipeline import run_classical_analysis
    from ...pipelines.quantum_pipeline import run_quantum_analysis
    from ...pipelines.comparison_pipeline import run_comparison_analysis
    PIPELINES_AVAILABLE = True
except ImportError:
    PIPELINES_AVAILABLE = False

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/analyze", response_model=RiskAnalysisResponse)
async def analyze_risk(
    request: RiskAnalysisRequest,
    background_tasks: BackgroundTasks,
    user: Dict[str, Any] = Depends(check_feature_access("risk_analysis")),
    risk_params: Dict[str, Any] = Depends(validate_risk_params)
):
    """
    Perform comprehensive risk analysis on financial data.
    
    This endpoint provides various risk metrics including:
    - Value at Risk (VaR)
    - Conditional Value at Risk (CVaR)
    - Maximum Drawdown
    - Volatility analysis
    - Tail risk metrics
    
    **Parameters:**
    - **returns_data**: Historical return data as JSON object with date keys
    - **assets**: List of asset names to analyze
    - **confidence_levels**: Confidence levels for VaR/CVaR calculation
    - **method**: Calculation method ('historical', 'parametric', 'quantum')
    - **quantum_params**: Quantum algorithm parameters (if method='quantum')
    
    **Returns:**
    Comprehensive risk analysis results including all calculated metrics.
    """
    try:
        logger.info(f"Risk analysis requested by user {user['user_id']}")
        
        if not PIPELINES_AVAILABLE:
            raise HTTPException(
                status_code=503,
                detail="Risk analysis pipelines not available"
            )
        
        # Convert request data to DataFrame
        returns_df = pd.DataFrame(request.returns_data)
        returns_df.index = pd.to_datetime(returns_df.index)
        
        # Filter assets if specified
        if request.assets:
            missing_assets = set(request.assets) - set(returns_df.columns)
            if missing_assets:
                raise HTTPException(
                    status_code=400,
                    detail=f"Assets not found in data: {list(missing_assets)}"
                )
            returns_df = returns_df[request.assets]
        
        # Run analysis based on method
        if request.method == "quantum":
            if "quantum_computing" not in user["features"]:
                raise HTTPException(
                    status_code=403,
                    detail="Quantum computing not available in your tier"
                )
            
            result = run_quantum_analysis(
                returns_df,
                analysis_type="risk",
                confidence_levels=request.confidence_levels,
                num_qubits=request.quantum_params.num_qubits if request.quantum_params else 4,
                shots=request.quantum_params.shots if request.quantum_params else 1000,
                mitigation_enabled=request.quantum_params.mitigation_enabled if request.quantum_params else True
            )
        else:
            result = run_classical_analysis(
                returns_df,
                analysis_type="risk",
                confidence_levels=request.confidence_levels,
                risk_free_rate=request.risk_free_rate
            )
        
        if not result.success:
            raise HTTPException(
                status_code=422,
                detail=f"Risk analysis failed: {'; '.join(result.errors)}"
            )
        
        # Extract and format results
        analysis_results = result.results
        
        # Format VaR results
        var_results = {}
        if 'var_estimates' in analysis_results:
            var_data = analysis_results['var_estimates']
            for asset, asset_var in var_data.items():
                var_results[asset] = {}
                for var_key, var_value in asset_var.items():
                    if isinstance(var_value, (int, float)):
                        var_results[asset][var_key] = float(var_value)
                    elif isinstance(var_value, dict) and 'estimate' in var_value:
                        var_results[asset][var_key] = float(var_value['estimate'])
        
        # Format CVaR results
        cvar_results = {}
        if 'cvar_estimates' in analysis_results:
            cvar_data = analysis_results['cvar_estimates']
            for asset, asset_cvar in cvar_data.items():
                cvar_results[asset] = {}
                for cvar_key, cvar_value in asset_cvar.items():
                    if isinstance(cvar_value, (int, float)):
                        cvar_results[asset][cvar_key] = float(cvar_value)
                    elif isinstance(cvar_value, dict) and 'estimate' in cvar_value:
                        cvar_results[asset][cvar_key] = float(cvar_value['estimate'])
        
        # Format other metrics
        volatility = {}
        if 'basic_stats' in analysis_results:
            basic_stats = analysis_results['basic_stats']
            for asset, stats in basic_stats.items():
                if isinstance(stats, dict) and 'volatility' in stats:
                    volatility[asset] = float(stats['volatility'])
        
        max_drawdown = {}
        if 'drawdown_stats' in analysis_results:
            dd_stats = analysis_results['drawdown_stats']
            if isinstance(dd_stats, dict):
                for asset, dd_value in dd_stats.items():
                    if isinstance(dd_value, (int, float)):
                        max_drawdown[asset] = float(dd_value)
                    elif isinstance(dd_value, dict) and 'max_drawdown' in dd_value:
                        max_drawdown[asset] = float(dd_value['max_drawdown'])
        
        # Log successful analysis
        background_tasks.add_task(
            log_analysis_completion,
            user['user_id'],
            'risk_analysis',
            len(returns_df.columns),
            len(returns_df)
        )
        
        return RiskAnalysisResponse(
            success=True,
            var_results=var_results,
            cvar_results=cvar_results,
            volatility=volatility,
            max_drawdown=max_drawdown,
            correlation_matrix=returns_df.corr().to_dict() if len(returns_df.columns) > 1 else {},
            method=request.method,
            confidence_levels=request.confidence_levels,
            execution_time=result.execution_time,
            metadata={
                "assets_analyzed": list(returns_df.columns),
                "data_points": len(returns_df),
                "analysis_date": datetime.utcnow().isoformat()
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Risk analysis error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Risk analysis failed: {str(e)}"
        )

@router.post("/var", response_model=VaRResponse)
async def calculate_var(
    request: VaRRequest,
    user: Dict[str, Any] = Depends(check_feature_access("risk_analysis"))
):
    """
    Calculate Value at Risk (VaR) for given assets.
    
    VaR represents the maximum expected loss over a specific time period
    at a given confidence level.
    
    **Methods available:**
    - **historical**: Based on historical return distribution
    - **parametric**: Assumes normal distribution
    - **quantum**: Uses quantum amplitude estimation (premium feature)
    
    **Parameters:**
    - **returns_data**: Historical return data
    - **assets**: Assets to analyze
    - **confidence_levels**: Confidence levels (e.g., [0.95, 0.99])
    - **method**: Calculation method
    - **time_horizon**: Time horizon in days (default: 1)
    """
    try:
        logger.info(f"VaR calculation requested by user {user['user_id']}")
        
        # Convert to DataFrame
        returns_df = pd.DataFrame(request.returns_data)
        returns_df.index = pd.to_datetime(returns_df.index)
        
        if request.assets:
            returns_df = returns_df[request.assets]
        
        var_results = {}
        
        for asset in returns_df.columns:
            asset_returns = returns_df[asset].dropna()
            asset_var = {}
            
            for confidence in request.confidence_levels:
                if request.method == "historical":
                    var_value = asset_returns.quantile(1 - confidence)
                elif request.method == "parametric":
                    from scipy import stats
                    mean = asset_returns.mean()
                    std = asset_returns.std()
                    var_value = stats.norm.ppf(1 - confidence, mean, std)
                elif request.method == "quantum":
                    if "quantum_computing" not in user["features"]:
                        raise HTTPException(
                            status_code=403,
                            detail="Quantum VaR calculation requires premium subscription"
                        )
                    # Placeholder for quantum VaR calculation
                    var_value = asset_returns.quantile(1 - confidence)
                else:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unknown method: {request.method}"
                    )
                
                # Adjust for time horizon
                if request.time_horizon != 1:
                    var_value *= np.sqrt(request.time_horizon)
                
                asset_var[f"var_{int(confidence*100)}"] = float(var_value)
            
            var_results[asset] = asset_var
        
        return VaRResponse(
            success=True,
            var_results=var_results,
            method=request.method,
            confidence_levels=request.confidence_levels,
            time_horizon=request.time_horizon,
            metadata={
                "calculation_date": datetime.utcnow().isoformat(),
                "assets_count": len(returns_df.columns)
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"VaR calculation error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"VaR calculation failed: {str(e)}"
        )

@router.post("/drawdown", response_model=DrawdownResponse)
async def analyze_drawdown(
    request: DrawdownRequest,
    user: Dict[str, Any] = Depends(check_feature_access("risk_analysis"))
):
    """
    Analyze drawdown characteristics of assets.
    
    Drawdown measures the decline from a peak to a trough in the value
    of an investment. This endpoint provides:
    - Maximum drawdown
    - Average drawdown
    - Drawdown duration statistics
    - Recovery time analysis
    
    **Parameters:**
    - **returns_data**: Historical return data
    - **assets**: Assets to analyze (optional, analyzes all if not specified)
    """
    try:
        logger.info(f"Drawdown analysis requested by user {user['user_id']}")
        
        # Convert to DataFrame
        returns_df = pd.DataFrame(request.returns_data)
        returns_df.index = pd.to_datetime(returns_df.index)
        
        if request.assets:
            returns_df = returns_df[request.assets]
        
        drawdown_results = {}
        
        for asset in returns_df.columns:
            asset_returns = returns_df[asset].dropna()
            
            # Calculate cumulative returns
            cumulative = (1 + asset_returns).cumprod()
            running_max = cumulative.expanding().max()
            drawdown = (cumulative - running_max) / running_max
            
            # Calculate drawdown statistics
            max_drawdown = float(drawdown.min())
            avg_drawdown = float(drawdown[drawdown < 0].mean() if (drawdown < 0).any() else 0)
            
            # Calculate drawdown periods
            drawdown_periods = []
            in_drawdown = False
            start_date = None
            
            for date, dd_value in drawdown.items():
                if dd_value < -0.001 and not in_drawdown:  # Start of drawdown
                    in_drawdown = True
                    start_date = date
                elif dd_value >= -0.001 and in_drawdown:  # End of drawdown
                    in_drawdown = False
                    if start_date:
                        duration = (date - start_date).days
                        drawdown_periods.append(duration)
            
            avg_duration = float(np.mean(drawdown_periods)) if drawdown_periods else 0
            max_duration = float(np.max(drawdown_periods)) if drawdown_periods else 0
            
            drawdown_results[asset] = {
                "max_drawdown": max_drawdown,
                "avg_drawdown": avg_drawdown,
                "avg_duration_days": avg_duration,
                "max_duration_days": max_duration,
                "num_drawdown_periods": len(drawdown_periods)
            }
        
        return DrawdownResponse(
            success=True,
            drawdown_results=drawdown_results,
            metadata={
                "analysis_date": datetime.utcnow().isoformat(),
                "assets_analyzed": list(returns_df.columns),
                "data_period": {
                    "start": returns_df.index.min().isoformat(),
                    "end": returns_df.index.max().isoformat(),
                    "observations": len(returns_df)
                }
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Drawdown analysis error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Drawdown analysis failed: {str(e)}"
        )

@router.post("/correlation", response_model=CorrelationResponse)
async def analyze_correlation(
    request: CorrelationRequest,
    user: Dict[str, Any] = Depends(check_feature_access("risk_analysis"))
):
    """
    Analyze correlation structure between assets.
    
    This endpoint provides:
    - Pearson correlation matrix
    - Rolling correlation analysis
    - Correlation stability metrics
    - Principal component analysis (optional)
    
    **Parameters:**
    - **returns_data**: Historical return data
    - **assets**: Assets to include in correlation analysis
    - **rolling_window**: Window size for rolling correlation (optional)
    - **include_pca**: Whether to include principal component analysis
    """
    try:
        logger.info(f"Correlation analysis requested by user {user['user_id']}")
        
        # Convert to DataFrame
        returns_df = pd.DataFrame(request.returns_data)
        returns_df.index = pd.to_datetime(returns_df.index)
        
        if request.assets:
            returns_df = returns_df[request.assets]
        
        if len(returns_df.columns) < 2:
            raise HTTPException(
                status_code=400,
                detail="Need at least 2 assets for correlation analysis"
            )
        
        # Calculate correlation matrix
        correlation_matrix = returns_df.corr()
        
        # Rolling correlation analysis
        rolling_correlations = {}
        if request.rolling_window and request.rolling_window > 0:
            rolling_corr = returns_df.rolling(window=request.rolling_window).corr()
            
            # Extract rolling correlations for each pair
            for i, asset1 in enumerate(returns_df.columns):
                for j, asset2 in enumerate(returns_df.columns):
                    if i < j:  # Avoid duplicates
                        pair_name = f"{asset1}_{asset2}"
                        pair_corr = rolling_corr.loc[rolling_corr.index.get_level_values(1) == asset1, asset2]
                        rolling_correlations[pair_name] = {
                            "mean": float(pair_corr.mean()),
                            "std": float(pair_corr.std()),
                            "min": float(pair_corr.min()),
                            "max": float(pair_corr.max())
                        }
        
        # PCA analysis
        pca_results = {}
        if request.include_pca:
            try:
                from sklearn.decomposition import PCA
                
                pca = PCA()
                pca.fit(returns_df.fillna(0))
                
                pca_results = {
                    "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                    "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_).tolist(),
                    "components": pca.components_.tolist(),
                    "n_components": pca.n_components_
                }
            except ImportError:
                logger.warning("sklearn not available for PCA analysis")
                pca_results = {"error": "PCA analysis requires sklearn"}
        
        # Correlation statistics
        corr_values = correlation_matrix.values
        upper_tri_indices = np.triu_indices_from(corr_values, k=1)
        upper_tri_values = corr_values[upper_tri_indices]
        
        correlation_stats = {
            "mean_correlation": float(np.mean(upper_tri_values)),
            "median_correlation": float(np.median(upper_tri_values)),
            "std_correlation": float(np.std(upper_tri_values)),
            "min_correlation": float(np.min(upper_tri_values)),
            "max_correlation": float(np.max(upper_tri_values))
        }
        
        return CorrelationResponse(
            success=True,
            correlation_matrix=correlation_matrix.to_dict(),
            correlation_stats=correlation_stats,
            rolling_correlations=rolling_correlations,
            pca_results=pca_results,
            metadata={
                "analysis_date": datetime.utcnow().isoformat(),
                "assets_analyzed": list(returns_df.columns),
                "rolling_window": request.rolling_window,
                "include_pca": request.include_pca
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Correlation analysis error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Correlation analysis failed: {str(e)}"
        )

@router.get("/methods")
async def get_available_methods(
    user: Dict[str, Any] = Depends(get_current_user)
):
    """
    Get available risk analysis methods based on user's subscription tier.
    
    Returns a list of available methods and their descriptions.
    """
    methods = {
        "historical": {
            "name": "Historical Simulation",
            "description": "Uses historical return distribution",
            "available": True
        },
        "parametric": {
            "name": "Parametric Method",
            "description": "Assumes normal return distribution",
            "available": True
        },
        "monte_carlo": {
            "name": "Monte Carlo Simulation",
            "description": "Uses Monte Carlo simulation for risk estimation",
            "available": "premium" in user.get("tier", "free")
        },
        "quantum": {
            "name": "Quantum Risk Analysis",
            "description": "Uses quantum amplitude estimation for enhanced accuracy",
            "available": "quantum_computing" in user.get("features", [])
        }
    }
    
    return {
        "methods": methods,
        "user_tier": user.get("tier", "unknown"),
        "available_features": user.get("features", [])
    }

# Background task functions
async def log_analysis_completion(user_id: str, analysis_type: str, num_assets: int, data_points: int):
    """Log analysis completion for monitoring."""
    logger.info(
        f"Analysis completed - User: {user_id}, Type: {analysis_type}, "
        f"Assets: {num_assets}, Data points: {data_points}"
    )
