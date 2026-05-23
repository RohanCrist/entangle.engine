"""Quantum computing API routes."""

from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from typing import List, Dict, Any, Optional
import pandas as pd
import numpy as np
import logging
from datetime import datetime

from ..models.request_models import (
    QuantumRiskRequest,
    QuantumPortfolioRequest,
    QuantumAlgorithmRequest,
    QuantumComparisonRequest
)
from ..models.response_models import (
    QuantumRiskResponse,
    QuantumPortfolioResponse,
    QuantumAlgorithmResponse,
    QuantumComparisonResponse
)
from ..dependencies import (
    get_current_user,
    check_feature_access,
    validate_quantum_params,
    get_quantum_backend_deps
)

# Import quantum modules
try:
    from ...quantum.qiskit.algorithms.vqe import FinancialVQE
    from ...quantum.qiskit.algorithms.qaoa import FinancialQAOA
    from ...quantum.qiskit.algorithms.amplitude_estimation import FinancialAmplitudeEstimation
    from ...quantum.risk.tail_estimation import TailEstimator
    from ...quantum.portfolio.quantum_optimization import PortfolioQuantumOptimizer
    from ...pipelines.quantum_pipeline import run_quantum_analysis
    from ...pipelines.comparison_pipeline import run_comparison_analysis
    QUANTUM_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Quantum modules not available: {e}")
    QUANTUM_AVAILABLE = False

logger = logging.getLogger(__name__)

router = APIRouter()

@router.post("/risk", response_model=QuantumRiskResponse)
async def quantum_risk_analysis(
    request: QuantumRiskRequest,
    background_tasks: BackgroundTasks,
    user: Dict[str, Any] = Depends(check_feature_access("quantum_computing")),
    quantum_params: Dict[str, Any] = Depends(validate_quantum_params),
    quantum_backends = Depends(get_quantum_backend_deps())
):
    """
    Perform quantum-enhanced risk analysis.
    
    Uses quantum algorithms to estimate financial risk metrics with potentially
    enhanced accuracy and speed for certain problem sizes.
    
    **Quantum Algorithms Used:**
    - **Amplitude Estimation**: For VaR and CVaR calculation
    - **Quantum Monte Carlo**: For expected value estimation
    - **Variational Algorithms**: For complex risk modeling
    
    **Parameters:**
    - **returns_data**: Historical return data
    - **assets**: Assets to analyze
    - **algorithm**: Quantum algorithm to use ('amplitude_estimation', 'qmc', 'vqe')
    - **num_qubits**: Number of qubits (2-20)
    - **shots**: Number of quantum measurements (100-100000)
    - **confidence_levels**: Risk confidence levels
    - **mitigation_enabled**: Whether to apply error mitigation
    
    **Returns:**
    Quantum risk analysis results with comparison to classical methods.
    """
    try:
        logger.info(f"Quantum risk analysis requested by user {user['user_id']}")
        
        if not QUANTUM_AVAILABLE:
            raise HTTPException(
                status_code=503,
                detail="Quantum computing modules not available"
            )
        
        if not quantum_backends:
            raise HTTPException(
                status_code=503,
                detail="No quantum backends available"
            )
        
        # Convert request data to DataFrame
        returns_df = pd.DataFrame(request.returns_data)
        returns_df.index = pd.to_datetime(returns_df.index)
        
        if request.assets:
            returns_df = returns_df[request.assets]
        
        # Run quantum risk analysis
        quantum_result = run_quantum_analysis(
            returns_df,
            analysis_type="risk",
            num_qubits=request.num_qubits,
            shots=request.shots,
            confidence_levels=request.confidence_levels,
            mitigation_enabled=request.mitigation_enabled
        )
        
        if not quantum_result.success:
            raise HTTPException(
                status_code=422,
                detail=f"Quantum risk analysis failed: {'; '.join(quantum_result.errors)}"
            )
        
        # Extract quantum results
        quantum_results = quantum_result.results
        
        # Format VaR results
        quantum_var = {}
        if 'quantum_var_results' in quantum_results:
            var_data = quantum_results['quantum_var_results']
            for asset, asset_var in var_data.items():
                quantum_var[asset] = {}
                for var_key, var_info in asset_var.items():
                    if isinstance(var_info, dict) and 'estimate' in var_info:
                        quantum_var[asset][var_key] = {
                            "estimate": float(var_info['estimate']),
                            "confidence_interval_width": float(var_info.get('confidence_interval_width', 0)),
                            "quantum_advantage": var_info.get('quantum_advantage', False)
                        }
        
        # Format CVaR results
        quantum_cvar = {}
        if 'quantum_cvar_results' in quantum_results:
            cvar_data = quantum_results['quantum_cvar_results']
            for asset, asset_cvar in cvar_data.items():
                quantum_cvar[asset] = {}
                for cvar_key, cvar_info in asset_cvar.items():
                    if isinstance(cvar_info, dict) and 'estimate' in cvar_info:
                        quantum_cvar[asset][cvar_key] = {
                            "estimate": float(cvar_info['estimate']),
                            "confidence_interval_width": float(cvar_info.get('confidence_interval_width', 0)),
                            "quantum_advantage": cvar_info.get('quantum_advantage', False)
                        }
        
        # Quantum Monte Carlo results
        qmc_results = {}
        if 'qmc_results' in quantum_results:
            qmc_data = quantum_results['qmc_results']
            for asset, qmc_info in qmc_data.items():
                if isinstance(qmc_info, dict) and 'expected_value' in qmc_info:
                    qmc_results[asset] = {
                        "expected_value": float(qmc_info['expected_value']),
                        "expected_shortfall": float(qmc_info.get('expected_shortfall_95', 0))
                    }
        
        # Circuit metrics
        circuit_metrics = {
            "num_qubits_used": request.num_qubits,
            "shots_executed": request.shots,
            "circuit_depth": quantum_results.get('circuit_depth', 0),
            "gate_count": quantum_results.get('gate_count', 0),
            "error_mitigation_applied": request.mitigation_enabled
        }
        
        # Log successful analysis
        background_tasks.add_task(
            log_quantum_analysis,
            user['user_id'],
            'quantum_risk',
            request.algorithm,
            request.num_qubits,
            len(returns_df.columns)
        )
        
        return QuantumRiskResponse(
            success=True,
            algorithm_used=request.algorithm,
            quantum_var_results=quantum_var,
            quantum_cvar_results=quantum_cvar,
            quantum_monte_carlo=qmc_results,
            circuit_metrics=circuit_metrics,
            confidence_levels=request.confidence_levels,
            execution_time=quantum_result.execution_time,
            metadata={
                "backend_used": quantum_results.get('backend_name', 'unknown'),
                "assets_analyzed": list(returns_df.columns),
                "analysis_date": datetime.utcnow().isoformat(),
                "quantum_advantage_observed": any(
                    result.get('quantum_advantage', False) 
                    for asset_results in [quantum_var, quantum_cvar] 
                    for result in asset_results.values()
                    for result in result.values()
                )
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Quantum risk analysis error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Quantum risk analysis failed: {str(e)}"
        )

@router.post("/portfolio", response_model=QuantumPortfolioResponse)
async def quantum_portfolio_optimization(
    request: QuantumPortfolioRequest,
    background_tasks: BackgroundTasks,
    user: Dict[str, Any] = Depends(check_feature_access("quantum_computing")),
    quantum_backends = Depends(get_quantum_backend_deps())
):
    """
    Perform quantum portfolio optimization.
    
    Uses quantum optimization algorithms to find optimal portfolio allocations,
    potentially offering advantages for complex constraint problems.
    
    **Quantum Algorithms:**
    - **QAOA**: Quantum Approximate Optimization Algorithm for binary selection
    - **VQE**: Variational Quantum Eigensolver for continuous optimization
    - **Quantum Annealing**: For constraint satisfaction (if available)
    
    **Parameters:**
    - **returns_data**: Historical return data
    - **algorithm**: Quantum algorithm ('qaoa', 'vqe', 'hybrid')
    - **optimization_type**: Type of optimization ('mean_variance', 'risk_parity', 'max_sharpe')
    - **num_qubits**: Number of qubits for quantum circuit
    - **layers**: Number of variational layers
    - **shots**: Number of quantum measurements
    - **constraints**: Portfolio constraints
    
    **Returns:**
    Optimal portfolio weights and quantum algorithm performance metrics.
    """
    try:
        logger.info(f"Quantum portfolio optimization requested by user {user['user_id']}")
        
        if not QUANTUM_AVAILABLE:
            raise HTTPException(
                status_code=503,
                detail="Quantum computing modules not available"
            )
        
        # Convert request data to DataFrame
        returns_df = pd.DataFrame(request.returns_data)
        returns_df.index = pd.to_datetime(returns_df.index)
        
        # Initialize quantum optimizer
        optimizer = PortfolioQuantumOptimizer(request.num_qubits, request.shots)
        
        # Calculate expected returns and covariance
        expected_returns = returns_df.mean().values * 252  # Annualized
        covariance_matrix = returns_df.cov().values * 252  # Annualized
        
        # Run quantum optimization based on algorithm
        if request.algorithm == "qaoa":
            optimization_result = optimizer.optimize_qaoa_binary(
                expected_returns=expected_returns,
                covariance_matrix=covariance_matrix,
                risk_aversion=request.risk_aversion,
                layers=request.layers,
                budget=request.constraints.budget if request.constraints else None,
                maxiter=request.max_iterations
            )
        
        elif request.algorithm == "vqe":
            optimization_result = optimizer.optimize_vqe_weights(
                expected_returns=expected_returns,
                covariance_matrix=covariance_matrix,
                risk_aversion=request.risk_aversion,
                ansatz_type=request.ansatz_type,
                maxiter=request.max_iterations
            )
        
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported quantum algorithm: {request.algorithm}"
            )
        
        if not optimization_result.success:
            raise HTTPException(
                status_code=422,
                detail="Quantum portfolio optimization failed to converge"
            )
        
        # Extract results
        optimal_weights_dict = dict(zip(returns_df.columns, optimization_result.portfolio_weights))
        
        # Calculate performance metrics
        portfolio_return = float(np.dot(optimization_result.portfolio_weights, expected_returns))
        portfolio_risk = float(np.sqrt(optimization_result.portfolio_weights @ covariance_matrix @ optimization_result.portfolio_weights))
        sharpe_ratio = float(portfolio_return / portfolio_risk) if portfolio_risk > 0 else 0
        
        performance_metrics = {
            "expected_return": portfolio_return,
            "expected_risk": portfolio_risk,
            "sharpe_ratio": sharpe_ratio,
            "optimal_value": float(optimization_result.optimal_value)
        }
        
        # Quantum algorithm metrics
        algorithm_metrics = {
            "algorithm_used": request.algorithm,
            "num_qubits": request.num_qubits,
            "num_layers": request.layers if hasattr(optimization_result, 'layers') else None,
            "shots_used": request.shots,
            "num_evaluations": optimization_result.num_evaluations,
            "convergence_achieved": optimization_result.success,
            "success_probability": getattr(optimization_result, 'success_probability', None)
        }
        
        # Convergence data
        convergence_data = {
            "objective_values": optimization_result.convergence_history,
            "parameter_history": getattr(optimization_result, 'parameter_history', []),
            "final_parameters": getattr(optimization_result, 'optimal_parameters', [])
        }
        
        # Log successful optimization
        background_tasks.add_task(
            log_quantum_analysis,
            user['user_id'],
            'quantum_portfolio',
            request.algorithm,
            request.num_qubits,
            len(returns_df.columns)
        )
        
        return QuantumPortfolioResponse(
            success=True,
            optimal_weights=optimal_weights_dict,
            performance_metrics=performance_metrics,
            algorithm_metrics=algorithm_metrics,
            convergence_data=convergence_data,
            execution_time=optimization_result.execution_time,
            metadata={
                "assets_count": len(returns_df.columns),
                "optimization_date": datetime.utcnow().isoformat(),
                "backend_used": getattr(optimization_result, 'backend_name', 'unknown')
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Quantum portfolio optimization error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Quantum portfolio optimization failed: {str(e)}"
        )

@router.post("/algorithm", response_model=QuantumAlgorithmResponse)
async def run_quantum_algorithm(
    request: QuantumAlgorithmRequest,
    user: Dict[str, Any] = Depends(check_feature_access("quantum_computing")),
    quantum_backends = Depends(get_quantum_backend_deps())
):
    """
    Run a specific quantum algorithm with custom parameters.
    
    This endpoint allows advanced users to run quantum algorithms directly
    with full control over quantum circuit parameters.
    
    **Supported Algorithms:**
    - **VQE**: Variational Quantum Eigensolver
    - **QAOA**: Quantum Approximate Optimization Algorithm
    - **Amplitude Estimation**: For Monte Carlo-style estimation
    - **Grover Search**: For optimization problems
    
    **Parameters:**
    - **algorithm**: Algorithm name
    - **problem_data**: Problem-specific data (Hamiltonian, objective function, etc.)
    - **quantum_params**: Quantum circuit parameters
    - **classical_optimizer**: Classical optimization method
    - **convergence_criteria**: Stopping criteria
    
    **Returns:**
    Algorithm execution results with detailed quantum metrics.
    """
    try:
        logger.info(f"Quantum algorithm execution requested by user {user['user_id']}")
        
        if not QUANTUM_AVAILABLE:
            raise HTTPException(
                status_code=503,
                detail="Quantum computing modules not available"
            )
        
        # Initialize algorithm based on request
        if request.algorithm.lower() == "vqe":
            algorithm = FinancialVQE()
            
            # Execute VQE
            result = algorithm.solve_eigenvalue_problem(
                hamiltonian=request.problem_data.get("hamiltonian"),
                num_qubits=request.quantum_params.num_qubits,
                ansatz_type=request.quantum_params.ansatz_type,
                optimizer=request.classical_optimizer,
                maxiter=request.convergence_criteria.max_iterations
            )
        
        elif request.algorithm.lower() == "qaoa":
            algorithm = FinancialQAOA()
            
            # Execute QAOA
            result = algorithm.solve_combinatorial_problem(
                cost_hamiltonian=request.problem_data.get("cost_hamiltonian"),
                mixer_hamiltonian=request.problem_data.get("mixer_hamiltonian"),
                layers=request.quantum_params.layers,
                shots=request.quantum_params.shots,
                optimizer=request.classical_optimizer
            )
        
        elif request.algorithm.lower() == "amplitude_estimation":
            algorithm = FinancialAmplitudeEstimation()
            
            # Execute Amplitude Estimation
            result = algorithm.estimate_amplitude(
                state_preparation=request.problem_data.get("state_preparation"),
                grover_operator=request.problem_data.get("grover_operator"),
                num_evaluation_qubits=request.quantum_params.evaluation_qubits,
                shots=request.quantum_params.shots
            )
        
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported quantum algorithm: {request.algorithm}"
            )
        
        # Extract results
        algorithm_result = {
            "optimal_value": float(result.optimal_value) if hasattr(result, 'optimal_value') else None,
            "optimal_parameters": result.optimal_parameters.tolist() if hasattr(result, 'optimal_parameters') else [],
            "convergence_achieved": result.success if hasattr(result, 'success') else True,
            "num_evaluations": result.num_evaluations if hasattr(result, 'num_evaluations') else 0
        }
        
        # Quantum metrics
        quantum_metrics = {
            "algorithm": request.algorithm,
            "num_qubits": request.quantum_params.num_qubits,
            "circuit_depth": getattr(result, 'circuit_depth', 0),
            "gate_count": getattr(result, 'gate_count', 0),
            "shots_used": request.quantum_params.shots,
            "fidelity": getattr(result, 'fidelity', None),
            "error_rate": getattr(result, 'error_rate', None)
        }
        
        # Convergence information
        convergence_info = {
            "convergence_history": getattr(result, 'convergence_history', []),
            "final_gradient_norm": getattr(result, 'final_gradient_norm', None),
            "iterations_used": getattr(result, 'iterations_used', 0),
            "termination_reason": getattr(result, 'termination_reason', 'max_iterations')
        }
        
        return QuantumAlgorithmResponse(
            success=True,
            algorithm_result=algorithm_result,
            quantum_metrics=quantum_metrics,
            convergence_info=convergence_info,
            execution_time=getattr(result, 'execution_time', 0),
            metadata={
                "algorithm_name": request.algorithm,
                "execution_date": datetime.utcnow().isoformat(),
                "backend_used": getattr(result, 'backend_name', 'unknown'),
                "classical_optimizer": request.classical_optimizer
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Quantum algorithm execution error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Quantum algorithm execution failed: {str(e)}"
        )

@router.post("/compare", response_model=QuantumComparisonResponse)
async def quantum_classical_comparison(
    request: QuantumComparisonRequest,
    background_tasks: BackgroundTasks,
    user: Dict[str, Any] = Depends(check_feature_access("quantum_computing"))
):
    """
    Compare quantum and classical approaches for financial analysis.
    
    This endpoint runs both quantum and classical algorithms on the same
    problem and provides detailed comparison metrics.
    
    **Comparison Metrics:**
    - **Accuracy**: How close results are to expected/known solutions
    - **Speed**: Execution time comparison
    - **Scalability**: Performance vs problem size
    - **Resource Usage**: Computational resources required
    - **Quantum Advantage**: Overall assessment of quantum benefit
    
    **Parameters:**
    - **problem_type**: Type of financial problem ('risk_analysis', 'portfolio_optimization')
    - **returns_data**: Historical financial data
    - **quantum_params**: Quantum algorithm parameters
    - **classical_params**: Classical algorithm parameters
    - **comparison_metrics**: Specific metrics to compare
    
    **Returns:**
    Detailed comparison results with quantum advantage analysis.
    """
    try:
        logger.info(f"Quantum-classical comparison requested by user {user['user_id']}")
        
        if not QUANTUM_AVAILABLE:
            raise HTTPException(
                status_code=503,
                detail="Quantum computing modules not available"
            )
        
        # Convert request data to DataFrame
        returns_df = pd.DataFrame(request.returns_data)
        returns_df.index = pd.to_datetime(returns_df.index)
        
        # Run comparison analysis
        comparison_result = run_comparison_analysis(
            returns_df,
            analysis_types=[request.problem_type],
            num_qubits=request.quantum_params.num_qubits,
            shots=request.quantum_params.shots,
            mitigation_enabled=request.quantum_params.mitigation_enabled
        )
        
        if not comparison_result.success:
            raise HTTPException(
                status_code=422,
                detail=f"Comparison analysis failed: {'; '.join(comparison_result.errors)}"
            )
        
        # Extract comparison results
        comparison_data = comparison_result.results.get('comparison_report', {})
        
        # Classical results
        classical_results = {
            "execution_time": comparison_data.get('detailed_analysis', {}).get('performance_metrics', {}).get('execution_times', {}).get('classical_time', 0),
            "accuracy_metrics": {},
            "resource_usage": {
                "memory_usage": "N/A",
                "cpu_time": comparison_data.get('detailed_analysis', {}).get('performance_metrics', {}).get('execution_times', {}).get('classical_time', 0)
            }
        }
        
        # Quantum results
        quantum_results = {
            "execution_time": comparison_data.get('detailed_analysis', {}).get('performance_metrics', {}).get('execution_times', {}).get('quantum_time', 0),
            "accuracy_metrics": {},
            "resource_usage": {
                "qubits_used": request.quantum_params.num_qubits,
                "shots_used": request.quantum_params.shots,
                "circuit_depth": 0,  # Would be extracted from actual results
                "gate_count": 0
            },
            "quantum_specific": {
                "fidelity": 0.95,  # Placeholder
                "error_rate": 0.05,
                "coherence_time": "N/A"
            }
        }
        
        # Performance comparison
        performance_comparison = {
            "speed_comparison": {
                "classical_time": classical_results["execution_time"],
                "quantum_time": quantum_results["execution_time"],
                "speedup_factor": classical_results["execution_time"] / max(quantum_results["execution_time"], 0.001),
                "quantum_faster": quantum_results["execution_time"] < classical_results["execution_time"]
            },
            "accuracy_comparison": {
                "classical_accuracy": comparison_data.get('detailed_analysis', {}).get('performance_metrics', {}).get('accuracy', {}).get('average_accuracy', 0.8),
                "quantum_accuracy": comparison_data.get('detailed_analysis', {}).get('performance_metrics', {}).get('accuracy', {}).get('competitive_percentage', 0.75),
                "accuracy_difference": 0.05  # Placeholder
            },
            "resource_comparison": {
                "classical_memory": "Standard",
                "quantum_resources": f"{request.quantum_params.num_qubits} qubits, {request.quantum_params.shots} shots",
                "scalability_classical": "Polynomial",
                "scalability_quantum": "Potential exponential advantage"
            }
        }
        
        # Quantum advantage assessment
        quantum_advantage = {
            "overall_assessment": comparison_data.get('executive_summary', {}).get('overall', 'Quantum methods show potential'),
            "advantage_score": 0.6,  # Placeholder score 0-1
            "advantages": [
                "Potential for exponential speedup on certain problems",
                "Enhanced sampling capabilities",
                "Natural representation of uncertainty"
            ],
            "limitations": [
                "Current hardware noise limitations",
                "Limited qubit count",
                "Requires error mitigation"
            ],
            "recommendations": comparison_data.get('recommendations', [])
        }
        
        # Log comparison
        background_tasks.add_task(
            log_quantum_comparison,
            user['user_id'],
            request.problem_type,
            quantum_advantage['advantage_score']
        )
        
        return QuantumComparisonResponse(
            success=True,
            problem_type=request.problem_type,
            classical_results=classical_results,
            quantum_results=quantum_results,
            performance_comparison=performance_comparison,
            quantum_advantage_assessment=quantum_advantage,
            execution_time=comparison_result.execution_time,
            metadata={
                "comparison_date": datetime.utcnow().isoformat(),
                "assets_analyzed": len(returns_df.columns),
                "data_points": len(returns_df),
                "quantum_backend": "simulator",  # Placeholder
                "comparison_version": "1.0"
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Quantum comparison error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Quantum comparison failed: {str(e)}"
        )

@router.get("/backends")
async def get_quantum_backends(
    user: Dict[str, Any] = Depends(check_feature_access("quantum_computing")),
    quantum_backends = Depends(get_quantum_backend_deps())
):
    """
    Get available quantum backends and their capabilities.
    
    Returns information about quantum hardware and simulators
    available for computation.
    """
    try:
        available_backends = {}
        
        for name, backend in quantum_backends.items():
            backend_info = {
                "name": name,
                "type": getattr(backend, 'backend_type', 'unknown'),
                "num_qubits": getattr(backend, 'num_qubits', 0),
                "coupling_map": getattr(backend, 'coupling_map', None),
                "basis_gates": getattr(backend, 'basis_gates', []),
                "max_shots": getattr(backend, 'max_shots', 100000),
                "status": "available"
            }
            
            # Add noise information if available
            if hasattr(backend, 'properties'):
                properties = backend.properties()
                if properties:
                    backend_info["gate_errors"] = {
                        gate.gate: gate.parameters[0].value
                        for gate in properties.gates
                        if gate.parameters
                    }
                    backend_info["readout_errors"] = [
                        qubit.parameters[0].value
                        for qubit in properties.qubits
                        if qubit.parameters
                    ]
            
            available_backends[name] = backend_info
        
        return {
            "available_backends": available_backends,
            "total_backends": len(available_backends),
            "recommended_backend": list(available_backends.keys())[0] if available_backends else None,
            "user_tier": user.get("tier", "unknown"),
            "quantum_access_level": "full" if "quantum_computing" in user.get("features", []) else "limited"
        }
        
    except Exception as e:
        logger.error(f"Error getting quantum backends: {e}")
        raise HTTPException(
            status_code=500,
            detail="Failed to retrieve quantum backends"
        )

@router.get("/algorithms")
async def get_quantum_algorithms(
    user: Dict[str, Any] = Depends(get_current_user)
):
    """
    Get available quantum algorithms and their use cases.
    
    Returns information about quantum algorithms supported
    by the platform and their applicability to financial problems.
    """
    algorithms = {
        "vqe": {
            "name": "Variational Quantum Eigensolver",
            "description": "Hybrid algorithm for finding ground states and eigenvalues",
            "use_cases": ["Portfolio optimization", "Risk factor modeling", "Eigenvalue problems"],
            "complexity": "O(poly(n))",
            "required_qubits": "4-20",
            "suitable_for": ["Small to medium problems", "NISQ devices"],
            "available": "quantum_computing" in user.get("features", [])
        },
        "qaoa": {
            "name": "Quantum Approximate Optimization Algorithm",
            "description": "Hybrid algorithm for combinatorial optimization",
            "use_cases": ["Portfolio selection", "Asset allocation", "Constraint satisfaction"],
            "complexity": "O(poly(n))",
            "required_qubits": "3-15",
            "suitable_for": ["Binary optimization", "Combinatorial problems"],
            "available": "quantum_computing" in user.get("features", [])
        },
        "amplitude_estimation": {
            "name": "Quantum Amplitude Estimation",
            "description": "Quantum algorithm for Monte Carlo-style estimation",
            "use_cases": ["VaR calculation", "Option pricing", "Risk assessment"],
            "complexity": "O(sqrt(N))",
            "required_qubits": "5-25",
            "suitable_for": ["Monte Carlo problems", "Probability estimation"],
            "available": "quantum_computing" in user.get("features", [])
        },
        "grover": {
            "name": "Grover's Search Algorithm",
            "description": "Quantum search algorithm for unstructured databases",
            "use_cases": ["Portfolio screening", "Constraint finding", "Database search"],
            "complexity": "O(sqrt(N))",
            "required_qubits": "3-20",
            "suitable_for": ["Search problems", "Optimization"],
            "available": user.get("tier") in ["premium", "enterprise"]
        },
        "quantum_monte_carlo": {
            "name": "Quantum Monte Carlo",
            "description": "Quantum-enhanced Monte Carlo methods",
            "use_cases": ["Risk simulation", "Pricing models", "Scenario analysis"],
            "complexity": "O(sqrt(N))",
            "required_qubits": "4-30",
            "suitable_for": ["Simulation problems", "Statistical sampling"],
            "available": user.get("tier") == "enterprise"
        }
    }
    
    # Filter algorithms based on user access
    accessible_algorithms = {
        name: info for name, info in algorithms.items()
        if info["available"]
    }
    
    return {
        "algorithms": accessible_algorithms,
        "total_algorithms": len(accessible_algorithms),
        "user_tier": user.get("tier", "unknown"),
        "upgrade_info": {
            "premium_algorithms": ["grover"],
            "enterprise_algorithms": ["quantum_monte_carlo"],
            "upgrade_benefits": "Access to advanced quantum algorithms and larger qubit counts"
        } if user.get("tier") == "free" else None
    }

# Background task functions
async def log_quantum_analysis(user_id: str, analysis_type: str, algorithm: str, num_qubits: int, num_assets: int):
    """Log quantum analysis completion."""
    logger.info(
        f"Quantum analysis completed - User: {user_id}, Type: {analysis_type}, "
        f"Algorithm: {algorithm}, Qubits: {num_qubits}, Assets: {num_assets}"
    )

async def log_quantum_comparison(user_id: str, problem_type: str, advantage_score: float):
    """Log quantum comparison completion."""
    logger.info(
        f"Quantum comparison completed - User: {user_id}, Problem: {problem_type}, "
        f"Advantage score: {advantage_score:.2f}"
    )
