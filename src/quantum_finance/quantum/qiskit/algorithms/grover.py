"""Grover's Algorithm for quantum search and optimization in finance."""

import numpy as np
from typing import List, Dict, Optional, Union, Tuple, Callable
import time
import logging
from dataclasses import dataclass
import math

from qiskit import QuantumCircuit, ClassicalRegister
from qiskit.circuit.library import GroverOperator
from qiskit.quantum_info import Statevector

from ..primitives.sampler_impl import QiskitSamplerImpl
from ..circuits.state_preparation import prepare_uniform_superposition
from ....core.exceptions import QuantumExecutionError, InvalidParameterError
from ....core.utils import timing_decorator

logger = logging.getLogger(__name__)


@dataclass
class GroverResult:
    """Result from Grover's algorithm."""
    
    solution_bitstrings: List[str]
    success_probability: float
    num_iterations: int
    num_solutions: int
    execution_time: float
    success: bool
    measurement_counts: Dict[str, int]
    theoretical_optimum: int
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class GroverAlgorithm:
    """Grover's algorithm implementation for quantum search."""
    
    def __init__(self, 
                 sampler: Optional[QiskitSamplerImpl] = None,
                 shots: int = 1000):
        """
        Initialize Grover's algorithm.
        
        Args:
            sampler: Quantum sampler for measurements
            shots: Number of measurement shots
        """
        self.sampler = sampler or QiskitSamplerImpl(shots=shots)
        self.shots = shots
    
    @timing_decorator
    def search(self,
               num_qubits: int,
               oracle_function: Callable[[str], bool],
               num_solutions: Optional[int] = None,
               max_iterations: Optional[int] = None) -> GroverResult:
        """
        Run Grover's algorithm to find solutions.
        
        Args:
            num_qubits: Number of qubits in search space
            oracle_function: Function that returns True for solutions
            num_solutions: Number of expected solutions (estimated if None)
            max_iterations: Maximum iterations (optimal if None)
            
        Returns:
            Grover algorithm result
        """
        start_time = time.time()
        
        try:
            # Estimate number of solutions if not provided
            if num_solutions is None:
                num_solutions = self._estimate_solution_count(
                    num_qubits, oracle_function
                )
            
            # Calculate optimal number of iterations
            if max_iterations is None:
                total_states = 2 ** num_qubits
                if num_solutions > 0:
                    optimal_iterations = int(np.pi * np.sqrt(total_states / num_solutions) / 4)
                    max_iterations = max(1, optimal_iterations)
                else:
                    max_iterations = 1
            
            # Create Grover circuit
            grover_circuit = self._create_grover_circuit(
                num_qubits, oracle_function, max_iterations
            )
            
            # Execute circuit
            result = self.sampler.sample_circuit(grover_circuit, self.shots)
            
            if not result.success:
                raise QuantumExecutionError("Grover circuit execution failed")
            
            # Extract solutions
            solutions = []
            for bitstring, count in result.counts.items():
                if oracle_function(bitstring):
                    solutions.append(bitstring)
            
            # Calculate success probability
            success_counts = sum(count for bitstring, count in result.counts.items() 
                               if oracle_function(bitstring))
            success_probability = success_counts / self.shots
            
            execution_time = time.time() - start_time
            
            return GroverResult(
                solution_bitstrings=solutions,
                success_probability=success_probability,
                num_iterations=max_iterations,
                num_solutions=len(solutions),
                execution_time=execution_time,
                success=True,
                measurement_counts=result.counts,
                theoretical_optimum=int(np.pi * np.sqrt(2**num_qubits / max(num_solutions, 1)) / 4),
                metadata={
                    'total_states': 2**num_qubits,
                    'estimated_solutions': num_solutions,
                    'shots': self.shots
                }
            )
            
        except Exception as e:
            execution_time = time.time() - start_time
            logger.error(f"Grover search failed: {e}")
            
            return GroverResult(
                solution_bitstrings=[],
                success_probability=0.0,
                num_iterations=0,
                num_solutions=0,
                execution_time=execution_time,
                success=False,
                measurement_counts={},
                theoretical_optimum=0,
                metadata={'error': str(e)}
            )
    
    def _create_grover_circuit(self,
                             num_qubits: int,
                             oracle_function: Callable[[str], bool],
                             iterations: int) -> QuantumCircuit:
        """Create complete Grover circuit."""
        circuit = QuantumCircuit(num_qubits)
        
        # Initialize in uniform superposition
        circuit.h(range(num_qubits))
        
        # Apply Grover iterations
        for _ in range(iterations):
            # Oracle
            self._add_oracle(circuit, oracle_function, num_qubits)
            
            # Diffusion operator
            self._add_diffusion_operator(circuit, num_qubits)
        
        # Add measurements
        circuit.measure_all()
        
        return circuit
    
    def _add_oracle(self,
                   circuit: QuantumCircuit,
                   oracle_function: Callable[[str], bool],
                   num_qubits: int) -> None:
        """Add oracle operator to circuit."""
        # This is a simplified oracle implementation
        # In practice, oracles are problem-specific and can be complex
        
        # For demonstration, implement a simple oracle
        # Real oracles would be constructed based on the specific problem
        
        # Example: Oracle for satisfiability problems
        # This would need to be replaced with problem-specific implementation
        
        # Multi-controlled Z gate for states that satisfy oracle
        # This is a placeholder - actual implementation depends on oracle function
        
        # Simple approach: iterate through all possible states (exponential!)
        # This is only for demonstration and not practical for large systems
        
        if num_qubits <= 4:  # Only for small examples
            for state_int in range(2**num_qubits):
                bitstring = format(state_int, f'0{num_qubits}b')
                if oracle_function(bitstring):
                    # Flip phase for this state
                    self._add_conditional_phase_flip(circuit, bitstring)
        else:
            # For larger systems, would need efficient oracle construction
            # This is problem-specific and requires careful implementation
            logger.warning("Oracle not implemented for large systems")
    
    def _add_conditional_phase_flip(self,
                                   circuit: QuantumCircuit,
                                   target_bitstring: str) -> None:
        """Add conditional phase flip for specific bitstring."""
        num_qubits = len(target_bitstring)
        
        # Flip qubits that should be 0
        for i, bit in enumerate(target_bitstring):
            if bit == '0':
                circuit.x(i)
        
        # Multi-controlled Z gate
        if num_qubits == 1:
            circuit.z(0)
        elif num_qubits == 2:
            circuit.cz(0, 1)
        else:
            # Multi-controlled Z (simplified implementation)
            circuit.h(num_qubits - 1)
            circuit.mcx(list(range(num_qubits - 1)), num_qubits - 1)
            circuit.h(num_qubits - 1)
        
        # Flip back
        for i, bit in enumerate(target_bitstring):
            if bit == '0':
                circuit.x(i)
    
    def _add_diffusion_operator(self, circuit: QuantumCircuit, num_qubits: int) -> None:
        """Add diffusion operator (amplitude amplification about average)."""
        # H^⊗n
        circuit.h(range(num_qubits))
        
        # 2|0⟩⟨0| - I
        circuit.x(range(num_qubits))
        
        # Multi-controlled Z
        if num_qubits == 1:
            circuit.z(0)
        elif num_qubits == 2:
            circuit.cz(0, 1)
        else:
            circuit.h(num_qubits - 1)
            circuit.mcx(list(range(num_qubits - 1)), num_qubits - 1)
            circuit.h(num_qubits - 1)
        
        circuit.x(range(num_qubits))
        circuit.h(range(num_qubits))
    
    def _estimate_solution_count(self,
                               num_qubits: int,
                               oracle_function: Callable[[str], bool],
                               sample_size: int = 1000) -> int:
        """Estimate number of solutions by random sampling."""
        if num_qubits <= 10:
            # For small spaces, count exactly
            count = 0
            for state_int in range(2**num_qubits):
                bitstring = format(state_int, f'0{num_qubits}b')
                if oracle_function(bitstring):
                    count += 1
            return count
        else:
            # For large spaces, estimate by sampling
            count = 0
            for _ in range(sample_size):
                # Generate random bitstring
                bitstring = ''.join(np.random.choice(['0', '1']) for _ in range(num_qubits))
                if oracle_function(bitstring):
                    count += 1
            
            # Scale up to full space
            estimated_count = int(count * (2**num_qubits) / sample_size)
            return max(1, estimated_count)


class FinancialGroverSearch:
    """Grover's algorithm specialized for financial search problems."""
    
    def __init__(self, sampler: Optional[QiskitSamplerImpl] = None):
        """Initialize financial Grover search."""
        self.sampler = sampler or QiskitSamplerImpl()
        self.grover = GroverAlgorithm(sampler)
    
    def find_optimal_portfolio(self,
                              expected_returns: np.ndarray,
                              min_return_threshold: float,
                              max_risk_threshold: float,
                              covariance_matrix: Optional[np.ndarray] = None,
                              **kwargs) -> GroverResult:
        """
        Find optimal portfolio allocations using Grover search.
        
        Args:
            expected_returns: Expected returns for assets
            min_return_threshold: Minimum required return
            max_risk_threshold: Maximum acceptable risk
            covariance_matrix: Covariance matrix for risk calculation
            **kwargs: Additional parameters
            
        Returns:
            Grover search result with optimal portfolios
        """
        num_assets = len(expected_returns)
        num_qubits = kwargs.get('num_qubits', num_assets)
        
        # Simple risk model if covariance not provided
        if covariance_matrix is None:
            # Use diagonal risk model (independent assets)
            asset_volatilities = kwargs.get('volatilities', np.ones(num_assets) * 0.2)
            covariance_matrix = np.diag(asset_volatilities ** 2)
        
        def portfolio_oracle(bitstring: str) -> bool:
            """Oracle function for optimal portfolio."""
            # Convert bitstring to portfolio weights
            weights = self._bitstring_to_portfolio_weights(bitstring, num_assets)
            
            # Calculate portfolio return
            portfolio_return = np.dot(weights, expected_returns)
            
            # Calculate portfolio risk (standard deviation)
            portfolio_variance = weights @ covariance_matrix @ weights
            portfolio_risk = np.sqrt(portfolio_variance)
            
            # Check constraints
            return (portfolio_return >= min_return_threshold and 
                   portfolio_risk <= max_risk_threshold)
        
        # Run Grover search
        result = self.grover.search(
            num_qubits=num_qubits,
            oracle_function=portfolio_oracle,
            **kwargs
        )
        
        # Add portfolio-specific metadata
        if result.success and result.solution_bitstrings:
            portfolios = []
            for bitstring in result.solution_bitstrings:
                weights = self._bitstring_to_portfolio_weights(bitstring, num_assets)
                portfolio_return = np.dot(weights, expected_returns)
                portfolio_risk = np.sqrt(weights @ covariance_matrix @ weights)
                
                portfolios.append({
                    'bitstring': bitstring,
                    'weights': weights,
                    'expected_return': portfolio_return,
                    'risk': portfolio_risk
                })
            
            result.metadata['portfolios'] = portfolios
            result.metadata['min_return_threshold'] = min_return_threshold
            result.metadata['max_risk_threshold'] = max_risk_threshold
        
        return result
    
    def search_arbitrage_opportunities(self,
                                     price_matrix: np.ndarray,
                                     transaction_costs: Optional[np.ndarray] = None,
                                     min_profit_threshold: float = 0.01,
                                     **kwargs) -> GroverResult:
        """
        Search for arbitrage opportunities using Grover's algorithm.
        
        Args:
            price_matrix: Matrix of asset prices across different markets/times
            transaction_costs: Transaction costs for each market
            min_profit_threshold: Minimum profit threshold for arbitrage
            **kwargs: Additional parameters
            
        Returns:
            Grover search result with arbitrage opportunities
        """
        num_markets, num_assets = price_matrix.shape
        num_qubits = kwargs.get('num_qubits', num_markets + num_assets)
        
        if transaction_costs is None:
            transaction_costs = np.ones(num_markets) * 0.001  # 0.1% default
        
        def arbitrage_oracle(bitstring: str) -> bool:
            """Oracle function for arbitrage opportunities."""
            # Decode trading strategy from bitstring
            strategy = self._decode_arbitrage_strategy(
                bitstring, num_markets, num_assets
            )
            
            # Calculate profit
            profit = self._calculate_arbitrage_profit(
                strategy, price_matrix, transaction_costs
            )
            
            return profit >= min_profit_threshold
        
        # Run Grover search
        result = self.grover.search(
            num_qubits=num_qubits,
            oracle_function=arbitrage_oracle,
            **kwargs
        )
        
        # Add arbitrage-specific metadata
        if result.success and result.solution_bitstrings:
            opportunities = []
            for bitstring in result.solution_bitstrings:
                strategy = self._decode_arbitrage_strategy(
                    bitstring, num_markets, num_assets
                )
                profit = self._calculate_arbitrage_profit(
                    strategy, price_matrix, transaction_costs
                )
                
                opportunities.append({
                    'bitstring': bitstring,
                    'strategy': strategy,
                    'expected_profit': profit
                })
            
            result.metadata['arbitrage_opportunities'] = opportunities
            result.metadata['min_profit_threshold'] = min_profit_threshold
        
        return result
    
    def find_risk_scenarios(self,
                           portfolio_weights: np.ndarray,
                           asset_returns: np.ndarray,
                           loss_threshold: float,
                           **kwargs) -> GroverResult:
        """
        Find worst-case risk scenarios using Grover search.
        
        Args:
            portfolio_weights: Current portfolio weights
            asset_returns: Historical asset returns matrix
            loss_threshold: Loss threshold for risk scenarios
            **kwargs: Additional parameters
            
        Returns:
            Grover search result with risk scenarios
        """
        num_periods, num_assets = asset_returns.shape
        num_qubits = kwargs.get('num_qubits', int(np.ceil(np.log2(num_periods))))
        
        def risk_oracle(bitstring: str) -> bool:
            """Oracle function for risk scenarios."""
            # Convert bitstring to time period index
            period_index = int(bitstring, 2) % num_periods
            
            # Calculate portfolio return for this period
            period_returns = asset_returns[period_index]
            portfolio_return = np.dot(portfolio_weights, period_returns)
            
            # Check if loss exceeds threshold
            return portfolio_return <= -loss_threshold
        
        # Run Grover search
        result = self.grover.search(
            num_qubits=num_qubits,
            oracle_function=risk_oracle,
            **kwargs
        )
        
        # Add risk scenario metadata
        if result.success and result.solution_bitstrings:
            scenarios = []
            for bitstring in result.solution_bitstrings:
                period_index = int(bitstring, 2) % num_periods
                period_returns = asset_returns[period_index]
                portfolio_return = np.dot(portfolio_weights, period_returns)
                
                scenarios.append({
                    'bitstring': bitstring,
                    'period_index': period_index,
                    'portfolio_return': portfolio_return,
                    'asset_returns': period_returns
                })
            
            result.metadata['risk_scenarios'] = scenarios
            result.metadata['loss_threshold'] = loss_threshold
        
        return result
    
    def _bitstring_to_portfolio_weights(self, 
                                      bitstring: str, 
                                      num_assets: int) -> np.ndarray:
        """Convert bitstring to normalized portfolio weights."""
        # Simple encoding: each bit represents whether asset is included
        weights = np.zeros(num_assets)
        
        selected_assets = []
        for i, bit in enumerate(bitstring[:num_assets]):
            if bit == '1':
                selected_assets.append(i)
        
        # Equal allocation to selected assets
        if selected_assets:
            weight_per_asset = 1.0 / len(selected_assets)
            for asset in selected_assets:
                weights[asset] = weight_per_asset
        
        return weights
    
    def _decode_arbitrage_strategy(self,
                                 bitstring: str,
                                 num_markets: int,
                                 num_assets: int) -> Dict[str, Any]:
        """Decode arbitrage strategy from bitstring."""
        # Simple encoding: first bits for buy market, next for sell market, rest for asset
        market_bits = int(np.ceil(np.log2(num_markets)))
        asset_bits = int(np.ceil(np.log2(num_assets)))
        
        # Extract components
        buy_market_str = bitstring[:market_bits] or '0'
        sell_market_str = bitstring[market_bits:2*market_bits] or '0'
        asset_str = bitstring[2*market_bits:2*market_bits+asset_bits] or '0'
        
        buy_market = int(buy_market_str, 2) % num_markets
        sell_market = int(sell_market_str, 2) % num_markets
        asset = int(asset_str, 2) % num_assets
        
        return {
            'buy_market': buy_market,
            'sell_market': sell_market,
            'asset': asset
        }
    
    def _calculate_arbitrage_profit(self,
                                  strategy: Dict[str, Any],
                                  price_matrix: np.ndarray,
                                  transaction_costs: np.ndarray) -> float:
        """Calculate profit from arbitrage strategy."""
        buy_market = strategy['buy_market']
        sell_market = strategy['sell_market']
        asset = strategy['asset']
        
        if buy_market == sell_market:
            return 0.0  # No arbitrage within same market
        
        # Buy price (including transaction cost)
        buy_price = price_matrix[buy_market, asset] * (1 + transaction_costs[buy_market])
        
        # Sell price (minus transaction cost)
        sell_price = price_matrix[sell_market, asset] * (1 - transaction_costs[sell_market])
        
        # Profit per unit
        profit = sell_price - buy_price
        
        return profit / buy_price  # Return as percentage


# Utility functions
def adaptive_grover_search(oracle_function: Callable[[str], bool],
                          num_qubits: int,
                          sampler: Optional[QiskitSamplerImpl] = None,
                          max_iterations: int = 100) -> GroverResult:
    """
    Adaptive Grover search that adjusts iterations based on results.
    
    Args:
        oracle_function: Oracle function
        num_qubits: Number of qubits
        sampler: Quantum sampler
        max_iterations: Maximum iterations to try
        
    Returns:
        Best Grover result found
    """
    grover = GroverAlgorithm(sampler)
    best_result = None
    
    # Try different iteration counts
    iteration_counts = [1, 2, 3, 5, 8, 10, 15, 20]
    iteration_counts = [i for i in iteration_counts if i <= max_iterations]
    
    for iterations in iteration_counts:
        try:
            result = grover.search(
                num_qubits=num_qubits,
                oracle_function=oracle_function,
                max_iterations=iterations
            )
            
            if (best_result is None or 
                result.success_probability > best_result.success_probability):
                best_result = result
                
        except Exception as e:
            logger.warning(f"Grover search with {iterations} iterations failed: {e}")
            continue
    
    return best_result or GroverResult(
        solution_bitstrings=[],
        success_probability=0.0,
        num_iterations=0,
        num_solutions=0,
        execution_time=0.0,
        success=False,
        measurement_counts={},
        theoretical_optimum=0
    )


def create_satisfiability_oracle(clauses: List[List[int]]) -> Callable[[str], bool]:
    """
    Create oracle for Boolean satisfiability problem.
    
    Args:
        clauses: List of clauses, where each clause is a list of literals
                (positive for variable, negative for NOT variable)
        
    Returns:
        Oracle function for SAT problem
    """
    def sat_oracle(bitstring: str) -> bool:
        # Convert bitstring to variable assignment
        variables = [bit == '1' for bit in bitstring]
        
        # Check all clauses
        for clause in clauses:
            clause_satisfied = False
            for literal in clause:
                var_index = abs(literal) - 1  # Convert to 0-indexed
                
                if var_index < len(variables):
                    var_value = variables[var_index]
                    
                    # Check if literal is satisfied
                    if literal > 0 and var_value:
                        clause_satisfied = True
                        break
                    elif literal < 0 and not var_value:
                        clause_satisfied = True
                        break
            
            if not clause_satisfied:
                return False
        
        return True
    
    return sat_oracle


def benchmark_grover_performance(num_qubits_list: List[int],
                               sampler: Optional[QiskitSamplerImpl] = None) -> Dict[int, Dict[str, float]]:
    """
    Benchmark Grover's algorithm performance for different problem sizes.
    
    Args:
        num_qubits_list: List of qubit counts to benchmark
        sampler: Quantum sampler
        
    Returns:
        Dictionary with performance metrics
    """
    results = {}
    
    for num_qubits in num_qubits_list:
        try:
            # Create simple search problem (find all-ones state)
            def simple_oracle(bitstring: str) -> bool:
                return bitstring == '1' * num_qubits
            
            grover = GroverAlgorithm(sampler)
            result = grover.search(
                num_qubits=num_qubits,
                oracle_function=simple_oracle,
                num_solutions=1
            )
            
            results[num_qubits] = {
                'success_probability': result.success_probability,
                'execution_time': result.execution_time,
                'num_iterations': result.num_iterations,
                'theoretical_optimum': result.theoretical_optimum
            }
            
        except Exception as e:
            logger.error(f"Benchmark failed for {num_qubits} qubits: {e}")
            results[num_qubits] = {'error': str(e)}
    
    return results
