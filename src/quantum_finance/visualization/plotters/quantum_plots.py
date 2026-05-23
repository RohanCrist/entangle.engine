"""Quantum-specific visualization plots."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings

from qiskit.visualization import plot_histogram, plot_bloch_vector
from qiskit.quantum_info import Statevector

class QuantumPlotter:
    """Quantum computation visualization utilities."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """Initialize quantum plotter."""
        self.figsize = figsize
        plt.style.use('seaborn-v0_8')
    
    def plot_amplitude_estimation_convergence(self,
                                            ae_results: Dict[str, Any],
                                            title: str = "Amplitude Estimation Convergence") -> plt.Figure:
        """Plot amplitude estimation convergence."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Extract convergence data
        if 'convergence_history' in ae_results:
            convergence = ae_results['convergence_history']
            iterations = range(len(convergence))
            
            ax1.plot(iterations, convergence, 'b-o', linewidth=2, markersize=6)
            ax1.set_xlabel('Iteration')
            ax1.set_ylabel('Estimated Amplitude')
            ax1.set_title('Amplitude Estimation Convergence')
            ax1.grid(True, alpha=0.3)
            
            # Add final estimate line
            if 'estimated_value' in ae_results:
                final_estimate = ae_results['estimated_value']
                ax1.axhline(y=final_estimate, color='red', linestyle='--', 
                           label=f'Final: {final_estimate:.4f}')
                ax1.legend()
        
        # Plot confidence intervals if available
        if 'confidence_interval' in ae_results:
            ci = ae_results['confidence_interval']
            estimate = ae_results.get('estimated_value', 0)
            
            # Bar plot with error bars
            ax2.bar(['Amplitude'], [estimate], 
                   yerr=[[estimate - ci[0]], [ci[1] - estimate]],
                   capsize=10, color='steelblue', alpha=0.7)
            ax2.set_ylabel('Amplitude')
            ax2.set_title('Final Estimate with Confidence Interval')
            ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_vqe_optimization(self,
                            vqe_results: Dict[str, Any],
                            title: str = "VQE Optimization Progress") -> plt.Figure:
        """Plot VQE optimization progress."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Energy convergence
        if 'convergence_history' in vqe_results:
            energies = vqe_results['convergence_history']
            iterations = range(len(energies))
            
            ax1.plot(iterations, energies, 'g-o', linewidth=2, markersize=4)
            ax1.set_xlabel('Iteration')
            ax1.set_ylabel('Energy')
            ax1.set_title('Energy Convergence')
            ax1.grid(True, alpha=0.3)
            
            # Add final energy line
            if 'optimal_value' in vqe_results:
                final_energy = vqe_results['optimal_value']
                ax1.axhline(y=final_energy, color='red', linestyle='--',
                           label=f'Final: {final_energy:.6f}')
                ax1.legend()
        
        # Parameter evolution
        if 'parameter_history' in vqe_results:
            param_history = vqe_results['parameter_history']
            for i, params in enumerate(zip(*param_history)):
                ax2.plot(range(len(params)), params, label=f'θ_{i}', alpha=0.7)
            
            ax2.set_xlabel('Iteration')
            ax2.set_ylabel('Parameter Value')
            ax2.set_title('Parameter Evolution')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # Final parameters bar plot
        if 'optimal_parameters' in vqe_results:
            params = vqe_results['optimal_parameters']
            param_labels = [f'θ_{i}' for i in range(len(params))]
            
            bars = ax3.bar(param_labels, params, color='orange', alpha=0.7)
            ax3.set_xlabel('Parameters')
            ax3.set_ylabel('Value')
            ax3.set_title('Final Optimal Parameters')
            ax3.tick_params(axis='x', rotation=45)
            ax3.grid(True, alpha=0.3)
            
            # Add value labels
            for bar, param in zip(bars, params):
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height,
                        f'{param:.3f}', ha='center', va='bottom')
        
        # Execution statistics
        stats = {}
        if 'num_evaluations' in vqe_results:
            stats['Evaluations'] = vqe_results['num_evaluations']
        if 'execution_time' in vqe_results:
            stats['Time (s)'] = vqe_results['execution_time']
        
        if stats:
            ax4.bar(stats.keys(), stats.values(), color='purple', alpha=0.7)
            ax4.set_title('Execution Statistics')
            ax4.grid(True, alpha=0.3)
            
            for i, (key, value) in enumerate(stats.items()):
                ax4.text(i, value, f'{value:.2f}', ha='center', va='bottom')
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_qaoa_optimization(self,
                             qaoa_results: Dict[str, Any],
                             title: str = "QAOA Optimization Results") -> plt.Figure:
        """Plot QAOA optimization results."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Energy convergence
        if 'convergence_history' in qaoa_results:
            energies = qaoa_results['convergence_history']
            iterations = range(len(energies))
            
            ax1.plot(iterations, energies, 'r-o', linewidth=2, markersize=4)
            ax1.set_xlabel('Iteration')
            ax1.set_ylabel('Cost Function Value')
            ax1.set_title('QAOA Cost Function Convergence')
            ax1.grid(True, alpha=0.3)
        
        # Success probability
        if 'success_probability' in qaoa_results:
            success_prob = qaoa_results['success_probability']
            layers = qaoa_results.get('layers', 1)
            
            ax2.bar(['Success Probability'], [success_prob], 
                   color='green', alpha=0.7, width=0.5)
            ax2.set_ylabel('Probability')
            ax2.set_title(f'Success Probability (p={layers})')
            ax2.set_ylim(0, 1)
            ax2.grid(True, alpha=0.3)
            
            # Add percentage label
            ax2.text(0, success_prob + 0.02, f'{success_prob*100:.1f}%',
                    ha='center', va='bottom', fontweight='bold')
        
        # Measurement distribution
        if 'measurement_counts' in qaoa_results:
            counts = qaoa_results['measurement_counts']
            if counts:
                # Show top 10 most probable states
                sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:10]
                states, probs = zip(*sorted_counts)
                
                bars = ax3.bar(range(len(states)), probs, color='skyblue', alpha=0.7)
                ax3.set_xlabel('Measurement States')
                ax3.set_ylabel('Counts')
                ax3.set_title('Top Measurement Outcomes')
                ax3.set_xticks(range(len(states)))
                ax3.set_xticklabels(states, rotation=45)
                ax3.grid(True, alpha=0.3)
        
        # Optimal bitstring visualization
        if 'optimal_bitstring' in qaoa_results:
            bitstring = qaoa_results['optimal_bitstring']
            bits = [int(b) for b in bitstring]
            colors = ['red' if b == 1 else 'lightblue' for b in bits]
            
            ax4.bar(range(len(bits)), [1]*len(bits), color=colors, alpha=0.8)
            ax4.set_xlabel('Qubit Index')
            ax4.set_ylabel('State')
            ax4.set_title(f'Optimal Solution: {bitstring}')
            ax4.set_ylim(0, 1.2)
            ax4.set_yticks([0, 1])
            ax4.set_yticklabels(['|0⟩', '|1⟩'])
            
            # Add bit labels
            for i, bit in enumerate(bits):
                ax4.text(i, 0.5, str(bit), ha='center', va='center',
                        fontweight='bold', fontsize=14)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_quantum_state_tomography(self,
                                    state_data: Dict[str, Any],
                                    title: str = "Quantum State Analysis") -> plt.Figure:
        """Plot quantum state tomography results."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # State fidelity
        if 'fidelity' in state_data:
            fidelity = state_data['fidelity']
            ax1.bar(['Fidelity'], [fidelity], color='green', alpha=0.7, width=0.5)
            ax1.set_ylabel('Fidelity')
            ax1.set_title('State Preparation Fidelity')
            ax1.set_ylim(0, 1)
            ax1.grid(True, alpha=0.3)
            
            # Add percentage label
            ax1.text(0, fidelity + 0.02, f'{fidelity*100:.1f}%',
                    ha='center', va='bottom', fontweight='bold')
        
        # Amplitude distribution
        if 'amplitudes' in state_data:
            amplitudes = state_data['amplitudes']
            n_qubits = int(np.log2(len(amplitudes)))
            states = [format(i, f'0{n_qubits}b') for i in range(len(amplitudes))]
            
            ax2.bar(range(len(amplitudes)), np.abs(amplitudes)**2, 
                   color='purple', alpha=0.7)
            ax2.set_xlabel('Basis States')
            ax2.set_ylabel('Probability')
            ax2.set_title('State Probability Distribution')
            ax2.set_xticks(range(len(states)))
            ax2.set_xticklabels(states, rotation=90)
            ax2.grid(True, alpha=0.3)
        
        # Phase information
        if 'amplitudes' in state_data:
            phases = np.angle(state_data['amplitudes'])
            ax3.bar(range(len(phases)), phases, color='orange', alpha=0.7)
            ax3.set_xlabel('Basis States')
            ax3.set_ylabel('Phase (radians)')
            ax3.set_title('State Phase Distribution')
            ax3.set_xticks(range(len(states)))
            ax3.set_xticklabels(states, rotation=90)
            ax3.grid(True, alpha=0.3)
        
        # Entanglement measure
        if 'entanglement_entropy' in state_data:
            entropy = state_data['entanglement_entropy']
            max_entropy = np.log2(min(2**(n_qubits//2), 2**(n_qubits - n_qubits//2)))
            
            ax4.bar(['Entanglement'], [entropy], color='red', alpha=0.7, width=0.5)
            ax4.axhline(y=max_entropy, color='black', linestyle='--', 
                       label=f'Max: {max_entropy:.2f}')
            ax4.set_ylabel('Entropy')
            ax4.set_title('Entanglement Entropy')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_error_mitigation_comparison(self,
                                       mitigation_results: Dict[str, Dict[str, float]],
                                       title: str = "Error Mitigation Comparison") -> plt.Figure:
        """Plot error mitigation method comparison."""
        methods = list(mitigation_results.keys())
        metrics = ['fidelity', 'execution_time', 'overhead']
        
        fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 6))
        if len(metrics) == 1:
            axes = [axes]
        
        colors = plt.cm.Set2(np.linspace(0, 1, len(methods)))
        
        for i, metric in enumerate(metrics):
            values = []
            labels = []
            
            for method in methods:
                if metric in mitigation_results[method]:
                    values.append(mitigation_results[method][metric])
                    labels.append(method)
            
            if values:
                bars = axes[i].bar(labels, values, color=colors[:len(values)], alpha=0.8)
                axes[i].set_title(f'{metric.replace("_", " ").title()}')
                axes[i].tick_params(axis='x', rotation=45)
                axes[i].grid(True, alpha=0.3)
                
                # Add value labels
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    axes[i].text(bar.get_x() + bar.get_width()/2., height,
                               f'{value:.3f}', ha='center', va='bottom')
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_circuit_depth_analysis(self,
                                   depth_data: Dict[str, List[float]],
                                   title: str = "Circuit Depth Analysis") -> plt.Figure:
        """Plot circuit depth vs performance analysis."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Depth vs accuracy
        if 'depths' in depth_data and 'accuracies' in depth_data:
            depths = depth_data['depths']
            accuracies = depth_data['accuracies']
            
            ax1.plot(depths, accuracies, 'b-o', linewidth=2, markersize=6)
            ax1.set_xlabel('Circuit Depth')
            ax1.set_ylabel('Accuracy')
            ax1.set_title('Accuracy vs Circuit Depth')
            ax1.grid(True, alpha=0.3)
        
        # Depth vs execution time
        if 'depths' in depth_data and 'execution_times' in depth_data:
            depths = depth_data['depths']
            times = depth_data['execution_times']
            
            ax2.plot(depths, times, 'r-s', linewidth=2, markersize=6)
            ax2.set_xlabel('Circuit Depth')
            ax2.set_ylabel('Execution Time (s)')
            ax2.set_title('Execution Time vs Circuit Depth')
            ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig


class InteractiveQuantumPlotter:
    """Interactive quantum plots using Plotly."""
    
    def plot_interactive_bloch_sphere(self,
                                    state_vector: np.ndarray,
                                    title: str = "Interactive Bloch Sphere") -> go.Figure:
        """Create interactive Bloch sphere visualization."""
        # Calculate Bloch vector coordinates
        if len(state_vector) != 2:
            raise ValueError("State vector must be 2-dimensional for Bloch sphere")
        
        # Normalize state vector
        state_vector = state_vector / np.linalg.norm(state_vector)
        
        # Calculate Bloch coordinates
        alpha, beta = state_vector[0], state_vector[1]
        
        # Pauli matrices
        sigma_x = np.array([[0, 1], [1, 0]])
        sigma_y = np.array([[0, -1j], [1j, 0]])
        sigma_z = np.array([[1, 0], [0, -1]])
        
        # Calculate expectation values
        density_matrix = np.outer(state_vector.conj(), state_vector)
        x = np.real(np.trace(density_matrix @ sigma_x))
        y = np.real(np.trace(density_matrix @ sigma_y))
        z = np.real(np.trace(density_matrix @ sigma_z))
        
        # Create Bloch sphere
        fig = go.Figure()
        
        # Add sphere surface
        u = np.linspace(0, 2 * np.pi, 50)
        v = np.linspace(0, np.pi, 50)
        sphere_x = np.outer(np.cos(u), np.sin(v))
        sphere_y = np.outer(np.sin(u), np.sin(v))
        sphere_z = np.outer(np.ones(np.size(u)), np.cos(v))
        
        fig.add_trace(go.Surface(
            x=sphere_x, y=sphere_y, z=sphere_z,
            opacity=0.3, colorscale='Blues',
            showscale=False, name='Bloch Sphere'
        ))
        
        # Add state vector
        fig.add_trace(go.Scatter3d(
            x=[0, x], y=[0, y], z=[0, z],
            mode='lines+markers',
            line=dict(color='red', width=8),
            marker=dict(size=[0, 10], color=['red', 'red']),
            name='State Vector'
        ))
        
        # Add coordinate axes
        fig.add_trace(go.Scatter3d(
            x=[-1, 1], y=[0, 0], z=[0, 0],
            mode='lines', line=dict(color='black', width=2),
            name='X-axis'
        ))
        fig.add_trace(go.Scatter3d(
            x=[0, 0], y=[-1, 1], z=[0, 0],
            mode='lines', line=dict(color='black', width=2),
            name='Y-axis'
        ))
        fig.add_trace(go.Scatter3d(
            x=[0, 0], y=[0, 0], z=[-1, 1],
            mode='lines', line=dict(color='black', width=2),
            name='Z-axis'
        ))
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z',
                aspectmode='cube'
            ),
            template="plotly_white"
        )
        
        return fig
    
    def plot_quantum_algorithm_comparison(self,
                                        algorithm_results: Dict[str, Dict[str, float]],
                                        title: str = "Quantum Algorithm Comparison") -> go.Figure:
        """Create interactive comparison of quantum algorithms."""
        fig = go.Figure()
        
        algorithms = list(algorithm_results.keys())
        metrics = ['accuracy', 'execution_time', 'quantum_advantage']
        
        for metric in metrics:
            values = []
            for alg in algorithms:
                values.append(algorithm_results[alg].get(metric, 0))
            
            fig.add_trace(go.Bar(
                name=metric.replace('_', ' ').title(),
                x=algorithms,
                y=values,
                text=[f'{v:.3f}' for v in values],
                textposition='auto'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Algorithm",
            yaxis_title="Performance Metric",
            barmode='group',
            template="plotly_white"
        )
        
        return fig


def plot_quantum_noise_analysis(noise_data: Dict[str, Any],
                               title: str = "Quantum Noise Analysis") -> plt.Figure:
    """Plot quantum noise characterization."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Gate fidelities
    if 'gate_fidelities' in noise_data:
        gates = list(noise_data['gate_fidelities'].keys())
        fidelities = list(noise_data['gate_fidelities'].values())
        
        bars = ax1.bar(gates, fidelities, color='lightcoral', alpha=0.8)
        ax1.set_xlabel('Gate Type')
        ax1.set_ylabel('Fidelity')
        ax1.set_title('Gate Fidelities')
        ax1.tick_params(axis='x', rotation=45)
        ax1.grid(True, alpha=0.3)
        
        # Add fidelity labels
        for bar, fidelity in zip(bars, fidelities):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{fidelity:.3f}', ha='center', va='bottom')
    
    # Readout errors
    if 'readout_errors' in noise_data:
        qubits = list(noise_data['readout_errors'].keys())
        errors = list(noise_data['readout_errors'].values())
        
        ax2.bar(qubits, errors, color='lightblue', alpha=0.8)
        ax2.set_xlabel('Qubit')
        ax2.set_ylabel('Readout Error')
        ax2.set_title('Readout Error Rates')
        ax2.grid(True, alpha=0.3)
    
    # Coherence times
    if 'coherence_times' in noise_data:
        qubits = list(noise_data['coherence_times'].keys())
        t1_times = [times.get('T1', 0) for times in noise_data['coherence_times'].values()]
        t2_times = [times.get('T2', 0) for times in noise_data['coherence_times'].values()]
        
        x = np.arange(len(qubits))
        width = 0.35
        
        ax3.bar(x - width/2, t1_times, width, label='T1', color='orange', alpha=0.8)
        ax3.bar(x + width/2, t2_times, width, label='T2', color='green', alpha=0.8)
        
        ax3.set_xlabel('Qubit')
        ax3.set_ylabel('Coherence Time (μs)')
        ax3.set_title('Coherence Times')
        ax3.set_xticks(x)
        ax3.set_xticklabels(qubits)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
    
    # Error rates over time
    if 'error_evolution' in noise_data:
        time_points = noise_data['error_evolution']['time']
        error_rates = noise_data['error_evolution']['error_rates']
        
        ax4.plot(time_points, error_rates, 'r-o', linewidth=2, markersize=4)
        ax4.set_xlabel('Time')
        ax4.set_ylabel('Error Rate')
        ax4.set_title('Error Rate Evolution')
        ax4.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    return fig


def plot_quantum_resource_analysis(resource_data: Dict[str, Any],
                                  title: str = "Quantum Resource Analysis") -> plt.Figure:
    """Plot quantum resource requirements analysis."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Circuit depth vs problem size
    if 'problem_sizes' in resource_data and 'circuit_depths' in resource_data:
        sizes = resource_data['problem_sizes']
        depths = resource_data['circuit_depths']
        
        ax1.loglog(sizes, depths, 'b-o', linewidth=2, markersize=6)
        ax1.set_xlabel('Problem Size')
        ax1.set_ylabel('Circuit Depth')
        ax1.set_title('Circuit Depth Scaling')
        ax1.grid(True, alpha=0.3)
    
    # Gate count breakdown
    if 'gate_counts' in resource_data:
        gate_types = list(resource_data['gate_counts'].keys())
        counts = list(resource_data['gate_counts'].values())
        
        wedges, texts, autotexts = ax2.pie(counts, labels=gate_types, autopct='%1.1f%%')
        ax2.set_title('Gate Count Distribution')
    
    # Execution time scaling
    if 'problem_sizes' in resource_data and 'execution_times' in resource_data:
        sizes = resource_data['problem_sizes']
        times = resource_data['execution_times']
        
        ax3.loglog(sizes, times, 'r-s', linewidth=2, markersize=6)
        ax3.set_xlabel('Problem Size')
        ax3.set_ylabel('Execution Time (s)')
        ax3.set_title('Execution Time Scaling')
        ax3.grid(True, alpha=0.3)
    
    # Memory requirements
    if 'memory_usage' in resource_data:
        components = list(resource_data['memory_usage'].keys())
        memory = list(resource_data['memory_usage'].values())
        
        bars = ax4.bar(components, memory, color='purple', alpha=0.7)
        ax4.set_xlabel('Component')
        ax4.set_ylabel('Memory (MB)')
        ax4.set_title('Memory Usage')
        ax4.tick_params(axis='x', rotation=45)
        ax4.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, mem in zip(bars, memory):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{mem:.1f}', ha='center', va='bottom')
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    return fig
