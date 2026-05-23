"""Classical vs Quantum comparison visualization plots."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Any, Union

class ComparisonPlotter:
    """Classical vs Quantum comparison plotting utilities."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """Initialize comparison plotter."""
        self.figsize = figsize
        plt.style.use('seaborn-v0_8')
    
    def plot_accuracy_comparison(self,
                               comparison_data: Dict[str, Dict[str, float]],
                               title: str = "Classical vs Quantum Accuracy") -> plt.Figure:
        """Plot accuracy comparison between classical and quantum methods."""
        methods = list(comparison_data.keys())
        classical_acc = [data.get('classical_accuracy', 0) for data in comparison_data.values()]
        quantum_acc = [data.get('quantum_accuracy', 0) for data in comparison_data.values()]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Side-by-side bar chart
        x = np.arange(len(methods))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, classical_acc, width, label='Classical', 
                       color='blue', alpha=0.7)
        bars2 = ax1.bar(x + width/2, quantum_acc, width, label='Quantum', 
                       color='red', alpha=0.7)
        
        ax1.set_xlabel('Methods')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Accuracy Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(methods, rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}', ha='center', va='bottom')
        
        # Scatter plot
        ax2.scatter(classical_acc, quantum_acc, s=100, alpha=0.7)
        
        # Add diagonal line for reference
        min_acc = min(min(classical_acc), min(quantum_acc))
        max_acc = max(max(classical_acc), max(quantum_acc))
        ax2.plot([min_acc, max_acc], [min_acc, max_acc], 'k--', alpha=0.5)
        
        ax2.set_xlabel('Classical Accuracy')
        ax2.set_ylabel('Quantum Accuracy')
        ax2.set_title('Classical vs Quantum Accuracy Scatter')
        ax2.grid(True, alpha=0.3)
        
        # Add method labels
        for i, method in enumerate(methods):
            ax2.annotate(method, (classical_acc[i], quantum_acc[i]),
                        xytext=(5, 5), textcoords='offset points')
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_performance_comparison(self,
                                  performance_data: Dict[str, Dict[str, float]],
                                  title: str = "Performance Comparison") -> plt.Figure:
        """Plot comprehensive performance comparison."""
        metrics = ['accuracy', 'execution_time', 'memory_usage', 'convergence_rate']
        n_metrics = len(metrics)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        methods = list(performance_data.keys())
        
        for i, metric in enumerate(metrics):
            if i < len(axes):
                classical_values = []
                quantum_values = []
                
                for method in methods:
                    method_data = performance_data[method]
                    classical_values.append(method_data.get(f'classical_{metric}', 0))
                    quantum_values.append(method_data.get(f'quantum_{metric}', 0))
                
                x = np.arange(len(methods))
                width = 0.35
                
                axes[i].bar(x - width/2, classical_values, width, 
                           label='Classical', color='blue', alpha=0.7)
                axes[i].bar(x + width/2, quantum_values, width, 
                           label='Quantum', color='red', alpha=0.7)
                
                axes[i].set_xlabel('Methods')
                axes[i].set_ylabel(metric.replace('_', ' ').title())
                axes[i].set_title(f'{metric.replace("_", " ").title()} Comparison')
                axes[i].set_xticks(x)
                axes[i].set_xticklabels(methods, rotation=45)
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_scalability_analysis(self,
                                scalability_data: Dict[str, Dict[str, List[float]]],
                                title: str = "Scalability Analysis") -> plt.Figure:
        """Plot scalability comparison."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        problem_sizes = scalability_data.get('problem_sizes', [])
        
        # Execution time scaling
        if 'execution_times' in scalability_data:
            classical_times = scalability_data['execution_times'].get('classical', [])
            quantum_times = scalability_data['execution_times'].get('quantum', [])
            
            ax1.loglog(problem_sizes, classical_times, 'b-o', label='Classical', linewidth=2)
            ax1.loglog(problem_sizes, quantum_times, 'r-s', label='Quantum', linewidth=2)
            ax1.set_xlabel('Problem Size')
            ax1.set_ylabel('Execution Time (s)')
            ax1.set_title('Execution Time Scaling')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        # Memory usage scaling
        if 'memory_usage' in scalability_data:
            classical_memory = scalability_data['memory_usage'].get('classical', [])
            quantum_memory = scalability_data['memory_usage'].get('quantum', [])
            
            ax2.loglog(problem_sizes, classical_memory, 'b-o', label='Classical', linewidth=2)
            ax2.loglog(problem_sizes, quantum_memory, 'r-s', label='Quantum', linewidth=2)
            ax2.set_xlabel('Problem Size')
            ax2.set_ylabel('Memory Usage (MB)')
            ax2.set_title('Memory Usage Scaling')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
        
        # Accuracy scaling
        if 'accuracy' in scalability_data:
            classical_acc = scalability_data['accuracy'].get('classical', [])
            quantum_acc = scalability_data['accuracy'].get('quantum', [])
            
            ax3.semilogx(problem_sizes, classical_acc, 'b-o', label='Classical', linewidth=2)
            ax3.semilogx(problem_sizes, quantum_acc, 'r-s', label='Quantum', linewidth=2)
            ax3.set_xlabel('Problem Size')
            ax3.set_ylabel('Accuracy')
            ax3.set_title('Accuracy vs Problem Size')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Speedup factor
        if 'speedup_factor' in scalability_data:
            speedup = scalability_data['speedup_factor']
            
            ax4.semilogx(problem_sizes, speedup, 'g-^', linewidth=2, markersize=8)
            ax4.axhline(y=1, color='black', linestyle='--', alpha=0.5, label='No speedup')
            ax4.set_xlabel('Problem Size')
            ax4.set_ylabel('Speedup Factor')
            ax4.set_title('Quantum Speedup vs Problem Size')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_quantum_advantage_heatmap(self,
                                     advantage_data: pd.DataFrame,
                                     title: str = "Quantum Advantage Heatmap") -> plt.Figure:
        """Plot quantum advantage as heatmap."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Create heatmap
        sns.heatmap(advantage_data, annot=True, cmap='RdYlGn', center=1,
                   square=True, fmt='.2f', cbar_kws={'label': 'Quantum Advantage Factor'})
        
        ax.set_title(title)
        ax.set_xlabel('Problem Parameters')
        ax.set_ylabel('Methods')
        
        plt.tight_layout()
        return fig
    
    def plot_error_comparison(self,
                            error_data: Dict[str, Dict[str, float]],
                            title: str = "Error Analysis Comparison") -> plt.Figure:
        """Plot error analysis comparison."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        methods = list(error_data.keys())
        
        # Absolute error
        classical_abs_err = [data.get('classical_absolute_error', 0) for data in error_data.values()]
        quantum_abs_err = [data.get('quantum_absolute_error', 0) for data in error_data.values()]
        
        x = np.arange(len(methods))
        width = 0.35
        
        ax1.bar(x - width/2, classical_abs_err, width, label='Classical', color='blue', alpha=0.7)
        ax1.bar(x + width/2, quantum_abs_err, width, label='Quantum', color='red', alpha=0.7)
        ax1.set_xlabel('Methods')
        ax1.set_ylabel('Absolute Error')
        ax1.set_title('Absolute Error Comparison')
        ax1.set_xticks(x)
        ax1.set_xticklabels(methods, rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Relative error
        classical_rel_err = [data.get('classical_relative_error', 0) for data in error_data.values()]
        quantum_rel_err = [data.get('quantum_relative_error', 0) for data in error_data.values()]
        
        ax2.bar(x - width/2, classical_rel_err, width, label='Classical', color='blue', alpha=0.7)
        ax2.bar(x + width/2, quantum_rel_err, width, label='Quantum', color='red', alpha=0.7)
        ax2.set_xlabel('Methods')
        ax2.set_ylabel('Relative Error (%)')
        ax2.set_title('Relative Error Comparison')
        ax2.set_xticks(x)
        ax2.set_xticklabels(methods, rotation=45)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Error distribution
        all_classical_errors = classical_abs_err
        all_quantum_errors = quantum_abs_err
        
        ax3.hist(all_classical_errors, bins=10, alpha=0.5, label='Classical', color='blue')
        ax3.hist(all_quantum_errors, bins=10, alpha=0.5, label='Quantum', color='red')
        ax3.set_xlabel('Absolute Error')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Error Distribution')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # Error correlation
        ax4.scatter(classical_abs_err, quantum_abs_err, s=100, alpha=0.7)
        ax4.plot([0, max(max(classical_abs_err), max(quantum_abs_err))], 
                [0, max(max(classical_abs_err), max(quantum_abs_err))], 'k--', alpha=0.5)
        ax4.set_xlabel('Classical Absolute Error')
        ax4.set_ylabel('Quantum Absolute Error')
        ax4.set_title('Error Correlation')
        ax4.grid(True, alpha=0.3)
        
        # Add method labels
        for i, method in enumerate(methods):
            ax4.annotate(method, (classical_abs_err[i], quantum_abs_err[i]),
                        xytext=(5, 5), textcoords='offset points')
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_convergence_comparison(self,
                                  convergence_data: Dict[str, Dict[str, List[float]]],
                                  title: str = "Convergence Comparison") -> plt.Figure:
        """Plot convergence behavior comparison."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        methods = list(convergence_data.keys())
        colors = plt.cm.Set1(np.linspace(0, 1, len(methods)))
        
        for i, method in enumerate(methods):
            method_data = convergence_data[method]
            
            # Classical convergence
            if 'classical_history' in method_data:
                classical_history = method_data['classical_history']
                iterations = range(len(classical_history))
                axes[0].plot(iterations, classical_history, label=method, 
                           color=colors[i], linestyle='-', linewidth=2)
            
            # Quantum convergence
            if 'quantum_history' in method_data:
                quantum_history = method_data['quantum_history']
                iterations = range(len(quantum_history))
                axes[1].plot(iterations, quantum_history, label=method,
                           color=colors[i], linestyle='-', linewidth=2)
        
        axes[0].set_xlabel('Iteration')
        axes[0].set_ylabel('Objective Value')
        axes[0].set_title('Classical Convergence')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].set_xlabel('Iteration')
        axes[1].set_ylabel('Objective Value')
        axes[1].set_title('Quantum Convergence')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Convergence rate comparison
        classical_rates = []
        quantum_rates = []
        method_names = []
        
        for method, data in convergence_data.items():
            if 'classical_rate' in data and 'quantum_rate' in data:
                classical_rates.append(data['classical_rate'])
                quantum_rates.append(data['quantum_rate'])
                method_names.append(method)
        
        if classical_rates and quantum_rates:
            x = np.arange(len(method_names))
            width = 0.35
            
            axes[2].bar(x - width/2, classical_rates, width, label='Classical', 
                       color='blue', alpha=0.7)
            axes[2].bar(x + width/2, quantum_rates, width, label='Quantum', 
                       color='red', alpha=0.7)
            axes[2].set_xlabel('Methods')
            axes[2].set_ylabel('Convergence Rate')
            axes[2].set_title('Convergence Rate Comparison')
            axes[2].set_xticks(x)
            axes[2].set_xticklabels(method_names, rotation=45)
            axes[2].legend()
            axes[2].grid(True, alpha=0.3)
        
        # Final value comparison
        classical_final = []
        quantum_final = []
        
        for method, data in convergence_data.items():
            if 'classical_final' in data and 'quantum_final' in data:
                classical_final.append(data['classical_final'])
                quantum_final.append(data['quantum_final'])
        
        if classical_final and quantum_final:
            axes[3].scatter(classical_final, quantum_final, s=100, alpha=0.7)
            axes[3].plot([min(min(classical_final), min(quantum_final)),
                         max(max(classical_final), max(quantum_final))],
                        [min(min(classical_final), min(quantum_final)),
                         max(max(classical_final), max(quantum_final))], 'k--', alpha=0.5)
            axes[3].set_xlabel('Classical Final Value')
            axes[3].set_ylabel('Quantum Final Value')
            axes[3].set_title('Final Value Comparison')
            axes[3].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig


class InteractiveComparisonPlotter:
    """Interactive comparison plots using Plotly."""
    
    def plot_interactive_performance_radar(self,
                                         performance_metrics: Dict[str, Dict[str, float]],
                                         title: str = "Performance Radar Chart") -> go.Figure:
        """Create interactive radar chart for performance comparison."""
        fig = go.Figure()
        
        # Extract metrics
        all_metrics = set()
        for method_data in performance_metrics.values():
            all_metrics.update(method_data.keys())
        
        metrics = sorted(list(all_metrics))
        
        # Add traces for each method
        for method, data in performance_metrics.items():
            values = [data.get(metric, 0) for metric in metrics]
            
            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=metrics,
                fill='toself',
                name=method,
                hovertemplate='<b>%{fullData.name}</b><br>' +
                             'Metric: %{theta}<br>' +
                             'Value: %{r:.3f}<br>' +
                             '<extra></extra>'
            ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=True,
            title=title,
            template="plotly_white"
        )
        
        return fig
    
    def plot_interactive_advantage_surface(self,
                                         advantage_data: pd.DataFrame,
                                         title: str = "Quantum Advantage Surface") -> go.Figure:
        """Create 3D surface plot of quantum advantage."""
        fig = go.Figure(data=[go.Surface(
            z=advantage_data.values,
            x=advantage_data.columns,
            y=advantage_data.index,
            colorscale='RdYlGn',
            cmin=0,
            cmax=2,
            colorbar=dict(title="Advantage Factor")
        )])
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='Parameter 1',
                yaxis_title='Parameter 2',
                zaxis_title='Advantage Factor'
            ),
            template="plotly_white"
        )
        
        return fig


def plot_cost_benefit_analysis(cost_benefit_data: Dict[str, Dict[str, float]],
                              title: str = "Cost-Benefit Analysis") -> plt.Figure:
    """Plot cost-benefit analysis for quantum vs classical approaches."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    methods = list(cost_benefit_data.keys())
    
    # Implementation cost
    classical_cost = [data.get('classical_cost', 0) for data in cost_benefit_data.values()]
    quantum_cost = [data.get('quantum_cost', 0) for data in cost_benefit_data.values()]
    
    x = np.arange(len(methods))
    width = 0.35
    
    ax1.bar(x - width/2, classical_cost, width, label='Classical', color='blue', alpha=0.7)
    ax1.bar(x + width/2, quantum_cost, width, label='Quantum', color='red', alpha=0.7)
    ax1.set_xlabel('Methods')
    ax1.set_ylabel('Implementation Cost')
    ax1.set_title('Implementation Cost Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels(methods, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Performance benefit
    classical_benefit = [data.get('classical_benefit', 0) for data in cost_benefit_data.values()]
    quantum_benefit = [data.get('quantum_benefit', 0) for data in cost_benefit_data.values()]
    
    ax2.bar(x - width/2, classical_benefit, width, label='Classical', color='blue', alpha=0.7)
    ax2.bar(x + width/2, quantum_benefit, width, label='Quantum', color='red', alpha=0.7)
    ax2.set_xlabel('Methods')
    ax2.set_ylabel('Performance Benefit')
    ax2.set_title('Performance Benefit Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels(methods, rotation=45)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # ROI calculation
    classical_roi = np.array(classical_benefit) / np.maximum(np.array(classical_cost), 1e-6)
    quantum_roi = np.array(quantum_benefit) / np.maximum(np.array(quantum_cost), 1e-6)
    
    ax3.bar(x - width/2, classical_roi, width, label='Classical', color='blue', alpha=0.7)
    ax3.bar(x + width/2, quantum_roi, width, label='Quantum', color='red', alpha=0.7)
    ax3.set_xlabel('Methods')
    ax3.set_ylabel('Return on Investment')
    ax3.set_title('ROI Comparison')
    ax3.set_xticks(x)
    ax3.set_xticklabels(methods, rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Overall assessment
    overall_scores = []
    method_labels = []
    colors = []
    
    for i, method in enumerate(methods):
        classical_score = classical_benefit[i] - classical_cost[i]
        quantum_score = quantum_benefit[i] - quantum_cost[i]
        
        overall_scores.extend([classical_score, quantum_score])
        method_labels.extend([f'{method}\n(Classical)', f'{method}\n(Quantum)'])
        colors.extend(['blue', 'red'])
    
    bars = ax4.bar(range(len(overall_scores)), overall_scores, color=colors, alpha=0.7)
    ax4.set_xlabel('Method-Approach')
    ax4.set_ylabel('Overall Score (Benefit - Cost)')
    ax4.set_title('Overall Assessment')
    ax4.set_xticks(range(len(method_labels)))
    ax4.set_xticklabels(method_labels, rotation=45, fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    # Add zero line
    ax4.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    return fig
