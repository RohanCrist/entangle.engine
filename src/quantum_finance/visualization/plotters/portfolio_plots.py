"""Portfolio optimization visualization plots."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings

from ...core.types import Returns, Weights

class PortfolioPlotter:
    """Portfolio optimization plotting utilities."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """Initialize portfolio plotter."""
        self.figsize = figsize
        plt.style.use('seaborn-v0_8')
    
    def plot_efficient_frontier(self,
                              frontier_data: Dict[str, np.ndarray],
                              individual_assets: Optional[Dict[str, Tuple[float, float]]] = None,
                              optimal_portfolios: Optional[Dict[str, Tuple[float, float]]] = None,
                              title: str = "Efficient Frontier") -> plt.Figure:
        """
        Plot efficient frontier.
        
        Args:
            frontier_data: Dictionary with 'risk' and 'return' arrays
            individual_assets: Dictionary mapping asset names to (risk, return) tuples
            optimal_portfolios: Dictionary mapping portfolio names to (risk, return) tuples
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Plot efficient frontier
        if 'risk' in frontier_data and 'return' in frontier_data:
            ax.plot(frontier_data['risk'], frontier_data['return'], 
                   'b-', linewidth=3, label='Efficient Frontier')
        
        # Plot individual assets
        if individual_assets:
            risks = [data[0] for data in individual_assets.values()]
            returns = [data[1] for data in individual_assets.values()]
            
            ax.scatter(risks, returns, s=100, c='red', marker='o', alpha=0.7)
            
            # Add asset labels
            for asset, (risk, ret) in individual_assets.items():
                ax.annotate(asset, (risk, ret), xytext=(5, 5), 
                           textcoords='offset points', fontsize=9)
        
        # Plot optimal portfolios
        if optimal_portfolios:
            colors = ['green', 'orange', 'purple', 'brown']
            markers = ['*', 's', '^', 'D']
            
            for i, (name, (risk, ret)) in enumerate(optimal_portfolios.items()):
                color = colors[i % len(colors)]
                marker = markers[i % len(markers)]
                
                ax.scatter([risk], [ret], s=200, c=color, marker=marker,
                          label=name, edgecolors='black', linewidth=1)
        
        ax.set_xlabel('Risk (Volatility)')
        ax.set_ylabel('Expected Return')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_portfolio_weights(self,
                             portfolio_weights: Dict[str, np.ndarray],
                             asset_names: List[str],
                             title: str = "Portfolio Weights Comparison") -> plt.Figure:
        """Plot portfolio weights comparison."""
        n_portfolios = len(portfolio_weights)
        n_assets = len(asset_names)
        
        fig, axes = plt.subplots(1, n_portfolios, figsize=(5*n_portfolios, 6))
        if n_portfolios == 1:
            axes = [axes]
        
        colors = plt.cm.Set3(np.linspace(0, 1, n_assets))
        
        for i, (portfolio_name, weights) in enumerate(portfolio_weights.items()):
            # Pie chart
            wedges, texts, autotexts = axes[i].pie(weights, labels=asset_names, 
                                                  autopct='%1.1f%%', colors=colors)
            axes[i].set_title(f'{portfolio_name} Portfolio')
            
            # Make percentage text bold
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_weight_bars(self,
                        portfolio_weights: Dict[str, np.ndarray],
                        asset_names: List[str],
                        title: str = "Portfolio Weights Bar Chart") -> plt.Figure:
        """Plot portfolio weights as bar chart."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        x = np.arange(len(asset_names))
        width = 0.8 / len(portfolio_weights)
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(portfolio_weights)))
        
        for i, (portfolio_name, weights) in enumerate(portfolio_weights.items()):
            ax.bar(x + i * width, weights, width, label=portfolio_name, 
                  color=colors[i], alpha=0.8)
        
        ax.set_xlabel('Assets')
        ax.set_ylabel('Weight')
        ax.set_title(title)
        ax.set_xticks(x + width * (len(portfolio_weights) - 1) / 2)
        ax.set_xticklabels(asset_names, rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_risk_return_scatter(self,
                               portfolio_metrics: Dict[str, Dict[str, float]],
                               title: str = "Risk-Return Scatter") -> plt.Figure:
        """Plot risk-return scatter for multiple portfolios."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        portfolio_names = list(portfolio_metrics.keys())
        risks = [metrics.get('risk', 0) for metrics in portfolio_metrics.values()]
        returns = [metrics.get('return', 0) for metrics in portfolio_metrics.values()]
        sharpe_ratios = [metrics.get('sharpe_ratio', 0) for metrics in portfolio_metrics.values()]
        
        # Create scatter plot with color mapping to Sharpe ratio
        scatter = ax.scatter(risks, returns, c=sharpe_ratios, s=200, 
                           cmap='viridis', alpha=0.7, edgecolors='black')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Sharpe Ratio')
        
        # Add portfolio labels
        for i, name in enumerate(portfolio_names):
            ax.annotate(name, (risks[i], returns[i]), xytext=(5, 5),
                       textcoords='offset points', fontsize=9)
        
        ax.set_xlabel('Risk (Volatility)')
        ax.set_ylabel('Expected Return')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_portfolio_performance(self,
                                 portfolio_returns: Dict[str, pd.Series],
                                 benchmark_return: Optional[pd.Series] = None,
                                 title: str = "Portfolio Performance") -> plt.Figure:
        """Plot portfolio performance over time."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(self.figsize[0], self.figsize[1]*1.3))
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(portfolio_returns)))
        
        # Cumulative returns
        for i, (name, returns) in enumerate(portfolio_returns.items()):
            cumulative = (1 + returns).cumprod()
            ax1.plot(cumulative.index, cumulative.values, 
                    label=name, color=colors[i], linewidth=2)
        
        if benchmark_return is not None:
            benchmark_cum = (1 + benchmark_return).cumprod()
            ax1.plot(benchmark_cum.index, benchmark_cum.values, 
                    label='Benchmark', color='black', linestyle='--', linewidth=2)
        
        ax1.set_ylabel('Cumulative Return')
        ax1.set_title('Cumulative Performance')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Rolling volatility
        window = min(252, len(list(portfolio_returns.values())[0]) // 4)  # 1 year or 1/4 of data
        
        for i, (name, returns) in enumerate(portfolio_returns.items()):
            rolling_vol = returns.rolling(window).std() * np.sqrt(252)
            ax2.plot(rolling_vol.index, rolling_vol.values, 
                    label=name, color=colors[i], linewidth=2)
        
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Annualized Volatility')
        ax2.set_title(f'Rolling Volatility ({window} days)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_optimization_convergence(self,
                                    convergence_data: Dict[str, List[float]],
                                    title: str = "Optimization Convergence") -> plt.Figure:
        """Plot optimization algorithm convergence."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for method_name, values in convergence_data.items():
            iterations = range(len(values))
            ax.plot(iterations, values, label=method_name, linewidth=2, marker='o')
        
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Objective Value')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_risk_contribution_waterfall(self,
                                       risk_contributions: Dict[str, float],
                                       total_risk: float,
                                       title: str = "Risk Contribution Waterfall") -> plt.Figure:
        """Plot risk contribution waterfall chart."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        assets = list(risk_contributions.keys())
        contributions = list(risk_contributions.values())
        
        # Calculate cumulative values for waterfall
        cumulative = np.cumsum([0] + contributions)
        
        # Create waterfall chart
        for i, (asset, contrib) in enumerate(zip(assets, contributions)):
            color = 'green' if contrib > 0 else 'red'
            ax.bar(i, contrib, bottom=cumulative[i], color=color, alpha=0.7)
            
            # Add value labels
            ax.text(i, cumulative[i] + contrib/2, f'{contrib:.3f}',
                   ha='center', va='center', fontweight='bold')
        
        # Add total bar
        ax.bar(len(assets), total_risk, color='blue', alpha=0.7, label='Total Risk')
        ax.text(len(assets), total_risk/2, f'{total_risk:.3f}',
               ha='center', va='center', fontweight='bold', color='white')
        
        ax.set_xticks(range(len(assets) + 1))
        ax.set_xticklabels(assets + ['Total'], rotation=45)
        ax.set_ylabel('Risk Contribution')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig


class InteractivePortfolioPlotter:
    """Interactive portfolio plots using Plotly."""
    
    def plot_interactive_efficient_frontier(self,
                                          frontier_data: Dict[str, np.ndarray],
                                          individual_assets: Optional[Dict[str, Tuple[float, float]]] = None,
                                          optimal_portfolios: Optional[Dict[str, Tuple[float, float]]] = None,
                                          title: str = "Interactive Efficient Frontier") -> go.Figure:
        """Create interactive efficient frontier plot."""
        fig = go.Figure()
        
        # Plot efficient frontier
        if 'risk' in frontier_data and 'return' in frontier_data:
            fig.add_trace(go.Scatter(
                x=frontier_data['risk'],
                y=frontier_data['return'],
                mode='lines',
                name='Efficient Frontier',
                line=dict(color='blue', width=3),
                hovertemplate='Risk: %{x:.4f}<br>Return: %{y:.4f}<extra></extra>'
            ))
        
        # Plot individual assets
        if individual_assets:
            risks = [data[0] for data in individual_assets.values()]
            returns = [data[1] for data in individual_assets.values()]
            names = list(individual_assets.keys())
            
            fig.add_trace(go.Scatter(
                x=risks,
                y=returns,
                mode='markers+text',
                text=names,
                textposition="top center",
                name='Individual Assets',
                marker=dict(size=12, color='red', opacity=0.7),
                hovertemplate='<b>%{text}</b><br>Risk: %{x:.4f}<br>Return: %{y:.4f}<extra></extra>'
            ))
        
        # Plot optimal portfolios
        if optimal_portfolios:
            for name, (risk, ret) in optimal_portfolios.items():
                fig.add_trace(go.Scatter(
                    x=[risk],
                    y=[ret],
                    mode='markers',
                    name=name,
                    marker=dict(size=15, symbol='star', line=dict(width=2, color='black')),
                    hovertemplate=f'<b>{name}</b><br>Risk: %{{x:.4f}}<br>Return: %{{y:.4f}}<extra></extra>'
                ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Risk (Volatility)",
            yaxis_title="Expected Return",
            template="plotly_white",
            showlegend=True
        )
        
        return fig
    
    def plot_interactive_weights_sunburst(self,
                                        portfolio_weights: Dict[str, np.ndarray],
                                        asset_names: List[str],
                                        title: str = "Portfolio Weights Sunburst") -> go.Figure:
        """Create interactive sunburst chart for portfolio weights."""
        # Prepare data for sunburst
        ids = []
        labels = []
        parents = []
        values = []
        
        # Root
        ids.append("Portfolio")
        labels.append("Portfolio")
        parents.append("")
        values.append(0)  # Will be calculated automatically
        
        for portfolio_name, weights in portfolio_weights.items():
            # Portfolio level
            portfolio_id = f"Portfolio - {portfolio_name}"
            ids.append(portfolio_id)
            labels.append(portfolio_name)
            parents.append("Portfolio")
            values.append(0)
            
            # Asset level
            for asset, weight in zip(asset_names, weights):
                if weight > 0.001:  # Only show significant weights
                    asset_id = f"{portfolio_id} - {asset}"
                    ids.append(asset_id)
                    labels.append(f"{asset}<br>{weight:.1%}")
                    parents.append(portfolio_id)
                    values.append(weight)
        
        fig = go.Figure(go.Sunburst(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            hovertemplate='<b>%{label}</b><br>Value: %{value:.3f}<extra></extra>',
            maxdepth=3
        ))
        
        fig.update_layout(title=title, template="plotly_white")
        
        return fig
    
    def plot_performance_dashboard(self,
                                 portfolio_returns: Dict[str, pd.Series],
                                 benchmark_return: Optional[pd.Series] = None,
                                 title: str = "Portfolio Performance Dashboard") -> go.Figure:
        """Create comprehensive performance dashboard."""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Cumulative Returns', 'Rolling Sharpe Ratio',
                           'Drawdown', 'Return Distribution'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        colors = px.colors.qualitative.Set1
        
        for i, (name, returns) in enumerate(portfolio_returns.items()):
            color = colors[i % len(colors)]
            
            # Cumulative returns
            cumulative = (1 + returns).cumprod()
            fig.add_trace(
                go.Scatter(x=cumulative.index, y=cumulative.values,
                          name=f'{name} Cumulative', line=dict(color=color)),
                row=1, col=1
            )
            
            # Rolling Sharpe ratio
            window = min(252, len(returns) // 4)
            rolling_sharpe = returns.rolling(window).mean() / returns.rolling(window).std() * np.sqrt(252)
            fig.add_trace(
                go.Scatter(x=rolling_sharpe.index, y=rolling_sharpe.values,
                          name=f'{name} Sharpe', line=dict(color=color)),
                row=1, col=2
            )
            
            # Drawdown
            rolling_max = cumulative.expanding().max()
            drawdown = (cumulative - rolling_max) / rolling_max * 100
            fig.add_trace(
                go.Scatter(x=drawdown.index, y=drawdown.values,
                          fill='tonexty', name=f'{name} Drawdown',
                          line=dict(color=color), fillcolor=f'rgba{color[3:-1]}, 0.3)'),
                row=2, col=1
            )
            
            # Return distribution
            fig.add_trace(
                go.Histogram(x=returns.values, name=f'{name} Returns',
                           opacity=0.7, nbinsx=30),
                row=2, col=2
            )
        
        # Add benchmark if provided
        if benchmark_return is not None:
            benchmark_cum = (1 + benchmark_return).cumprod()
            fig.add_trace(
                go.Scatter(x=benchmark_cum.index, y=benchmark_cum.values,
                          name='Benchmark', line=dict(color='black', dash='dash')),
                row=1, col=1
            )
        
        fig.update_layout(
            title=title,
            height=800,
            template="plotly_white",
            showlegend=True
        )
        
        return fig


def plot_portfolio_risk_metrics(portfolio_metrics: Dict[str, Dict[str, float]],
                               title: str = "Portfolio Risk Metrics") -> plt.Figure:
    """Plot comprehensive portfolio risk metrics comparison."""
    metrics_df = pd.DataFrame(portfolio_metrics).T
    
    # Select key metrics to plot
    key_metrics = ['volatility', 'sharpe_ratio', 'max_drawdown', 'var_95']
    available_metrics = [m for m in key_metrics if m in metrics_df.columns]
    
    n_metrics = len(available_metrics)
    n_cols = 2
    n_rows = (n_metrics + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(metrics_df.index)))
    
    for i, metric in enumerate(available_metrics):
        row, col = i // n_cols, i % n_cols
        ax = axes[row, col]
        
        values = metrics_df[metric].values
        portfolios = metrics_df.index
        
        bars = ax.bar(portfolios, values, color=colors, alpha=0.8)
        ax.set_title(f'{metric.replace("_", " ").title()}')
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{value:.3f}', ha='center', va='bottom')
    
    # Hide unused subplots
    for i in range(n_metrics, n_rows * n_cols):
        row, col = i // n_cols, i % n_cols
        axes[row, col].set_visible(False)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    return fig


def plot_weight_evolution(weight_history: pd.DataFrame,
                         title: str = "Portfolio Weight Evolution") -> plt.Figure:
    """Plot evolution of portfolio weights over time."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Stacked area plot
    ax.stackplot(weight_history.index, *weight_history.T.values,
                labels=weight_history.columns, alpha=0.7)
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Weight')
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig
