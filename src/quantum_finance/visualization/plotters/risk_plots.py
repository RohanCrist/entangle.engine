"""Risk analysis visualization plots."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Any, Union
import warnings

from ...core.types import Returns, Prices
from ...core.exceptions import InvalidParameterError

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class RiskPlotter:
    """Risk analysis plotting utilities."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8), style: str = 'seaborn'):
        """Initialize risk plotter."""
        self.figsize = figsize
        self.style = style
        plt.style.use(style)
    
    def plot_var_evolution(self, 
                          var_data: Dict[str, pd.Series],
                          confidence_levels: List[float] = None,
                          title: str = "Value at Risk Evolution") -> plt.Figure:
        """
        Plot VaR evolution over time.
        
        Args:
            var_data: Dictionary mapping confidence levels to VaR time series
            confidence_levels: Confidence levels to plot
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        if confidence_levels is None:
            confidence_levels = [0.95, 0.99]
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        for conf_level in confidence_levels:
            conf_key = f'var_{int(conf_level*100)}'
            if conf_key in var_data:
                var_series = var_data[conf_key]
                ax.plot(var_series.index, var_series.values, 
                       label=f'VaR {conf_level*100}%', linewidth=2)
        
        ax.set_xlabel('Date')
        ax.set_ylabel('VaR')
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Format x-axis if datetime
        if hasattr(var_series, 'index') and hasattr(var_series.index, 'to_pydatetime'):
            fig.autofmt_xdate()
        
        plt.tight_layout()
        return fig
    
    def plot_risk_decomposition(self,
                              risk_contributions: Dict[str, float],
                              title: str = "Risk Contribution by Asset") -> plt.Figure:
        """Plot risk contribution decomposition."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        assets = list(risk_contributions.keys())
        contributions = list(risk_contributions.values())
        
        # Bar chart
        bars = ax1.bar(assets, contributions, color=plt.cm.Set3(np.linspace(0, 1, len(assets))))
        ax1.set_xlabel('Assets')
        ax1.set_ylabel('Risk Contribution')
        ax1.set_title('Risk Contributions')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, contrib in zip(bars, contributions):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{contrib:.3f}', ha='center', va='bottom')
        
        # Pie chart
        ax2.pie(contributions, labels=assets, autopct='%1.1f%%',
                colors=plt.cm.Set3(np.linspace(0, 1, len(assets))))
        ax2.set_title('Risk Contribution Distribution')
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_drawdown_analysis(self,
                              returns: pd.Series,
                              title: str = "Drawdown Analysis") -> plt.Figure:
        """Plot drawdown analysis."""
        # Calculate cumulative returns and drawdown
        cumulative = (1 + returns).cumprod()
        rolling_max = cumulative.expanding().max()
        drawdown = (cumulative - rolling_max) / rolling_max * 100
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(self.figsize[0], self.figsize[1]*1.2))
        
        # Cumulative returns
        ax1.plot(cumulative.index, cumulative.values, color='blue', linewidth=2)
        ax1.plot(rolling_max.index, rolling_max.values, color='red', 
                linestyle='--', alpha=0.7, label='Peak')
        ax1.set_ylabel('Cumulative Return')
        ax1.set_title('Cumulative Returns vs Peak')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Drawdown
        ax2.fill_between(drawdown.index, drawdown.values, 0, 
                        color='red', alpha=0.3)
        ax2.plot(drawdown.index, drawdown.values, color='red', linewidth=1)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Drawdown (%)')
        ax2.set_title(f'Drawdown (Max: {drawdown.min():.2f}%)')
        ax2.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_tail_risk_distribution(self,
                                   returns: pd.Series,
                                   var_threshold: float = 0.05,
                                   title: str = "Tail Risk Distribution") -> plt.Figure:
        """Plot tail risk distribution analysis."""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Return distribution
        ax1.hist(returns, bins=50, alpha=0.7, density=True, color='skyblue', edgecolor='black')
        ax1.axvline(returns.quantile(var_threshold), color='red', linestyle='--', 
                   label=f'{(1-var_threshold)*100}% VaR')
        ax1.set_xlabel('Returns')
        ax1.set_ylabel('Density')
        ax1.set_title('Return Distribution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(returns, dist="norm", plot=ax2)
        ax2.set_title('Q-Q Plot (Normal)')
        ax2.grid(True, alpha=0.3)
        
        # Box plot
        ax3.boxplot(returns, vert=True)
        ax3.set_ylabel('Returns')
        ax3.set_title('Box Plot')
        ax3.grid(True, alpha=0.3)
        
        # Tail analysis
        tail_returns = returns[returns <= returns.quantile(var_threshold)]
        if len(tail_returns) > 0:
            ax4.hist(tail_returns, bins=20, alpha=0.7, color='red', edgecolor='black')
            ax4.set_xlabel('Tail Returns')
            ax4.set_ylabel('Frequency')
            ax4.set_title(f'Tail Distribution (Bottom {var_threshold*100}%)')
            ax4.grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig
    
    def plot_correlation_heatmap(self,
                               correlation_matrix: pd.DataFrame,
                               title: str = "Asset Correlation Heatmap") -> plt.Figure:
        """Plot correlation heatmap."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Create heatmap
        sns.heatmap(correlation_matrix, annot=True, cmap='RdBu_r', center=0,
                   square=True, fmt='.2f', cbar_kws={'label': 'Correlation'})
        
        ax.set_title(title)
        plt.tight_layout()
        return fig
    
    def plot_risk_metrics_comparison(self,
                                   metrics_data: Dict[str, Dict[str, float]],
                                   title: str = "Risk Metrics Comparison") -> plt.Figure:
        """Plot comparison of risk metrics across assets/methods."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        # Convert to DataFrame for easier plotting
        df = pd.DataFrame(metrics_data).T
        
        metrics_to_plot = ['VaR_95', 'CVaR_95', 'Volatility', 'Max_Drawdown']
        available_metrics = [m for m in metrics_to_plot if m in df.columns]
        
        for i, metric in enumerate(available_metrics[:4]):
            if i < len(axes):
                df[metric].plot(kind='bar', ax=axes[i])
                axes[i].set_title(f'{metric} by Asset')
                axes[i].set_ylabel(metric)
                axes[i].tick_params(axis='x', rotation=45)
                axes[i].grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(len(available_metrics), len(axes)):
            axes[i].set_visible(False)
        
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        return fig


class InteractiveRiskPlotter:
    """Interactive risk plots using Plotly."""
    
    def plot_interactive_var(self,
                           var_data: Dict[str, pd.Series],
                           confidence_levels: List[float] = None,
                           title: str = "Interactive VaR Evolution") -> go.Figure:
        """Create interactive VaR plot."""
        if confidence_levels is None:
            confidence_levels = [0.95, 0.99]
        
        fig = go.Figure()
        
        colors = px.colors.qualitative.Set1
        
        for i, conf_level in enumerate(confidence_levels):
            conf_key = f'var_{int(conf_level*100)}'
            if conf_key in var_data:
                var_series = var_data[conf_key]
                
                fig.add_trace(go.Scatter(
                    x=var_series.index,
                    y=var_series.values,
                    mode='lines',
                    name=f'VaR {conf_level*100}%',
                    line=dict(color=colors[i % len(colors)], width=2),
                    hovertemplate='<b>%{fullData.name}</b><br>' +
                                 'Date: %{x}<br>' +
                                 'VaR: %{y:.4f}<br>' +
                                 '<extra></extra>'
                ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="VaR",
            hovermode='x unified',
            showlegend=True,
            template="plotly_white"
        )
        
        return fig
    
    def plot_interactive_drawdown(self,
                                returns: pd.Series,
                                title: str = "Interactive Drawdown Analysis") -> go.Figure:
        """Create interactive drawdown plot."""
        # Calculate cumulative returns and drawdown
        cumulative = (1 + returns).cumprod()
        rolling_max = cumulative.expanding().max()
        drawdown = (cumulative - rolling_max) / rolling_max * 100
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Cumulative Returns', 'Drawdown'),
            vertical_spacing=0.08
        )
        
        # Cumulative returns
        fig.add_trace(
            go.Scatter(
                x=cumulative.index,
                y=cumulative.values,
                mode='lines',
                name='Cumulative Return',
                line=dict(color='blue', width=2)
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=rolling_max.index,
                y=rolling_max.values,
                mode='lines',
                name='Peak',
                line=dict(color='red', width=2, dash='dash')
            ),
            row=1, col=1
        )
        
        # Drawdown
        fig.add_trace(
            go.Scatter(
                x=drawdown.index,
                y=drawdown.values,
                mode='lines',
                fill='tonexty',
                name='Drawdown',
                line=dict(color='red'),
                fillcolor='rgba(255, 0, 0, 0.3)'
            ),
            row=2, col=1
        )
        
        # Add zero line for drawdown
        fig.add_hline(y=0, line_dash="dash", line_color="black", 
                     opacity=0.5, row=2, col=1)
        
        fig.update_layout(
            title=title,
            height=600,
            showlegend=True,
            template="plotly_white"
        )
        
        fig.update_xaxes(title_text="Date", row=2, col=1)
        fig.update_yaxes(title_text="Cumulative Return", row=1, col=1)
        fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
        
        return fig
    
    def plot_risk_surface(self,
                         risk_data: pd.DataFrame,
                         x_col: str,
                         y_col: str,
                         z_col: str,
                         title: str = "Risk Surface") -> go.Figure:
        """Create 3D risk surface plot."""
        fig = go.Figure(data=[go.Surface(
            x=risk_data[x_col].values,
            y=risk_data[y_col].values,
            z=risk_data[z_col].values.reshape(-1, 1),
            colorscale='Viridis'
        )])
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title=x_col,
                yaxis_title=y_col,
                zaxis_title=z_col
            ),
            template="plotly_white"
        )
        
        return fig


def plot_var_confidence_intervals(var_estimates: Dict[str, Dict[str, float]],
                                 title: str = "VaR Confidence Intervals") -> plt.Figure:
    """Plot VaR estimates with confidence intervals."""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    assets = list(var_estimates.keys())
    x_pos = np.arange(len(assets))
    
    # Get VaR values and confidence intervals
    var_values = []
    lower_bounds = []
    upper_bounds = []
    
    for asset in assets:
        var_data = var_estimates[asset]
        var_val = var_data.get('estimate', 0)
        ci_width = var_data.get('confidence_interval_width', 0)
        
        var_values.append(var_val)
        lower_bounds.append(var_val - ci_width/2)
        upper_bounds.append(var_val + ci_width/2)
    
    # Plot bars with error bars
    bars = ax.bar(x_pos, var_values, yerr=[np.array(var_values) - np.array(lower_bounds),
                                          np.array(upper_bounds) - np.array(var_values)],
                 capsize=5, alpha=0.7, color='steelblue')
    
    ax.set_xlabel('Assets')
    ax.set_ylabel('VaR')
    ax.set_title(title)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(assets, rotation=45)
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, var_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
               f'{value:.4f}', ha='center', va='bottom')
    
    plt.tight_layout()
    return fig


def plot_risk_factor_analysis(factor_loadings: pd.DataFrame,
                             factor_names: List[str],
                             title: str = "Risk Factor Analysis") -> plt.Figure:
    """Plot risk factor loadings."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Create heatmap of factor loadings
    sns.heatmap(factor_loadings, annot=True, cmap='RdBu_r', center=0,
               fmt='.3f', square=False, cbar_kws={'label': 'Factor Loading'})
    
    ax.set_title(title)
    ax.set_xlabel('Risk Factors')
    ax.set_ylabel('Assets')
    
    plt.tight_layout()
    return fig


def plot_extreme_value_analysis(returns: pd.Series,
                               block_size: int = 252,
                               title: str = "Extreme Value Analysis") -> plt.Figure:
    """Plot extreme value analysis."""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Block maxima
    n_blocks = len(returns) // block_size
    block_maxima = []
    
    for i in range(n_blocks):
        start_idx = i * block_size
        end_idx = min((i + 1) * block_size, len(returns))
        block_data = returns.iloc[start_idx:end_idx]
        block_maxima.append(block_data.min())  # Using min for losses (negative returns)
    
    block_maxima = pd.Series(block_maxima)
    
    # Plot 1: Block maxima time series
    ax1.plot(block_maxima.index, block_maxima.values, 'o-', color='red')
    ax1.set_title('Block Minima (Extreme Losses)')
    ax1.set_xlabel('Block')
    ax1.set_ylabel('Minimum Return')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Distribution of block maxima
    ax2.hist(block_maxima, bins=20, alpha=0.7, color='red', edgecolor='black')
    ax2.set_title('Distribution of Block Minima')
    ax2.set_xlabel('Minimum Return')
    ax2.set_ylabel('Frequency')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Threshold exceedances
    threshold = returns.quantile(0.05)  # 5% threshold
    exceedances = returns[returns < threshold]
    
    ax3.scatter(range(len(exceedances)), exceedances.values, alpha=0.6, color='orange')
    ax3.axhline(y=threshold, color='red', linestyle='--', label=f'Threshold: {threshold:.4f}')
    ax3.set_title('Threshold Exceedances')
    ax3.set_xlabel('Observation')
    ax3.set_ylabel('Return')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Exceedance distribution
    if len(exceedances) > 0:
        ax4.hist(exceedances, bins=15, alpha=0.7, color='orange', edgecolor='black')
        ax4.set_title('Exceedance Distribution')
        ax4.set_xlabel('Exceedance')
        ax4.set_ylabel('Frequency')
        ax4.grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    return fig
