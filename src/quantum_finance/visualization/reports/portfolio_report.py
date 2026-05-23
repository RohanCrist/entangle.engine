"""Portfolio optimization report generation."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import json
from datetime import datetime

from ..plotters.portfolio_plots import PortfolioPlotter, InteractivePortfolioPlotter
from ...core.types import Returns, Weights
from ...core.utils import timing_decorator

class PortfolioReport:
    """Comprehensive portfolio optimization report generator."""
    
    def __init__(self, output_dir: Optional[Path] = None):
        """Initialize portfolio report generator."""
        self.output_dir = Path(output_dir) if output_dir else Path("portfolio_reports")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.portfolio_plotter = PortfolioPlotter()
        self.interactive_plotter = InteractivePortfolioPlotter()
        
        # Report data storage
        self.report_data = {}
        self.figures = []
    
    @timing_decorator
    def generate_comprehensive_report(self,
                                    returns: Returns,
                                    portfolio_results: Dict[str, Any],
                                    title: str = "Portfolio Optimization Report",
                                    save_html: bool = True,
                                    save_pdf: bool = True) -> Dict[str, Any]:
        """
        Generate comprehensive portfolio optimization report.
        
        Args:
            returns: Return data
            portfolio_results: Dictionary containing portfolio optimization results
            title: Report title
            save_html: Whether to save HTML report
            save_pdf: Whether to save PDF report
            
        Returns:
            Report metadata
        """
        self.report_data = {
            'title': title,
            'generation_date': datetime.now().isoformat(),
            'data_period': {
                'start': returns.index.min().isoformat(),
                'end': returns.index.max().isoformat(),
                'observations': len(returns)
            },
            'assets': list(returns.columns),
            'portfolio_results': portfolio_results
        }
        
        # Generate report sections
        self._generate_portfolio_summary(returns, portfolio_results)
        self._generate_efficient_frontier_section(portfolio_results)
        self._generate_weight_analysis_section(portfolio_results)
        self._generate_performance_analysis_section(returns, portfolio_results)
        self._generate_risk_analysis_section(portfolio_results)
        
        # Save report
        report_files = {}
        if save_html:
            html_file = self._save_html_report()
            report_files['html'] = html_file
        
        if save_pdf:
            pdf_file = self._save_pdf_report()
            report_files['pdf'] = pdf_file
        
        # Save raw data
        json_file = self._save_json_data()
        report_files['json'] = json_file
        
        return {
            'report_title': title,
            'generation_date': self.report_data['generation_date'],
            'output_files': report_files,
            'portfolio_summary': self.report_data.get('portfolio_summary', {}),
            'best_portfolio': self.report_data.get('best_portfolio', {})
        }
    
    def _generate_portfolio_summary(self, returns: Returns, portfolio_results: Dict[str, Any]):
        """Generate portfolio summary section."""
        summary = {}
        
        # Individual asset statistics
        asset_stats = {}
        for asset in returns.columns:
            asset_returns = returns[asset].dropna()
            asset_stats[asset] = {
                'mean_return': float(asset_returns.mean() * 252),  # Annualized
                'volatility': float(asset_returns.std() * np.sqrt(252)),  # Annualized
                'sharpe_ratio': float(asset_returns.mean() / asset_returns.std() * np.sqrt(252)),
                'min_return': float(asset_returns.min()),
                'max_return': float(asset_returns.max())
            }
        
        summary['asset_statistics'] = asset_stats
        
        # Portfolio comparison summary
        if 'portfolio_comparison' in portfolio_results:
            portfolio_comp = portfolio_results['portfolio_comparison']
            
            portfolio_metrics = {}
            best_sharpe = -float('inf')
            best_portfolio = None
            
            for portfolio_name, portfolio_data in portfolio_comp.items():
                if isinstance(portfolio_data, dict) and 'metrics' in portfolio_data:
                    metrics = portfolio_data['metrics']
                    
                    portfolio_metrics[portfolio_name] = {
                        'expected_return': metrics.get('expected_return', 0),
                        'expected_risk': metrics.get('expected_risk', 0),
                        'expected_sharpe': metrics.get('expected_sharpe', 0),
                        'weights': portfolio_data.get('weights', [])
                    }
                    
                    # Track best Sharpe ratio portfolio
                    if metrics.get('expected_sharpe', -float('inf')) > best_sharpe:
                        best_sharpe = metrics['expected_sharpe']
                        best_portfolio = portfolio_name
            
            summary['portfolio_metrics'] = portfolio_metrics
            summary['best_portfolio'] = best_portfolio
            
            # Store best portfolio info
            if best_portfolio and best_portfolio in portfolio_metrics:
                self.report_data['best_portfolio'] = {
                    'name': best_portfolio,
                    'metrics': portfolio_metrics[best_portfolio]
                }
        
        self.report_data['portfolio_summary'] = summary
    
    def _generate_efficient_frontier_section(self, portfolio_results: Dict[str, Any]):
        """Generate efficient frontier analysis section."""
        if 'mv_results' in portfolio_results:
            mv_results = portfolio_results['mv_results']
            
            if mv_results.get('optimization_success', False):
                # Extract efficient frontier data
                efficient_frontier = mv_results.get('efficient_frontier', {})
                
                # Individual assets for comparison
                individual_assets = None
                if 'portfolio_summary' in self.report_data:
                    asset_stats = self.report_data['portfolio_summary']['asset_statistics']
                    individual_assets = {
                        asset: (stats['volatility'], stats['mean_return'])
                        for asset, stats in asset_stats.items()
                    }
                
                # Optimal portfolios
                optimal_portfolios = {}
                if 'max_sharpe_weights' in mv_results:
                    # Calculate metrics for max Sharpe portfolio
                    weights = mv_results['max_sharpe_weights']
                    if individual_assets:
                        returns_array = np.array([data[1] for data in individual_assets.values()])
                        risks_array = np.array([data[0] for data in individual_assets.values()])
                        
                        portfolio_return = np.dot(weights, returns_array)
                        # Simplified risk calculation (assumes no correlation)
                        portfolio_risk = np.sqrt(np.dot(weights**2, risks_array**2))
                        
                        optimal_portfolios['Max Sharpe'] = (portfolio_risk, portfolio_return)
                
                if 'min_variance_weights' in mv_results:
                    weights = mv_results['min_variance_weights']
                    if individual_assets:
                        returns_array = np.array([data[1] for data in individual_assets.values()])
                        risks_array = np.array([data[0] for data in individual_assets.values()])
                        
                        portfolio_return = np.dot(weights, returns_array)
                        portfolio_risk = np.sqrt(np.dot(weights**2, risks_array**2))
                        
                        optimal_portfolios['Min Variance'] = (portfolio_risk, portfolio_return)
                
                # Generate efficient frontier plot
                if efficient_frontier:
                    fig = self.portfolio_plotter.plot_efficient_frontier(
                        efficient_frontier,
                        individual_assets,
                        optimal_portfolios,
                        "Efficient Frontier Analysis"
                    )
                    self.figures.append(('efficient_frontier', fig))
                    plt.close()
    
    def _generate_weight_analysis_section(self, portfolio_results: Dict[str, Any]):
        """Generate portfolio weight analysis section."""
        portfolio_weights = {}
        
        # Extract weights from different optimization methods
        if 'mv_results' in portfolio_results:
            mv_results = portfolio_results['mv_results']
            if mv_results.get('optimization_success', False):
                if 'max_sharpe_weights' in mv_results:
                    portfolio_weights['Max Sharpe'] = mv_results['max_sharpe_weights']
                if 'min_variance_weights' in mv_results:
                    portfolio_weights['Min Variance'] = mv_results['min_variance_weights']
        
        if 'rp_results' in portfolio_results:
            rp_results = portfolio_results['rp_results']
            if rp_results.get('optimization_success', False):
                if 'risk_parity_weights' in rp_results:
                    portfolio_weights['Risk Parity'] = rp_results['risk_parity_weights']
        
        if 'bl_results' in portfolio_results:
            bl_results = portfolio_results['bl_results']
            if bl_results.get('optimization_success', False):
                if 'bl_weights' in bl_results:
                    portfolio_weights['Black-Litterman'] = bl_results['bl_weights']
        
        # Equal weight benchmark
        if self.report_data['assets']:
            n_assets = len(self.report_data['assets'])
            portfolio_weights['Equal Weight'] = np.ones(n_assets) / n_assets
        
        if portfolio_weights:
            asset_names = self.report_data['assets']
            
            # Portfolio weights pie charts
            fig = self.portfolio_plotter.plot_portfolio_weights(
                portfolio_weights, asset_names, "Portfolio Allocation Comparison"
            )
            self.figures.append(('portfolio_weights_pie', fig))
            plt.close()
            
            # Portfolio weights bar chart
            fig = self.portfolio_plotter.plot_weight_bars(
                portfolio_weights, asset_names, "Portfolio Weights Comparison"
            )
            self.figures.append(('portfolio_weights_bar', fig))
            plt.close()
    
    def _generate_performance_analysis_section(self, returns: Returns, portfolio_results: Dict[str, Any]):
        """Generate performance analysis section."""
        # Calculate portfolio returns for each strategy
        portfolio_returns = {}
        
        if 'portfolio_comparison' in portfolio_results:
            portfolio_comp = portfolio_results['portfolio_comparison']
            
            for portfolio_name, portfolio_data in portfolio_comp.items():
                if isinstance(portfolio_data, dict) and 'weights' in portfolio_data:
                    weights = portfolio_data['weights']
                    if len(weights) == len(returns.columns):
                        # Calculate portfolio returns
                        portfolio_ret = (returns * weights).sum(axis=1)
                        portfolio_returns[portfolio_name] = portfolio_ret
        
        if portfolio_returns:
            # Performance comparison plot
            fig = self.portfolio_plotter.plot_portfolio_performance(
                portfolio_returns, title="Portfolio Performance Comparison"
            )
            self.figures.append(('portfolio_performance', fig))
            plt.close()
            
            # Risk-return scatter
            portfolio_metrics = {}
            for name, ret_series in portfolio_returns.items():
                portfolio_metrics[name] = {
                    'return': float(ret_series.mean() * 252),
                    'risk': float(ret_series.std() * np.sqrt(252)),
                    'sharpe_ratio': float(ret_series.mean() / ret_series.std() * np.sqrt(252))
                }
            
            fig = self.portfolio_plotter.plot_risk_return_scatter(
                portfolio_metrics, "Risk-Return Analysis"
            )
            self.figures.append(('risk_return_scatter', fig))
            plt.close()
    
    def _generate_risk_analysis_section(self, portfolio_results: Dict[str, Any]):
        """Generate risk analysis section."""
        # Risk contribution analysis
        if 'rp_results' in portfolio_results:
            rp_results = portfolio_results['rp_results']
            
            if (rp_results.get('optimization_success', False) and 
                'risk_contributions' in rp_results):
                
                risk_contributions = rp_results['risk_contributions']
                asset_names = self.report_data['assets']
                
                if len(risk_contributions) == len(asset_names):
                    risk_contrib_dict = dict(zip(asset_names, risk_contributions))
                    total_risk = sum(risk_contributions)
                    
                    fig = self.portfolio_plotter.plot_risk_contribution_waterfall(
                        risk_contrib_dict, total_risk, "Risk Contribution Analysis"
                    )
                    self.figures.append(('risk_contribution', fig))
                    plt.close()
        
        # Portfolio risk metrics comparison
        if 'portfolio_comparison' in portfolio_results:
            portfolio_comp = portfolio_results['portfolio_comparison']
            
            risk_metrics = {}
            for portfolio_name, portfolio_data in portfolio_comp.items():
                if isinstance(portfolio_data, dict) and 'metrics' in portfolio_data:
                    metrics = portfolio_data['metrics']
                    risk_metrics[portfolio_name] = {
                        'volatility': metrics.get('expected_risk', 0),
                        'sharpe_ratio': metrics.get('expected_sharpe', 0),
                        'return': metrics.get('expected_return', 0)
                    }
            
            if risk_metrics:
                from ..plotters.portfolio_plots import plot_portfolio_risk_metrics
                fig = plot_portfolio_risk_metrics(risk_metrics, "Portfolio Risk Metrics")
                self.figures.append(('portfolio_risk_metrics', fig))
                plt.close()
    
    def _save_html_report(self) -> Path:
        """Save HTML report."""
        html_content = self._generate_html_content()
        
        html_file = self.output_dir / f"portfolio_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        
        with open(html_file, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        return html_file
    
    def _generate_html_content(self) -> str:
        """Generate HTML report content."""
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>{self.report_data['title']}</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; margin-bottom: 30px; }}
                .section {{ margin: 30px 0; }}
                .metrics-table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
                .metrics-table th, .metrics-table td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
                .metrics-table th {{ background-color: #f2f2f2; font-weight: bold; }}
                .metrics-table tr:nth-child(even) {{ background-color: #f9f9f9; }}
                .figure {{ text-align: center; margin: 30px 0; }}
                .figure img {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
                .highlight {{ background-color: #ffffcc; padding: 15px; border-left: 5px solid #ffcc00; }}
                .recommendation {{ background-color: #e8f5e8; padding: 15px; border-left: 5px solid #4CAF50; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>{self.report_data['title']}</h1>
                <p><strong>Generated:</strong> {self.report_data['generation_date']}</p>
                <p><strong>Data Period:</strong> {self.report_data['data_period']['start']} to {self.report_data['data_period']['end']}</p>
                <p><strong>Assets Analyzed:</strong> {', '.join(self.report_data['assets'])}</p>
                <p><strong>Total Observations:</strong> {self.report_data['data_period']['observations']}</p>
            </div>
            
            <div class="section">
                <h2>Executive Summary</h2>
                {self._generate_executive_summary_html()}
            </div>
            
            <div class="section">
                <h2>Asset Statistics</h2>
                {self._generate_asset_statistics_table()}
            </div>
            
            <div class="section">
                <h2>Portfolio Comparison</h2>
                {self._generate_portfolio_comparison_table()}
            </div>
            
            <div class="section">
                <h2>Optimization Results</h2>
                {self._generate_figure_html()}
            </div>
            
            <div class="section">
                <h2>Recommendations</h2>
                {self._generate_recommendations()}
            </div>
        </body>
        </html>
        """
        
        return html
    
    def _generate_executive_summary_html(self) -> str:
        """Generate executive summary HTML."""
        if 'best_portfolio' not in self.report_data:
            return "<p>No portfolio optimization results available.</p>"
        
        best_portfolio = self.report_data['best_portfolio']
        
        html = f"""
        <div class="highlight">
            <h3>Best Performing Strategy: {best_portfolio['name']}</h3>
            <ul>
                <li><strong>Expected Annual Return:</strong> {best_portfolio['metrics']['expected_return']:.2%}</li>
                <li><strong>Expected Annual Volatility:</strong> {best_portfolio['metrics']['expected_risk']:.2%}</li>
                <li><strong>Sharpe Ratio:</strong> {best_portfolio['metrics']['expected_sharpe']:.3f}</li>
            </ul>
        </div>
        """
        
        return html
    
    def _generate_asset_statistics_table(self) -> str:
        """Generate asset statistics table HTML."""
        if 'portfolio_summary' not in self.report_data:
            return "<p>No asset statistics available.</p>"
        
        asset_stats = self.report_data['portfolio_summary']['asset_statistics']
        
        html = '<table class="metrics-table">'
        html += '<tr><th>Asset</th><th>Annual Return</th><th>Annual Volatility</th><th>Sharpe Ratio</th><th>Min Return</th><th>Max Return</th></tr>'
        
        for asset, stats in asset_stats.items():
            html += f"""
            <tr>
                <td><strong>{asset}</strong></td>
                <td>{stats['mean_return']:.2%}</td>
                <td>{stats['volatility']:.2%}</td>
                <td>{stats['sharpe_ratio']:.3f}</td>
                <td>{stats['min_return']:.2%}</td>
                <td>{stats['max_return']:.2%}</td>
            </tr>
            """
        
        html += '</table>'
        return html
    
    def _generate_portfolio_comparison_table(self) -> str:
        """Generate portfolio comparison table HTML."""
        if ('portfolio_summary' not in self.report_data or 
            'portfolio_metrics' not in self.report_data['portfolio_summary']):
            return "<p>No portfolio comparison data available.</p>"
        
        portfolio_metrics = self.report_data['portfolio_summary']['portfolio_metrics']
        
        html = '<table class="metrics-table">'
        html += '<tr><th>Strategy</th><th>Expected Return</th><th>Expected Risk</th><th>Sharpe Ratio</th><th>Top Holdings</th></tr>'
        
        for portfolio_name, metrics in portfolio_metrics.items():
            # Get top 3 holdings
            weights = metrics.get('weights', [])
            if len(weights) == len(self.report_data['assets']):
                top_holdings = []
                sorted_weights = sorted(zip(self.report_data['assets'], weights), 
                                      key=lambda x: x[1], reverse=True)[:3]
                for asset, weight in sorted_weights:
                    if weight > 0.001:  # Only show significant holdings
                        top_holdings.append(f"{asset} ({weight:.1%})")
                top_holdings_str = ", ".join(top_holdings)
            else:
                top_holdings_str = "N/A"
            
            html += f"""
            <tr>
                <td><strong>{portfolio_name}</strong></td>
                <td>{metrics['expected_return']:.2%}</td>
                <td>{metrics['expected_risk']:.2%}</td>
                <td>{metrics['expected_sharpe']:.3f}</td>
                <td>{top_holdings_str}</td>
            </tr>
            """
        
        html += '</table>'
        return html
    
    def _generate_figure_html(self) -> str:
        """Generate HTML for figures."""
        html = ""
        
        for fig_name, fig in self.figures:
            # Save figure as image
            img_path = self.output_dir / f"{fig_name}.png"
            fig.savefig(img_path, dpi=150, bbox_inches='tight')
            
            html += f"""
            <div class="figure">
                <h3>{fig_name.replace('_', ' ').title()}</h3>
                <img src="{img_path.name}" alt="{fig_name}">
            </div>
            """
        
        return html
    
    def _generate_recommendations(self) -> str:
        """Generate recommendations HTML."""
        recommendations = []
        
        if 'best_portfolio' in self.report_data:
            best_portfolio = self.report_data['best_portfolio']
            
            if best_portfolio['metrics']['expected_sharpe'] > 1.0:
                recommendations.append("The optimal portfolio shows strong risk-adjusted returns with a Sharpe ratio above 1.0.")
            elif best_portfolio['metrics']['expected_sharpe'] > 0.5:
                recommendations.append("The optimal portfolio shows reasonable risk-adjusted returns.")
            else:
                recommendations.append("Consider reviewing the investment universe or constraints, as current optimal portfolio shows low risk-adjusted returns.")
            
            if best_portfolio['metrics']['expected_risk'] > 0.2:
                recommendations.append("The optimal portfolio has high volatility. Consider risk management strategies.")
            
            recommendations.append(f"Consider implementing the {best_portfolio['name']} strategy for optimal risk-adjusted returns.")
        
        if 'portfolio_summary' in self.report_data:
            asset_stats = self.report_data['portfolio_summary']['asset_statistics']
            
            # Find assets with negative Sharpe ratios
            negative_sharpe_assets = [asset for asset, stats in asset_stats.items() 
                                    if stats['sharpe_ratio'] < 0]
            
            if negative_sharpe_assets:
                recommendations.append(f"Consider excluding assets with negative Sharpe ratios: {', '.join(negative_sharpe_assets)}")
            
            # Find highly volatile assets
            high_vol_assets = [asset for asset, stats in asset_stats.items() 
                             if stats['volatility'] > 0.3]
            
            if high_vol_assets:
                recommendations.append(f"Monitor high-volatility assets closely: {', '.join(high_vol_assets)}")
        
        if not recommendations:
            recommendations.append("No specific recommendations available based on current analysis.")
        
        html = '<div class="recommendation"><ul>'
        for rec in recommendations:
            html += f'<li>{rec}</li>'
        html += '</ul></div>'
        
        return html
    
    def _save_pdf_report(self) -> Optional[Path]:
        """Save PDF report."""
        try:
            from weasyprint import HTML
            
            html_content = self._generate_html_content()
            pdf_file = self.output_dir / f"portfolio_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            
            HTML(string=html_content).write_pdf(pdf_file)
            return pdf_file
            
        except ImportError:
            print("Warning: PDF generation requires 'weasyprint' package.")
            return None
        except Exception as e:
            print(f"Warning: PDF generation failed: {e}")
            return None
    
    def _save_json_data(self) -> Path:
        """Save report data as JSON."""
        json_file = self.output_dir / f"portfolio_report_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        # Convert any non-serializable data
        serializable_data = self._make_serializable(self.report_data)
        
        with open(json_file, 'w') as f:
            json.dump(serializable_data, f, indent=2, default=str)
        
        return json_file
    
    def _make_serializable(self, data: Any) -> Any:
        """Make data JSON serializable."""
        if isinstance(data, dict):
            return {k: self._make_serializable(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._make_serializable(item) for item in data]
        elif isinstance(data, (np.integer, np.floating)):
            return float(data)
        elif isinstance(data, np.ndarray):
            return data.tolist()
        elif isinstance(data, pd.Series):
            return data.to_dict()
        elif isinstance(data, pd.DataFrame):
            return data.to_dict('records')
        else:
            return data


def generate_portfolio_report(returns: Returns,
                            portfolio_results: Dict[str, Any],
                            title: str = "Portfolio Optimization Report",
                            output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Convenience function to generate portfolio report.
    
    Args:
        returns: Return data
        portfolio_results: Portfolio optimization results
        title: Report title
        output_dir: Output directory
        
    Returns:
        Report metadata
    """
    report_generator = PortfolioReport(output_dir)
    return report_generator.generate_comprehensive_report(returns, portfolio_results, title)
