"""Risk analysis report generation."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import json
from datetime import datetime

from ..plotters.risk_plots import RiskPlotter, InteractiveRiskPlotter
from ...core.types import Returns
from ...core.utils import timing_decorator

class RiskReport:
    """Comprehensive risk analysis report generator."""
    
    def __init__(self, output_dir: Optional[Path] = None):
        """Initialize risk report generator."""
        self.output_dir = Path(output_dir) if output_dir else Path("risk_reports")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.risk_plotter = RiskPlotter()
        self.interactive_plotter = InteractiveRiskPlotter()
        
        # Report data storage
        self.report_data = {}
        self.figures = []
        
    @timing_decorator
    def generate_comprehensive_report(self,
                                    returns: Returns,
                                    risk_metrics: Dict[str, Any],
                                    title: str = "Risk Analysis Report",
                                    save_html: bool = True,
                                    save_pdf: bool = True) -> Dict[str, Any]:
        """
        Generate comprehensive risk analysis report.
        
        Args:
            returns: Return data
            risk_metrics: Dictionary containing risk analysis results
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
            'risk_metrics': risk_metrics
        }
        
        # Generate report sections
        self._generate_summary_section(returns, risk_metrics)
        self._generate_var_analysis_section(returns, risk_metrics)
        self._generate_drawdown_analysis_section(returns)
        self._generate_correlation_analysis_section(returns)
        self._generate_tail_risk_section(returns)
        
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
            'summary_statistics': self.report_data.get('summary_statistics', {})
        }
    
    def _generate_summary_section(self, returns: Returns, risk_metrics: Dict[str, Any]):
        """Generate executive summary section."""
        summary_stats = {}
        
        for asset in returns.columns:
            asset_returns = returns[asset].dropna()
            
            stats = {
                'mean_return': float(asset_returns.mean()),
                'volatility': float(asset_returns.std()),
                'sharpe_ratio': float(asset_returns.mean() / asset_returns.std() * np.sqrt(252)),
                'skewness': float(asset_returns.skew()),
                'kurtosis': float(asset_returns.kurtosis()),
                'min_return': float(asset_returns.min()),
                'max_return': float(asset_returns.max())
            }
            
            # Add VaR metrics if available
            if 'var_estimates' in risk_metrics and asset in risk_metrics['var_estimates']:
                var_data = risk_metrics['var_estimates'][asset]
                if isinstance(var_data, dict):
                    for var_key, var_value in var_data.items():
                        if isinstance(var_value, (int, float)):
                            stats[var_key] = float(var_value)
            
            summary_stats[asset] = stats
        
        self.report_data['summary_statistics'] = summary_stats
        
        # Create summary visualization
        if len(returns.columns) > 1:
            # Risk-return scatter plot
            fig = plt.figure(figsize=(12, 8))
            
            mean_returns = [stats['mean_return'] * 252 for stats in summary_stats.values()]
            volatilities = [stats['volatility'] * np.sqrt(252) for stats in summary_stats.values()]
            
            plt.scatter(volatilities, mean_returns, s=100, alpha=0.7)
            
            for i, asset in enumerate(returns.columns):
                plt.annotate(asset, (volatilities[i], mean_returns[i]),
                           xytext=(5, 5), textcoords='offset points')
            
            plt.xlabel('Annualized Volatility')
            plt.ylabel('Annualized Return')
            plt.title('Risk-Return Profile')
            plt.grid(True, alpha=0.3)
            
            self.figures.append(('summary_risk_return', fig))
            plt.close()
    
    def _generate_var_analysis_section(self, returns: Returns, risk_metrics: Dict[str, Any]):
        """Generate VaR analysis section."""
        if 'var_estimates' not in risk_metrics:
            return
        
        var_data = risk_metrics['var_estimates']
        
        # VaR comparison plot
        fig = self.risk_plotter.plot_var_confidence_intervals(
            var_data, "Value at Risk Analysis"
        )
        self.figures.append(('var_analysis', fig))
        plt.close()
        
        # VaR evolution over time (if time series data available)
        if isinstance(var_data, dict) and any(isinstance(v, pd.Series) for v in var_data.values()):
            var_series = {k: v for k, v in var_data.items() if isinstance(v, pd.Series)}
            fig = self.risk_plotter.plot_var_evolution(var_series, title="VaR Evolution Over Time")
            self.figures.append(('var_evolution', fig))
            plt.close()
    
    def _generate_drawdown_analysis_section(self, returns: Returns):
        """Generate drawdown analysis section."""
        # Generate drawdown plots for each asset
        for asset in returns.columns:
            asset_returns = returns[asset].dropna()
            
            fig = self.risk_plotter.plot_drawdown_analysis(
                asset_returns, f"Drawdown Analysis - {asset}"
            )
            self.figures.append((f'drawdown_{asset}', fig))
            plt.close()
    
    def _generate_correlation_analysis_section(self, returns: Returns):
        """Generate correlation analysis section."""
        if len(returns.columns) > 1:
            correlation_matrix = returns.corr()
            
            fig = self.risk_plotter.plot_correlation_heatmap(
                correlation_matrix, "Asset Correlation Matrix"
            )
            self.figures.append(('correlation_heatmap', fig))
            plt.close()
            
            # Store correlation statistics
            corr_values = correlation_matrix.values[np.triu_indices_from(correlation_matrix.values, k=1)]
            self.report_data['correlation_statistics'] = {
                'mean_correlation': float(np.mean(corr_values)),
                'max_correlation': float(np.max(corr_values)),
                'min_correlation': float(np.min(corr_values)),
                'correlation_std': float(np.std(corr_values))
            }
    
    def _generate_tail_risk_section(self, returns: Returns):
        """Generate tail risk analysis section."""
        for asset in returns.columns:
            asset_returns = returns[asset].dropna()
            
            # Tail risk distribution
            fig = self.risk_plotter.plot_tail_risk_distribution(
                asset_returns, title=f"Tail Risk Analysis - {asset}"
            )
            self.figures.append((f'tail_risk_{asset}', fig))
            plt.close()
            
            # Extreme value analysis
            fig = self.risk_plotter.plot_extreme_value_analysis(
                asset_returns, title=f"Extreme Value Analysis - {asset}"
            )
            self.figures.append((f'extreme_value_{asset}', fig))
            plt.close()
    
    def _save_html_report(self) -> Path:
        """Save HTML report."""
        html_content = self._generate_html_content()
        
        html_file = self.output_dir / f"risk_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        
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
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                .section {{ margin: 30px 0; }}
                .metrics-table {{ border-collapse: collapse; width: 100%; }}
                .metrics-table th, .metrics-table td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                .metrics-table th {{ background-color: #f2f2f2; }}
                .figure {{ text-align: center; margin: 20px 0; }}
                .figure img {{ max-width: 100%; height: auto; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>{self.report_data['title']}</h1>
                <p><strong>Generated:</strong> {self.report_data['generation_date']}</p>
                <p><strong>Data Period:</strong> {self.report_data['data_period']['start']} to {self.report_data['data_period']['end']}</p>
                <p><strong>Assets:</strong> {', '.join(self.report_data['assets'])}</p>
            </div>
            
            <div class="section">
                <h2>Executive Summary</h2>
                {self._generate_summary_table()}
            </div>
            
            <div class="section">
                <h2>Risk Analysis Visualizations</h2>
                {self._generate_figure_html()}
            </div>
            
            <div class="section">
                <h2>Key Findings</h2>
                {self._generate_key_findings()}
            </div>
        </body>
        </html>
        """
        
        return html
    
    def _generate_summary_table(self) -> str:
        """Generate HTML summary statistics table."""
        if 'summary_statistics' not in self.report_data:
            return "<p>No summary statistics available.</p>"
        
        stats = self.report_data['summary_statistics']
        
        html = '<table class="metrics-table"><tr><th>Asset</th>'
        
        # Get all metric names
        all_metrics = set()
        for asset_stats in stats.values():
            all_metrics.update(asset_stats.keys())
        
        metrics = sorted(list(all_metrics))
        
        for metric in metrics:
            html += f'<th>{metric.replace("_", " ").title()}</th>'
        html += '</tr>'
        
        for asset, asset_stats in stats.items():
            html += f'<tr><td><strong>{asset}</strong></td>'
            for metric in metrics:
                value = asset_stats.get(metric, 'N/A')
                if isinstance(value, float):
                    html += f'<td>{value:.4f}</td>'
                else:
                    html += f'<td>{value}</td>'
            html += '</tr>'
        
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
    
    def _generate_key_findings(self) -> str:
        """Generate key findings section."""
        findings = []
        
        if 'summary_statistics' in self.report_data:
            stats = self.report_data['summary_statistics']
            
            # Find highest/lowest risk assets
            volatilities = {asset: data.get('volatility', 0) for asset, data in stats.items()}
            if volatilities:
                highest_risk = max(volatilities.keys(), key=lambda x: volatilities[x])
                lowest_risk = min(volatilities.keys(), key=lambda x: volatilities[x])
                
                findings.append(f"<li><strong>Highest Risk Asset:</strong> {highest_risk} "
                              f"(Volatility: {volatilities[highest_risk]:.4f})</li>")
                findings.append(f"<li><strong>Lowest Risk Asset:</strong> {lowest_risk} "
                              f"(Volatility: {volatilities[lowest_risk]:.4f})</li>")
            
            # Best/worst Sharpe ratios
            sharpe_ratios = {asset: data.get('sharpe_ratio', 0) for asset, data in stats.items()}
            if sharpe_ratios:
                best_sharpe = max(sharpe_ratios.keys(), key=lambda x: sharpe_ratios[x])
                worst_sharpe = min(sharpe_ratios.keys(), key=lambda x: sharpe_ratios[x])
                
                findings.append(f"<li><strong>Best Risk-Adjusted Return:</strong> {best_sharpe} "
                              f"(Sharpe: {sharpe_ratios[best_sharpe]:.4f})</li>")
                findings.append(f"<li><strong>Worst Risk-Adjusted Return:</strong> {worst_sharpe} "
                              f"(Sharpe: {sharpe_ratios[worst_sharpe]:.4f})</li>")
        
        if 'correlation_statistics' in self.report_data:
            corr_stats = self.report_data['correlation_statistics']
            findings.append(f"<li><strong>Average Correlation:</strong> "
                          f"{corr_stats['mean_correlation']:.4f}</li>")
            findings.append(f"<li><strong>Correlation Range:</strong> "
                          f"{corr_stats['min_correlation']:.4f} to {corr_stats['max_correlation']:.4f}</li>")
        
        if not findings:
            findings.append("<li>No specific findings available.</li>")
        
        return f"<ul>{''.join(findings)}</ul>"
    
    def _save_pdf_report(self) -> Optional[Path]:
        """Save PDF report (requires additional dependencies)."""
        try:
            from weasyprint import HTML, CSS
            
            html_content = self._generate_html_content()
            pdf_file = self.output_dir / f"risk_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            
            HTML(string=html_content).write_pdf(pdf_file)
            return pdf_file
            
        except ImportError:
            print("Warning: PDF generation requires 'weasyprint' package. Install with: pip install weasyprint")
            return None
        except Exception as e:
            print(f"Warning: PDF generation failed: {e}")
            return None
    
    def _save_json_data(self) -> Path:
        """Save report data as JSON."""
        json_file = self.output_dir / f"risk_report_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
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


def generate_risk_report(returns: Returns,
                        risk_metrics: Dict[str, Any],
                        title: str = "Risk Analysis Report",
                        output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Convenience function to generate risk report.
    
    Args:
        returns: Return data
        risk_metrics: Risk analysis results
        title: Report title
        output_dir: Output directory
        
    Returns:
        Report metadata
    """
    report_generator = RiskReport(output_dir)
    return report_generator.generate_comprehensive_report(returns, risk_metrics, title)


def create_executive_summary(risk_metrics: Dict[str, Any],
                           assets: List[str]) -> Dict[str, Any]:
    """Create executive summary from risk metrics."""
    summary = {
        'total_assets': len(assets),
        'analysis_date': datetime.now().isoformat(),
        'key_metrics': {}
    }
    
    # Extract key metrics
    if 'var_estimates' in risk_metrics:
        var_data = risk_metrics['var_estimates']
        summary['key_metrics']['var_95'] = {}
        
        for asset in assets:
            if asset in var_data:
                asset_var = var_data[asset]
                if isinstance(asset_var, dict) and 'var_95_historical' in asset_var:
                    summary['key_metrics']['var_95'][asset] = asset_var['var_95_historical']
    
    if 'drawdown_stats' in risk_metrics:
        dd_stats = risk_metrics['drawdown_stats']
        summary['key_metrics']['max_drawdown'] = {}
        
        for asset in assets:
            if hasattr(dd_stats, 'loc') and asset in dd_stats.index:
                summary['key_metrics']['max_drawdown'][asset] = float(dd_stats.loc[asset, 'max_drawdown'])
    
    return summary
