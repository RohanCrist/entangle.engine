"""Experiment and comparison report generation."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import json
from datetime import datetime

from ..plotters.comparison_plots import ComparisonPlotter, InteractiveComparisonPlotter
from ..plotters.quantum_plots import QuantumPlotter
from ...core.utils import timing_decorator

class ExperimentReport:
    """Comprehensive experiment and comparison report generator."""
    
    def __init__(self, output_dir: Optional[Path] = None):
        """Initialize experiment report generator."""
        self.output_dir = Path(output_dir) if output_dir else Path("experiment_reports")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.comparison_plotter = ComparisonPlotter()
        self.quantum_plotter = QuantumPlotter()
        
        # Report data storage
        self.report_data = {}
        self.figures = []
    
    @timing_decorator
    def generate_experiment_report(self,
                                 experiment_results: Dict[str, Any],
                                 title: str = "Quantum Finance Experiment Report",
                                 save_html: bool = True,
                                 save_pdf: bool = True) -> Dict[str, Any]:
        """
        Generate comprehensive experiment report.
        
        Args:
            experiment_results: Dictionary containing experiment results
            title: Report title
            save_html: Whether to save HTML report
            save_pdf: Whether to save PDF report
            
        Returns:
            Report metadata
        """
        self.report_data = {
            'title': title,
            'generation_date': datetime.now().isoformat(),
            'experiment_results': experiment_results
        }
        
        # Generate report sections
        self._generate_experiment_summary(experiment_results)
        self._generate_comparison_analysis(experiment_results)
        self._generate_performance_analysis(experiment_results)
        self._generate_quantum_advantage_analysis(experiment_results)
        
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
            'experiment_summary': self.report_data.get('experiment_summary', {}),
            'key_findings': self.report_data.get('key_findings', [])
        }
    
    def _generate_experiment_summary(self, experiment_results: Dict[str, Any]):
        """Generate experiment summary section."""
        summary = {
            'total_experiments': 0,
            'successful_experiments': 0,
            'methods_compared': set(),
            'datasets_analyzed': set(),
            'analysis_types': set()
        }
        
        # Extract experiment metadata
        for exp_name, exp_data in experiment_results.items():
            if isinstance(exp_data, dict):
                summary['total_experiments'] += 1
                
                if exp_data.get('success', False):
                    summary['successful_experiments'] += 1
                
                # Extract methods
                if 'comparison_report' in exp_data:
                    comp_report = exp_data['comparison_report']
                    if 'detailed_analysis' in comp_report:
                        detailed = comp_report['detailed_analysis']
                        
                        # Extract risk metrics methods
                        if 'risk_metrics' in detailed:
                            summary['methods_compared'].update(['Classical Risk', 'Quantum Risk'])
                        
                        # Extract portfolio methods  
                        if 'portfolio_optimization' in detailed:
                            summary['methods_compared'].update(['Classical Portfolio', 'Quantum Portfolio'])
                
                # Extract datasets (simplified - would depend on actual structure)
                if 'metadata' in exp_data:
                    metadata = exp_data['metadata']
                    if 'datasets' in metadata:
                        summary['datasets_analyzed'].update(metadata['datasets'])
                    if 'analysis_types' in metadata:
                        summary['analysis_types'].update(metadata['analysis_types'])
        
        # Convert sets to lists for JSON serialization
        summary['methods_compared'] = list(summary['methods_compared'])
        summary['datasets_analyzed'] = list(summary['datasets_analyzed'])
        summary['analysis_types'] = list(summary['analysis_types'])
        
        summary['success_rate'] = (summary['successful_experiments'] / 
                                 max(summary['total_experiments'], 1) * 100)
        
        self.report_data['experiment_summary'] = summary
    
    def _generate_comparison_analysis(self, experiment_results: Dict[str, Any]):
        """Generate comparison analysis section."""
        comparison_data = {
            'accuracy_comparison': {},
            'performance_comparison': {},
            'error_analysis': {}
        }
        
        # Extract comparison data from experiments
        for exp_name, exp_data in experiment_results.items():
            if isinstance(exp_data, dict) and 'comparison_report' in exp_data:
                comp_report = exp_data['comparison_report']
                
                # Extract accuracy data
                if 'detailed_analysis' in comp_report:
                    detailed = comp_report['detailed_analysis']
                    
                    # Risk metrics comparison
                    if 'risk_metrics' in detailed:
                        risk_comp = detailed['risk_metrics']
                        
                        # Extract VaR comparison data
                        if 'var' in risk_comp:
                            var_comp = risk_comp['var']
                            comparison_data['accuracy_comparison'][f'{exp_name}_var'] = {
                                'classical_accuracy': self._extract_classical_accuracy(var_comp),
                                'quantum_accuracy': self._extract_quantum_accuracy(var_comp)
                            }
                    
                    # Performance metrics
                    if 'performance_metrics' in detailed:
                        perf_metrics = detailed['performance_metrics']
                        comparison_data['performance_comparison'][exp_name] = {
                            'classical_execution_time': perf_metrics.get('execution_times', {}).get('classical_time', 0),
                            'quantum_execution_time': perf_metrics.get('execution_times', {}).get('quantum_time', 0),
                            'classical_accuracy': perf_metrics.get('accuracy', {}).get('average_accuracy', 0),
                            'quantum_accuracy': perf_metrics.get('accuracy', {}).get('competitive_percentage', 0)
                        }
        
        # Generate comparison plots
        if comparison_data['accuracy_comparison']:
            fig = self.comparison_plotter.plot_accuracy_comparison(
                comparison_data['accuracy_comparison'],
                "Classical vs Quantum Accuracy Comparison"
            )
            self.figures.append(('accuracy_comparison', fig))
            plt.close()
        
        if comparison_data['performance_comparison']:
            fig = self.comparison_plotter.plot_performance_comparison(
                comparison_data['performance_comparison'],
                "Performance Comparison Analysis"
            )
            self.figures.append(('performance_comparison', fig))
            plt.close()
        
        self.report_data['comparison_analysis'] = comparison_data
    
    def _generate_performance_analysis(self, experiment_results: Dict[str, Any]):
        """Generate performance analysis section."""
        performance_data = {
            'execution_times': {'classical': [], 'quantum': []},
            'accuracy_scores': {'classical': [], 'quantum': []},
            'success_rates': {'classical': [], 'quantum': []},
            'quantum_advantage_instances': 0,
            'total_comparisons': 0
        }
        
        # Extract performance data
        for exp_name, exp_data in experiment_results.items():
            if isinstance(exp_data, dict) and exp_data.get('success', False):
                performance_data['total_comparisons'] += 1
                
                # Extract execution times
                if 'execution_time' in exp_data:
                    # This might be total time; try to extract classical/quantum breakdown
                    exec_time = exp_data['execution_time']
                    # Simplified assumption - split equally
                    performance_data['execution_times']['classical'].append(exec_time / 2)
                    performance_data['execution_times']['quantum'].append(exec_time / 2)
                
                # Check for quantum advantage
                if 'comparison_report' in exp_data:
                    comp_report = exp_data['comparison_report']
                    if 'executive_summary' in comp_report:
                        summary = comp_report['executive_summary']
                        overall = summary.get('overall', '').lower()
                        
                        if ('quantum advantage' in overall or 
                            'quantum methods are competitive' in overall):
                            performance_data['quantum_advantage_instances'] += 1
        
        # Calculate quantum advantage rate
        if performance_data['total_comparisons'] > 0:
            performance_data['quantum_advantage_rate'] = (
                performance_data['quantum_advantage_instances'] / 
                performance_data['total_comparisons'] * 100
            )
        else:
            performance_data['quantum_advantage_rate'] = 0
        
        # Generate performance visualizations
        if performance_data['execution_times']['classical']:
            # Scalability analysis (simplified)
            problem_sizes = list(range(1, len(performance_data['execution_times']['classical']) + 1))
            scalability_data = {
                'problem_sizes': problem_sizes,
                'execution_times': {
                    'classical': performance_data['execution_times']['classical'],
                    'quantum': performance_data['execution_times']['quantum']
                }
            }
            
            fig = self.comparison_plotter.plot_scalability_analysis(
                scalability_data, "Scalability Analysis"
            )
            self.figures.append(('scalability_analysis', fig))
            plt.close()
        
        self.report_data['performance_analysis'] = performance_data
    
    def _generate_quantum_advantage_analysis(self, experiment_results: Dict[str, Any]):
        """Generate quantum advantage analysis section."""
        advantage_data = {
            'advantage_by_method': {},
            'advantage_by_problem_size': {},
            'advantage_summary': {}
        }
        
        # Analyze quantum advantage patterns
        method_advantages = {}
        problem_size_advantages = {}
        
        for exp_name, exp_data in experiment_results.items():
            if isinstance(exp_data, dict) and exp_data.get('success', False):
                has_advantage = False
                
                if 'comparison_report' in exp_data:
                    comp_report = exp_data['comparison_report']
                    if 'executive_summary' in comp_report:
                        summary = comp_report['executive_summary']
                        overall = summary.get('overall', '').lower()
                        
                        if ('quantum advantage' in overall or 
                            'quantum methods are competitive' in overall):
                            has_advantage = True
                
                # Categorize by method (simplified)
                method = 'risk' if 'risk' in exp_name.lower() else 'portfolio'
                if method not in method_advantages:
                    method_advantages[method] = {'advantage': 0, 'total': 0}
                
                method_advantages[method]['total'] += 1
                if has_advantage:
                    method_advantages[method]['advantage'] += 1
        
        # Calculate advantage rates by method
        for method, data in method_advantages.items():
            if data['total'] > 0:
                advantage_data['advantage_by_method'][method] = {
                    'advantage_rate': data['advantage'] / data['total'] * 100,
                    'total_experiments': data['total'],
                    'advantage_count': data['advantage']
                }
        
        # Overall advantage summary
        total_experiments = sum(data['total'] for data in method_advantages.values())
        total_advantages = sum(data['advantage'] for data in method_advantages.values())
        
        advantage_data['advantage_summary'] = {
            'total_experiments': total_experiments,
            'quantum_advantages': total_advantages,
            'overall_advantage_rate': (total_advantages / max(total_experiments, 1) * 100),
            'recommendation': self._generate_quantum_recommendation(total_advantages, total_experiments)
        }
        
        self.report_data['quantum_advantage_analysis'] = advantage_data
        
        # Generate key findings
        self._generate_key_findings()
    
    def _generate_key_findings(self):
        """Generate key findings from the analysis."""
        findings = []
        
        # Experiment summary findings
        if 'experiment_summary' in self.report_data:
            summary = self.report_data['experiment_summary']
            findings.append(f"Conducted {summary['total_experiments']} experiments with "
                          f"{summary['success_rate']:.1f}% success rate")
            
            if summary['methods_compared']:
                findings.append(f"Compared {len(summary['methods_compared'])} different methods: "
                              f"{', '.join(summary['methods_compared'])}")
        
        # Performance findings
        if 'performance_analysis' in self.report_data:
            perf = self.report_data['performance_analysis']
            if perf.get('quantum_advantage_rate', 0) > 50:
                findings.append(f"Quantum methods showed advantage in "
                              f"{perf['quantum_advantage_rate']:.1f}% of experiments")
            elif perf.get('quantum_advantage_rate', 0) > 25:
                findings.append(f"Quantum methods showed competitive performance in "
                              f"{perf['quantum_advantage_rate']:.1f}% of experiments")
            else:
                findings.append("Classical methods generally outperformed quantum approaches "
                              "in current experiments")
        
        # Quantum advantage findings
        if 'quantum_advantage_analysis' in self.report_data:
            qa = self.report_data['quantum_advantage_analysis']
            advantage_summary = qa.get('advantage_summary', {})
            
            if advantage_summary.get('overall_advantage_rate', 0) > 30:
                findings.append("Quantum computing shows significant promise for financial applications")
            elif advantage_summary.get('overall_advantage_rate', 0) > 10:
                findings.append("Quantum computing shows moderate potential for specific financial use cases")
            else:
                findings.append("Quantum approaches require further development for practical financial applications")
        
        self.report_data['key_findings'] = findings
    
    def _extract_classical_accuracy(self, comparison_data: Any) -> float:
        """Extract classical accuracy from comparison data."""
        # Simplified extraction - would depend on actual data structure
        if isinstance(comparison_data, dict):
            for key, value in comparison_data.items():
                if isinstance(value, dict) and 'classical_result' in value:
                    return 0.8  # Placeholder
        return 0.7  # Default placeholder
    
    def _extract_quantum_accuracy(self, comparison_data: Any) -> float:
        """Extract quantum accuracy from comparison data."""
        # Simplified extraction - would depend on actual data structure
        if isinstance(comparison_data, dict):
            for key, value in comparison_data.items():
                if isinstance(value, dict) and 'quantum_result' in value:
                    return 0.75  # Placeholder
        return 0.65  # Default placeholder
    
    def _generate_quantum_recommendation(self, advantages: int, total: int) -> str:
        """Generate quantum computing recommendation."""
        if total == 0:
            return "Insufficient data for recommendation"
        
        rate = advantages / total * 100
        
        if rate > 70:
            return "Strong recommendation for quantum computing adoption in finance"
        elif rate > 50:
            return "Moderate recommendation for quantum computing in specific financial applications"
        elif rate > 25:
            return "Consider quantum computing for research and development in finance"
        else:
            return "Focus on classical methods while monitoring quantum computing developments"
    
    def _save_html_report(self) -> Path:
        """Save HTML report."""
        html_content = self._generate_html_content()
        
        html_file = self.output_dir / f"experiment_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        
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
                .figure {{ text-align: center; margin: 30px 0; }}
                .figure img {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
                .highlight {{ background-color: #e8f4fd; padding: 15px; border-left: 5px solid #2196F3; }}
                .finding {{ background-color: #fff3cd; padding: 10px; margin: 10px 0; border-left: 3px solid #ffc107; }}
                .recommendation {{ background-color: #d4edda; padding: 15px; border-left: 5px solid #28a745; }}
            </style>
        </head>
        <body>
            <div class="header">
                <h1>{self.report_data['title']}</h1>
                <p><strong>Generated:</strong> {self.report_data['generation_date']}</p>
            </div>
            
            <div class="section">
                <h2>Executive Summary</h2>
                {self._generate_executive_summary_html()}
            </div>
            
            <div class="section">
                <h2>Experiment Overview</h2>
                {self._generate_experiment_overview_html()}
            </div>
            
            <div class="section">
                <h2>Quantum Advantage Analysis</h2>
                {self._generate_quantum_advantage_html()}
            </div>
            
            <div class="section">
                <h2>Key Findings</h2>
                {self._generate_key_findings_html()}
            </div>
            
            <div class="section">
                <h2>Visualizations</h2>
                {self._generate_figure_html()}
            </div>
            
            <div class="section">
                <h2>Recommendations</h2>
                {self._generate_recommendations_html()}
            </div>
        </body>
        </html>
        """
        
        return html
    
    def _generate_executive_summary_html(self) -> str:
        """Generate executive summary HTML."""
        if 'quantum_advantage_analysis' not in self.report_data:
            return "<p>No quantum advantage analysis available.</p>"
        
        qa = self.report_data['quantum_advantage_analysis']
        advantage_summary = qa.get('advantage_summary', {})
        
        html = f"""
        <div class="highlight">
            <h3>Quantum Computing Assessment Results</h3>
            <ul>
                <li><strong>Total Experiments:</strong> {advantage_summary.get('total_experiments', 0)}</li>
                <li><strong>Quantum Advantages Observed:</strong> {advantage_summary.get('quantum_advantages', 0)}</li>
                <li><strong>Overall Advantage Rate:</strong> {advantage_summary.get('overall_advantage_rate', 0):.1f}%</li>
                <li><strong>Recommendation:</strong> {advantage_summary.get('recommendation', 'No recommendation available')}</li>
            </ul>
        </div>
        """
        
        return html
    
    def _generate_experiment_overview_html(self) -> str:
        """Generate experiment overview HTML."""
        if 'experiment_summary' not in self.report_data:
            return "<p>No experiment summary available.</p>"
        
        summary = self.report_data['experiment_summary']
        
        html = f"""
        <table class="metrics-table">
            <tr><th>Metric</th><th>Value</th></tr>
            <tr><td>Total Experiments</td><td>{summary.get('total_experiments', 0)}</td></tr>
            <tr><td>Successful Experiments</td><td>{summary.get('successful_experiments', 0)}</td></tr>
            <tr><td>Success Rate</td><td>{summary.get('success_rate', 0):.1f}%</td></tr>
            <tr><td>Methods Compared</td><td>{', '.join(summary.get('methods_compared', []))}</td></tr>
            <tr><td>Analysis Types</td><td>{', '.join(summary.get('analysis_types', []))}</td></tr>
        </table>
        """
        
        return html
    
    def _generate_quantum_advantage_html(self) -> str:
        """Generate quantum advantage analysis HTML."""
        if 'quantum_advantage_analysis' not in self.report_data:
            return "<p>No quantum advantage analysis available.</p>"
        
        qa = self.report_data['quantum_advantage_analysis']
        
        html = "<h3>Quantum Advantage by Method</h3>"
        
        if 'advantage_by_method' in qa and qa['advantage_by_method']:
            html += '<table class="metrics-table">'
            html += '<tr><th>Method</th><th>Advantage Rate</th><th>Experiments</th><th>Advantages</th></tr>'
            
            for method, data in qa['advantage_by_method'].items():
                html += f"""
                <tr>
                    <td>{method.title()}</td>
                    <td>{data['advantage_rate']:.1f}%</td>
                    <td>{data['total_experiments']}</td>
                    <td>{data['advantage_count']}</td>
                </tr>
                """
            
            html += '</table>'
        else:
            html += "<p>No method-specific quantum advantage data available.</p>"
        
        return html
    
    def _generate_key_findings_html(self) -> str:
        """Generate key findings HTML."""
        if 'key_findings' not in self.report_data:
            return "<p>No key findings available.</p>"
        
        findings = self.report_data['key_findings']
        
        html = ""
        for finding in findings:
            html += f'<div class="finding">{finding}</div>'
        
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
    
    def _generate_recommendations_html(self) -> str:
        """Generate recommendations HTML."""
        if 'quantum_advantage_analysis' not in self.report_data:
            return "<p>No recommendations available.</p>"
        
        qa = self.report_data['quantum_advantage_analysis']
        advantage_summary = qa.get('advantage_summary', {})
        recommendation = advantage_summary.get('recommendation', '')
        
        html = f'<div class="recommendation"><h3>Primary Recommendation</h3><p>{recommendation}</p></div>'
        
        # Additional recommendations based on analysis
        additional_recommendations = []
        
        if advantage_summary.get('overall_advantage_rate', 0) > 30:
            additional_recommendations.append("Consider pilot implementation of quantum algorithms for financial risk analysis")
            additional_recommendations.append("Invest in quantum computing research and development capabilities")
        elif advantage_summary.get('overall_advantage_rate', 0) > 10:
            additional_recommendations.append("Continue monitoring quantum computing developments in finance")
            additional_recommendations.append("Consider partnerships with quantum computing providers")
        else:
            additional_recommendations.append("Focus on improving classical algorithms while tracking quantum progress")
            additional_recommendations.append("Evaluate quantum computing readiness annually")
        
        if additional_recommendations:
            html += '<h3>Additional Recommendations</h3><ul>'
            for rec in additional_recommendations:
                html += f'<li>{rec}</li>'
            html += '</ul>'
        
        return html
    
    def _save_pdf_report(self) -> Optional[Path]:
        """Save PDF report."""
        try:
            from weasyprint import HTML
            
            html_content = self._generate_html_content()
            pdf_file = self.output_dir / f"experiment_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            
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
        json_file = self.output_dir / f"experiment_report_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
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


def generate_experiment_report(experiment_results: Dict[str, Any],
                             title: str = "Quantum Finance Experiment Report",
                             output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """
    Convenience function to generate experiment report.
    
    Args:
        experiment_results: Experiment results data
        title: Report title
        output_dir: Output directory
        
    Returns:
        Report metadata
    """
    report_generator = ExperimentReport(output_dir)
    return report_generator.generate_experiment_report(experiment_results, title)
