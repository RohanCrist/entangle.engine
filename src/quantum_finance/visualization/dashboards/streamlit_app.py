"""Streamlit dashboard for quantum finance analysis."""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import io
import sys
from pathlib import Path

# Add the project root to the path
project_root = Path(__file__).parent.parent.parent.parent.parent
sys.path.append(str(project_root))

try:
    from src.quantum_finance.pipelines.classical_pipeline import run_classical_analysis
    from src.quantum_finance.pipelines.quantum_pipeline import run_quantum_analysis
    from src.quantum_finance.pipelines.comparison_pipeline import run_comparison_analysis
    from src.quantum_finance.visualization.plotters.risk_plots import InteractiveRiskPlotter
    from src.quantum_finance.visualization.plotters.portfolio_plots import InteractivePortfolioPlotter
    from src.quantum_finance.visualization.plotters.comparison_plots import InteractiveComparisonPlotter
    from src.quantum_finance.visualization.reports.risk_report import generate_risk_report
    from src.quantum_finance.visualization.reports.portfolio_report import generate_portfolio_report
    IMPORTS_AVAILABLE = True
except ImportError as e:
    st.error(f"Import error: {e}")
    IMPORTS_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="Quantum Finance Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .sidebar .sidebar-content {
        background-color: #262730;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main dashboard application."""
    
    # Header
    st.markdown('<h1 class="main-header">🔬 Quantum Finance Dashboard</h1>', unsafe_allow_html=True)
    
    if not IMPORTS_AVAILABLE:
        st.error("Required modules not available. Please check installation.")
        return
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/200x100/1f77b4/white?text=Quantum+Finance", 
                 caption="Quantum Finance Engine")
        
        st.markdown("### Navigation")
        page = st.selectbox(
            "Select Analysis Type",
            ["Overview", "Data Upload", "Risk Analysis", "Portfolio Optimization", 
             "Quantum vs Classical", "Experiment Runner", "Reports"]
        )
        
        st.markdown("### Settings")
        analysis_mode = st.selectbox("Analysis Mode", ["Classical", "Quantum", "Both"])
        
        if analysis_mode in ["Quantum", "Both"]:
            num_qubits = st.slider("Number of Qubits", 2, 8, 4)
            shots = st.selectbox("Number of Shots", [500, 1000, 2000, 5000], index=1)
            mitigation = st.checkbox("Error Mitigation", value=True)
        
        confidence_levels = st.multiselect(
            "Confidence Levels", 
            [0.90, 0.95, 0.99], 
            default=[0.95, 0.99]
        )
    
    # Main content
    if page == "Overview":
        show_overview()
    elif page == "Data Upload":
        show_data_upload()
    elif page == "Risk Analysis":
        show_risk_analysis()
    elif page == "Portfolio Optimization":
        show_portfolio_optimization()
    elif page == "Quantum vs Classical":
        show_quantum_classical_comparison()
    elif page == "Experiment Runner":
        show_experiment_runner()
    elif page == "Reports":
        show_reports()

def show_overview():
    """Show dashboard overview."""
    st.markdown('<h2 class="section-header">📊 Dashboard Overview</h2>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            label="Analysis Types",
            value="4",
            delta="Risk, Portfolio, Quantum, Classical"
        )
    
    with col2:
        st.metric(
            label="Quantum Algorithms",
            value="6",
            delta="VQE, QAOA, AE, Grover"
        )
    
    with col3:
        st.metric(
            label="Error Mitigation",
            value="3",
            delta="ZNE, Readout, Symmetry"
        )
    
    with col4:
        st.metric(
            label="Visualization Types",
            value="20+",
            delta="Static & Interactive"
        )
    
    # Features overview
    st.markdown("### 🚀 Key Features")
    
    features_col1, features_col2 = st.columns(2)
    
    with features_col1:
        st.markdown("""
        **Classical Finance Analysis:**
        - Risk metrics (VaR, CVaR, drawdown)
        - Portfolio optimization (Markowitz, Risk Parity)
        - Performance attribution
        - Correlation analysis
        
        **Quantum Computing:**
        - Quantum risk estimation
        - Variational portfolio optimization
        - Amplitude estimation for tail risk
        - Quantum Monte Carlo methods
        """)
    
    with features_col2:
        st.markdown("""
        **Comparison & Benchmarking:**
        - Classical vs Quantum performance
        - Accuracy and speed comparisons
        - Quantum advantage analysis
        - Scalability studies
        
        **Advanced Features:**
        - Error mitigation techniques
        - Batch processing capabilities
        - Comprehensive reporting
        - Interactive visualizations
        """)
    
    # Quick start guide
    st.markdown("### 🎯 Quick Start Guide")
    
    with st.expander("How to get started"):
        st.markdown("""
        1. **Upload Data**: Go to 'Data Upload' and load your financial data (CSV format)
        2. **Choose Analysis**: Select from Risk Analysis or Portfolio Optimization
        3. **Configure Settings**: Set quantum parameters (qubits, shots) if using quantum methods
        4. **Run Analysis**: Execute classical, quantum, or comparison analysis
        5. **View Results**: Explore interactive plots and detailed metrics
        6. **Generate Reports**: Create comprehensive PDF/HTML reports
        """)

def show_data_upload():
    """Show data upload interface."""
    st.markdown('<h2 class="section-header">📁 Data Upload & Management</h2>', unsafe_allow_html=True)
    
    upload_method = st.radio("Data Source", ["Upload File", "Use Sample Data", "Market Data API"])
    
    if upload_method == "Upload File":
        uploaded_file = st.file_uploader(
            "Choose a CSV file", 
            type="csv",
            help="Upload a CSV file with date index and asset return columns"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file, index_col=0, parse_dates=True)
                st.success(f"Data uploaded successfully! Shape: {df.shape}")
                
                # Store in session state
                st.session_state['data'] = df
                
                # Data preview
                st.markdown("### Data Preview")
                st.dataframe(df.head())
                
                # Data info
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Dataset Info:**")
                    st.write(f"- Rows: {len(df)}")
                    st.write(f"- Columns: {len(df.columns)}")
                    st.write(f"- Date range: {df.index.min()} to {df.index.max()}")
                
                with col2:
                    st.markdown("**Data Quality:**")
                    missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
                    st.write("Missing data percentage:")
                    st.write(missing_pct.to_dict())
                
            except Exception as e:
                st.error(f"Error loading data: {e}")
    
    elif upload_method == "Use Sample Data":
        st.markdown("### Generate Sample Data")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            n_assets = st.number_input("Number of Assets", 2, 10, 5)
        with col2:
            n_days = st.number_input("Number of Days", 100, 2000, 500)
        with col3:
            random_seed = st.number_input("Random Seed", 0, 100, 42)
        
        if st.button("Generate Sample Data"):
            # Generate sample return data
            np.random.seed(random_seed)
            dates = pd.date_range(end=datetime.now(), periods=n_days, freq='D')
            
            asset_names = [f"Asset_{i+1}" for i in range(n_assets)]
            
            # Generate correlated returns
            mean_returns = np.random.uniform(-0.001, 0.002, n_assets)
            volatilities = np.random.uniform(0.01, 0.03, n_assets)
            
            correlation_matrix = np.random.uniform(-0.5, 0.8, (n_assets, n_assets))
            correlation_matrix = (correlation_matrix + correlation_matrix.T) / 2
            np.fill_diagonal(correlation_matrix, 1.0)
            
            cov_matrix = np.outer(volatilities, volatilities) * correlation_matrix
            
            returns = np.random.multivariate_normal(mean_returns, cov_matrix, n_days)
            
            df = pd.DataFrame(returns, index=dates, columns=asset_names)
            
            st.session_state['data'] = df
            st.success("Sample data generated successfully!")
            st.dataframe(df.head())
    
    elif upload_method == "Market Data API":
        st.markdown("### Market Data Integration")
        st.info("Market data API integration would be implemented here")
        st.markdown("**Supported APIs:**")
        st.write("- Yahoo Finance")
        st.write("- Alpha Vantage") 
        st.write("- Quandl")
        st.write("- Bloomberg API")

def show_risk_analysis():
    """Show risk analysis interface."""
    st.markdown('<h2 class="section-header">⚠️ Risk Analysis</h2>', unsafe_allow_html=True)
    
    if 'data' not in st.session_state:
        st.warning("Please upload data first in the 'Data Upload' section.")
        return
    
    data = st.session_state['data']
    
    # Analysis configuration
    col1, col2 = st.columns(2)
    
    with col1:
        selected_assets = st.multiselect(
            "Select Assets", 
            data.columns.tolist(), 
            default=data.columns.tolist()[:3]
        )
    
    with col2:
        analysis_methods = st.multiselect(
            "Analysis Methods",
            ["VaR", "CVaR", "Drawdown", "Tail Risk", "Correlation"],
            default=["VaR", "CVaR", "Drawdown"]
        )
    
    if not selected_assets:
        st.warning("Please select at least one asset.")
        return
    
    if st.button("Run Risk Analysis", type="primary"):
        with st.spinner("Running risk analysis..."):
            try:
                # Prepare data
                analysis_data = data[selected_assets].dropna()
                
                # Run classical analysis
                result = run_classical_analysis(
                    analysis_data, 
                    analysis_type="risk",
                    confidence_levels=st.session_state.get('confidence_levels', [0.95])
                )
                
                if result.success:
                    st.success("Risk analysis completed successfully!")
                    
                    # Display results
                    display_risk_results(result.results, analysis_data)
                else:
                    st.error("Risk analysis failed!")
                    st.write(result.errors)
            
            except Exception as e:
                st.error(f"Error in risk analysis: {e}")

def display_risk_results(results, data):
    """Display risk analysis results."""
    
    # Risk metrics table
    if 'basic_stats' in results:
        st.markdown("### 📈 Basic Statistics")
        basic_stats = pd.DataFrame(results['basic_stats']).T
        st.dataframe(basic_stats.round(4))
    
    # VaR results
    if 'var_estimates' in results:
        st.markdown("### 💰 Value at Risk (VaR)")
        
        var_data = results['var_estimates']
        
        # Create VaR comparison chart
        if isinstance(var_data, dict):
            var_df = pd.DataFrame(var_data).T
            
            fig = go.Figure()
            
            for col in var_df.columns:
                if 'historical' in col:
                    confidence = col.split('_')[1]
                    fig.add_trace(go.Bar(
                        name=f"{confidence}% VaR",
                        x=var_df.index,
                        y=var_df[col].abs(),
                        text=[f"{val:.4f}" for val in var_df[col].abs()],
                        textposition='auto'
                    ))
            
            fig.update_layout(
                title="Value at Risk by Asset",
                xaxis_title="Assets",
                yaxis_title="VaR (Absolute Value)",
                barmode='group'
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    # Drawdown analysis
    if 'drawdown_stats' in results:
        st.markdown("### 📉 Drawdown Analysis")
        
        # Interactive drawdown plot
        plotter = InteractiveRiskPlotter()
        
        for asset in data.columns:
            asset_returns = data[asset].dropna()
            
            fig = plotter.plot_interactive_drawdown(
                asset_returns, 
                f"Drawdown Analysis - {asset}"
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    # Correlation heatmap
    if len(data.columns) > 1:
        st.markdown("### 🔗 Correlation Analysis")
        
        correlation_matrix = data.corr()
        
        fig = px.imshow(
            correlation_matrix,
            text_auto=True,
            color_continuous_scale='RdBu_r',
            zmin=-1, zmax=1,
            title="Asset Correlation Matrix"
        )
        
        st.plotly_chart(fig, use_container_width=True)

def show_portfolio_optimization():
    """Show portfolio optimization interface."""
    st.markdown('<h2 class="section-header">📊 Portfolio Optimization</h2>', unsafe_allow_html=True)
    
    if 'data' not in st.session_state:
        st.warning("Please upload data first in the 'Data Upload' section.")
        return
    
    data = st.session_state['data']
    
    # Optimization settings
    col1, col2, col3 = st.columns(3)
    
    with col1:
        optimization_method = st.selectbox(
            "Optimization Method",
            ["Mean-Variance", "Risk Parity", "Black-Litterman", "All Methods"]
        )
    
    with col2:
        risk_aversion = st.slider("Risk Aversion", 0.1, 5.0, 1.0, 0.1)
    
    with col3:
        rebalancing = st.selectbox("Rebalancing", ["Static", "Monthly", "Quarterly"])
    
    # Additional constraints
    with st.expander("Portfolio Constraints"):
        col1, col2 = st.columns(2)
        
        with col1:
            max_weight = st.slider("Maximum Weight per Asset", 0.1, 1.0, 0.4, 0.05)
            min_weight = st.slider("Minimum Weight per Asset", 0.0, 0.2, 0.0, 0.01)
        
        with col2:
            target_return = st.number_input("Target Return (optional)", 0.0, 0.5, 0.1)
            max_volatility = st.number_input("Max Volatility (optional)", 0.0, 1.0, 0.3)
    
    if st.button("Optimize Portfolio", type="primary"):
        with st.spinner("Optimizing portfolio..."):
            try:
                # Run portfolio optimization
                result = run_classical_analysis(
                    data,
                    analysis_type="portfolio",
                    risk_aversion=risk_aversion
                )
                
                if result.success:
                    st.success("Portfolio optimization completed successfully!")
                    display_portfolio_results(result.results, data)
                else:
                    st.error("Portfolio optimization failed!")
                    st.write(result.errors)
            
            except Exception as e:
                st.error(f"Error in portfolio optimization: {e}")

def display_portfolio_results(results, data):
    """Display portfolio optimization results."""
    
    if 'portfolio_comparison' in results:
        portfolio_data = results['portfolio_comparison']
        
        # Portfolio weights visualization
        st.markdown("### 🥧 Portfolio Allocations")
        
        weights_data = {}
        metrics_data = {}
        
        for portfolio_name, portfolio_info in portfolio_data.items():
            if isinstance(portfolio_info, dict) and 'weights' in portfolio_info:
                weights_data[portfolio_name] = portfolio_info['weights']
                if 'metrics' in portfolio_info:
                    metrics_data[portfolio_name] = portfolio_info['metrics']
        
        if weights_data:
            # Create interactive pie charts
            n_portfolios = len(weights_data)
            cols = st.columns(min(n_portfolios, 3))
            
            for i, (portfolio_name, weights) in enumerate(weights_data.items()):
                with cols[i % 3]:
                    fig = go.Figure(data=[go.Pie(
                        labels=data.columns,
                        values=weights,
                        name=portfolio_name,
                        hole=0.3
                    )])
                    
                    fig.update_layout(
                        title=f"{portfolio_name} Portfolio",
                        showlegend=True
                    )
                    
                    st.plotly_chart(fig, use_container_width=True)
        
        # Performance metrics comparison
        if metrics_data:
            st.markdown("### 📊 Performance Comparison")
            
            metrics_df = pd.DataFrame(metrics_data).T
            st.dataframe(metrics_df.round(4))
            
            # Risk-return scatter plot
            if 'expected_return' in metrics_df.columns and 'expected_risk' in metrics_df.columns:
                fig = px.scatter(
                    metrics_df,
                    x='expected_risk',
                    y='expected_return',
                    size='expected_sharpe' if 'expected_sharpe' in metrics_df.columns else None,
                    hover_name=metrics_df.index,
                    title="Risk-Return Profile",
                    labels={
                        'expected_risk': 'Expected Risk (Volatility)',
                        'expected_return': 'Expected Return'
                    }
                )
                
                st.plotly_chart(fig, use_container_width=True)

def show_quantum_classical_comparison():
    """Show quantum vs classical comparison interface."""
    st.markdown('<h2 class="section-header">🔬 Quantum vs Classical Comparison</h2>', unsafe_allow_html=True)
    
    if 'data' not in st.session_state:
        st.warning("Please upload data first in the 'Data Upload' section.")
        return
    
    data = st.session_state['data']
    
    # Comparison settings
    col1, col2, col3 = st.columns(3)
    
    with col1:
        comparison_type = st.selectbox(
            "Comparison Type",
            ["Risk Analysis", "Portfolio Optimization", "Both"]
        )
    
    with col2:
        num_trials = st.number_input("Number of Trials", 1, 10, 3)
    
    with col3:
        quantum_params = st.expander("Quantum Parameters")
        with quantum_params:
            qubits = st.slider("Qubits", 2, 6, 4)
            shots = st.selectbox("Shots", [500, 1000, 2000], index=1)
    
    if st.button("Run Comparison", type="primary"):
        with st.spinner("Running quantum vs classical comparison..."):
            try:
                # Prepare analysis types
                analysis_types = []
                if comparison_type in ["Risk Analysis", "Both"]:
                    analysis_types.append("risk")
                if comparison_type in ["Portfolio Optimization", "Both"]:
                    analysis_types.append("portfolio")
                
                # Run comparison
                result = run_comparison_analysis(
                    data,
                    analysis_types=analysis_types,
                    num_qubits=qubits,
                    shots=shots,
                    mitigation_enabled=True
                )
                
                if result.success:
                    st.success("Comparison analysis completed successfully!")
                    display_comparison_results(result.results)
                else:
                    st.error("Comparison analysis failed!")
                    st.write(result.errors)
            
            except Exception as e:
                st.error(f"Error in comparison analysis: {e}")

def display_comparison_results(results):
    """Display quantum vs classical comparison results."""
    
    if 'comparison_report' in results:
        report = results['comparison_report']
        
        # Executive summary
        if 'executive_summary' in report:
            st.markdown("### 🎯 Executive Summary")
            summary = report['executive_summary']
            
            for key, value in summary.items():
                st.info(f"**{key.replace('_', ' ').title()}:** {value}")
        
        # Detailed analysis
        if 'detailed_analysis' in report:
            detailed = report['detailed_analysis']
            
            # Performance metrics
            if 'performance_metrics' in detailed:
                st.markdown("### ⚡ Performance Metrics")
                perf_metrics = detailed['performance_metrics']
                
                if 'execution_times' in perf_metrics:
                    exec_times = perf_metrics['execution_times']
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric(
                            "Classical Time (s)",
                            f"{exec_times.get('classical_time', 0):.2f}"
                        )
                    with col2:
                        st.metric(
                            "Quantum Time (s)",
                            f"{exec_times.get('quantum_time', 0):.2f}"
                        )
                    with col3:
                        speedup = exec_times.get('speedup_factor', 1)
                        st.metric(
                            "Speedup Factor",
                            f"{speedup:.2f}x",
                            delta="Faster" if speedup > 1 else "Slower"
                        )
                
                # Accuracy comparison
                if 'accuracy' in perf_metrics:
                    accuracy = perf_metrics['accuracy']
                    
                    st.markdown("#### Accuracy Metrics")
                    acc_df = pd.DataFrame({
                        'Metric': ['Average Accuracy', 'Competitive Results', 'Total Results'],
                        'Value': [
                            f"{accuracy.get('average_relative_error', 0):.4f}",
                            f"{accuracy.get('competitive_results', 0)}",
                            f"{accuracy.get('total_results', 0)}"
                        ]
                    })
                    st.dataframe(acc_df)
        
        # Recommendations
        if 'recommendations' in report:
            st.markdown("### 💡 Recommendations")
            recommendations = report['recommendations']
            
            for i, rec in enumerate(recommendations, 1):
                st.write(f"{i}. {rec}")

def show_experiment_runner():
    """Show experiment runner interface."""
    st.markdown('<h2 class="section-header">🧪 Experiment Runner</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    The Experiment Runner allows you to design and execute systematic studies 
    comparing quantum and classical approaches across multiple parameters and datasets.
    """)
    
    # Experiment configuration
    with st.expander("Experiment Configuration", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            experiment_name = st.text_input("Experiment Name", "Quantum_Advantage_Study")
            description = st.text_area("Description", "Systematic study of quantum advantage in financial analysis")
        
        with col2:
            parameter_sweep = st.checkbox("Enable Parameter Sweep")
            if parameter_sweep:
                st.multiselect("Sweep Parameters", ["num_qubits", "shots", "layers", "risk_aversion"])
    
    # Dataset selection
    st.markdown("#### Dataset Configuration")
    if 'data' in st.session_state:
        use_uploaded = st.checkbox("Use Uploaded Data", value=True)
        if use_uploaded:
            st.success("Using uploaded dataset")
    
    generate_synthetic = st.checkbox("Generate Synthetic Datasets")
    if generate_synthetic:
        n_synthetic = st.number_input("Number of Synthetic Datasets", 1, 10, 3)
    
    # Experiment execution
    if st.button("Run Experiment", type="primary"):
        st.info("Experiment execution would be implemented here")
        
        with st.spinner("Running experiment..."):
            # Placeholder for experiment execution
            progress_bar = st.progress(0)
            for i in range(100):
                progress_bar.progress(i + 1)
            
            st.success("Experiment completed!")
            
            # Mock results
            st.markdown("### 📊 Experiment Results")
            
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Runs", "27")
            with col2:
                st.metric("Success Rate", "89%")
            with col3:
                st.metric("Quantum Advantage", "33%")
            with col4:
                st.metric("Avg Runtime", "4.2s")

def show_reports():
    """Show report generation interface."""
    st.markdown('<h2 class="section-header">📄 Report Generation</h2>', unsafe_allow_html=True)
    
    if 'data' not in st.session_state:
        st.warning("Please upload data and run analysis first.")
        return
    
    # Report type selection
    report_type = st.selectbox(
        "Report Type",
        ["Risk Analysis Report", "Portfolio Optimization Report", "Experiment Report", "Custom Report"]
    )
    
    # Report configuration
    col1, col2 = st.columns(2)
    
    with col1:
        report_title = st.text_input("Report Title", f"Quantum Finance {report_type}")
        include_plots = st.checkbox("Include Visualizations", value=True)
    
    with col2:
        output_format = st.multiselect("Output Formats", ["HTML", "PDF", "JSON"], default=["HTML"])
        include_raw_data = st.checkbox("Include Raw Data", value=False)
    
    # Report sections
    with st.expander("Report Sections"):
        sections = st.multiselect(
            "Include Sections",
            ["Executive Summary", "Methodology", "Results", "Visualizations", "Recommendations", "Appendix"],
            default=["Executive Summary", "Results", "Visualizations", "Recommendations"]
        )
    
    if st.button("Generate Report", type="primary"):
        with st.spinner("Generating report..."):
            try:
                # Mock report generation
                st.success("Report generated successfully!")
                
                # Provide download links
                st.markdown("### 📥 Download Reports")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if "HTML" in output_format:
                        st.download_button(
                            label="Download HTML Report",
                            data="<html><body><h1>Sample Report</h1></body></html>",
                            file_name=f"{report_title.replace(' ', '_')}.html",
                            mime="text/html"
                        )
                
                with col2:
                    if "PDF" in output_format:
                        st.info("PDF generation requires additional setup")
                
                with col3:
                    if "JSON" in output_format:
                        st.download_button(
                            label="Download JSON Data",
                            data='{"report": "sample_data"}',
                            file_name=f"{report_title.replace(' ', '_')}.json",
                            mime="application/json"
                        )
            
            except Exception as e:
                st.error(f"Error generating report: {e}")

if __name__ == "__main__":
    main()
