"""Dash dashboard for quantum finance analysis."""

import dash
from dash import dcc, html, Input, Output, State, dash_table, callback
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import base64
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
    IMPORTS_AVAILABLE = True
except ImportError as e:
    print(f"Import error: {e}")
    IMPORTS_AVAILABLE = False

# Initialize Dash app
app = dash.Dash(__name__, suppress_callback_exceptions=True)

# Custom CSS styling
external_stylesheets = [
    'https://codepen.io/chriddyp/pen/bWLwgP.css',
    'https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap'
]

app = dash.Dash(__name__, external_stylesheets=external_stylesheets)

# Custom CSS
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            body {
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                margin: 0;
                background-color: #f8fafc;
            }
            .header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 20px;
                text-align: center;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }
            .main-container {
                max-width: 1400px;
                margin: 0 auto;
                padding: 20px;
            }
            .card {
                background: white;
                border-radius: 12px;
                padding: 24px;
                margin: 16px 0;
                box-shadow: 0 4px 6px rgba(0,0,0,0.07);
                border: 1px solid #e2e8f0;
            }
            .metric-card {
                text-align: center;
                padding: 20px;
                background: white;
                border-radius: 8px;
                box-shadow: 0 2px 4px rgba(0,0,0,0.05);
                border-left: 4px solid #667eea;
            }
            .nav-tabs {
                border-bottom: 2px solid #e2e8f0;
                margin-bottom: 24px;
            }
            .nav-tab {
                display: inline-block;
                padding: 12px 24px;
                margin-right: 8px;
                border: none;
                background: none;
                cursor: pointer;
                border-bottom: 2px solid transparent;
                font-weight: 500;
                color: #64748b;
                transition: all 0.2s;
            }
            .nav-tab.active {
                color: #667eea;
                border-bottom-color: #667eea;
            }
            .nav-tab:hover {
                color: #667eea;
                background-color: #f1f5f9;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Global data store
data_store = {}

# Layout components
def create_header():
    """Create application header."""
    return html.Div([
        html.H1("🔬 Quantum Finance Dashboard", 
                style={'margin': '0', 'fontSize': '2.5rem', 'fontWeight': '700'}),
        html.P("Advanced quantum computing for financial analysis and optimization",
               style={'margin': '8px 0 0 0', 'fontSize': '1.1rem', 'opacity': '0.9'})
    ], className='header')

def create_sidebar():
    """Create sidebar with navigation and settings."""
    return html.Div([
        html.H3("Navigation", style={'color': '#1a202c', 'marginBottom': '16px'}),
        
        dcc.Tabs(id="main-tabs", value='overview', children=[
            dcc.Tab(label='📊 Overview', value='overview'),
            dcc.Tab(label='📁 Data', value='data'),
            dcc.Tab(label='⚠️ Risk Analysis', value='risk'),
            dcc.Tab(label='📊 Portfolio', value='portfolio'),
            dcc.Tab(label='🔬 Quantum vs Classical', value='comparison'),
            dcc.Tab(label='🧪 Experiments', value='experiments'),
            dcc.Tab(label='📄 Reports', value='reports'),
        ], style={'marginBottom': '24px'}),
        
        html.Hr(),
        
        html.H4("Settings", style={'color': '#1a202c', 'marginBottom': '16px'}),
        
        html.Label("Analysis Mode:", style={'fontWeight': '500', 'marginBottom': '8px'}),
        dcc.Dropdown(
            id='analysis-mode',
            options=[
                {'label': 'Classical Only', 'value': 'classical'},
                {'label': 'Quantum Only', 'value': 'quantum'},
                {'label': 'Both (Comparison)', 'value': 'both'}
            ],
            value='both',
            style={'marginBottom': '16px'}
        ),
        
        html.Label("Quantum Parameters:", style={'fontWeight': '500', 'marginBottom': '8px'}),
        
        html.Label("Number of Qubits:", style={'fontSize': '0.9rem', 'color': '#64748b'}),
        dcc.Slider(
            id='num-qubits',
            min=2, max=8, step=1, value=4,
            marks={i: str(i) for i in range(2, 9)},
            tooltip={"placement": "bottom", "always_visible": True}
        ),
        
        html.Label("Number of Shots:", style={'fontSize': '0.9rem', 'color': '#64748b', 'marginTop': '16px'}),
        dcc.Dropdown(
            id='num-shots',
            options=[
                {'label': '500', 'value': 500},
                {'label': '1000', 'value': 1000},
                {'label': '2000', 'value': 2000},
                {'label': '5000', 'value': 5000}
            ],
            value=1000,
            style={'marginBottom': '16px'}
        ),
        
        html.Label("Error Mitigation:", style={'fontSize': '0.9rem', 'color': '#64748b'}),
        dcc.Checklist(
            id='error-mitigation',
            options=[{'label': 'Enable', 'value': 'enable'}],
            value=['enable'],
            style={'marginBottom': '16px'}
        ),
        
        html.Label("Confidence Levels:", style={'fontSize': '0.9rem', 'color': '#64748b'}),
        dcc.Checklist(
            id='confidence-levels',
            options=[
                {'label': '90%', 'value': 0.90},
                {'label': '95%', 'value': 0.95},
                {'label': '99%', 'value': 0.99}
            ],
            value=[0.95, 0.99],
            style={'marginBottom': '16px'}
        ),
        
    ], style={'width': '300px', 'padding': '20px', 'backgroundColor': 'white', 
              'height': '100vh', 'position': 'fixed', 'overflowY': 'auto',
              'borderRight': '1px solid #e2e8f0'})

def create_main_content():
    """Create main content area."""
    return html.Div([
        dcc.Store(id='data-store'),
        dcc.Store(id='results-store'),
        html.Div(id='main-content')
    ], style={'marginLeft': '320px', 'padding': '20px'})

# Main app layout
app.layout = html.Div([
    create_header(),
    html.Div([
        create_sidebar(),
        create_main_content()
    ])
])

# Overview page
def create_overview_page():
    """Create overview/dashboard page."""
    return html.Div([
        html.H2("Dashboard Overview", style={'color': '#1a202c', 'marginBottom': '24px'}),
        
        # Metrics cards
        html.Div([
            html.Div([
                html.H3("4", style={'fontSize': '2.5rem', 'margin': '0', 'color': '#667eea'}),
                html.P("Analysis Types", style={'margin': '8px 0 0 0', 'color': '#64748b'})
            ], className='metric-card', style={'width': '23%', 'display': 'inline-block', 'margin': '0 1%'}),
            
            html.Div([
                html.H3("6", style={'fontSize': '2.5rem', 'margin': '0', 'color': '#667eea'}),
                html.P("Quantum Algorithms", style={'margin': '8px 0 0 0', 'color': '#64748b'})
            ], className='metric-card', style={'width': '23%', 'display': 'inline-block', 'margin': '0 1%'}),
            
            html.Div([
                html.H3("3", style={'fontSize': '2.5rem', 'margin': '0', 'color': '#667eea'}),
                html.P("Error Mitigation", style={'margin': '8px 0 0 0', 'color': '#64748b'})
            ], className='metric-card', style={'width': '23%', 'display': 'inline-block', 'margin': '0 1%'}),
            
            html.Div([
                html.H3("20+", style={'fontSize': '2.5rem', 'margin': '0', 'color': '#667eea'}),
                html.P("Visualizations", style={'margin': '8px 0 0 0', 'color': '#64748b'})
            ], className='metric-card', style={'width': '23%', 'display': 'inline-block', 'margin': '0 1%'}),
        ], style={'marginBottom': '32px'}),
        
        # Features overview
        html.Div([
            html.Div([
                html.H3("🚀 Key Features", style={'color': '#1a202c', 'marginBottom': '16px'}),
                html.Div([
                    html.H4("Classical Finance Analysis", style={'color': '#667eea', 'fontSize': '1.1rem'}),
                    html.Ul([
                        html.Li("Risk metrics (VaR, CVaR, drawdown)"),
                        html.Li("Portfolio optimization (Markowitz, Risk Parity)"),
                        html.Li("Performance attribution"),
                        html.Li("Correlation analysis")
                    ], style={'color': '#64748b'}),
                    
                    html.H4("Quantum Computing", style={'color': '#667eea', 'fontSize': '1.1rem', 'marginTop': '20px'}),
                    html.Ul([
                        html.Li("Quantum risk estimation"),
                        html.Li("Variational portfolio optimization"),
                        html.Li("Amplitude estimation for tail risk"),
                        html.Li("Quantum Monte Carlo methods")
                    ], style={'color': '#64748b'})
                ])
            ], className='card', style={'width': '48%', 'display': 'inline-block', 'marginRight': '2%'}),
            
            html.Div([
                html.H3("⚡ Advanced Capabilities", style={'color': '#1a202c', 'marginBottom': '16px'}),
                html.Div([
                    html.H4("Comparison & Benchmarking", style={'color': '#667eea', 'fontSize': '1.1rem'}),
                    html.Ul([
                        html.Li("Classical vs Quantum performance"),
                        html.Li("Accuracy and speed comparisons"),
                        html.Li("Quantum advantage analysis"),
                        html.Li("Scalability studies")
                    ], style={'color': '#64748b'}),
                    
                    html.H4("Enterprise Features", style={'color': '#667eea', 'fontSize': '1.1rem', 'marginTop': '20px'}),
                    html.Ul([
                        html.Li("Error mitigation techniques"),
                        html.Li("Batch processing capabilities"),
                        html.Li("Comprehensive reporting"),
                        html.Li("Interactive visualizations")
                    ], style={'color': '#64748b'})
                ])
            ], className='card', style={'width': '48%', 'display': 'inline-block', 'marginLeft': '2%'})
        ]),
        
        # Quick start guide
        html.Div([
            html.H3("🎯 Quick Start Guide", style={'color': '#1a202c', 'marginBottom': '16px'}),
            html.Ol([
                html.Li("Upload Data: Load your financial data (CSV format)", style={'marginBottom': '8px'}),
                html.Li("Choose Analysis: Select from Risk Analysis or Portfolio Optimization", style={'marginBottom': '8px'}),
                html.Li("Configure Settings: Set quantum parameters if using quantum methods", style={'marginBottom': '8px'}),
                html.Li("Run Analysis: Execute classical, quantum, or comparison analysis", style={'marginBottom': '8px'}),
                html.Li("View Results: Explore interactive plots and detailed metrics", style={'marginBottom': '8px'}),
                html.Li("Generate Reports: Create comprehensive PDF/HTML reports", style={'marginBottom': '8px'})
            ], style={'color': '#64748b', 'fontSize': '1rem'})
        ], className='card')
    ])

# Data upload page
def create_data_page():
    """Create data upload page."""
    return html.Div([
        html.H2("Data Management", style={'color': '#1a202c', 'marginBottom': '24px'}),
        
        html.Div([
            html.H3("Upload Financial Data", style={'marginBottom': '16px'}),
            
            dcc.Upload(
                id='upload-data',
                children=html.Div([
                    html.I(className='fas fa-cloud-upload-alt', 
                          style={'fontSize': '2rem', 'color': '#667eea', 'marginBottom': '8px'}),
                    html.Br(),
                    'Drag and Drop or ',
                    html.A('Select Files', style={'color': '#667eea', 'textDecoration': 'underline'})
                ]),
                style={
                    'width': '100%', 'height': '120px', 'lineHeight': '120px',
                    'borderWidth': '2px', 'borderStyle': 'dashed', 'borderRadius': '8px',
                    'borderColor': '#cbd5e0', 'textAlign': 'center', 'backgroundColor': '#f7fafc',
                    'cursor': 'pointer', 'transition': 'all 0.2s'
                },
                multiple=False
            ),
            
            html.Div(id='upload-status', style={'marginTop': '16px'}),
            
            html.Hr(style={'margin': '24px 0'}),
            
            html.H4("Sample Data Generation", style={'marginBottom': '16px'}),
            html.Div([
                html.Div([
                    html.Label("Number of Assets:", style={'fontWeight': '500'}),
                    dcc.Input(id='n-assets', type='number', value=5, min=2, max=10,
                             style={'width': '100%', 'padding': '8px', 'marginTop': '4px'})
                ], style={'width': '30%', 'display': 'inline-block', 'marginRight': '3%'}),
                
                html.Div([
                    html.Label("Number of Days:", style={'fontWeight': '500'}),
                    dcc.Input(id='n-days', type='number', value=500, min=100, max=2000,
                             style={'width': '100%', 'padding': '8px', 'marginTop': '4px'})
                ], style={'width': '30%', 'display': 'inline-block', 'marginRight': '3%'}),
                
                html.Div([
                    html.Label("Random Seed:", style={'fontWeight': '500'}),
                    dcc.Input(id='random-seed', type='number', value=42, min=0, max=100,
                             style={'width': '100%', 'padding': '8px', 'marginTop': '4px'})
                ], style={'width': '30%', 'display': 'inline-block'}),
            ]),
            
            html.Button('Generate Sample Data', id='generate-data-btn', 
                       style={'marginTop': '16px', 'padding': '12px 24px', 
                              'backgroundColor': '#667eea', 'color': 'white',
                              'border': 'none', 'borderRadius': '6px', 'cursor': 'pointer'})
        ], className='card'),
        
        html.Div(id='data-preview', style={'marginTop': '20px'})
    ])

# Callback for main content routing
@app.callback(
    Output('main-content', 'children'),
    Input('main-tabs', 'value')
)
def update_main_content(active_tab):
    """Update main content based on active tab."""
    if active_tab == 'overview':
        return create_overview_page()
    elif active_tab == 'data':
        return create_data_page()
    elif active_tab == 'risk':
        return create_risk_analysis_page()
    elif active_tab == 'portfolio':
        return create_portfolio_page()
    elif active_tab == 'comparison':
        return create_comparison_page()
    elif active_tab == 'experiments':
        return create_experiments_page()
    elif active_tab == 'reports':
        return create_reports_page()
    else:
        return create_overview_page()

def create_risk_analysis_page():
    """Create risk analysis page."""
    return html.Div([
        html.H2("Risk Analysis", style={'color': '#1a202c', 'marginBottom': '24px'}),
        
        html.Div([
            html.H3("Configuration", style={'marginBottom': '16px'}),
            
            html.Div([
                html.Label("Select Assets:", style={'fontWeight': '500', 'marginBottom': '8px'}),
                dcc.Dropdown(
                    id='risk-assets',
                    multi=True,
                    placeholder="Select assets for analysis",
                    style={'marginBottom': '16px'}
                ),
                
                html.Label("Analysis Methods:", style={'fontWeight': '500', 'marginBottom': '8px'}),
                dcc.Checklist(
                    id='risk-methods',
                    options=[
                        {'label': 'Value at Risk (VaR)', 'value': 'var'},
                        {'label': 'Conditional VaR (CVaR)', 'value': 'cvar'},
                        {'label': 'Maximum Drawdown', 'value': 'drawdown'},
                        {'label': 'Tail Risk Analysis', 'value': 'tail_risk'},
                        {'label': 'Correlation Analysis', 'value': 'correlation'}
                    ],
                    value=['var', 'cvar', 'drawdown'],
                    style={'marginBottom': '16px'}
                ),
                
                html.Button('Run Risk Analysis', id='run-risk-btn',
                           style={'padding': '12px 24px', 'backgroundColor': '#dc2626',
                                  'color': 'white', 'border': 'none', 'borderRadius': '6px'})
            ])
        ], className='card'),
        
        html.Div(id='risk-results', style={'marginTop': '20px'})
    ])

def create_portfolio_page():
    """Create portfolio optimization page."""
    return html.Div([
        html.H2("Portfolio Optimization", style={'color': '#1a202c', 'marginBottom': '24px'}),
        
        html.Div([
            html.H3("Optimization Settings", style={'marginBottom': '16px'}),
            
            html.Div([
                html.Div([
                    html.Label("Optimization Method:", style={'fontWeight': '500'}),
                    dcc.Dropdown(
                        id='opt-method',
                        options=[
                            {'label': 'Mean-Variance', 'value': 'mean_variance'},
                            {'label': 'Risk Parity', 'value': 'risk_parity'},
                            {'label': 'Black-Litterman', 'value': 'black_litterman'},
                            {'label': 'All Methods', 'value': 'all'}
                        ],
                        value='mean_variance',
                        style={'marginBottom': '16px'}
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'marginRight': '2%'}),
                
                html.Div([
                    html.Label("Risk Aversion:", style={'fontWeight': '500'}),
                    dcc.Slider(
                        id='risk-aversion',
                        min=0.1, max=5.0, step=0.1, value=1.0,
                        marks={i: f'{i}' for i in [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]},
                        tooltip={"placement": "bottom", "always_visible": True}
                    )
                ], style={'width': '48%', 'display': 'inline-block', 'marginLeft': '2%'})
            ]),
            
            html.Button('Optimize Portfolio', id='run-portfolio-btn',
                       style={'padding': '12px 24px', 'backgroundColor': '#059669',
                              'color': 'white', 'border': 'none', 'borderRadius': '6px'})
        ], className='card'),
        
        html.Div(id='portfolio-results', style={'marginTop': '20px'})
    ])

def create_comparison_page():
    """Create quantum vs classical comparison page."""
    return html.Div([
        html.H2("Quantum vs Classical Comparison", style={'color': '#1a202c', 'marginBottom': '24px'}),
        
        html.Div([
            html.H3("Comparison Configuration", style={'marginBottom': '16px'}),
            
            html.Div([
                html.Label("Comparison Type:", style={'fontWeight': '500', 'marginBottom': '8px'}),
                dcc.RadioItems(
                    id='comparison-type',
                    options=[
                        {'label': 'Risk Analysis', 'value': 'risk'},
                        {'label': 'Portfolio Optimization', 'value': 'portfolio'},
                        {'label': 'Both', 'value': 'both'}
                    ],
                    value='risk',
                    style={'marginBottom': '16px'}
                ),
                
                html.Label("Number of Trials:", style={'fontWeight': '500', 'marginBottom': '8px'}),
                dcc.Input(
                    id='n-trials',
                    type='number',
                    value=3,
                    min=1, max=10,
                    style={'width': '100px', 'padding': '8px', 'marginBottom': '16px'}
                ),
                
                html.Button('Run Comparison', id='run-comparison-btn',
                           style={'padding': '12px 24px', 'backgroundColor': '#7c3aed',
                                  'color': 'white', 'border': 'none', 'borderRadius': '6px'})
            ])
        ], className='card'),
        
        html.Div(id='comparison-results', style={'marginTop': '20px'})
    ])

def create_experiments_page():
    """Create experiments page."""
    return html.Div([
        html.H2("Experiment Runner", style={'color': '#1a202c', 'marginBottom': '24px'}),
        
        html.Div([
            html.P("Design and execute systematic studies comparing quantum and classical approaches.",
                   style={'color': '#64748b', 'fontSize': '1.1rem', 'marginBottom': '24px'}),
            
            html.H3("Experiment Configuration", style={'marginBottom': '16px'}),
            
            html.Div([
                html.Label("Experiment Name:", style={'fontWeight': '500'}),
                dcc.Input(
                    id='exp-name',
                    type='text',
                    value='Quantum_Advantage_Study',
                    style={'width': '100%', 'padding': '8px', 'marginBottom': '16px'}
                ),
                
                html.Label("Description:", style={'fontWeight': '500'}),
                dcc.Textarea(
                    id='exp-description',
                    value='Systematic study of quantum advantage in financial analysis',
                    style={'width': '100%', 'height': '80px', 'padding': '8px', 'marginBottom': '16px'}
                ),
                
                dcc.Checklist(
                    id='exp-options',
                    options=[
                        {'label': 'Enable Parameter Sweep', 'value': 'param_sweep'},
                        {'label': 'Generate Synthetic Datasets', 'value': 'synthetic_data'},
                        {'label': 'Include Quantum Algorithms', 'value': 'quantum_algos'}
                    ],
                    value=['param_sweep', 'quantum_algos'],
                    style={'marginBottom': '16px'}
                ),
                
                html.Button('Run Experiment', id='run-experiment-btn',
                           style={'padding': '12px 24px', 'backgroundColor': '#ea580c',
                                  'color': 'white', 'border': 'none', 'borderRadius': '6px'})
            ])
        ], className='card'),
        
        html.Div(id='experiment-results', style={'marginTop': '20px'})
    ])

def create_reports_page():
    """Create reports page."""
    return html.Div([
        html.H2("Report Generation", style={'color': '#1a202c', 'marginBottom': '24px'}),
        
        html.Div([
            html.H3("Report Configuration", style={'marginBottom': '16px'}),
            
            html.Div([
                html.Label("Report Type:", style={'fontWeight': '500'}),
                dcc.Dropdown(
                    id='report-type',
                    options=[
                        {'label': 'Risk Analysis Report', 'value': 'risk'},
                        {'label': 'Portfolio Optimization Report', 'value': 'portfolio'},
                        {'label': 'Experiment Report', 'value': 'experiment'},
                        {'label': 'Custom Report', 'value': 'custom'}
                    ],
                    value='risk',
                    style={'marginBottom': '16px'}
                ),
                
                html.Label("Report Title:", style={'fontWeight': '500'}),
                dcc.Input(
                    id='report-title',
                    type='text',
                    value='Quantum Finance Analysis Report',
                    style={'width': '100%', 'padding': '8px', 'marginBottom': '16px'}
                ),
                
                html.Label("Output Formats:", style={'fontWeight': '500'}),
                dcc.Checklist(
                    id='output-formats',
                    options=[
                        {'label': 'HTML', 'value': 'html'},
                        {'label': 'PDF', 'value': 'pdf'},
                        {'label': 'JSON', 'value': 'json'}
                    ],
                    value=['html'],
                    style={'marginBottom': '16px'}
                ),
                
                html.Button('Generate Report', id='generate-report-btn',
                           style={'padding': '12px 24px', 'backgroundColor': '#0891b2',
                                  'color': 'white', 'border': 'none', 'borderRadius': '6px'})
            ])
        ], className='card'),
        
        html.Div(id='report-output', style={'marginTop': '20px'})
    ])

# Callback for data upload
@app.callback(
    [Output('upload-status', 'children'),
     Output('data-store', 'data')],
    [Input('upload-data', 'contents'),
     Input('generate-data-btn', 'n_clicks')],
    [State('upload-data', 'filename'),
     State('n-assets', 'value'),
     State('n-days', 'value'),
     State('random-seed', 'value')]
)
def handle_data_upload(contents, generate_clicks, filename, n_assets, n_days, seed):
    """Handle data upload and generation."""
    ctx = dash.callback_context
    
    if not ctx.triggered:
        return "", {}
    
    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    if trigger_id == 'upload-data' and contents:
        try:
            # Parse uploaded file
            content_type, content_string = contents.split(',')
            decoded = base64.b64decode(content_string)
            
            if filename.endswith('.csv'):
                df = pd.read_csv(io.StringIO(decoded.decode('utf-8')), index_col=0, parse_dates=True)
                
                status = html.Div([
                    html.I(className='fas fa-check-circle', 
                          style={'color': '#10b981', 'marginRight': '8px'}),
                    f"Successfully uploaded {filename}. Shape: {df.shape}"
                ], style={'color': '#10b981', 'fontWeight': '500'})
                
                return status, df.to_dict('series')
            else:
                return html.Div("Please upload a CSV file.", style={'color': '#dc2626'}), {}
                
        except Exception as e:
            return html.Div(f"Error uploading file: {str(e)}", style={'color': '#dc2626'}), {}
    
    elif trigger_id == 'generate-data-btn' and generate_clicks:
        try:
            # Generate sample data
            np.random.seed(seed or 42)
            dates = pd.date_range(end=datetime.now(), periods=n_days or 500, freq='D')
            
            asset_names = [f"Asset_{i+1}" for i in range(n_assets or 5)]
            
            # Generate correlated returns
            mean_returns = np.random.uniform(-0.001, 0.002, len(asset_names))
            volatilities = np.random.uniform(0.01, 0.03, len(asset_names))
            
            returns = []
            for i in range(len(dates)):
                daily_returns = np.random.normal(mean_returns, volatilities)
                returns.append(daily_returns)
            
            df = pd.DataFrame(returns, index=dates, columns=asset_names)
            
            status = html.Div([
                html.I(className='fas fa-check-circle', 
                      style={'color': '#10b981', 'marginRight': '8px'}),
                f"Generated sample data. Shape: {df.shape}"
            ], style={'color': '#10b981', 'fontWeight': '500'})
            
            return status, df.to_dict('series')
            
        except Exception as e:
            return html.Div(f"Error generating data: {str(e)}", style={'color': '#dc2626'}), {}
    
    return "", {}

# Main execution
if __name__ == '__main__':
    app.run_server(debug=True, port=8050)
