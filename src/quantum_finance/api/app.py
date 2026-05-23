"""FastAPI application for Quantum Finance Engine."""

from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.openapi.utils import get_openapi
import uvicorn
import logging
from contextlib import asynccontextmanager
from typing import Dict, Any
import time
import traceback

from .middleware import (
    LoggingMiddleware, 
    RateLimitMiddleware, 
    AuthenticationMiddleware,
    ErrorHandlerMiddleware
)
from .dependencies import get_current_user, get_rate_limiter, get_logger
from .routes import risk_analysis, portfolio, quantum, data

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Application metadata
APP_METADATA = {
    "title": "Quantum Finance Engine API",
    "description": """
    # Quantum Finance Engine API
    
    A comprehensive REST API for quantum-enhanced financial analysis and optimization.
    
    ## Features
    
    - **Risk Analysis**: Classical and quantum risk metrics (VaR, CVaR, drawdown)
    - **Portfolio Optimization**: Mean-variance, risk parity, quantum optimization
    - **Quantum Computing**: VQE, QAOA, amplitude estimation algorithms
    - **Data Management**: Upload, validation, and preprocessing of financial data
    - **Comparison Studies**: Classical vs quantum performance analysis
    - **Visualization**: Interactive charts and comprehensive reports
    
    ## Authentication
    
    Most endpoints require API key authentication. Include your API key in the header:
    ```
    Authorization: Bearer your-api-key
    ```
    
    ## Rate Limits
    
    - **Free tier**: 100 requests/hour
    - **Premium tier**: 1000 requests/hour
    - **Enterprise tier**: Unlimited
    
    ## Error Handling
    
    The API returns standard HTTP status codes and detailed error messages in JSON format.
    """,
    "version": "1.0.0",
    "contact": {
        "name": "Quantum Finance Team",
        "email": "support@quantumfinance.ai",
        "url": "https://quantumfinance.ai"
    },
    "license_info": {
        "name": "MIT",
        "url": "https://opensource.org/licenses/MIT",
    },
    "servers": [
        {"url": "https://api.quantumfinance.ai", "description": "Production server"},
        {"url": "https://staging-api.quantumfinance.ai", "description": "Staging server"},
        {"url": "http://localhost:8000", "description": "Development server"}
    ]
}

# Global state management
app_state = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting Quantum Finance Engine API...")
    
    # Initialize global components
    app_state["start_time"] = time.time()
    app_state["request_count"] = 0
    app_state["active_connections"] = 0
    
    try:
        # Initialize quantum backends
        from ..quantum.qiskit.backends.manager import initialize_backends
        app_state["quantum_backends"] = await initialize_backends()
        logger.info("Quantum backends initialized successfully")
    except Exception as e:
        logger.warning(f"Failed to initialize quantum backends: {e}")
        app_state["quantum_backends"] = {}
    
    # Initialize cache
    app_state["cache"] = {}
    
    logger.info("API startup complete")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Quantum Finance Engine API...")
    
    # Cleanup resources
    if "quantum_backends" in app_state:
        # Close quantum backend connections
        pass
    
    # Clear cache
    app_state.clear()
    
    logger.info("API shutdown complete")

# Create FastAPI application
app = FastAPI(
    lifespan=lifespan,
    **APP_METADATA,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# Add middleware
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Custom middleware
app.add_middleware(ErrorHandlerMiddleware)
app.add_middleware(LoggingMiddleware)
app.add_middleware(RateLimitMiddleware, requests_per_minute=60)
app.add_middleware(AuthenticationMiddleware)

# Include routers
app.include_router(
    data.router,
    prefix="/api/v1/data",
    tags=["Data Management"],
    dependencies=[Depends(get_rate_limiter)]
)

app.include_router(
    risk_analysis.router,
    prefix="/api/v1/risk",
    tags=["Risk Analysis"],
    dependencies=[Depends(get_current_user), Depends(get_rate_limiter)]
)

app.include_router(
    portfolio.router,
    prefix="/api/v1/portfolio",
    tags=["Portfolio Optimization"],
    dependencies=[Depends(get_current_user), Depends(get_rate_limiter)]
)

app.include_router(
    quantum.router,
    prefix="/api/v1/quantum",
    tags=["Quantum Computing"],
    dependencies=[Depends(get_current_user), Depends(get_rate_limiter)]
)

# Root endpoints
@app.get("/", tags=["System"])
async def root():
    """API root endpoint with basic information."""
    return {
        "message": "Quantum Finance Engine API",
        "version": APP_METADATA["version"],
        "status": "operational",
        "uptime": time.time() - app_state.get("start_time", time.time()),
        "docs": "/docs",
        "redoc": "/redoc"
    }

@app.get("/health", tags=["System"])
async def health_check():
    """Health check endpoint for monitoring."""
    try:
        # Check system components
        health_status = {
            "status": "healthy",
            "timestamp": time.time(),
            "uptime": time.time() - app_state.get("start_time", time.time()),
            "request_count": app_state.get("request_count", 0),
            "active_connections": app_state.get("active_connections", 0),
            "components": {
                "api": "healthy",
                "cache": "healthy" if app_state.get("cache") is not None else "unavailable",
                "quantum_backends": "healthy" if app_state.get("quantum_backends") else "limited"
            }
        }
        
        return health_status
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "error": str(e),
                "timestamp": time.time()
            }
        )

@app.get("/metrics", tags=["System"])
async def get_metrics(current_user: dict = Depends(get_current_user)):
    """Get API metrics and statistics."""
    try:
        uptime = time.time() - app_state.get("start_time", time.time())
        
        metrics = {
            "api": {
                "uptime_seconds": uptime,
                "total_requests": app_state.get("request_count", 0),
                "requests_per_second": app_state.get("request_count", 0) / max(uptime, 1),
                "active_connections": app_state.get("active_connections", 0)
            },
            "quantum": {
                "available_backends": len(app_state.get("quantum_backends", {})),
                "backend_types": list(app_state.get("quantum_backends", {}).keys())
            },
            "cache": {
                "entries": len(app_state.get("cache", {})),
                "memory_usage": "N/A"  # Could implement memory tracking
            }
        }
        
        return metrics
        
    except Exception as e:
        logger.error(f"Failed to get metrics: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve metrics")

@app.get("/status", tags=["System"])
async def get_status():
    """Get detailed system status."""
    try:
        status = {
            "api_status": "online",
            "version": APP_METADATA["version"],
            "uptime": time.time() - app_state.get("start_time", time.time()),
            "quantum_backends": {
                name: {"status": "available", "type": type(backend).__name__}
                for name, backend in app_state.get("quantum_backends", {}).items()
            },
            "features": {
                "risk_analysis": True,
                "portfolio_optimization": True,
                "quantum_computing": bool(app_state.get("quantum_backends")),
                "data_management": True,
                "visualization": True,
                "reporting": True
            }
        }
        
        return status
        
    except Exception as e:
        logger.error(f"Status check failed: {e}")
        raise HTTPException(status_code=500, detail="Status check failed")

# Custom OpenAPI schema
def custom_openapi():
    """Custom OpenAPI schema with enhanced documentation."""
    if app.openapi_schema:
        return app.openapi_schema
    
    openapi_schema = get_openapi(
        title=APP_METADATA["title"],
        version=APP_METADATA["version"],
        description=APP_METADATA["description"],
        routes=app.routes,
    )
    
    # Add custom security schemes
    openapi_schema["components"]["securitySchemes"] = {
        "BearerAuth": {
            "type": "http",
            "scheme": "bearer",
            "bearerFormat": "JWT",
            "description": "Enter your API key"
        },
        "ApiKeyAuth": {
            "type": "apiKey",
            "in": "header",
            "name": "X-API-Key",
            "description": "Enter your API key"
        }
    }
    
    # Add servers
    openapi_schema["servers"] = APP_METADATA["servers"]
    
    # Add contact info
    openapi_schema["info"]["contact"] = APP_METADATA["contact"]
    openapi_schema["info"]["license"] = APP_METADATA["license_info"]
    
    app.openapi_schema = openapi_schema
    return app.openapi_schema

app.openapi = custom_openapi

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    """Custom HTTP exception handler."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": {
                "code": exc.status_code,
                "message": exc.detail,
                "type": "http_error",
                "timestamp": time.time()
            }
        }
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception):
    """General exception handler."""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": 500,
                "message": "Internal server error",
                "type": "server_error",
                "timestamp": time.time(),
                "detail": str(exc) if app.debug else "An unexpected error occurred"
            }
        }
    )

# Custom documentation
@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    """Custom Swagger UI with enhanced styling."""
    return get_swagger_ui_html(
        openapi_url=app.openapi_url,
        title=f"{APP_METADATA['title']} - Interactive API Documentation",
        oauth2_redirect_url=app.swagger_ui_oauth2_redirect_url,
        swagger_js_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.9.0/swagger-ui-bundle.js",
        swagger_css_url="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5.9.0/swagger-ui.css",
        swagger_ui_parameters={"syntaxHighlight.theme": "arta"}
    )

if __name__ == "__main__":
    # Development server
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
        access_log=True
    )
