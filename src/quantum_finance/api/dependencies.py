"""FastAPI dependencies for authentication, validation, and shared resources."""

from fastapi import Depends, HTTPException, Request, Header
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from typing import Optional, Dict, Any, List
import logging
from datetime import datetime, timedelta
import json

logger = logging.getLogger(__name__)

# Security scheme
security = HTTPBearer(auto_error=False)

# Mock user database - in production, use proper database
USERS_DB = {
    "demo_user": {
        "user_id": "demo_user",
        "email": "demo@example.com",
        "tier": "free",
        "rate_limit": 100,
        "features": ["risk_analysis", "portfolio_optimization"]
    },
    "premium_user": {
        "user_id": "premium_user",
        "email": "premium@example.com",
        "tier": "premium",
        "rate_limit": 1000,
        "features": ["risk_analysis", "portfolio_optimization", "quantum_computing"]
    },
    "enterprise_user": {
        "user_id": "enterprise_user",
        "email": "enterprise@example.com",
        "tier": "enterprise",
        "rate_limit": -1,  # Unlimited
        "features": ["risk_analysis", "portfolio_optimization", "quantum_computing", "batch_processing", "custom_reports"]
    }
}

# API Keys mapping
API_KEYS = {
    "demo_key_123": "demo_user",
    "premium_key_456": "premium_user",
    "enterprise_key_789": "enterprise_user"
}

def get_current_user(request: Request) -> Dict[str, Any]:
    """Get current authenticated user from request."""
    if hasattr(request.state, 'user'):
        user_info = request.state.user
        user_id = user_info.get('user_id')
        
        if user_id in USERS_DB:
            return USERS_DB[user_id]
    
    # Return anonymous user for demo purposes
    return {
        "user_id": "anonymous",
        "tier": "free",
        "rate_limit": 10,
        "features": ["risk_analysis"]
    }

def get_user_from_token(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security)
) -> Dict[str, Any]:
    """Extract user from JWT token or API key."""
    if not credentials:
        raise HTTPException(status_code=401, detail="Authentication required")
    
    token = credentials.credentials
    
    # Check if it's an API key
    if token in API_KEYS:
        user_id = API_KEYS[token]
        if user_id in USERS_DB:
            return USERS_DB[user_id]
    
    # Check if it's a JWT token (simplified validation)
    if token.startswith("valid_"):
        user_id = token.replace("valid_", "")
        if user_id in USERS_DB:
            return USERS_DB[user_id]
    
    raise HTTPException(status_code=401, detail="Invalid authentication credentials")

def get_api_key(x_api_key: Optional[str] = Header(None)) -> Optional[str]:
    """Extract API key from header."""
    return x_api_key

def validate_api_key(api_key: Optional[str] = Depends(get_api_key)) -> Dict[str, Any]:
    """Validate API key and return user information."""
    if not api_key:
        raise HTTPException(status_code=401, detail="API key required")
    
    if api_key not in API_KEYS:
        raise HTTPException(status_code=401, detail="Invalid API key")
    
    user_id = API_KEYS[api_key]
    if user_id not in USERS_DB:
        raise HTTPException(status_code=401, detail="User not found")
    
    return USERS_DB[user_id]

def check_feature_access(feature: str):
    """Dependency to check if user has access to specific feature."""
    def _check_feature_access(user: Dict[str, Any] = Depends(get_current_user)):
        if feature not in user.get("features", []):
            raise HTTPException(
                status_code=403,
                detail=f"Access denied. Feature '{feature}' not available in {user.get('tier', 'unknown')} tier."
            )
        return user
    return _check_feature_access

def check_rate_limit(user: Dict[str, Any] = Depends(get_current_user)):
    """Check user's rate limit."""
    # This is handled by the middleware, but we can add additional checks here
    return user

def get_rate_limiter():
    """Get rate limiter dependency."""
    def _rate_limiter(user: Dict[str, Any] = Depends(get_current_user)):
        # Rate limiting is handled by middleware
        # This is a placeholder for additional rate limiting logic
        return True
    return _rate_limiter

def get_logger(request: Request) -> logging.Logger:
    """Get logger for request."""
    request_id = getattr(request.state, 'request_id', 'unknown')
    return logging.getLogger(f"api.{request_id}")

def validate_request_size(request: Request, max_size_mb: int = 10):
    """Validate request size."""
    async def _validate_size():
        content_length = request.headers.get("content-length")
        if content_length:
            size_mb = int(content_length) / (1024 * 1024)
            if size_mb > max_size_mb:
                raise HTTPException(
                    status_code=413,
                    detail=f"Request too large. Maximum size: {max_size_mb}MB"
                )
    return _validate_size

def get_pagination_params(
    page: int = 1,
    limit: int = 100,
    max_limit: int = 1000
) -> Dict[str, int]:
    """Get pagination parameters with validation."""
    if page < 1:
        raise HTTPException(status_code=400, detail="Page must be >= 1")
    
    if limit < 1:
        raise HTTPException(status_code=400, detail="Limit must be >= 1")
    
    if limit > max_limit:
        raise HTTPException(
            status_code=400,
            detail=f"Limit cannot exceed {max_limit}"
        )
    
    offset = (page - 1) * limit
    
    return {
        "page": page,
        "limit": limit,
        "offset": offset
    }

def validate_date_range(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> Dict[str, Optional[datetime]]:
    """Validate date range parameters."""
    parsed_start = None
    parsed_end = None
    
    try:
        if start_date:
            parsed_start = datetime.fromisoformat(start_date.replace('Z', '+00:00'))
        
        if end_date:
            parsed_end = datetime.fromisoformat(end_date.replace('Z', '+00:00'))
        
        # Validate date range
        if parsed_start and parsed_end:
            if parsed_start >= parsed_end:
                raise HTTPException(
                    status_code=400,
                    detail="Start date must be before end date"
                )
            
            # Check if range is too large (e.g., more than 10 years)
            if (parsed_end - parsed_start).days > 3650:
                raise HTTPException(
                    status_code=400,
                    detail="Date range cannot exceed 10 years"
                )
    
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date format. Use ISO format (YYYY-MM-DD): {e}"
        )
    
    return {
        "start_date": parsed_start,
        "end_date": parsed_end
    }

def get_quantum_backend_deps():
    """Get quantum backend dependencies."""
    def _get_quantum_backends(request: Request):
        # Get quantum backends from app state
        app_state = getattr(request.app, 'state', {})
        if hasattr(app_state, '__dict__'):
            app_state = app_state.__dict__
        
        quantum_backends = app_state.get('quantum_backends', {})
        
        if not quantum_backends:
            logger.warning("No quantum backends available")
        
        return quantum_backends
    
    return _get_quantum_backends

def validate_quantum_params(
    num_qubits: int = 4,
    shots: int = 1000,
    layers: int = 1
) -> Dict[str, int]:
    """Validate quantum algorithm parameters."""
    if not 1 <= num_qubits <= 20:
        raise HTTPException(
            status_code=400,
            detail="Number of qubits must be between 1 and 20"
        )
    
    if not 1 <= shots <= 100000:
        raise HTTPException(
            status_code=400,
            detail="Number of shots must be between 1 and 100,000"
        )
    
    if not 1 <= layers <= 10:
        raise HTTPException(
            status_code=400,
            detail="Number of layers must be between 1 and 10"
        )
    
    return {
        "num_qubits": num_qubits,
        "shots": shots,
        "layers": layers
    }

def validate_risk_params(
    confidence_levels: List[float] = [0.95],
    method: str = "historical"
) -> Dict[str, Any]:
    """Validate risk analysis parameters."""
    # Validate confidence levels
    for level in confidence_levels:
        if not 0.5 <= level <= 0.999:
            raise HTTPException(
                status_code=400,
                detail="Confidence levels must be between 0.5 and 0.999"
            )
    
    # Validate method
    valid_methods = ["historical", "parametric", "monte_carlo"]
    if method not in valid_methods:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid method. Must be one of: {valid_methods}"
        )
    
    return {
        "confidence_levels": confidence_levels,
        "method": method
    }

def validate_portfolio_params(
    risk_aversion: float = 1.0,
    target_return: Optional[float] = None,
    max_weight: float = 1.0,
    min_weight: float = 0.0
) -> Dict[str, Any]:
    """Validate portfolio optimization parameters."""
    if risk_aversion <= 0:
        raise HTTPException(
            status_code=400,
            detail="Risk aversion must be positive"
        )
    
    if target_return is not None and not -1 <= target_return <= 1:
        raise HTTPException(
            status_code=400,
            detail="Target return must be between -1 and 1"
        )
    
    if not 0 <= min_weight <= max_weight <= 1:
        raise HTTPException(
            status_code=400,
            detail="Weight constraints must satisfy: 0 <= min_weight <= max_weight <= 1"
        )
    
    return {
        "risk_aversion": risk_aversion,
        "target_return": target_return,
        "max_weight": max_weight,
        "min_weight": min_weight
    }

def get_cache_dependency():
    """Get cache dependency."""
    def _get_cache(request: Request):
        app_state = getattr(request.app, 'state', {})
        if hasattr(app_state, '__dict__'):
            app_state = app_state.__dict__
        
        return app_state.get('cache', {})
    
    return _get_cache

class DatabaseDependency:
    """Database dependency (placeholder for actual database)."""
    
    def __init__(self):
        self.connected = True
    
    async def get_connection(self):
        """Get database connection."""
        if not self.connected:
            raise HTTPException(status_code=503, detail="Database unavailable")
        
        # Return mock connection
        return {"type": "mock", "status": "connected"}
    
    async def close_connection(self):
        """Close database connection."""
        pass

# Global database instance
db_dependency = DatabaseDependency()

def get_db():
    """Get database dependency."""
    return db_dependency

# Custom validators
def validate_json_data(data: Any) -> Dict[str, Any]:
    """Validate JSON data structure."""
    if not isinstance(data, dict):
        raise HTTPException(
            status_code=400,
            detail="Request data must be a JSON object"
        )
    
    return data

def validate_file_type(filename: str, allowed_types: List[str] = None) -> str:
    """Validate file type."""
    if allowed_types is None:
        allowed_types = ['.csv', '.json', '.xlsx']
    
    if not any(filename.lower().endswith(ext) for ext in allowed_types):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed types: {allowed_types}"
        )
    
    return filename

# Request context dependencies
def get_request_context(request: Request) -> Dict[str, Any]:
    """Get request context information."""
    return {
        "method": request.method,
        "url": str(request.url),
        "headers": dict(request.headers),
        "client": request.client.host if request.client else None,
        "timestamp": datetime.utcnow().isoformat()
    }

def log_request_info(context: Dict[str, Any] = Depends(get_request_context)):
    """Log request information."""
    logger.info(f"Request: {context['method']} {context['url']}")
    return context

# Health check dependencies
def check_system_health():
    """Check system health dependencies."""
    def _health_check():
        # Check various system components
        health_status = {
            "database": True,  # Mock check
            "quantum_backends": True,  # Mock check
            "cache": True,  # Mock check
            "external_services": True  # Mock check
        }
        
        if not all(health_status.values()):
            raise HTTPException(
                status_code=503,
                detail="System health check failed"
            )
        
        return health_status
    
    return _health_check
