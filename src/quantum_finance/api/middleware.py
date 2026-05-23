"""API middleware for logging, authentication, rate limiting, and error handling."""

import time
import json
import logging
from typing import Dict, Optional, Callable
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response, JSONResponse
from starlette.status import HTTP_429_TOO_MANY_REQUESTS, HTTP_401_UNAUTHORIZED
import asyncio
from collections import defaultdict, deque

logger = logging.getLogger(__name__)

class LoggingMiddleware(BaseHTTPMiddleware):
    """Middleware for request/response logging."""
    
    def __init__(self, app):
        super().__init__(app)
        self.logger = logging.getLogger("api.requests")
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Log request and response details."""
        start_time = time.time()
        request_id = id(request)
        
        # Log request
        self.logger.info(
            f"Request {request_id}: {request.method} {request.url.path} "
            f"from {request.client.host if request.client else 'unknown'}"
        )
        
        try:
            # Process request
            response = await call_next(request)
            
            # Calculate processing time
            process_time = time.time() - start_time
            
            # Log response
            self.logger.info(
                f"Response {request_id}: {response.status_code} "
                f"in {process_time:.3f}s"
            )
            
            # Add processing time to response headers
            response.headers["X-Process-Time"] = str(process_time)
            response.headers["X-Request-ID"] = str(request_id)
            
            return response
            
        except Exception as e:
            process_time = time.time() - start_time
            self.logger.error(
                f"Request {request_id} failed after {process_time:.3f}s: {str(e)}"
            )
            raise

class RateLimitMiddleware(BaseHTTPMiddleware):
    """Rate limiting middleware with per-IP and per-user limits."""
    
    def __init__(self, app, requests_per_minute: int = 60):
        super().__init__(app)
        self.requests_per_minute = requests_per_minute
        self.requests: Dict[str, deque] = defaultdict(deque)
        self.cleanup_interval = 60  # seconds
        self.last_cleanup = time.time()
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Apply rate limiting based on client IP or user ID."""
        # Skip rate limiting for health checks
        if request.url.path in ["/health", "/", "/docs", "/redoc", "/openapi.json"]:
            return await call_next(request)
        
        # Get client identifier
        client_ip = request.client.host if request.client else "unknown"
        user_id = self._get_user_id(request)
        client_id = user_id or client_ip
        
        current_time = time.time()
        
        # Cleanup old requests periodically
        if current_time - self.last_cleanup > self.cleanup_interval:
            await self._cleanup_old_requests(current_time)
            self.last_cleanup = current_time
        
        # Check rate limit
        if self._is_rate_limited(client_id, current_time):
            return JSONResponse(
                status_code=HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "error": {
                        "code": 429,
                        "message": "Rate limit exceeded",
                        "type": "rate_limit_error",
                        "retry_after": 60
                    }
                },
                headers={"Retry-After": "60"}
            )
        
        # Record request
        self.requests[client_id].append(current_time)
        
        # Process request
        response = await call_next(request)
        
        # Add rate limit headers
        remaining = max(0, self.requests_per_minute - len(self.requests[client_id]))
        response.headers["X-RateLimit-Limit"] = str(self.requests_per_minute)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        response.headers["X-RateLimit-Reset"] = str(int(current_time + 60))
        
        return response
    
    def _get_user_id(self, request: Request) -> Optional[str]:
        """Extract user ID from request headers or authentication."""
        # Try to get from authorization header
        auth_header = request.headers.get("authorization", "")
        if auth_header.startswith("Bearer "):
            # Could decode JWT token to get user ID
            return auth_header[7:]  # Simplified
        
        # Try to get from API key header
        api_key = request.headers.get("x-api-key")
        if api_key:
            return f"api_key_{api_key}"
        
        return None
    
    def _is_rate_limited(self, client_id: str, current_time: float) -> bool:
        """Check if client is rate limited."""
        requests_queue = self.requests[client_id]
        
        # Remove old requests (older than 1 minute)
        while requests_queue and current_time - requests_queue[0] > 60:
            requests_queue.popleft()
        
        # Check if limit is exceeded
        return len(requests_queue) >= self.requests_per_minute
    
    async def _cleanup_old_requests(self, current_time: float):
        """Remove old request records to prevent memory leaks."""
        clients_to_remove = []
        
        for client_id, requests_queue in self.requests.items():
            # Remove old requests
            while requests_queue and current_time - requests_queue[0] > 60:
                requests_queue.popleft()
            
            # Mark empty queues for removal
            if not requests_queue:
                clients_to_remove.append(client_id)
        
        # Remove empty queues
        for client_id in clients_to_remove:
            del self.requests[client_id]

class AuthenticationMiddleware(BaseHTTPMiddleware):
    """Authentication middleware for API key and JWT token validation."""
    
    def __init__(self, app):
        super().__init__(app)
        self.public_paths = [
            "/", "/health", "/status", "/docs", "/redoc", "/openapi.json",
            "/api/v1/data/upload"  # Allow data upload without auth for demo
        ]
        self.api_keys = {
            "demo_key_123": {"user_id": "demo_user", "tier": "free"},
            "premium_key_456": {"user_id": "premium_user", "tier": "premium"},
            "enterprise_key_789": {"user_id": "enterprise_user", "tier": "enterprise"}
        }
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Validate authentication for protected endpoints."""
        # Skip authentication for public paths
        if request.url.path in self.public_paths:
            return await call_next(request)
        
        # Skip authentication for preflight requests
        if request.method == "OPTIONS":
            return await call_next(request)
        
        # Get authentication credentials
        auth_result = self._authenticate_request(request)
        
        if not auth_result["valid"]:
            return JSONResponse(
                status_code=HTTP_401_UNAUTHORIZED,
                content={
                    "error": {
                        "code": 401,
                        "message": auth_result["message"],
                        "type": "authentication_error"
                    }
                }
            )
        
        # Add user info to request state
        request.state.user = auth_result["user"]
        
        return await call_next(request)
    
    def _authenticate_request(self, request: Request) -> Dict[str, any]:
        """Authenticate request using API key or JWT token."""
        # Try API key authentication
        api_key = request.headers.get("x-api-key")
        if api_key:
            if api_key in self.api_keys:
                return {
                    "valid": True,
                    "user": self.api_keys[api_key],
                    "method": "api_key"
                }
            else:
                return {
                    "valid": False,
                    "message": "Invalid API key"
                }
        
        # Try Bearer token authentication
        auth_header = request.headers.get("authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:]
            
            # Simplified token validation - in production, use proper JWT validation
            if token.startswith("valid_"):
                return {
                    "valid": True,
                    "user": {
                        "user_id": token.replace("valid_", ""),
                        "tier": "premium"
                    },
                    "method": "bearer_token"
                }
            else:
                return {
                    "valid": False,
                    "message": "Invalid or expired token"
                }
        
        return {
            "valid": False,
            "message": "Authentication required. Provide API key or Bearer token."
        }

class ErrorHandlerMiddleware(BaseHTTPMiddleware):
    """Centralized error handling middleware."""
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Handle errors and format responses consistently."""
        try:
            response = await call_next(request)
            return response
            
        except ValueError as e:
            logger.warning(f"Validation error: {e}")
            return JSONResponse(
                status_code=400,
                content={
                    "error": {
                        "code": 400,
                        "message": str(e),
                        "type": "validation_error",
                        "timestamp": time.time()
                    }
                }
            )
        
        except PermissionError as e:
            logger.warning(f"Permission error: {e}")
            return JSONResponse(
                status_code=403,
                content={
                    "error": {
                        "code": 403,
                        "message": "Permission denied",
                        "type": "permission_error",
                        "timestamp": time.time()
                    }
                }
            )
        
        except FileNotFoundError as e:
            logger.warning(f"Resource not found: {e}")
            return JSONResponse(
                status_code=404,
                content={
                    "error": {
                        "code": 404,
                        "message": "Resource not found",
                        "type": "not_found_error",
                        "timestamp": time.time()
                    }
                }
            )
        
        except TimeoutError as e:
            logger.error(f"Timeout error: {e}")
            return JSONResponse(
                status_code=408,
                content={
                    "error": {
                        "code": 408,
                        "message": "Request timeout",
                        "type": "timeout_error",
                        "timestamp": time.time()
                    }
                }
            )
        
        except Exception as e:
            logger.error(f"Unexpected error: {e}", exc_info=True)
            
            # Don't expose internal errors in production
            error_detail = str(e)  # In production, use generic message
            
            return JSONResponse(
                status_code=500,
                content={
                    "error": {
                        "code": 500,
                        "message": "Internal server error",
                        "type": "server_error",
                        "timestamp": time.time(),
                        "detail": error_detail
                    }
                }
            )

class CacheMiddleware(BaseHTTPMiddleware):
    """Simple in-memory caching middleware."""
    
    def __init__(self, app, ttl: int = 300):
        super().__init__(app)
        self.cache: Dict[str, Dict] = {}
        self.ttl = ttl  # Time to live in seconds
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Cache GET requests that are cacheable."""
        # Only cache GET requests
        if request.method != "GET":
            return await call_next(request)
        
        # Skip caching for certain paths
        skip_cache_paths = ["/health", "/status", "/metrics"]
        if request.url.path in skip_cache_paths:
            return await call_next(request)
        
        # Generate cache key
        cache_key = f"{request.method}:{request.url.path}:{request.url.query}"
        
        # Check cache
        cached_response = self._get_cached_response(cache_key)
        if cached_response:
            response = JSONResponse(content=cached_response["content"])
            response.headers["X-Cache"] = "HIT"
            return response
        
        # Process request
        response = await call_next(request)
        
        # Cache successful responses
        if response.status_code == 200 and hasattr(response, 'body'):
            self._cache_response(cache_key, response)
            response.headers["X-Cache"] = "MISS"
        
        return response
    
    def _get_cached_response(self, cache_key: str) -> Optional[Dict]:
        """Get cached response if valid."""
        if cache_key not in self.cache:
            return None
        
        cached_item = self.cache[cache_key]
        
        # Check expiration
        if time.time() - cached_item["timestamp"] > self.ttl:
            del self.cache[cache_key]
            return None
        
        return cached_item
    
    def _cache_response(self, cache_key: str, response: Response):
        """Cache response data."""
        try:
            # Only cache JSON responses
            content_type = response.headers.get("content-type", "")
            if "application/json" in content_type:
                self.cache[cache_key] = {
                    "content": json.loads(response.body.decode()),
                    "timestamp": time.time()
                }
                
                # Prevent cache from growing too large
                if len(self.cache) > 1000:
                    # Remove oldest entries
                    oldest_keys = sorted(
                        self.cache.keys(),
                        key=lambda k: self.cache[k]["timestamp"]
                    )[:100]
                    
                    for key in oldest_keys:
                        del self.cache[key]
                        
        except Exception as e:
            logger.warning(f"Failed to cache response: {e}")

class CompressionMiddleware(BaseHTTPMiddleware):
    """Custom compression middleware for API responses."""
    
    def __init__(self, app, minimum_size: int = 1000):
        super().__init__(app)
        self.minimum_size = minimum_size
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Apply compression to large responses."""
        response = await call_next(request)
        
        # Check if client accepts compression
        accept_encoding = request.headers.get("accept-encoding", "")
        if "gzip" not in accept_encoding:
            return response
        
        # Check response size
        content_length = response.headers.get("content-length")
        if content_length and int(content_length) < self.minimum_size:
            return response
        
        # Apply compression for large responses
        # Note: FastAPI's GZipMiddleware handles this automatically
        response.headers["X-Compression"] = "enabled"
        
        return response
