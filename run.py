#!/usr/bin/env python3
"""
Launcher for the entangle.engine quantum finance API.
"""
import os
import sys
import argparse
import uvicorn

# Automatically add the 'src' directory to the Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

def main():
    parser = argparse.ArgumentParser(description="Run the Entangle Engine API server")
    parser.add_argument("--host", default="0.0.0.0", help="Host address to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to run the server on")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()

    # Launch uvicorn pointing to the app in src/quantum_finance/api/app.py
    uvicorn.run(
        "quantum_finance.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )

if __name__ == "__main__":
    main()
