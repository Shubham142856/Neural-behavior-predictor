#!/usr/bin/env python3
"""
Neural Behavior Predictor - Server Launcher
Starts the unified FastAPI service on localhost:8010
No Docker required - all 5 modules integrated
"""

import os
import sys
import uvicorn
from pathlib import Path

# Load environment variables from .env
from dotenv import load_dotenv
load_dotenv()

# Verify Gemini API key
gemini_key = os.getenv("GEMINI_API_KEY")
if not gemini_key:
    print("\n⚠️  WARNING: GEMINI_API_KEY not set")
    print("   Module 5 (Gemini Agent) will be disabled")
    print("   To enable: Setup guide in README.md\n")
    print("   To enable Gemini: set GEMINI_API_KEY=... in .env")
else:
    print(f"✓ Gemini API Key configured: {gemini_key[:20]}...{gemini_key[-4:]}")

# Start server
if __name__ == "__main__":
    import uvicorn
    
    print("=" * 80)
    print("UNIFIED NEURAL BEHAVIOR PREDICTOR - STARTING SERVER")
    print("=" * 80)
    print("\nServer Configuration:")
    print("  • Host: 0.0.0.0 (all interfaces)")
    print("  • Port: 8010")
    print("  • Modules: 1-5 integrated (no Docker)")
    print("  • API: http://localhost:8010")
    print("  • Docs: http://localhost:8010/docs")
    print("\nEndpoints:")
    print("  POST /pipeline         - Full end-to-end pipeline")
    print("  POST /reward           - Feedback/reward signal")
    print("  GET  /health           - Health check")
    print("  GET  /stats            - Pipeline statistics")
    print("\nPress Ctrl+C to stop server")
    print("=" * 80 + "\n")
    
    uvicorn.run(
        "unified_pipeline:app",
        host="0.0.0.0",
        port=8010,
        reload=True,
        log_level="info"
    )
