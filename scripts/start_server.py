#!/usr/bin/env python3
"""
START NEURAL BEHAVIOR PREDICTOR SERVER
Unified pipeline on localhost:8010 - All 5 modules integrated
No Docker required
"""

import os
import sys
from pathlib import Path

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Check Gemini API key
gemini_key = os.getenv("GEMINI_API_KEY")
if not gemini_key:
    print("\n⚠️  WARNING: GEMINI_API_KEY not set")
    print("   Module 5 (Gemini Agent) will be disabled")
    print("   To enable: Get key from https://makersuite.google.com/app/apikey")
    print("   Then: Edit .env file and add GEMINI_API_KEY=your-key\n")

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

print("\n" + "=" * 70)
print("NEURAL BEHAVIOR PREDICTOR - STARTING SERVER")
print("=" * 70)
print("\nServer will start on: http://localhost:8010")
print("API Documentation: http://localhost:8010/docs")
print("\nWatch the startup messages to see which modules are ACTIVE/DISABLED")
print("=" * 70 + "\n")

# Import and run the unified pipeline
from unified_pipeline import app
import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8010,
        log_level="info"
    )
