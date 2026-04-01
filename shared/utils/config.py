"""
Shared utilities for all services.
"""

import os
import json
from typing import Any, Dict
from loguru import logger
import time


class Config:
    """Global configuration."""
    
    DEBUG = os.getenv("DEBUG", "false").lower() == "true"
    ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    # Service URLs (for orchestrator)
    SINCERITY_URL = os.getenv("SINCERITY_URL", "http://sincerity-filter:8000")
    BEHA2VEC_URL = os.getenv("BEHA2VEC_URL", "http://beha2vec:8001")
    ELCREC_URL = os.getenv("ELCREC_URL", "http://elcrec:8002")
    FLOWBOOST_URL = os.getenv("FLOWBOOST_URL", "http://flowboost:8003")
    
    # LLM config (Gemini)
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.0-flash")
    LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")
    
    # Model paths
    BEHA2VEC_CHECKPOINT = os.getenv("BEHA2VEC_CHECKPOINT", "/models/beha2vec.pt")
    ELCREC_CHECKPOINT = os.getenv("ELCREC_CHECKPOINT", "/models/elcrec.pt")
    FLOWBOOST_CHECKPOINT = os.getenv("FLOWBOOST_CHECKPOINT", "/models/flowboost.pt")
    
    # Data paths
    DATA_DIR = os.getenv("DATA_DIR", "/data")
    KAGGLE_CACHE = os.getenv("KAGGLE_CACHE", "/data/google_merch_store")


def setup_logging(service_name: str):
    """Configure loguru for a service."""
    logger.remove()
    logger.add(
        lambda msg: print(msg, end=""),
        format="<level>{time:YYYY-MM-DD HH:mm:ss}</level> | <level>{level: <8}</level> | {name}:{function}:{line} - {message}",
        level=Config.LOG_LEVEL
    )
    logger.info(f"{service_name} logging initialized at {Config.LOG_LEVEL} level")


def load_json(path: str) -> Dict[str, Any]:
    """Load JSON file."""
    try:
        with open(path, 'r') as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load JSON from {path}: {e}")
        return {}


def save_json(path: str, data: Dict[str, Any]):
    """Save JSON file."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved JSON to {path}")
    except Exception as e:
        logger.error(f"Failed to save JSON to {path}: {e}")


class Timer:
    """Context manager for timing code execution."""
    def __init__(self, name: str = ""):
        self.name = name
        self.start_time = None
        self.elapsed = None
    
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, *args):
        if self.start_time is not None:
            self.elapsed = time.time() - self.start_time
            logger.info(f"{self.name} took {self.elapsed:.3f}s" if self.name else f"Elapsed: {self.elapsed:.3f}s")


def batch_list(data: list, batch_size: int):
    """Yield successive batches of size batch_size."""
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]
