"""
Environment Configuration Loader
Loads API keys and configuration from .env file
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger

# Load .env file from project root (go up 3 levels: shared/utils/env_loader.py -> shared/utils -> shared -> root)
PROJECT_ROOT = Path(__file__).parent.parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

if ENV_FILE.exists():
    load_dotenv(ENV_FILE)
    logger.info(f"✓ Loaded environment from {ENV_FILE}")
else:
    logger.warning(f"⚠️  .env file not found at {ENV_FILE}")
    logger.info("Copy .env.example to .env and fill in your API keys")


class EnvConfig:
    """Environment variable accessor with defaults"""
    
    @staticmethod
    def get_gemini_api_key():
        """Get Gemini API key securely from environment"""
        key = os.getenv("GEMINI_API_KEY")
        if key:
            masked = f"{key[:10]}...{key[-4:]}"
            logger.info(f"✓ Gemini API Key configured: {masked}")
            return key
        logger.warning("⚠️  GEMINI_API_KEY not set")
        return None
    
    @staticmethod
    def get_openai_api_key():
        """Get OpenAI API key securely from environment"""
        key = os.getenv("OPENAI_API_KEY")
        if key:
            masked = f"{key[:10]}...{key[-4:]}"
            logger.info(f"✓ OpenAI API Key configured: {masked}")
            return key
        return None
    
    @staticmethod
    def get_anthropic_api_key():
        """Get Anthropic API key securely from environment"""
        key = os.getenv("ANTHROPIC_API_KEY")
        if key:
            masked = f"{key[:10]}...{key[-4:]}"
            logger.info(f"✓ Anthropic API Key configured: {masked}")
            return key
        return None
    
    @staticmethod
    def get_llm_provider():
        """Auto-detect LLM provider from available keys"""
        if EnvConfig.get_openai_api_key():
            return "openai"
        elif EnvConfig.get_gemini_api_key():
            return "gemini"
        elif EnvConfig.get_anthropic_api_key():
            return "anthropic"
        else:
            logger.warning("⚠️  No LLM API key found, using MOCK provider")
            return "mock"


# Initialize config on import
if __name__ != "__main__":
    provider = EnvConfig.get_llm_provider()
    logger.info(f"LLM Provider: {provider}")
