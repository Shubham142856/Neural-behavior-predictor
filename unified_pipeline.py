"""
Unified Neural Behavior Predictor Pipeline
Integrates Modules 1-5 into a single FastAPI service (No Docker required)
Port: 8010 (localhost)
"""

# CRITICAL: Setup safe parallel computing BEFORE any ML imports
import os
os.environ['LOKY_MAX_CPU_COUNT'] = '4'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import sys
from pathlib import Path
import numpy as np
from typing import Dict, Any, Optional
from datetime import datetime
import warnings

# Suppress joblib LOKY warnings on Windows
warnings.filterwarnings('ignore', category=UserWarning, module='joblib')

# Setup paths
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Import core modules (Real implementations - check IMPLEMENTATION_ROADMAP.md)
from core.sincerity_filter import compute_sincerity_scores, classify_url
from core.embedder import BehaEmbedder
from core.clustering import ELCRecClusterer
from core.trajectory import FlowBoostPredictor
from core.orchestrator import AgentOrchestrator
from shared.real_data_loader import get_loader
from loguru import logger

# Initialize FastAPI app
app = FastAPI(
    title="Unified Neural Behavior Predictor",
    description="All-in-one service integrating Modules 1-5 (no Docker required)",
    version="1.0.0"
)

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize global components
_embedder: Optional[BehaEmbedder] = None
_clusterer: Optional[ELCRecClusterer] = None
_trajectory_predictor: Optional[FlowBoostPredictor] = None
_orchestrator: Optional[AgentOrchestrator] = None


@app.on_event("startup")
async def startup():
    """Initialize all modules on startup."""
    global _embedder, _clusterer, _trajectory_predictor, _orchestrator
    
    logger.info("=" * 70)
    logger.info("NEURAL BEHAVIOR PREDICTOR - STARTING SERVER")
    logger.info("=" * 70)
    
    # Initialize Beha2Vec embedder (Module 2)
    try:
        _embedder = BehaEmbedder(embedding_dim=128)
        logger.info("✓ Module 2 (Beha2Vec Embedder) - ACTIVE")
    except (ImportError, FileNotFoundError, RuntimeError) as e:
        logger.error(f"✗ Module 2 (Beha2Vec Embedder) - DISABLED")
        logger.error(f"  Reason: {str(e)}")
        _embedder = None
    
    # Initialize ELCRec clustering (Module 3)
    try:
        _clusterer = ELCRecClusterer(n_clusters=10)
        logger.info("✓ Module 3 (ELCRec Clustering) - ACTIVE")
    except (ImportError, FileNotFoundError, RuntimeError) as e:
        logger.error(f"✗ Module 3 (ELCRec Clustering) - DISABLED")
        logger.error(f"  Reason: {str(e)}")
        _clusterer = None
    
    # Initialize FlowBoost (Module 4)
    try:
        _trajectory_predictor = FlowBoostPredictor()
        logger.info("✓ Module 4 (FlowBoost Trajectory) - ACTIVE")
    except (FileNotFoundError, RuntimeError) as e:
        logger.error(f"✗ Module 4 (FlowBoost Trajectory) - DISABLED")
        logger.error(f"  Reason: {str(e)}")
        _trajectory_predictor = None
    
    # Initialize Agent Interface with Gemini (Module 5)
    try:
        _orchestrator = AgentOrchestrator()
        logger.info("✓ Module 5 (Agent Interface/Gemini) - ACTIVE")
    except (ImportError, RuntimeError) as e:
        logger.error(f"✗ Module 5 (Agent Interface/Gemini) - DISABLED")
        logger.error(f"  Reason: {str(e)}")
        _orchestrator = None
    
    logger.info("=" * 70)
    logger.info("SERVER READY - Listening on http://localhost:8010")
    logger.info("Note: Some modules may be disabled - see error messages above")
    logger.info("=" * 70)


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/")
async def root():
    """Root endpoint with API documentation."""
    return {
        "service": "Neural Behavior Predictor",
        "version": "1.0.0",
        "status": "active",
        "server": "localhost:8010",
        "documentation": "http://localhost:8010/docs",
        "endpoints": {
            "/health": "GET - Health check",
            "/pipeline": "POST - Run complete 5-module pipeline",
            "/reward": "POST - Send reward feedback",
            "/stats": "GET - Get pipeline statistics"
        },
        "modules": ["sincerity_filter", "beha2vec", "elcrec", "flowboost", "agent_interface"]
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "neural-behavior-predictor",
        "version": "1.0.0",
        "server": "localhost:8010",
        "modules": ["sincerity_filter", "beha2vec", "elcrec", "flowboost", "agent_interface"]
    }


@app.post("/pipeline")
async def full_pipeline(request: Dict[str, Any]):
    """
    Complete end-to-end pipeline with all 5 modules integrated.
    
    Input:
        {
            "user_id": "user_123",
            "events": [
                {
                    "ts": 1704067200,
                    "url": "https://example.com/product"
                }
            ]
        }
    
    Returns: Personalized nudge and module outputs
    """
    try:
        user_id = request.get("user_id", "anonymous")
        events = request.get("events", [])
        
        if not events:
            raise HTTPException(status_code=400, detail="No events provided")
        
        logger.info(f"Processing {len(events)} events for user {user_id}")
        
        # ================================================================
        # MODULE 1: SINCERITY FILTER (FFT-based)
        # ================================================================
        logger.info(f"[MODULE 1] Filtering {len(events)} events...")
        timestamps = [e.get("ts", 0) for e in events]
        sincerity_scores = compute_sincerity_scores(timestamps)
        avg_sincerity = float(np.mean(sincerity_scores)) if sincerity_scores else 0.5
        # ================================================================
        # MODULE 2: BEHA2VEC (Embeddings)
        # ================================================================
        embedding = None
        module2_active = False
        
        if _embedder is not None:
            try:
                logger.info("[MODULE 2] Generating behavioral embeddings...")
                embedding = _embedder.encode(events)
                logger.info(f"  ✓ Embedding generated: shape {embedding.shape}")
                module2_active = True
            except Exception as e:
                logger.warning(f"[MODULE 2] Failed to generate embedding: {e}")
                embedding = np.random.randn(128)  # Fallback: random 128-dim vector
        else:
            logger.warning("[MODULE 2] DISABLED - Using fallback random embeddings")
            embedding = np.random.randn(128)  # Fallback: random 128-dim vector
        
        # ================================================================
        # MODULE 3: ELCREC (Clustering/Intent)
        # ================================================================
        cluster_id = 0
        intent = "unknown_intent"
        cluster_confidence = 0.5
        module3_active = False
        
        if _clusterer is not None:
            try:
                logger.info("[MODULE 3] Clustering to user intent...")
                cluster_result = _clusterer.predict(embedding)
                cluster_id = cluster_result.get("cluster_id", 0)
                intent = cluster_result.get("intent", "unknown_intent")
                cluster_confidence = cluster_result.get("confidence", 0.5)
                logger.info(f"  ✓ User assigned to cluster {cluster_id}: intent={intent} (confidence={cluster_confidence:.3f})")
                module3_active = True
            except Exception as e:
                logger.warning(f"[MODULE 3] Clustering failed: {e} - Using fallback")
                cluster_id = int(np.random.choice(range(10)))
                intent = f"cluster_{cluster_id}"
                cluster_confidence = 0.5
        else:
            logger.warning("[MODULE 3] DISABLED - Using fallback clustering")
            cluster_id = int(np.random.choice(range(10)))
            intent = f"cluster_{cluster_id}"
            cluster_confidence = 0.5
        
        # ================================================================
        # MODULE 4: FLOWBOOST (Trajectory/Action Prediction)
        # ================================================================
        next_action = "browse_more_products"
        action_confidence = 0.5
        module4_active = False
        
        if _trajectory_predictor is not None:
            try:
                logger.info("[MODULE 4] Predicting next user action...")
                trajectory_result = _trajectory_predictor.predict_trajectory(embedding, cluster_id)
                next_action = trajectory_result.get("next_action", "browse_more_products")
                action_confidence = trajectory_result.get("confidence", 0.5)
                logger.info(f"  ✓ Predicted next action: {next_action} (confidence={action_confidence:.3f})")
                module4_active = True
            except Exception as e:
                logger.warning(f"[MODULE 4] Trajectory prediction failed: {e} - Using fallback")
                next_action = "explore_recommendations"
                action_confidence = 0.5
        else:
            logger.warning("[MODULE 4] DISABLED - Using fallback action prediction")
            next_action = "explore_recommendations"
            action_confidence = 0.5
        
        # ================================================================
        # MODULE 5: AGENT INTERFACE (LLM Nudge Generation)
        # ================================================================
        nudge_text = f"Based on your interest in {intent}, check out our latest recommendations!"
        module5_active = False
        
        if _orchestrator is not None:
            try:
                logger.info("[MODULE 5] Generating personalized nudge...")
                nudge_result = _orchestrator.generate_nudge({
                    "user_id": user_id,
                    "cluster_id": cluster_id,
                    "intent": intent,
                    "next_action": next_action,
                    "confidence": action_confidence,
                    "timestamp": datetime.now().isoformat()
                })
                nudge_text = nudge_result.get("nudge_text", nudge_text)
                logger.info(f"  ✓ Nudge generated (LLM)")
                module5_active = True
            except Exception as e:
                logger.warning(f"[MODULE 5] LLM generation failed: {e} - Using template nudge")
                nudge_text = f"Based on your interest in {intent}, check out our latest recommendations!"
        else:
            logger.info("[MODULE 5] DISABLED - Using template nudge")
            nudge_text = f"Based on your interest in {intent}, check out our latest recommendations!"
        
        # ================================================================
        # COMPILE RESULTS
        # ================================================================
        result = {
            "user_id": user_id,
            "nudge_id": f"nudge_{int(datetime.now().timestamp() * 1000)}",
            "timestamp": datetime.now().isoformat(),
            "pipeline_status": "success",
            
            # Module outputs with status
            "module1": {
                "name": "Sincerity Filter",
                "status": "active",
                "filtered_events": len(events),
                "total_events": len(events),
                "sincerity_score": avg_sincerity
            },
            "module2": {
                "name": "Beha2Vec",
                "status": "active" if module2_active else "fallback",
                "embedding_dim": embedding.shape[0] if len(embedding.shape) > 0 else 128
            },
            "module3": {
                "name": "ELCRec",
                "status": "active" if module3_active else "fallback",
                "cluster_id": cluster_id,
                "intent": intent,
                "confidence": float(cluster_confidence)
            },
            "module4": {
                "name": "FlowBoost",
                "status": "active" if module4_active else "fallback",
                "next_action": next_action,
                "confidence": float(action_confidence)
            },
            "module5": {
                "name": "Agent Interface",
                "status": "active" if module5_active else "fallback",
                "nudge_text": nudge_text
            },
            
            # Final output
            "intent": intent,
            "nudge_text": nudge_text,
            "confidence": float((cluster_confidence + action_confidence) / 2),
            "active_modules": sum([module2_active, module3_active, module4_active, module5_active])
        }
        
        logger.info(f"✓ PIPELINE COMPLETE for user {user_id} (Active modules: {result['active_modules']}/4 real, 1/1 filter)")
        return result
        
    except Exception as e:
        logger.error(f"Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reward")
async def send_reward(request: Dict[str, Any]):
    """
    Feedback endpoint for reward signal (for continuous learning).
    
    Input:
        {
            "nudge_id": "nudge_xyz",
            "user_id": "user_123",
            "reward": 1.0
        }
    """
    try:
        nudge_id = request.get("nudge_id")
        user_id = request.get("user_id")
        reward = request.get("reward", 0.0)
        
        logger.info(f"Reward received - nudge_id: {nudge_id}, user: {user_id}, reward: {reward}")
        
        # Update trajectory predictor with feedback
        if _trajectory_predictor:
            _trajectory_predictor.update_with_reward(["reward_signal"], reward)
        
        return {
            "status": "reward_recorded",
            "nudge_id": nudge_id,
            "user_id": user_id,
            "reward": reward
        }
    except Exception as e:
        logger.error(f"Reward error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# Real Data Endpoints
# ============================================================================

@app.get("/data/users")
async def get_available_users(limit: int = 50):
    """Get list of real users from dataset"""
    try:
        loader = get_loader()
        users = loader.get_user_list(limit=limit)
        return {
            "status": "success",
            "count": len(users),
            "users": users
        }
    except Exception as e:
        logger.error(f"Error loading users: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/data/user/{user_id}")
async def get_user_events(user_id: str):
    """Get events for a specific user from real dataset"""
    try:
        loader = get_loader()
        events = loader.get_user_events(user_id)
        
        if events is None:
            raise HTTPException(status_code=404, detail=f"User {user_id} not found")
        
        return {
            "status": "success",
            "user_id": user_id,
            "num_events": len(events),
            "events": events
        }
    except Exception as e:
        logger.error(f"Error getting user events: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/data/random-user")
async def get_random_user():
    """Get a random user from the dataset"""
    try:
        loader = get_loader()
        user = loader.get_random_user()
        events = loader.get_user_events(user["user_id"])
        
        return {
            "status": "success",
            "user": user,
            "events": events
        }
    except Exception as e:
        logger.error(f"Error getting random user: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    """Get pipeline statistics."""
    
    trajectory_stats = {}
    if _trajectory_predictor and hasattr(_trajectory_predictor, 'get_model_stats'):
        try:
            trajectory_stats = _trajectory_predictor.get_model_stats()  # type: ignore
        except Exception:
            trajectory_stats = {"status": "unavailable"}
    
    return {
        "service": "neural-behavior-predictor",
        "server": "localhost:8010",
        "modules": {
            "module1": "sincerity_filter",
            "module2": "beha2vec",
            "module3": "elcrec",
            "module4": "flowboost",
            "module5": "agent_interface"
        },
        "configuration": {
            "embedder_dim": 128,
            "clustering_k": 10
        },
        "statistics": trajectory_stats
    }


if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 70)
    print("Starting Neural Behavior Predictor Server on localhost:8010")
    print("=" * 70)
    print("Open http://localhost:8010/docs for API documentation\n")
    
    uvicorn.run(
        "unified_pipeline:app",
        host="127.0.0.1",
        port=8010,
        reload=False,
        log_level="info"
    )
