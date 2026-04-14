"""
Unified Neural Behavior Predictor v2.0 - FastAPI Microservice
Integrates ALL Modules 1-5 with complete enhancements
Port: 8010
"""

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
import torch
from typing import Dict, Any, Optional, List
from datetime import datetime
import warnings
import json

warnings.filterwarnings('ignore', category=UserWarning)

# Setup paths
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from loguru import logger

# Import v2.0 modules
from shared.preprocessing.augmentation import DifferentiatedAugmentation, PIIIdentifier
from modules.beha2vec.hybrid_encoder_v2 import HybridBeha2Vec, triplet_loss
from core.clustering_v2 import LearnableClusteringV2
from core.trajectory_v2 import RewardGuidedPredictor
from core.orchestrator_v2 import AgentOrchestratorV2

# Initialize FastAPI app
app = FastAPI(
    title="Neural Behavior Predictor v2.0",
    description="Microservice with all Module 1-5 enhancements integrated",
    version="2.0.0"
)

# Add CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global components
augmenter: Optional[DifferentiatedAugmentation] = None
pii_identifier: Optional[PIIIdentifier] = None
encoder: Optional[HybridBeha2Vec] = None
clusterer: Optional[LearnableClusteringV2] = None
trajectory_predictor: Optional[RewardGuidedPredictor] = None
orchestrator: Optional[AgentOrchestratorV2] = None

# In-memory stats
reward_buffer = []
interaction_count = 0
total_reward = 0.0

# Action vocabulary for encoding
ACTION_VOCAB = {
    "view_product": 0, "add_to_cart": 1, "remove_from_cart": 2,
    "purchase": 3, "wishlist": 4, "search": 5, "filter": 6,
    "sort": 7, "page_view": 8, "scroll": 9
}

DEVICE_VOCAB = {"mobile": 0, "desktop": 1, "tablet": 2}
COUNTRY_VOCAB = {"US": 0, "UK": 1, "CA": 2, "AU": 3, "DE": 4, "FR": 5, "JP": 6, "IN": 7, "BR": 8, "MX": 9}


def tokenize_events(events: List[Dict[str, Any]]) -> List[int]:
    """Convert events to token IDs."""
    tokens = []
    for event in events:
        action = event.get("action", "page_view")
        token_id = ACTION_VOCAB.get(action, ACTION_VOCAB["page_view"])
        tokens.append(token_id)
    return tokens if tokens else [ACTION_VOCAB["page_view"]]


@app.on_event("startup")
async def startup():
    """Initialize all v2.0 modules."""
    global augmenter, pii_identifier, encoder, clusterer, trajectory_predictor, orchestrator
    
    logger.info("=" * 80)
    logger.info("NEURAL BEHAVIOR PREDICTOR v2.0 - MICROSERVICE STARTING")
    logger.info("=" * 80)
    
    try:
        # Module 1: Augmentation & PII Identification
        augmenter = DifferentiatedAugmentation(threshold=5)
        pii_identifier = PIIIdentifier()
        logger.info("✅ Module 1: Telemetry & Perception (Augmentation + PII ID) - INITIALIZED")
    except Exception as e:
        logger.error(f"❌ Module 1 failed: {e}")
        augmenter = None
        pii_identifier = None
    
    try:
        # Module 2: Hybrid Encoder (Transformer + GRU)
        encoder = HybridBeha2Vec(
            vocab_size=len(ACTION_VOCAB),
            embedding_dim=128,
            transformer_heads=4,
            gru_hidden_dim=128
        )
        encoder.eval()
        logger.info("✅ Module 2: Hybrid Encoder (Transformer + GRU + FiLM) - INITIALIZED")
    except Exception as e:
        logger.error(f"❌ Module 2 failed: {e}")
        encoder = None
    
    try:
        # Module 3: Intent-Assisted Clustering
        clusterer = LearnableClusteringV2(
            embedding_dim=128,
            n_clusters=10
        )
        clusterer.eval()
        logger.info("✅ Module 3: Intent-Assisted Clustering (ICL + Momentum) - INITIALIZED")
    except Exception as e:
        logger.error(f"❌ Module 3 failed: {e}")
        clusterer = None
    
    try:
        # Module 4: Reward-Guided Predictor
        trajectory_predictor = RewardGuidedPredictor(
            sequence_dim=128,
            hidden_dim=256,
            output_dim=128
        )
        trajectory_predictor.eval()
        logger.info("✅ Module 4: Trajectory Predictor (Reward-Guided CFM) - INITIALIZED")
    except Exception as e:
        logger.error(f"❌ Module 4 failed: {e}")
        trajectory_predictor = None
    
    try:
        # Module 5: Orchestrator with Dynamic Persona Synthesis
        orchestrator = AgentOrchestratorV2(num_clusters=10)
        logger.info("✅ Module 5: Orchestrator (Dynamic Persona + Feedback Loop) - INITIALIZED")
    except Exception as e:
        logger.error(f"❌ Module 5 failed: {e}")
        orchestrator = None
    
    logger.info("=" * 80)
    logger.info("📡 SERVER READY - Accessible at http://localhost:8010")
    logger.info("📚 API Docs:   http://localhost:8010/docs")
    logger.info("=" * 80)


# =====================================================================
# API ENDPOINTS
# =====================================================================

@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": "Neural Behavior Predictor v2.0",
        "version": "2.0.0",
        "status": "🟢 ACTIVE",
        "server": "http://localhost:8010",
        "documentation": "http://localhost:8010/docs",
        "endpoints": {
            "GET /": "This endpoint",
            "GET /health": "Health check with module status",
            "POST /pipeline": "Run complete 5-module pipeline",
            "POST /reward": "Log user feedback for continuous learning",
            "GET /stats": "Get system statistics",
            "GET /modules": "Check active modules"
        },
        "modules_v2": {
            "Module1": "Telemetry & Perception (Augmentation + PII)",
            "Module2": "Sequence Encoding (Hybrid Encoder + Triplet Loss)",
            "Module3": "Intent Discovery (ICL + Momentum)",
            "Module4": "Prediction (Reward-Guided CFM)",
            "Module5": "Orchestration (Dynamic Personas + Feedback)"
        }
    }


@app.get("/health")
async def health_check():
    """Health check - returns status of all modules."""
    return {
        "status": "🟢 HEALTHY",
        "service": "Neural Behavior Predictor v2.0",
        "timestamp": datetime.now().isoformat(),
        "modules": {
            "Module1_Augmentation": "✅" if augmenter else "❌",
            "Module2_Encoder": "✅" if encoder else "❌",
            "Module3_Clustering": "✅" if clusterer else "❌",
            "Module4_Trajectory": "✅" if trajectory_predictor else "❌",
            "Module5_Orchestrator": "✅" if orchestrator else "❌"
        },
        "stats": {
            "total_interactions": interaction_count,
            "avg_reward": total_reward / max(interaction_count, 1)
        }
    }


@app.get("/modules")
async def get_modules_status():
    """Get detailed status of each module."""
    return {
        "Module1": {
            "name": "Telemetry & Perception",
            "status": "✅ ACTIVE" if augmenter else "❌ INACTIVE",
            "features": ["Differentiated Augmentation", "PII Identification", "Learnable Spectral Filter"]
        },
        "Module2": {
            "name": "Sequence Encoding",
            "status": "✅ ACTIVE" if encoder else "❌ INACTIVE",
            "features": ["Transformer Encoder", "GRU Encoder", "Learnable Fusion (γ)", "FiLM Context Injection", "Triplet Loss"],
            "output_dim": 128
        },
        "Module3": {
            "name": "Latent Intent Discovery",
            "status": "✅ ACTIVE" if clusterer else "❌ INACTIVE",
            "features": ["Learnable Cluster Centers", "Intent-Assisted Contrastive Learning", "Momentum Updates (0.99)", "Dual-Component Loss"],
            "clusters": 10
        },
        "Module4": {
            "name": "Prediction & Projection",
            "status": "✅ ACTIVE" if trajectory_predictor else "❌ INACTIVE",
            "features": ["Set Transformer", "Reward-Guided CFM", "Teacher-Student Consistency", "Wasserstein Regularization"]
        },
        "Module5": {
            "name": "Orchestration & Execution",
            "status": "✅ ACTIVE" if orchestrator else "❌ INACTIVE",
            "features": ["Dynamic Persona Synthesis", "Complete Feedback Loop", "Environment-Aware Execution"]
        }
    }


@app.post("/pipeline")
async def pipeline(request: Dict[str, Any]):
    """
    Complete end-to-end pipeline with all 5 v2.0 modules.
    
    Example:
    {
        "user_id": "user_123",
        "device": "mobile",
        "country": "US",
        "events": [
            {"action": "view_product", "url": "https://shop.com/product1"},
            {"action": "add_to_cart", "url": "https://shop.com/product1"},
            {"action": "view_product", "url": "https://shop.com/product2"}
        ]
    }
    
    Returns: Full pipeline output with cluster assignment, persona, and nudge
    """
    try:
        user_id = request.get("user_id", "anonymous")
        device = request.get("device", "mobile")
        country = request.get("country", "US")
        events = request.get("events", [])
        
        if not events:
            raise HTTPException(status_code=400, detail="No events provided")
        
        logger.info(f"\n{'='*60}")
        logger.info(f"🚀 PIPELINE START - User: {user_id}, Device: {device}, Country: {country}")
        logger.info(f"{'='*60}")
        
        # ================================================================
        # MODULE 1: TELEMETRY & PERCEPTION
        # ================================================================
        logger.info(f"\n[MODULE 1] Processing {len(events)} events...")
        
        if not augmenter or not pii_identifier:
            raise HTTPException(status_code=500, detail="Module 1 not initialized")
        
        # Create stable user ID from PII
        email = request.get("email", f"{user_id}@example.com")
        stable_user_id = pii_identifier.create_stable_user_id(email)
        logger.info(f"  ✓ Stable User ID: {stable_user_id}")
        
        # Augment events
        event_sequence = [e.get("action", "page_view") for e in events]
        augmented_events = augmenter.augment(event_sequence)
        logger.info(f"  ✓ Events augmented: {len(event_sequence)} → {len(augmented_events)}")
        
        # ================================================================
        # MODULE 2: SEQUENCE ENCODING
        # ================================================================
        logger.info(f"\n[MODULE 2] Encoding sequence...")
        
        if not encoder:
            raise HTTPException(status_code=500, detail="Module 2 not initialized")
        
        # Tokenize augmented events
        tokens = tokenize_events([{"action": a} for a in augmented_events])
        tokens_tensor = torch.LongTensor(tokens).unsqueeze(0)
        
        # Add context
        device_id = DEVICE_VOCAB.get(device, 0)
        country_id = COUNTRY_VOCAB.get(country, 0)
        
        with torch.no_grad():
            embedding = encoder(tokens_tensor, device_id, country_id)
        
        logger.info(f"  ✓ Embedding generated: shape {embedding.shape}")
        logger.info(f"  ✓ Fusion weight (γ): {encoder.fusion.weight.item():.3f}")
        
        # ================================================================
        # MODULE 3: INTENT-ASSISTED CLUSTERING
        # ================================================================
        logger.info(f"\n[MODULE 3] Discovering intent...")
        
        if not clusterer:
            raise HTTPException(status_code=500, detail="Module 3 not initialized")
        
        with torch.no_grad():
            cluster_id = clusterer(embedding)
        
        cluster_id_val = cluster_id.item() if isinstance(cluster_id, torch.Tensor) else cluster_id
        logger.info(f"  ✓ Intent discovered: Cluster {cluster_id_val}")
        
        # ================================================================
        # MODULE 4: TRAJECTORY PREDICTION
        # ================================================================
        logger.info(f"\n[MODULE 4] Predicting trajectory...")
        
        if not trajectory_predictor:
            raise HTTPException(status_code=500, detail="Module 4 not initialized")
        
        # Create dummy rewards for prediction
        dummy_rewards = torch.tensor([0.5, 0.7, 0.3, 0.8])
        
        with torch.no_grad():
            next_action = trajectory_predictor.forward(embedding, dummy_rewards)
        
        logger.info(f"  ✓ Next action predicted: shape {next_action.shape}")
        logger.info(f"  ✓ Mean reward weight: {trajectory_predictor.reward_model.weight.mean().item():.3f}")
        
        # ================================================================
        # MODULE 5: ORCHESTRATION & PERSONALIZATION
        # ================================================================
        logger.info(f"\n[MODULE 5] Generating personalized nudge...")
        
        if not orchestrator:
            raise HTTPException(status_code=500, detail="Module 5 not initialized")
        
        # Generate persona from cluster
        persona = orchestrator.dynamic_persona_synthesis.get_persona_for_cluster(
            int(cluster_id_val), 
            embedding.numpy()
        )
        logger.info(f"  ✓ Persona: {persona}")
        
        # Generate nudge
        context = {
            "device": device,
            "country": country,
            "cluster": int(cluster_id_val),
            "action_count": len(events),
            "session_path": " → ".join([e.get("action", "view") for e in events[:3]])
        }
        
        nudge = orchestrator.environment_aware_execution.build_contextual_prompt(
            persona, 
            context,
            use_llm=False  # Use rule-based since this is a test
        )
        logger.info(f"  ✓ Nudge: {nudge[:50]}...")
        
        # Log interaction for feedback loop
        orchestrator.complete_feedback_loop.log_interaction({
            "user_id": stable_user_id,
            "cluster": int(cluster_id_val),
            "persona": persona,
            "nudge": nudge,
            "device": device,
            "country": country,
            "timestamp": datetime.now().isoformat()
        })
        
        # Prepare response
        response = {
            "status": "✅ SUCCESS",
            "user_id": stable_user_id,
            "pipeline_flow": {
                "Module1": {
                    "name": "Telemetry & Perception",
                    "input_events": len(events),
                    "augmented_events": len(augmented_events),
                    "status": "✅"
                },
                "Module2": {
                    "name": "Sequence Encoding",
                    "embedding_shape": str(embedding.shape),
                    "fusion_weight_gamma": float(encoder.fusion.weight.item()),
                    "status": "✅"
                },
                "Module3": {
                    "name": "Intent Discovery",
                    "cluster_id": int(cluster_id_val),
                    "n_clusters": 10,
                    "status": "✅"
                },
                "Module4": {
                    "name": "Trajectory Prediction",
                    "output_shape": str(next_action.shape),
                    "mean_reward_weight": float(trajectory_predictor.reward_model.weight.mean().item()),
                    "status": "✅"
                },
                "Module5": {
                    "name": "Orchestration",
                    "persona": persona,
                    "nudge": nudge,
                    "status": "✅"
                }
            },
            "metadata": {
                "device": device,
                "country": country,
                "event_count": len(events),
                "timestamp": datetime.now().isoformat()
            }
        }
        
        # Update global stats
        global interaction_count, total_reward
        interaction_count += 1
        
        logger.info(f"\n{'='*60}")
        logger.info(f"✅ PIPELINE COMPLETE - All 5 modules executed successfully!")
        logger.info(f"{'='*60}\n")
        
        return response
        
    except Exception as e:
        logger.error(f"❌ Pipeline error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reward")
async def log_reward(request: Dict[str, Any]):
    """
    Log user feedback for continuous learning.
    
    Example:
    {
        "user_id": "user_123",
        "action_taken": true,
        "reward": 0.85,
        "feedback": "Good recommendation"
    }
    """
    try:
        user_id = request.get("user_id", "anonymous")
        action_taken = request.get("action_taken", False)
        reward = request.get("reward", 0.0)
        feedback = request.get("feedback", "")
        
        # Log to orchestrator's feedback loop
        if orchestrator:
            orchestrator.complete_feedback_loop.log_interaction({
                "user_id": user_id,
                "action_taken": action_taken,
                "reward": reward,
                "feedback": feedback,
                "timestamp": datetime.now().isoformat()
            })
        
        # Update global stats
        global total_reward
        total_reward += reward
        
        logger.info(f"📊 Reward logged: user={user_id}, reward={reward:.2f}, action={action_taken}")
        
        return {
            "status": "✅ RECORDED",
            "user_id": user_id,
            "reward": reward,
            "action_taken": action_taken,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        logger.error(f"❌ Reward logging error: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_stats():
    """Get system-wide statistics."""
    return {
        "status": "🟢 ACTIVE",
        "total_interactions": interaction_count,
        "average_reward": total_reward / max(interaction_count, 1),
        "modules": {
            "Module1": "✅" if augmenter else "❌",
            "Module2": "✅" if encoder else "❌",
            "Module3": "✅" if clusterer else "❌",
            "Module4": "✅" if trajectory_predictor else "❌",
            "Module5": "✅" if orchestrator else "❌"
        },
        "timestamp": datetime.now().isoformat()
    }


if __name__ == "__main__":
    import uvicorn
    logger.info("Starting server with uvicorn...")
    uvicorn.run(app, host="localhost", port=8010, log_level="info")
