"""
Shared Pydantic models for all microservices.
"""

from pydantic import BaseModel
from typing import List, Optional, Dict


class ClickEvent(BaseModel):
    """Raw click/page view event."""
    user_id: str
    ts: float  # Unix timestamp or milliseconds
    url: str
    page_title: Optional[str] = None
    referrer: Optional[str] = None
    event_type: Optional[str] = None  # "click", "pageview", etc.


class FilteredEvent(BaseModel):
    """Event after sincerity filtering."""
    user_id: str
    ts: float
    url: str
    theme: Optional[str] = None
    page_type: Optional[str] = None
    sincerity_score: Optional[float] = None


class SessionRequest(BaseModel):
    """Request to filter or process raw events."""
    events: List[ClickEvent]


class SessionResponse(BaseModel):
    """Response from sincerity filter."""
    filtered_events: List[FilteredEvent]


class EmbedRequest(BaseModel):
    """Request embedding for user behavior."""
    user_id: str
    events: List[FilteredEvent]


class EmbedResponse(BaseModel):
    """Behavioral embedding response."""
    user_id: str
    embedding: List[float]
    model_version: str = "beha2vec-v1"


class IntentRequest(BaseModel):
    """Request intent clustering."""
    user_id: str
    embedding: List[float]


class IntentResponse(BaseModel):
    """Intent clustering response."""
    user_id: str
    cluster_id: int
    cluster_probs: List[float]
    model_version: str = "elcrec-v1"


class TrajectoryRequest(BaseModel):
    """Request trajectory prediction."""
    user_id: str
    past_embeddings: List[List[float]]
    constraints: Optional[Dict] = None


class TrajectoryResponse(BaseModel):
    """Trajectory prediction response."""
    user_id: str
    future_embeddings: List[List[float]]
    model_version: str = "flowboost-v1"


class NudgeRequest(BaseModel):
    """Full payload for nudge generation (from frontend)."""
    events: List[ClickEvent]
    user_context: Optional[Dict] = None  # Additional user data


class NudgeResponse(BaseModel):
    """Nudge recommendation response."""
    user_id: str
    cluster_id: int
    persona: str
    nudge_text: str
    confidence: float = 0.8


class RewardRequest(BaseModel):
    """User reward feedback (for reinforcement learning)."""
    user_id: str
    nudge_id: str
    reward: float  # e.g., 1.0 if clicked, 0.0 if ignored
    metadata: Optional[Dict] = None


class HealthCheck(BaseModel):
    """Service health status."""
    service: str
    status: str  # "healthy" or "degraded"
    version: str
    timestamp: float
