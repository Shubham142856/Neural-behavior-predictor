"""
Real data loader for Neural Behavior Predictor
Loads actual user sequences from Google Merchandise Store dataset
"""
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
from shared.preprocessing.semantic_operators import pick_semantic_item

class RealDataLoader:
    """Load real user behavior data from JSONL files"""
    
    def __init__(self):
        # Navigate up from shared/ to root, then to data/
        self.data_path = Path(__file__).parent.parent / "data" / "google_merch_store" / "processed"
        self.cache = {}
        self._load_all_users()
    
    def _load_all_users(self):
        """Load all users from train.jsonl"""
        train_file = self.data_path / "train.jsonl"
        if not train_file.exists():
            raise FileNotFoundError(f"Dataset not found at {train_file}")
        
        self.users = []
        with open(train_file, 'r') as f:
            for line in f:
                try:
                    user_data = json.loads(line)
                    self.users.append(user_data)
                except json.JSONDecodeError:
                    continue
        
        print(f"✓ Loaded {len(self.users)} real users from dataset")
    
    def get_user_list(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get list of available users with summary info"""
        indices = np.random.choice(len(self.users), size=min(limit, len(self.users)), replace=False)
        sampled = [self.users[i] for i in indices]
        return [
            {
                "user_id": u["user_id"],
                "num_events": u.get("num_events", len(u.get("events", []))),
                "event_types": u.get("event_types", []),
                "pages": u.get("pages", [])[:2],  # First 2 pages
                "countries": u.get("countries", []),
                "devices": u.get("devices", [])
            }
            for u in sampled
        ]
    
    def get_user_events(self, user_id: str) -> Optional[List[Dict[str, Any]]]:
        """Get events for a specific user formatted for pipeline"""
        # Find user in cache or dataset
        user_data = self.cache.get(user_id)
        if not user_data:
            user_data = next((u for u in self.users if u["user_id"] == user_id), None)
            if not user_data:
                return None
            self.cache[user_id] = user_data
        
        # Convert to pipeline format
        events = []
        for event in user_data.get("events", []):
            events.append({
                "user_id": user_id,
                "ts": event.get("event_timestamp", 0) // 1_000_000,  # Convert microseconds to seconds
                "url": event.get("page_location", ""),
                "event_name": event.get("event_name", ""),
                "device": event.get("device_category", ""),
                "country": event.get("geo_country", "")
            })
        
        return events
    
    def get_random_user(self) -> Dict[str, Any]:
        """Get a semantically representative user (most similar to corpus average)."""
        # Build a corpus-average event-type profile for comparison
        all_event_types = [et for u in self.users for et in u.get("event_types", [])]
        user_seqs = [u.get("event_types", []) for u in self.users]
        user = pick_semantic_item(all_event_types, user_seqs)
        # user is the event_types list — get the matching user dict
        matched = next(
            (u for u in self.users if u.get("event_types", []) == user),
            self.users[0]
        )
        return {
            "user_id": matched["user_id"],
            "num_events": matched.get("num_events", 0),
            "event_types": matched.get("event_types", []),
            "pages": matched.get("pages", [])
        }

# Global loader instance
_loader = None

def get_loader():
    global _loader
    if _loader is None:
        _loader = RealDataLoader()
    return _loader
