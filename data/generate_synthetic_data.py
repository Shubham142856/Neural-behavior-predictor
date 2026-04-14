"""
Synthetic Data Generator for Neural Behavior Predictor
Generates ~100 synthetic user session data for training and testing
without relying on the large GA4 dataset.

Features:
- Multiple user personas (browsers, purchasers, researchers, etc.)
- Realistic event sequences with temporal dynamics
- ~100 samples covering diverse behavior patterns
- PII hashing for privacy
- Device and country metadata
"""

import json
import hashlib
import random
import time
from datetime import datetime, timedelta
from typing import List, Dict, Any
import numpy as np

# User personas with characteristic behaviors
PERSONAS = {
    "quick_browser": {
        "event_sequences": [
            ["view_product", "view_product", "leave"],
            ["search", "view_product", "leave"],
            ["view_category", "view_product", "view_similar", "leave"],
        ],
        "avg_session_duration": 120,
        "urls": [
            "https://shop.com/products",
            "https://shop.com/search?q=jacket",
            "https://shop.com/category/apparel",
        ]
    },
    "deep_researcher": {
        "event_sequences": [
            ["search", "read_reviews", "compare", "read_specs", "leave"],
            ["view_product", "view_similar", "compare", "leave"],
            ["search", "read_reviews", "read_specs", "read_article", "leave"],
        ],
        "avg_session_duration": 600,
        "urls": [
            "https://shop.com/search",
            "https://shop.com/products/reviews",
            "https://shop.com/compare",
            "https://shop.com/specs",
            "https://shop.com/blog",
        ]
    },
    "converter": {
        "event_sequences": [
            ["view_product", "add_to_cart", "checkout", "purchase"],
            ["search", "view_product", "add_to_cart", "apply_coupon", "checkout", "purchase"],
            ["view_recommended", "view_product", "add_to_cart", "checkout", "purchase"],
        ],
        "avg_session_duration": 300,
        "urls": [
            "https://shop.com/recommended",
            "https://shop.com/products",
            "https://shop.com/cart",
            "https://shop.com/checkout",
        ]
    },
    "wishlist_saver": {
        "event_sequences": [
            ["view_product", "wishlist", "wishlist", "leave"],
            ["view_product", "compare", "wishlist", "leave"],
            ["search", "view_product", "wishlist", "leave"],
        ],
        "avg_session_duration": 180,
        "urls": [
            "https://shop.com/products",
            "https://shop.com/wishlist",
            "https://shop.com/compare",
        ]
    },
    "repeat_customer": {
        "event_sequences": [
            ["search", "view_product", "add_to_cart", "checkout", "purchase"],
            ["view_category", "view_product", "add_to_cart", "checkout", "purchase"],
            ["view_recent", "view_product", "add_to_cart", "checkout", "purchase"],
        ],
        "avg_session_duration": 250,
        "urls": [
            "https://shop.com/recent",
            "https://shop.com/recommended",
            "https://shop.com/products",
        ]
    },
    "cart_abandoner": {
        "event_sequences": [
            ["view_product", "add_to_cart", "checkout", "leave"],
            ["search", "view_product", "add_to_cart", "leave"],
            ["view_category", "view_product", "add_to_cart", "apply_coupon", "leave"],
        ],
        "avg_session_duration": 200,
        "urls": [
            "https://shop.com/products",
            "https://shop.com/cart",
            "https://shop.com/checkout",
        ]
    },
    "social_sharer": {
        "event_sequences": [
            ["view_product", "share", "view_similar", "share", "leave"],
            ["view_product", "like", "share", "view_similar", "leave"],
            ["view_featured", "share", "share", "leave"],
        ],
        "avg_session_duration": 150,
        "urls": [
            "https://shop.com/featured",
            "https://shop.com/products",
            "https://shop.com/trending",
        ]
    },
    "deal_hunter": {
        "event_sequences": [
            ["view_deals", "view_product", "add_to_cart", "checkout", "purchase"],
            ["search", "filter_by_discount", "view_product", "add_to_cart", "checkout", "purchase"],
            ["view_sale", "view_product", "view_similar", "add_to_cart", "checkout", "purchase"],
        ],
        "avg_session_duration": 280,
        "urls": [
            "https://shop.com/deals",
            "https://shop.com/sale",
            "https://shop.com/products?discount=true",
        ]
    },
}

DEVICES = ["mobile", "tablet", "desktop"]
COUNTRIES = ["US", "UK", "CA", "AU", "DE", "FR", "JP", "IN", "BR", "MX"]

def hash_email_pii(email: str) -> str:
    """Hash email for Privacy-Preserving PII."""
    return hashlib.sha256(email.encode()).hexdigest()

def generate_synthetic_events(persona: str, num_events: int = None) -> List[Dict[str, Any]]:
    """Generate realistic event sequences for a persona."""
    persona_config = PERSONAS[persona]
    
    # Pick a random sequence template
    sequence_template = random.choice(persona_config["event_sequences"])
    
    # Generate events with realistic timestamps
    events = []
    base_time = int(time.time()) - random.randint(3600, 86400*30)  # Last month
    current_time = base_time
    
    for action in sequence_template:
        # Vary inter-event timing (realism: humans don't click instantly)
        delay = random.randint(5, 120)  # 5-120 seconds between clicks
        current_time += delay
        
        event = {
            "ts": current_time,
            "action": action,
            "url": random.choice(persona_config["urls"]),
            "duration_ms": random.randint(500, 30000),  # Time on page
            "scroll_depth": random.uniform(0.0, 1.0),  # How far scrolled
        }
        events.append(event)
    
    return events

def generate_synthetic_samples(num_samples: int = 100) -> List[Dict[str, Any]]:
    """Generate synthetic user samples for training."""
    samples = []
    personas_dist = list(PERSONAS.keys())
    
    for i in range(num_samples):
        # Pick a persona (weighted towards diverse coverage)
        persona = random.choice(personas_dist)
        
        # Generate unique PII (hashed email)
        email = f"user_{i}@example.com"
        hashed_pii = hash_email_pii(email)
        
        # Generate events
        events = generate_synthetic_events(persona)
        
        # Create sample
        sample = {
            "user_id": hashed_pii[:16],  # Use first 16 chars of hash
            "email_hash": hashed_pii,
            "persona": persona,
            "device": random.choice(DEVICES),
            "country": random.choice(COUNTRIES),
            "events": events,
            "session_duration": events[-1]["ts"] - events[0]["ts"],
            "generated_at": datetime.now().isoformat(),
        }
        samples.append(sample)
    
    return samples

def save_synthetic_data(samples: List[Dict[str, Any]], output_path: str = "data/synthetic_data.jsonl"):
    """Save synthetic data to JSONL format."""
    with open(output_path, "w") as f:
        for sample in samples:
            f.write(json.dumps(sample) + "\n")
    print(f"✓ Generated {len(samples)} synthetic samples at {output_path}")
    return output_path

def load_synthetic_data(filepath: str = "data/synthetic_data.jsonl") -> List[Dict[str, Any]]:
    """Load synthetic data from JSONL format."""
    samples = []
    with open(filepath, "r") as f:
        for line in f:
            samples.append(json.loads(line))
    return samples

if __name__ == "__main__":
    print("Generating 100 synthetic user samples...")
    samples = generate_synthetic_samples(num_samples=100)
    
    # Print statistics
    print(f"\nGenerated {len(samples)} samples:")
    persona_counts = {}
    for sample in samples:
        persona = sample["persona"]
        persona_counts[persona] = persona_counts.get(persona, 0) + 1
    
    for persona, count in sorted(persona_counts.items()):
        print(f"  - {persona}: {count} samples")
    
    device_counts = {}
    for sample in samples:
        device = sample["device"]
        device_counts[device] = device_counts.get(device, 0) + 1
    
    print(f"\nDevice distribution:")
    for device, count in sorted(device_counts.items()):
        print(f"  - {device}: {count} samples")
    
    # Save data
    output_path = "data/synthetic_data.jsonl"
    save_synthetic_data(samples, output_path)
    
    print(f"\n✓ Synthetic data ready at: {output_path}")
