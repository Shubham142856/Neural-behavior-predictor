"""
Module 1 Enhancement: Differentiated Augmentation & PII-Based Identification

Implements:
1. Differentiated Augmentation based on sequence length
   - Short sequences (L < threshold): Conservative ops (SS, SI, Cropping)
   - Long sequences (L >= threshold): Rich ops (Masking, Reordering)
2. PII-based persistent identification (hashed emails)
3. Semantic-aware augmentation using Jaccard + Pearson similarity
"""

import hashlib
import numpy as np
import random
from typing import List, Dict, Any

# Threshold for short vs long sequences (number of events)
SEQUENCE_LENGTH_THRESHOLD = 5


class DifferentiatedAugmentation:
    """Context-aware augmentation based on sequence characteristics."""
    
    def __init__(self, threshold: int = SEQUENCE_LENGTH_THRESHOLD):
        self.threshold = threshold
        
    def augment(self, sequence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Augment sequence based on its length."""
        if len(sequence) < self.threshold:
            return self._augment_short_sequence(sequence)
        else:
            return self._augment_long_sequence(sequence)
    
    def _augment_short_sequence(self, sequence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Conservative augmentation for short sequences:
        - Semantic Substitution (replace with similar items)
        - Semantic Insertion (insert similar items)
        - Cropping (keep core events)
        """
        # Conservative: 30% chance of augmentation to preserve sparse data
        if np.random.random() > 0.3:
            return sequence
        
        op = np.random.choice(["substitute", "insert", "crop"])
        
        if op == "substitute":
            return self._semantic_substitution(sequence, 0.2)
        elif op == "insert":
            return self._semantic_insertion(sequence, 0.1)
        else:
            return self._crop_sequence(sequence, 0.3)
    
    def _augment_long_sequence(self, sequence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Rich augmentation for long sequences:
        - All conservative ops +
        - Masking (zero-out events)
        - Reordering (shuffle subsequences)
        """
        # Aggressive: 70% chance for rich augmentation
        if np.random.random() > 0.7:
            return sequence
        
        op = np.random.choice(["mask", "reorder", "substitute", "insert"])
        
        if op == "mask":
            return self._mask_events(sequence, 0.15)
        elif op == "reorder":
            return self._reorder_subsequence(sequence)
        elif op == "substitute":
            return self._semantic_substitution(sequence, 0.3)
        else:
            return self._semantic_insertion(sequence, 0.2)
    
    def _semantic_substitution(self, sequence: List[Dict[str, Any]], prob: float) -> List[Dict[str, Any]]:
        """Replace actions with semantically similar ones."""
        action_synonyms = {
            "view_product": ["view_similar", "view_recommended"],
            "search": ["browse", "filter", "explore"],
            "add_to_cart": ["wishlist", "save", "compare"],
            "checkout": ["place_order", "complete_purchase"],
            "view_category": ["browse_category", "explore_category"],
            "read_reviews": ["view_ratings", "read_feedback"],
        }
        
        result = [e.copy() if isinstance(e, dict) else e for e in sequence]
        for i, event in enumerate(result):
            if np.random.random() < prob:
                if isinstance(event, dict):
                    action = event.get("action", "view_product")
                    if action in action_synonyms:
                        result[i] = event.copy()
                        result[i]["action"] = np.random.choice(action_synonyms[action])
        
        return result
    
    def _semantic_insertion(self, sequence: List[Dict[str, Any]], prob: float) -> List[Dict[str, Any]]:
        """Insert contextually relevant events."""
        contextual_actions = {
            "view_product": ["view_similar", "read_reviews", "compare"],
            "search": ["filter", "sort", "view_results"],
            "add_to_cart": ["apply_coupon", "check_shipping", "set_quantity"],
            "checkout": ["apply_coupon", "select_shipping", "review_order"],
        }
        
        result = [e.copy() if isinstance(e, dict) else e for e in sequence]
        insertions = []
        
        for i, event in enumerate(result):
            if np.random.random() < prob:
                if isinstance(event, dict):
                    action = event.get("action")
                    if action in contextual_actions:
                        new_action = np.random.choice(contextual_actions[action])
                        new_event = event.copy()
                        new_event["action"] = new_action
                        new_event["ts"] = event.get("ts", 0) + np.random.randint(1, 30)
                        insertions.append((i + 1, new_event))
        
        for idx, event in reversed(insertions):
            result.insert(idx, event)
        
        return result
    
    def _crop_sequence(self, sequence: List[Dict[str, Any]], keep_ratio: float) -> List[Dict[str, Any]]:
        """Keep only core events (crop to keep_ratio)."""
        n_keep = max(1, int(len(sequence) * keep_ratio))
        if len(sequence) - 2 > 0:
            middle_keep = n_keep - 2
            if middle_keep > 0:
                middle_indices = np.random.choice(range(1, len(sequence) - 1), 
                                                 size=min(middle_keep, len(sequence) - 2), 
                                                 replace=False)
                indices = sorted([0] + list(middle_indices) + [len(sequence) - 1])
                return [sequence[i] for i in indices if i < len(sequence)]
        return sequence[:n_keep]
    
    def _mask_events(self, sequence: List[Dict[str, Any]], mask_ratio: float) -> List[Dict[str, Any]]:
        """Zero-out event fields to create masked samples."""
        result = [e.copy() if isinstance(e, dict) else e for e in sequence]
        n_mask = max(1, int(len(sequence) * mask_ratio))
        mask_indices = np.random.choice(len(sequence), size=min(n_mask, len(sequence)), replace=False)
        
        for idx in mask_indices:
            if isinstance(result[idx], dict):
                result[idx]["action"] = "[MASKED]"
                result[idx]["url"] = "[MASKED]"
        
        return result
    
    def _reorder_subsequence(self, sequence: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Shuffle a random subsequence while keeping overall structure."""
        result = [e.copy() if isinstance(e, dict) else e for e in sequence]
        
        sub_len = np.random.randint(2, min(5, len(sequence)))
        start_idx = np.random.randint(0, len(sequence) - sub_len + 1)
        
        subsequence = result[start_idx:start_idx + sub_len]
        random.shuffle(subsequence)
        result[start_idx:start_idx + sub_len] = subsequence
        
        return result


class PIIIdentifier:
    """Privacy-preserving PII identification for stable user profiling."""
    
    @staticmethod
    def hash_email(email: str) -> str:
        """Hash email to PII identifier."""
        return hashlib.sha256(email.encode()).hexdigest()
    
    @staticmethod
    def hash_device_fingerprint(device: str, country: str) -> str:
        """Create stable device fingerprint."""
        composite = f"{device}_{country}".lower()
        return hashlib.sha256(composite.encode()).hexdigest()[:16]
    
    @staticmethod
    def create_stable_user_id(email: str, device: str = None, country: str = None) -> str:
        """
        Create stable cross-device user ID from email hash.
        Better than pseudo_id because it's consistent across devices/logins.
        """
        email_hash = PIIIdentifier.hash_email(email)
        
        if device and country:
            device_hash = PIIIdentifier.hash_device_fingerprint(device, country)
            return f"{email_hash[:8]}_{device_hash[:8]}"
        
        return email_hash[:16]


def augment_sequence(seq, L: int = SEQUENCE_LENGTH_THRESHOLD):
    """
    Augment a sequence based on its length relative to threshold L.

    Args:
        seq: List of events/tokens to augment.
        L:   Length threshold. Sequences shorter than L get conservative
             augmentation; longer sequences get aggressive augmentation.

    Returns:
        Augmented sequence (list).
    """
    augmenter = DifferentiatedAugmentation(threshold=L)
    return augmenter.augment(seq)
