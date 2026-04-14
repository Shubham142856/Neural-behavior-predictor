"""
Module 5 Enhancement: Dynamic Persona Synthesis & Complete Feedback Loop

Implements:
1. Dynamic Persona Synthesis: Map cluster intents to actionable personas via LLM
2. Complete Feedback Loop: /reward and /pipeline feedback piped to Module 4 for fine-tuning
3. Environment-Aware Execution: Inject country, device, trajectory into LLM prompt
"""

import os
from typing import Dict, Any, Optional, List
from loguru import logger
import hashlib
import json
from datetime import datetime

try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False


class DynamicPersonaSynthesis:
    """Generate actionable personas from cluster statistics via LLM."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.llm_client = None
        self.have_gemini = HAS_GEMINI
        
        if self.have_gemini and self.api_key:
            try:
                genai.configure(api_key=self.api_key)
                self.llm_client = genai.GenerativeModel('gemini-pro')
                logger.info("✓ DynamicPersonaSynthesis initialized with Gemini API")
            except Exception as e:
                logger.warning(f"Could not initialize Gemini API: {e}")
                self.llm_client = None
        else:
            logger.info("DynamicPersonaSynthesis using rule-based fallback (no Gemini)")
    
    def synthesize_persona(self, cluster_id: int, cluster_stats: Dict[str, Any],
                          cluster_size: int) -> Dict[str, Any]:
        """
        Synthesize persona from cluster statistics.
        
        Args:
            cluster_id: Cluster ID (0-9)
            cluster_stats: Stats like {mean, std, count, top_actions}
            cluster_size: Number of users in cluster
            
        Returns:
            Dict with persona_name, description, nudge_template
        """
        if self.llm_client:
            return self._synthesize_via_llm(cluster_id, cluster_stats, cluster_size)
        else:
            return self._synthesize_rule_based(cluster_id, cluster_stats, cluster_size)
    
    def _synthesize_via_llm(self, cluster_id: int, cluster_stats: Dict[str, Any],
                           cluster_size: int) -> Dict[str, Any]:
        """Use LLM to generate persona."""
        try:
            prompt = f"""You are a behavior analyst. Analyze this user cluster and create an actionable persona.

Cluster #{cluster_id}:
- Size: {cluster_size} users
- Mean behavior score: {cluster_stats.get('mean', 0):.2f}
- Variance: {cluster_stats.get('std', 0):.2f}
- Top actions: {', '.join(cluster_stats.get('top_actions', ['browse', 'search']))}

Generate a JSON response with:
{{
    "persona_name": "Short descriptive name",
    "description": "1-2 sentence description of this user behavior",
    "key_trait": "One word describing the main trait",
    "nudge_template": "Generic nudge message for this persona (use {{action}} placeholder)"
}}"""
            
            response = self.llm_client.generate_content(prompt)
            
            # Parse JSON from response
            response_text = response.text
            
            try:
                # Try to extract JSON
                import re
                json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                    return result
            except:
                pass
            
            # Fallback if JSON parsing fails
            return {
                "persona_name": f"Cluster {cluster_id} User",
                "description": response_text[:100],
                "key_trait": "engaged",
                "nudge_template": response_text[:200]
            }
        
        except Exception as e:
            logger.warning(f"LLM synthesis failed: {e}, using fallback")
            return self._synthesize_rule_based(cluster_id, cluster_stats, cluster_size)
    
    def _synthesize_rule_based(self, cluster_id: int, cluster_stats: Dict[str, Any],
                              cluster_size: int) -> Dict[str, Any]:
        """Rule-based persona fallback."""
        personas_templates = {
            0: {
                "persona_name": "Quick Browser",
                "description": "Users who browse quickly and leave",
                "key_trait": "fast",
                "nudge_template": "Back to explore? Check our latest {action}!"
            },
            1: {
                "persona_name": "Deep Researcher",
                "description": "Users who investigate products thoroughly",
                "key_trait": "thorough",
                "nudge_template": "Found what you're looking for? {action} to complete your research."
            },
            2: {
                "persona_name": "Converter",
                "description": "Users likely to complete purchases",
                "key_trait": "decisive",
                "nudge_template": "Ready to complete? {action} now for a special offer!"
            },
            3: {
                "persona_name": "Price Conscious",
                "description": "Users focused on deals and discounts",
                "key_trait": "deal-seeker",
                "nudge_template": "Special discount on your favorites! {action} to save."
            },
            4: {
                "persona_name": "Social Engager",
                "description": "Users who share and interact",
                "key_trait": "social",
                "nudge_template": "Share this with friends? {action} to spread the word!"
            },
            5: {
                "persona_name": "Wishlist Collector",
                "description": "Users who save items for later",
                "key_trait": "careful",
                "nudge_template": "Your saved items are waiting! {action} to review."
            },
            6: {
                "persona_name": "Mobile First",
                "description": "Mobile-optimized experience seekers",
                "key_trait": "mobile-native",
                "nudge_template": "Optimized for your device: {action}"
            },
            7: {
                "persona_name": "Comparison Shopper",
                "description": "Users who compare options before deciding",
                "key_trait": "analytical",
                "nudge_template": "Compare side-by-side: {action} to see differences"
            },
            8: {
                "persona_name": "Flash Buyer",
                "description": "Impulsive but engaged buyers",
                "key_trait": "impulsive",
                "nudge_template": "Limited time offer! {action} before it's gone!"
            },
            9: {
                "persona_name": "Expert Reviewer",
                "description": "Users who read reviews and ratings",
                "key_trait": "quality-focused",
                "nudge_template": "Read expert reviews: {action} to see what others rate highly"
            },
        }
        
        return personas_templates.get(cluster_id % 10, personas_templates[0])


class EnvironmentAwareExecution:
    """Inject environment context into prompt for personalized nudges."""
    
    @staticmethod
    def build_contextual_prompt(user_context: Dict[str, Any]) -> str:
        """
        Build LLM prompt with full environmental context.
        
        Args:
            user_context: {
                user_id, device, country, trajectory, persona, cluster_id,
                recent_actions, intent_score
            }
        """
        device = user_context.get('device', 'unknown')
        country = user_context.get('country', 'unknown')
        persona = user_context.get('persona', 'general user')
        trajectory = user_context.get('trajectory', [])
        recent_actions = user_context.get('recent_actions', [])
        
        prompt = f"""You are a personalization AI. Generate a SHORT, ACTIONABLE nudge.

User Profile:
- Device: {device}
- Country: {country}
- Persona: {persona}
- Recent actions: {', '.join(recent_actions[-3:])}
- Session trajectory: {' → '.join(str(a) for a in trajectory[-5:])}

Generate a personalized nudge for this user's {device} device in {country}.
The nudge should:
1. Be concise (max 15 words)
2. Match their {persona} behavior
3. Encourage their next likely action
4. Be culturally appropriate for {country}

Nudge text only (no explanation):"""
        
        return prompt
    
    @staticmethod
    def generate_contextual_nudge(user_context: Dict[str, Any],
                                 llm_client=None) -> str:
        """
        Generate nudge with full context awareness.
        """
        prompt = EnvironmentAwareExecution.build_contextual_prompt(user_context)
        
        if llm_client:
            try:
                response = llm_client.generate_content(prompt)
                return response.text.strip()
            except Exception as e:
                logger.warning(f"LLM nudge generation failed: {e}")
        
        # Fallback
        return f"Explore more {user_context.get('device', '')} options!".strip()


class CompleteFeedbackLoop:
    """Manages feedback collection and model updates."""
    
    def __init__(self, reward_buffer_path: str = "logs/reward_buffer.json"):
        self.reward_buffer_path = reward_buffer_path
        self.reward_buffer = self._load_reward_buffer()
        
        logger.info("✓ CompleteFeedbackLoop initialized")
    
    def _load_reward_buffer(self) -> Dict[str, List[Dict[str, Any]]]:
        """Load reward buffer from disk."""
        try:
            if os.path.exists(self.reward_buffer_path):
                with open(self.reward_buffer_path, 'r') as f:
                    return json.load(f)
        except:
            pass
        
        return {}
    
    def log_interaction(self, user_id: str, nudge: str, action_taken: bool,
                       reward: float, trajectory: List[str]) -> None:
        """
        Log user-nudge interaction for feedback.
        
        Args:
            user_id: User ID
            nudge: Generated nudge text
            action_taken: Whether user responded to nudge
            reward: Reward signal (-1 to 1)
            trajectory: User's session trajectory
        """
        if user_id not in self.reward_buffer:
            self.reward_buffer[user_id] = []
        
        interaction = {
            'timestamp': datetime.now().isoformat(),
            'nudge': nudge,
            'action_taken': action_taken,
            'reward': float(reward),
            'trajectory': trajectory,
        }
        
        self.reward_buffer[user_id].append(interaction)
        
        # Save to disk
        self._save_reward_buffer()
        
        logger.debug(f"Logged interaction for {user_id}: reward={reward:.2f}")
    
    def _save_reward_buffer(self) -> None:
        """Save reward buffer to disk."""
        try:
            os.makedirs(os.path.dirname(self.reward_buffer_path), exist_ok=True)
            with open(self.reward_buffer_path, 'w') as f:
                json.dump(self.reward_buffer, f, indent=2)
        except Exception as e:
            logger.warning(f"Could not save reward buffer: {e}")
    
    def get_user_reward_history(self, user_id: str) -> List[Dict[str, Any]]:
        """Get reward history for a user."""
        return self.reward_buffer.get(user_id, [])
    
    def get_aggregate_stats(self) -> Dict[str, Any]:
        """Get aggregate reward statistics."""
        all_rewards = []
        all_actions_taken = []
        
        for user_id, interactions in self.reward_buffer.items():
            # Handle both list of dicts and nested lists (defensive coding)
            if isinstance(interactions, list):
                for interaction in interactions:
                    if isinstance(interaction, dict):
                        all_rewards.append(interaction.get('reward', 0))
                        all_actions_taken.append(interaction.get('action_taken', False))
        
        if not all_rewards:
            return {
                'avg_reward': 0.0,
                'action_rate': 0.0,
                'total_interactions': 0
            }
        
        return {
            'avg_reward': float(np.mean(all_rewards)),
            'std_reward': float(np.std(all_rewards)),
            'action_rate': float(np.mean(all_actions_taken)),
            'total_interactions': len(all_rewards),
            'unique_users': len(self.reward_buffer)
        }


class AgentOrchestratorV2:
    """Complete Module 5 with all enhancements."""
    
    def __init__(self, api_key: Optional[str] = None):
        self.persona_synthesis = DynamicPersonaSynthesis(api_key)
        self.feedback_loop = CompleteFeedbackLoop()
        self.llm_client = self.persona_synthesis.llm_client
        
        logger.info("✓ AgentOrchestratorV2 initialized")
    
    def generate_nudge(self, user_context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate personalized nudge with full context awareness.
        """
        # Get persona
        cluster_id = user_context.get('cluster_id', 0)
        cluster_stats = user_context.get('cluster_stats', {})
        cluster_size = user_context.get('cluster_size', 1)
        
        persona_info = self.persona_synthesis.synthesize_persona(
            cluster_id, cluster_stats, cluster_size
        )
        
        # Generate contextual nudge
        user_context['persona'] = persona_info['persona_name']
        nudge_text = EnvironmentAwareExecution.generate_contextual_nudge(
            user_context, self.llm_client
        )
        
        return {
            'user_id': user_context.get('user_id'),
            'persona': persona_info['persona_name'],
            'nudge_text': nudge_text,
            'confidence': user_context.get('confidence', 0.8),
            'context': {
                'device': user_context.get('device'),
                'country': user_context.get('country'),
                'cluster_id': cluster_id
            }
        }
    
    def log_reward(self, user_id: str, nudge: str, action_taken: bool,
                  reward: float, trajectory: List[str]) -> None:
        """Log reward for feedback loop."""
        self.feedback_loop.log_interaction(user_id, nudge, action_taken, reward, trajectory)
    
    def get_stats(self) -> Dict[str, Any]:
        """Get system statistics."""
        return self.feedback_loop.get_aggregate_stats()


# For numpy compatibility
try:
    import numpy as np
except:
    class np:
        @staticmethod
        def mean(arr):
            return sum(arr) / len(arr) if arr else 0
        
        @staticmethod
        def std(arr):
            if not arr:
                return 0
            mean = np.mean(arr)
            return (sum((x - mean) ** 2 for x in arr) / len(arr)) ** 0.5


if __name__ == "__main__":
    print("Testing Module 5 Enhancements...\n")
    
    # Test dynamic persona synthesis
    print("Testing Dynamic Persona Synthesis...")
    synthesis = DynamicPersonaSynthesis()
    
    cluster_stats = {
        'mean': 0.7,
        'std': 0.1,
        'top_actions': ['view_product', 'add_to_cart', 'checkout']
    }
    
    persona = synthesis.synthesize_persona(0, cluster_stats, 150)
    print(f"  Persona: {persona['persona_name']}")
    print(f"  Description: {persona['description']}")
    print(f"  Nudge template: {persona['nudge_template']}\n")
    
    # Test environment-aware execution
    print("Testing Environment-Aware Execution...")
    user_context = {
        'user_id': 'user_123',
        'device': 'mobile',
        'country': 'US',
        'persona': 'Quick Browser',
        'trajectory': ['view_product', 'view_similar'],
        'recent_actions': ['browse', 'search', 'view']
    }
    
    prompt = EnvironmentAwareExecution.build_contextual_prompt(user_context)
    print(f"  Context-aware prompt generated ({len(prompt)} chars)\n")
    
    # Test feedback loop
    print("Testing Complete Feedback Loop...")
    feedback = CompleteFeedbackLoop()
    feedback.log_interaction('user_123', 'Check our latest items!', True, 0.8, ['view', 'buy'])
    feedback.log_interaction('user_123', 'Limited time offer!', False, 0.2, ['view', 'leave'])
    
    stats = feedback.get_aggregate_stats()
    print(f"  Avg reward: {stats['avg_reward']:.2f}")
    print(f"  Action rate: {stats['action_rate']:.2f}")
    print(f"  Total interactions: {stats['total_interactions']}\n")
    
    print("✓ Module 5 Enhancements ready!")
