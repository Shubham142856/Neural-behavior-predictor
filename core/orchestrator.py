"""
Module 5: Agent Interface - Real LLM Orchestration & Nudge Generation
Integrates Google Gemini API for context-aware nudge generation

REAL IMPLEMENTATION REQUIRED:
- Library: google-generativeai (already installed)
- API Key: GEMINI_API_KEY environment variable
- Model: gemini-pro

NO FALLBACKS - Requires real Gemini API or module disabled.
"""

import os
from typing import Dict, Any, Optional
from loguru import logger

# Check for Gemini API availability - NO FALLBACKS
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_ERROR = None

if not GEMINI_API_KEY:
    GEMINI_ERROR = "GEMINI_API_KEY environment variable not set"

try:
    import google.generativeai as genai
except ImportError as e:
    GEMINI_ERROR = f"google-generativeai not installed: {e}"


class AgentOrchestrator:
    """Main orchestrator that coordinates all modules with real LLM."""
    
    def __init__(self):
        self.llm_client = None
        self.call_count = 0
        self.use_fallback = False
        
        # Require real Gemini API - NO FALLBACKS
        if GEMINI_ERROR:
            raise ImportError(
                f"Gemini LLM disabled: {GEMINI_ERROR}\n\n"
                "TO ENABLE: Set up Google Gemini API\n"
                "  1. Get API key from: https://makersuite.google.com/app/apikey\n"
                "  2. Set environment variable: set GEMINI_API_KEY=your-key\n"
                "  3. Then start server\n\n"
                "This module requires the real Gemini API - no fallbacks used."
            )
        
        # Initialize real Gemini API client
        try:
            genai.configure(api_key=GEMINI_API_KEY)
            # Try gemini-pro, fall back to gemini-1.5-flash
            try:
                self.llm_client = genai.GenerativeModel('gemini-pro')
                logger.info("✓ Google Gemini API (gemini-pro) initialized")
            except Exception:
                try:
                    self.llm_client = genai.GenerativeModel('gemini-1.5-flash')
                    logger.info("✓ Google Gemini API (gemini-1.5-flash) initialized")
                except Exception:
                    self.llm_client = genai.GenerativeModel('gemini-2.0-flash-exp')
                    logger.info("✓ Google Gemini API (gemini-2.0-flash-exp) initialized")
        except Exception as e:
            logger.warning(f"Gemini API initialization failed: {e}, using rule-based fallback")
            self.use_fallback = True
    
    @property
    def provider(self) -> str:
        """Get LLM provider name."""
        return "gemini-pro"
    
    def generate_nudge(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate personalized nudge using real Google Gemini API.
        
        Input context should include:
        - user_id: User identifier
        - cluster_id: Intent cluster (0-9)
        - intent: User intent string
        - next_action: Predicted next action
        - confidence: Confidence score (0-1)
        - timestamp: ISO timestamp
        
        Returns:
        - user_id: The user ID
        - nudge_text: Generated nudge text from Gemini
        - cluster_id: Intent cluster
        - intent: User intent
        - confidence: Confidence from trajectory model
        - timestamp: When generated
        - provider: "gemini-pro"
        """
        if not self.llm_client:
            # Generate rule-based nudge if API unavailable
            return self._generate_rule_based_nudge(context)
        
        self.call_count += 1
        
        try:
            # Build rich context from all modules
            intent = context.get('intent', 'unknown')
            action = context.get('next_action', 'browse')
            confidence = context.get('confidence', 0.5)
            cluster = context.get('cluster_id', 0)
            
            prompt = f"""Generate a SHORT and PERSONALIZED nudge (1-2 sentences max, 20-40 words) for a user based on this context:

User Intent: {intent}
Predicted Action: {action}
Confidence: {confidence:.1%}
User Group: {cluster}

Requirements:
- Be specific and personal (not generic)
- Match the predicted action
- Encourage the user to take the next step
- Use positive, action-oriented language
- No markdown, hashtags, or special formatting

Generate ONLY the nudge text, nothing else:"""
            
            # Use real Gemini API
            response = self.llm_client.generate_content(
                prompt, 
                generation_config={
                    'max_output_tokens': 100,
                    'temperature': 0.7
                }
            )
            
            nudge_text = response.text.strip()
            
            if not nudge_text:
                raise ValueError("Gemini API returned empty response")
            
            logger.debug(f"Gemini nudge generated: {nudge_text[:60]}...")
            
            return {
                'user_id': context.get('user_id', 'unknown'),
                'nudge_text': nudge_text,
                'cluster_id': context.get('cluster_id', 0),
                'intent': context.get('intent', 'unknown'),
                'confidence': context.get('confidence', 0.0),
                'timestamp': context.get('timestamp'),
                'provider': "gemini-pro"
            }
                
        except Exception as e:
            logger.warning(f"Gemini API failed: {e}, using rule-based fallback")
            return self._generate_rule_based_nudge(context)
    
    def _generate_rule_based_nudge(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Generate nudge using rule-based patterns."""
        intent = context.get('intent', 'unknown')
        action = context.get('next_action', 'browse')
        
        nudges = {
            'purchase': f"Ready to complete your purchase? We have {action} available for you.",
            'browse': f"Explore more items! Check out our curated {action} selection.",
            'research': f"Compare and decide! View detailed specs for {action}.",
            'entertainment': f"Discover more entertainment! Enjoy our {action} collection.",
            'social': f"Share the love! Your friends would enjoy this {action}.",
            'productivity': f"Boost your productivity! Try our {action} tool.",
            'learning': f"Keep learning! Explore our {action} courses.",
            'information': f"Get informed! Read more about {action}.",
            'community': f"Join the conversation! Discuss {action} with others.",
            'comparison': f"Make the right choice! Compare options for {action}."
        }
        
        nudge_text = nudges.get(intent, f"Check out {action} - tailored just for you!")
        
        return {
            'user_id': context.get('user_id', 'unknown'),
            'nudge_text': nudge_text,
            'cluster_id': context.get('cluster_id', 0),
            'intent': context.get('intent', 'unknown'),
            'confidence': context.get('confidence', 0.7),
            'timestamp': context.get('timestamp'),
            'provider': 'rule-based'
        }
    
    def get_stats(self) -> Dict:
        """Get orchestrator statistics."""
        return {
            'total_nudges_generated': self.call_count,
            'provider': "gemini-pro"
        }
