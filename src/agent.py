"""
Step E: Agent System (Chat, Planning, Reasoning, and Routing)

This module implements an agentic layer that provides:
- Conversational interface with memory
- Multi-step reasoning and planning
- Query routing to appropriate strategies
- State management and context tracking
"""

import logging
import re
from typing import List, Dict, Any, Optional, TYPE_CHECKING
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

if TYPE_CHECKING:
    from src.query_classifier import LLMQueryClassifier
    from src.guardrails import GuardrailManager

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QueryIntent(Enum):
    """Types of query intents."""
    FACTUAL = "factual"  # Simple fact retrieval
    EXPLANATORY = "explanatory"  # Requires explanation
    COMPARATIVE = "comparative"  # Comparison between concepts
    PROCEDURAL = "procedural"  # How something works
    CONVERSATIONAL = "conversational"  # Chitchat/greeting
    CLARIFICATION = "clarification"  # Needs more information
    CURRICULUM = "curriculum"  # Curriculum / lesson planning request
    EMAIL = "email"  # Email sending request


@dataclass
class ConversationTurn:
    """Single turn in conversation."""
    
    role: str  # "user" or "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'role': self.role,
            'content': self.content,
            'timestamp': self.timestamp.isoformat(),
            'metadata': self.metadata
        }


@dataclass
class ConversationState:
    """State of the conversation."""
    
    turns: List[ConversationTurn] = field(default_factory=list)
    current_topic: Optional[str] = None
    difficulty_level: str = "intermediate"
    user_context: Dict[str, Any] = field(default_factory=dict)
    
    def add_turn(self, role: str, content: str, metadata: Optional[Dict] = None):
        """Add a turn to conversation."""
        turn = ConversationTurn(
            role=role,
            content=content,
            metadata=metadata or {}
        )
        self.turns.append(turn)
    
    def get_history(self, last_n: Optional[int] = None) -> List[ConversationTurn]:
        """Get conversation history."""
        if last_n:
            return self.turns[-last_n:]
        return self.turns
    
    def format_history(self, last_n: Optional[int] = None, include_metadata: bool = False) -> str:
        """Format history as string."""
        turns = self.get_history(last_n)
        
        formatted = []
        for turn in turns:
            prefix = "Student" if turn.role == "user" else "SME"
            line = f"{prefix}: {turn.content}"
            if include_metadata and turn.metadata:
                line += f" (metadata: {turn.metadata})"
            formatted.append(line)
        
        return "\n".join(formatted)
    
    def clear_history(self):
        """Clear conversation history."""
        self.turns = []
        self.current_topic = None


class IntentClassifier:
    """Classifies user query intent."""
    
    DEFAULT_INTENT_PATTERNS = {
        QueryIntent.FACTUAL: [
            'what is', 'define', 'meaning of', 'what are',
            'which', 'who', 'when', 'where'
        ],
        QueryIntent.EXPLANATORY: [
            'explain', 'how does', 'why does', 'what causes',
            'describe', 'tell me about'
        ],
        QueryIntent.COMPARATIVE: [
            'difference between', 'compare', 'versus', 'vs',
            'better than', 'similar to', 'unlike'
        ],
        QueryIntent.PROCEDURAL: [
            'how to', 'steps to', 'process of', 'procedure',
            'how do you', 'how can'
        ],
        QueryIntent.CONVERSATIONAL: [
            'hello', 'hi', 'hey', 'thanks', 'thank you',
            'goodbye', 'bye', 'good morning', 'good evening'
        ],
        QueryIntent.CURRICULUM: [
            'curriculum', 'lesson plan', 'unit plan', 'scope and sequence',
            'schematic plan', 'syllabus', 'create slides', 'export plan',
            'teacher guide', 'teaching plan', 'curricular'
        ],
        QueryIntent.EMAIL: [
            'send to', 'email to', 'send email', 'email this', 'send this',
            'mail to', 'forward to', 'share with', 'send the', 'email the',
            'send it to', 'email it to', 'send that to', 'email that to'
        ],
    }

    DEFAULT_DOMAIN_KEYWORDS = [
        'climate', 'weather', 'temperature', 'rain', 'snow',
        'wind', 'atmosphere', 'hurricane', 'tornado', 'storm',
        'greenhouse', 'warming', 'carbon', 'ocean', 'ice',
        'cloud', 'precipitation', 'humidity', 'pressure'
    ]

    def __init__(self, query_classifier: Optional["LLMQueryClassifier"] = None):
        self.query_classifier = query_classifier
        self.intent_patterns = self.DEFAULT_INTENT_PATTERNS.copy()
        self.domain_keywords = list(self.DEFAULT_DOMAIN_KEYWORDS)
    
    def classify(self, query: str) -> QueryIntent:
        """
        Classify query intent.
        
        Args:
            query: User query
            
        Returns:
            QueryIntent
        """
        query_lower = query.lower().strip()

        # Always prioritize email detection heuristics (before curriculum)
        # This prevents "send curriculum plan to email" from being classified as curriculum
        if self._matches_patterns(query_lower, self.intent_patterns.get(QueryIntent.EMAIL, [])):
            logger.debug("Heuristic override: Email intent detected")
            return QueryIntent.EMAIL
        
        # Then check for curriculum detection
        if self._matches_patterns(query_lower, self.intent_patterns.get(QueryIntent.CURRICULUM, [])):
            logger.debug("Heuristic override: Curriculum intent detected")
            return QueryIntent.CURRICULUM

        if self.query_classifier:
            try:
                result = self.query_classifier.classify(query)
                intent = self._intent_from_string(result.intent)
                if intent:
                    logger.debug(f"LLM intent classification: {intent}")
                    return intent
            except Exception as exc:
                logger.warning(f"Intent classification via LLM failed: {exc}")
        
        for intent, patterns in self.intent_patterns.items():
            if any(pattern in query_lower for pattern in patterns):
                logger.debug(f"Heuristic classified intent: {intent}")
                return intent
        
        return QueryIntent.EXPLANATORY
    
    def is_domain_related(self, query: str) -> bool:
        """Check if query is related to climate/weather domain."""
        if self.query_classifier:
            try:
                result = self.query_classifier.classify(query)
                return any(domain != 'out_of_domain' for domain in result.domains)
            except Exception as exc:
                logger.warning(f"Domain classification via LLM failed: {exc}")
        
        query_lower = query.lower()
        return any(keyword in query_lower for keyword in self.domain_keywords)
    
    def _intent_from_string(self, value: Optional[str]) -> Optional[QueryIntent]:
        if not value:
            return None
        normalized = value.strip().lower()
        for intent in QueryIntent:
            if intent.value == normalized:
                return intent
        return None

    @staticmethod
    def _matches_patterns(query_lower: str, patterns: List[str]) -> bool:
        return any(pattern in query_lower for pattern in patterns)


class QueryRouter:
    """Routes queries to appropriate handling strategies."""
    
    def __init__(self, query_classifier: Optional["LLMQueryClassifier"] = None):
        """Initialize query router."""
        self.intent_classifier = IntentClassifier(query_classifier=query_classifier)
    
    def route(self, query: str, conversation_state: ConversationState) -> Dict[str, Any]:
        """
        Route query to appropriate strategy.
        
        Args:
            query: User query
            conversation_state: Current conversation state
            
        Returns:
            Routing decision with strategy and parameters
        """
        # Classify intent
        intent = self.intent_classifier.classify(query)
        
        # Check if domain-related
        is_domain = self.intent_classifier.is_domain_related(query)
        
        # Determine strategy
        if intent == QueryIntent.EMAIL:
            strategy = "email"
            needs_retrieval = False
        elif intent == QueryIntent.CURRICULUM:
            strategy = "curriculum"
            needs_retrieval = False
        elif intent == QueryIntent.CONVERSATIONAL:
            strategy = "conversational"
            needs_retrieval = False
        elif not is_domain:
            strategy = "out_of_domain"
            needs_retrieval = False
        elif intent == QueryIntent.COMPARATIVE:
            strategy = "comparative"
            needs_retrieval = True
        elif intent == QueryIntent.PROCEDURAL:
            strategy = "procedural"
            needs_retrieval = True
        elif intent == QueryIntent.FACTUAL:
            strategy = "factual"
            needs_retrieval = True
        else:
            strategy = "explanatory"
            needs_retrieval = True
        
        # Determine retrieval parameters
        if needs_retrieval:
            if intent == QueryIntent.COMPARATIVE:
                top_k = 8  # Need more context for comparison
            elif intent == QueryIntent.PROCEDURAL:
                top_k = 6  # Multi-step processes
            else:
                top_k = 5  # Standard retrieval
            
            include_parent = intent in [QueryIntent.EXPLANATORY, QueryIntent.PROCEDURAL]
        else:
            top_k = 0
            include_parent = False
        
        routing = {
            'strategy': strategy,
            'intent': intent.value,
            'needs_retrieval': needs_retrieval,
            'is_domain': is_domain,
            'top_k': top_k,
            'include_parent_context': include_parent,
            'difficulty_level': conversation_state.difficulty_level
        }
        
        logger.info(f"Routed to strategy: {strategy} (intent: {intent.value})")
        return routing


class ReasoningEngine:
    """
    Handles multi-step reasoning and planning.
    """
    
    def __init__(self):
        """Initialize reasoning engine."""
        pass
    
    def decompose_complex_query(self, query: str) -> List[str]:
        """
        Decompose complex query into simpler sub-queries.
        
        Args:
            query: Complex query
            
        Returns:
            List of sub-queries
        """
        # Simple rule-based decomposition
        query_lower = query.lower()
        
        sub_queries = []
        
        # Check for comparative queries
        if 'difference between' in query_lower or 'compare' in query_lower:
            # Extract concepts to compare
            # This is simplified - in production would use NER
            parts = query_lower.replace('difference between', '').replace('compare', '').split(' and ')
            if len(parts) >= 2:
                concept1 = parts[0].strip()
                concept2 = parts[1].strip()
                sub_queries.append(f"What is {concept1}?")
                sub_queries.append(f"What is {concept2}?")
                sub_queries.append(f"How do {concept1} and {concept2} differ?")
        
        # Check for cause-effect queries
        elif 'what causes' in query_lower or 'why does' in query_lower:
            # Keep as single query but mark for detailed retrieval
            sub_queries.append(query)
        
        # Default: treat as single query
        if not sub_queries:
            sub_queries.append(query)
        
        logger.debug(f"Decomposed into {len(sub_queries)} sub-queries")
        return sub_queries
    
    def synthesize_multi_step(
        self,
        sub_queries: List[str],
        sub_answers: List[str]
    ) -> str:
        """
        Synthesize answers from multiple steps.
        
        Args:
            sub_queries: List of sub-queries
            sub_answers: List of corresponding answers
            
        Returns:
            Synthesized answer
        """
        if len(sub_answers) == 1:
            return sub_answers[0]
        
        # Combine multiple answers
        synthesis = "Let me break this down:\n\n"
        
        for i, (query, answer) in enumerate(zip(sub_queries, sub_answers), 1):
            synthesis += f"**Part {i}:** {query}\n"
            synthesis += f"{answer}\n\n"
        
        return synthesis.strip()


class ConversationalAgent:
    """
    Main conversational agent with chat, planning, and routing.
    """
    
    def __init__(
        self,
        rag_pipeline,
        llm,
        enable_memory: bool = True,
        max_history: int = 10,
        query_classifier: Optional["LLMQueryClassifier"] = None,
        curriculum_generator=None,
        curriculum_exporter=None,
        tool_registry=None,
        guardrails: Optional["GuardrailManager"] = None,
    ):
        """
        Initialize conversational agent.
        
        Args:
            rag_pipeline: RAGPipeline instance
            llm: LLM instance
            enable_memory: Whether to maintain conversation memory
            max_history: Maximum number of turns to remember
        """
        self.rag_pipeline = rag_pipeline
        self.llm = llm
        self.enable_memory = enable_memory
        self.max_history = max_history
        
        # Agent components
        self.router = QueryRouter(query_classifier=query_classifier)
        self.reasoning = ReasoningEngine()
        self.query_classifier = query_classifier
        self.curriculum_generator = curriculum_generator
        self.curriculum_exporter = curriculum_exporter
        self.tool_registry = tool_registry
        self.guardrails = guardrails
        
        # Conversation state
        self.state = ConversationState()
        
        logger.info("Conversational Agent initialized")
    
    def chat(
        self,
        user_message: str,
        difficulty_level: Optional[str] = None
    ) -> str:
        """
        Process user message and generate response.
        
        Args:
            user_message: User's message
            difficulty_level: Optional difficulty level override
            
        Returns:
            Agent's response
        """
        raw_user_message = user_message

        # Update difficulty if specified
        if difficulty_level:
            self.state.difficulty_level = difficulty_level
        
        # Route query before any guardrail processing so we know the task type
        routing = self.router.route(raw_user_message, self.state)
        strategy = routing['strategy']

        # Guardrail: sanitize user input unless exempt strategy
        guardrail_required = self.guardrails is not None and strategy not in {"curriculum", "email"}
        if guardrail_required:
            sanitized, allowed, reason = self.guardrails.sanitize_user_input(raw_user_message)
            if not allowed:
                return (
                    "⚠️ I can't process that request because it violates our classroom safety guidelines. "
                    "Please ask a climate or weather question in a kid-friendly way."
                )
            user_message = sanitized
        else:
            user_message = raw_user_message

        logger.info(f"User: {user_message}")
        
        # Add user message to history (post-guardrail processing)
        if self.enable_memory:
            self.state.add_turn("user", user_message)
        
        # Handle based on strategy
        if strategy == "email":
            response = self._handle_email_request(user_message)
        elif strategy == "conversational":
            response = self._handle_conversational(user_message)
        elif strategy == "out_of_domain":
            response = self._handle_out_of_domain(user_message)
        elif strategy == "curriculum":
            response = self._handle_curriculum_request(user_message)
        else:
            # Domain-specific query - use RAG
            response = self._handle_domain_query(user_message, routing)
        
        # Add response to history
        if self.enable_memory:
            self.state.add_turn(
                "assistant",
                response,
                metadata={'strategy': strategy, 'routing': routing}
            )
        
        # Guardrail: moderate output
        if self.guardrails:
            response, allowed_output, _ = self.guardrails.moderate_output(response)
            if not allowed_output:
                logger.warning("Output moderated for safety.")

        logger.info(f"Agent: {response[:100]}...")
        return response
    
    def _handle_conversational(self, message: str) -> str:
        """Handle conversational/chitchat queries."""
        message_lower = message.lower().strip()
        
        greetings = ['hello', 'hi', 'hey', 'good morning', 'good evening']
        thanks = ['thanks', 'thank you', 'appreciate']
        goodbyes = ['bye', 'goodbye', 'see you']
        
        if any(g in message_lower for g in greetings):
            return ("Hello! I'm your Climate & Weather SME assistant. "
                   "I'm here to help you learn about climate and weather topics. "
                   "What would you like to know about?")
        
        elif any(t in message_lower for t in thanks):
            return ("You're welcome! I'm happy to help. "
                   "Feel free to ask if you have more questions about climate or weather!")
        
        elif any(b in message_lower for b in goodbyes):
            return ("Goodbye! Keep learning and stay curious about our planet's climate and weather systems!")
        
        else:
            return ("I'm here to help you with climate and weather questions. "
                   "What would you like to learn about?")
    
    def _handle_email_request(self, message: str) -> str:
        """Handle email sending requests."""
        if not self.tool_registry:
            return ("I don't have access to email tools. "
                   "Please configure the email tool in the agent settings.")
        
        email_tool = self.tool_registry.get_tool('email')
        if not email_tool:
            return ("Email functionality is not available. "
                   "Please ensure the email tool is registered.")
        
        # Extract email address from message
        email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
        email_matches = re.findall(email_pattern, message)
        
        if not email_matches:
            return ("I couldn't find an email address in your message. "
                   "Please provide an email address, for example: "
                   "'Send this to user@example.com'")
        
        to_email = email_matches[0]
        
        # Extract file path or check for curriculum/report references
        file_path = None
        attachment_name = None
        
        # Check if message mentions curriculum, report, or file
        message_lower = message.lower()
        
        # Look for file paths
        file_patterns = [
            r'["\']([^"\']+\.(pdf|docx|pptx|txt))["\']',
            r'([a-zA-Z0-9_/\\-]+\.(pdf|docx|pptx|txt))',
        ]
        for pattern in file_patterns:
            file_matches = re.findall(pattern, message)
            if file_matches:
                file_path = file_matches[0][0] if isinstance(file_matches[0], tuple) else file_matches[0]
                break
        
        # Check conversation history for recently generated curriculum
        if not file_path and self.state.turns:
            # Look for curriculum file references in recent conversation
            for turn in reversed(self.state.turns[-5:]):  # Check last 5 turns
                if turn.role == "assistant":
                    # Look for file paths in assistant responses
                    file_matches = re.findall(r'([a-zA-Z0-9_/\\-]+\.(pdf|docx|pptx))', turn.content)
                    if file_matches:
                        file_path = file_matches[0][0] if isinstance(file_matches[0], tuple) else file_matches[0]
                        break
        
        # Determine subject and body
        subject = "Climate & Weather SME Agent - Report"
        body = "Please find attached the requested document."
        
        if "curriculum" in message_lower or "lesson plan" in message_lower:
            subject = "Climate & Weather Curriculum Plan"
            body = "Please find attached the curriculum plan you requested."
        elif "report" in message_lower:
            subject = "Climate & Weather Report"
            body = "Please find attached the report you requested."
        elif "conversation" in message_lower or "chat" in message_lower:
            subject = "Chat History - Climate & Weather SME Agent"
            body = "Here is the conversation history you requested."
            # Include chat history
            if self.state.turns:
                history = self.state.format_history(include_metadata=False)
                body += "\n\n--- Conversation History ---\n" + history
        
        # Prepare email parameters
        email_params = {
            'to_email': to_email,
            'subject': subject,
            'body': body,
        }
        
        if file_path:
            email_params['attachment_path'] = file_path
            if attachment_name:
                email_params['attachment_name'] = attachment_name
        
        # Execute email tool
        result = email_tool.execute(**email_params)
        
        if result.success:
            response_msg = f"✓ Email sent successfully to {to_email}!"
            if file_path:
                response_msg += f"\n\nAttached file: {file_path}"
            return response_msg
        else:
            return f"❌ Failed to send email: {result.error}\n\nPlease check your email configuration (SMTP settings)."
    
    def _handle_out_of_domain(self, message: str) -> str:
        """Handle out-of-domain queries."""
        return ("I'm specialized in Climate and Weather topics. "
               "Your question seems to be outside my area of expertise. "
               "I'd be happy to help with questions about:\n"
               "- Weather patterns and phenomena\n"
               "- Climate change and global warming\n"
               "- Atmospheric science\n"
               "- Ocean and atmospheric circulation\n"
               "- Natural disasters (hurricanes, tornadoes, etc.)\n\n"
               "What would you like to know about these topics?")

    def _handle_curriculum_request(self, message: str) -> str:
        """Handle curriculum/lesson planning requests using LLM tooling."""
        if not self.curriculum_generator:
            return ("I can outline curricula once my planner module is enabled. "
                    "Please try again after curriculum generation is configured.")

        grade_band = self._infer_grade_band(message)
        export_format = self._infer_export_format(message)
        weeks = self._infer_weeks(message)

        request_payload = message
        if weeks:
            request_payload += f"\nTarget duration requested: {weeks} weeks."

        try:
            plan = self.curriculum_generator.generate_from_request(
                request_text=request_payload,
                default_grade_band=grade_band,
            )
            if weeks:
                plan.weeks = weeks
        except Exception as exc:
            logger.error(f"Curriculum generation failed: {exc}")
            return ("I wasn't able to generate that curriculum just now. "
                    "Could you restate the topics or grade band you'd like?")

        export_path = None
        if self.curriculum_exporter:
            timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
            base_name = f"exports/auto_curriculum_{plan.grade_band}_{timestamp}"
            try:
                export_path = self.curriculum_exporter.export(
                    plan,
                    export_format=export_format,
                    output_path=base_name,
                )
            except Exception as exc:
                logger.warning(f"Curriculum export failed: {exc}")

        summary = self._format_curriculum_summary(plan, export_path, export_format)
        return summary

    def _infer_grade_band(self, text: str) -> str:
        """Infer grade band from free-form request."""
        text_lower = text.lower()
        keywords = [
            ("k-2", "K1-5"),
            ("k1", "K1-5"),
            ("elementary", "K1-5"),
            ("primary", "K1-5"),
            ("k-5", "K1-5"),
            ("middle", "K6-8"),
            ("k6", "K6-8"),
            ("6-8", "K6-8"),
            ("k-8", "K6-8"),
            ("freshman", "K9-10"),
            ("sophomore", "K9-10"),
            ("high school", "K9-10"),
            ("9-10", "K9-10"),
            ("advanced", "K11-12"),
            ("ap ", "K11-12"),
            ("11-12", "K11-12"),
            ("k11", "K11-12"),
        ]
        for key, band in keywords:
            if key in text_lower:
                return band
        return "K6-8"

    def _infer_export_format(self, text: str) -> str:
        """Infer desired export format."""
        text_lower = text.lower()
        if any(keyword in text_lower for keyword in ["slide", "deck", "ppt"]):
            return "pptx"
        if any(keyword in text_lower for keyword in ["doc", "word"]):
            return "docx"
        return "pdf"

    def _infer_weeks(self, text: str) -> Optional[int]:
        """Infer requested duration."""
        text_lower = text.lower()
        match = re.search(r'(\d+)\s*(week|weeks|lesson|lessons)', text_lower)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                return None
        return None

    def _format_curriculum_summary(
        self,
        plan,
        export_path: Optional[str],
        export_format: str,
    ) -> str:
        """Format curriculum plan summary for chat."""
        header = f"📘 Curriculum plan ready for grade band {plan.grade_band} ({len(plan.lessons)} lessons)."
        overview = f"- Duration: {plan.weeks} weeks\n- Skills focus: {', '.join(plan.skills_focus[:3])}"

        lesson_lines = []
        for lesson in plan.lessons[:3]:
            lesson_lines.append(f"• {lesson.topic}: {lesson.essential_question}")
        if len(plan.lessons) > 3:
            lesson_lines.append(f"...and {len(plan.lessons) - 3} more lessons.")

        export_line = ""
        if export_path:
            export_line = f"\n📂 Exported {export_format.upper()} file saved to: {export_path}"
        else:
            export_line = ("\n⚠️ I couldn't export a file automatically, but you can rerun "
                           "the /use curriculum command later to produce one.")

        return "\n".join([header, overview, "", *lesson_lines, export_line])
    
    def _handle_domain_query(self, message: str, routing: Dict[str, Any]) -> str:
        """Handle domain-specific queries with RAG."""
        # Get conversation history for context
        conversation_history = None
        if self.enable_memory and self.state.turns:
            # Get last few turns (excluding current message which was just added)
            # Format as conversation history
            history_turns = self.state.turns[:-1]  # Exclude the current user message
            if history_turns:
                conversation_history = self.state.format_history(
                    last_n=min(5, len(history_turns)),
                    include_metadata=False
                )
        
        # Check if query needs decomposition
        sub_queries = self.reasoning.decompose_complex_query(message)
        
        if len(sub_queries) > 1:
            # Multi-step reasoning
            logger.info(f"Using multi-step reasoning for {len(sub_queries)} sub-queries")
            sub_answers = []
            
            for sub_query in sub_queries:
                try:
                    result = self.rag_pipeline.generate_answer(
                        query=sub_query,
                        difficulty_level=routing['difficulty_level'],
                        top_k=routing['top_k'],
                        include_parent_context=routing['include_parent_context'],
                        conversation_history=conversation_history
                    )
                    sub_answers.append(result.answer)
                except Exception as e:
                    logger.error(f"Error in sub-query: {e}")
                    sub_answers.append("Unable to retrieve information for this part.")
            
            # Synthesize answers
            response = self.reasoning.synthesize_multi_step(sub_queries, sub_answers)
        else:
            # Single-step query
            try:
                result = self.rag_pipeline.generate_answer(
                    query=message,
                    difficulty_level=routing['difficulty_level'],
                    top_k=routing['top_k'],
                    include_parent_context=routing['include_parent_context'],
                    conversation_history=conversation_history
                )
                
                response = result.format_for_display()
                
                # Update topic
                if self.enable_memory:
                    # Simple topic extraction (in production, use NER)
                    self.state.current_topic = message.split()[0]
                
            except Exception as e:
                logger.error(f"RAG error: {e}")
                response = ("I encountered an error while processing your question. "
                          "Could you please rephrase it or ask something else?")
        
        return response
    
    def reset_conversation(self):
        """Reset conversation state."""
        self.state.clear_history()
        logger.info("Conversation reset")
    
    def get_conversation_summary(self) -> Dict[str, Any]:
        """Get summary of current conversation."""
        return {
            'num_turns': len(self.state.turns),
            'current_topic': self.state.current_topic,
            'difficulty_level': self.state.difficulty_level,
            'history': [turn.to_dict() for turn in self.state.turns]
        }


# Demo and testing
if __name__ == "__main__":
    print("=" * 80)
    print("Testing Agent System (Step E)")
    print("=" * 80)
    
    # Test Intent Classifier
    print("\n1. Testing Intent Classifier:")
    print("-" * 40)
    
    classifier = IntentClassifier()
    
    test_queries = [
        ("What is climate change?", QueryIntent.FACTUAL),
        ("Explain how hurricanes form", QueryIntent.EXPLANATORY),
        ("Compare weather and climate", QueryIntent.COMPARATIVE),
        ("Hello, how are you?", QueryIntent.CONVERSATIONAL),
        ("What's the difference between El Niño and La Niña?", QueryIntent.COMPARATIVE),
    ]
    
    for query, expected in test_queries:
        classified = classifier.classify(query)
        status = "✓" if classified == expected else "✗"
        print(f"{status} '{query}' -> {classified.value}")
    
    # Test Query Router
    print("\n\n2. Testing Query Router:")
    print("-" * 40)
    
    router = QueryRouter()
    state = ConversationState()
    
    test_query = "Why do hurricanes form over warm ocean water?"
    routing = router.route(test_query, state)
    
    print(f"Query: {test_query}")
    print(f"Strategy: {routing['strategy']}")
    print(f"Intent: {routing['intent']}")
    print(f"Needs Retrieval: {routing['needs_retrieval']}")
    print(f"Top K: {routing['top_k']}")
    
    # Test Reasoning Engine
    print("\n\n3. Testing Reasoning Engine:")
    print("-" * 40)
    
    reasoning = ReasoningEngine()
    
    complex_query = "What's the difference between weather and climate?"
    sub_queries = reasoning.decompose_complex_query(complex_query)
    
    print(f"Original: {complex_query}")
    print(f"Decomposed into {len(sub_queries)} sub-queries:")
    for i, sq in enumerate(sub_queries, 1):
        print(f"  {i}. {sq}")
    
    # Test Conversation State
    print("\n\n4. Testing Conversation State:")
    print("-" * 40)
    
    conv_state = ConversationState()
    conv_state.add_turn("user", "What causes rain?")
    conv_state.add_turn("assistant", "Rain is caused by condensation...")
    conv_state.add_turn("user", "Tell me more")
    
    print("Conversation History:")
    print(conv_state.format_history())
    
    print("\n" + "=" * 80)
    print("Agent System Ready!")
    print("Provides: Chat, Planning, Reasoning, and Routing")
    print("=" * 80)
