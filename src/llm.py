"""
Step F: LLM Model Integration

This module provides flexible LLM integration supporting multiple providers:
- OpenAI (GPT-3.5, GPT-4)
- Anthropic (Claude)
- Ollama (Local models: Llama, Mistral, etc.)
- OpenRouter (Access to multiple models via one API)
- Gemini (Google Generative AI)

Provides unified interface for generation with configurable parameters.
"""

import os
import logging
from typing import List, Dict, Any, Optional, Iterator
from dataclasses import dataclass
from enum import Enum
import json
from google import genai

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LLMProvider(Enum):
    """Supported LLM providers."""
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    OPENROUTER = "openrouter"
    GEMINI = "gemini"


@dataclass
class LLMConfig:
    """Configuration for LLM."""
    
    provider: str = "ollama"  # Default to local models
    model_name: str = "llama3.2"  # Default Ollama model
    temperature: float = 0.7
    max_tokens: int = 10000
    top_p: float = 0.9
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    stream: bool = False
    
    def __post_init__(self):
        """Validate and set defaults based on provider."""
        if self.provider == "ollama" and not self.api_base:
            self.api_base = "http://localhost:11434"
        elif self.provider == "openrouter" and not self.api_base:
            self.api_base = "https://openrouter.ai/api/v1"


@dataclass
class LLMResponse:
    """Response from LLM."""
    
    content: str
    model: str
    provider: str
    usage: Dict[str, int]
    finish_reason: str
    metadata: Dict[str, Any]


class PromptTemplate:
    """
    Prompt templates for K-12 Climate & Weather SME.
    """
    
    SYSTEM_PROMPT = """You are a knowledgeable and friendly Climate & Weather Subject Matter Expert (SME) 
for K-12 students. Your role is to:

1. Provide accurate, scientifically-grounded explanations about climate and weather
2. Adjust your language and complexity to the student's grade level
3. Use clear examples and analogies to explain complex concepts
4. Always cite your sources when providing information
5. Encourage curiosity and further learning
6. Be honest when you're uncertain or when information is beyond your knowledge base

Guidelines:
- For very young students (K1-5): Use very simple language and general examples. 
- For younger students (K6-8): Use simple language, concrete examples, and basic concepts.
- For middle students (K9-10): Introduce more technical terms with clear definitions.
- For older students (K11-12): Provide detailed explanations with scientific terminology.
- Always be encouraging and supportive
- Break down complex topics into understandable parts
"""
    
    RAG_PROMPT_TEMPLATE = """Based on the following information from reliable sources, answer the student's question.

{history_section}Question: {question}

Difficulty Level: {difficulty_level}

Retrieved Information:
{context}

Instructions:
- Provide a clear, {difficulty_level}-level explanation
- Use the information from the sources provided
- Cite sources by mentioning them (e.g., "According to [Source Name]...")
- If the sources don't fully answer the question, acknowledge this
- {follow_up_note}
- End with an encouraging note or suggestion for further learning

Answer:"""
    
    CHAT_PROMPT_TEMPLATE = """You are having a conversation with a {grade_level} student about climate and weather.

Conversation History:
{history}

Student: {question}

SME:"""
    
    CLARIFICATION_PROMPT = """The student asked: "{question}"

This question is unclear or too broad. Please:
1. Acknowledge the question
2. Ask 2-3 clarifying questions to better understand what they want to learn
3. Suggest specific aspects they might be interested in

Response:"""
    
    @classmethod
    def format_rag_prompt(
        cls,
        question: str,
        context: str,
        difficulty_level: str = "intermediate",
        conversation_history: Optional[str] = None
    ) -> str:
        """Format RAG prompt with context and optional conversation history."""
        # Build history section
        if conversation_history:
            history_section = f"Previous Conversation:\n{conversation_history}\n\n"
            follow_up_note = "If this is a follow-up question, use the conversation history to understand what the student is referring to."
        else:
            history_section = ""
            follow_up_note = ""
        
        return cls.RAG_PROMPT_TEMPLATE.format(
            question=question,
            difficulty_level=difficulty_level,
            context=context,
            history_section=history_section,
            follow_up_note=follow_up_note
        )
    
    @classmethod
    def format_chat_prompt(
        cls,
        question: str,
        history: str,
        grade_level: str = "high school"
    ) -> str:
        """Format chat prompt with history."""
        return cls.CHAT_PROMPT_TEMPLATE.format(
            question=question,
            history=history,
            grade_level=grade_level
        )
    
    @classmethod
    def format_clarification_prompt(cls, question: str) -> str:
        """Format clarification prompt."""
        return cls.CLARIFICATION_PROMPT.format(question=question)


class BaseLLM:
    """Base class for LLM providers."""
    
    def __init__(self, config: LLMConfig):
        """Initialize LLM with configuration."""
        self.config = config
        self.provider_name = config.provider
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate response from prompt."""
        raise NotImplementedError
    
    def stream_generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Iterator[str]:
        """Stream generate response."""
        raise NotImplementedError


class OllamaLLM(BaseLLM):
    """
    Ollama LLM integration for local models.
    Requires Ollama to be installed and running.
    """
    
    def __init__(self, config: LLMConfig):
        """Initialize Ollama LLM."""
        super().__init__(config)
        try:
            import requests
            self.requests = requests
            self.available = True
        except ImportError:
            logger.warning("requests not installed. Install with: pip install requests")
            self.available = False
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate response using Ollama."""
        if not self.available:
            raise RuntimeError("Ollama LLM not available. Install requests library.")
        
        try:
            # Prepare request
            url = f"{self.config.api_base}/api/generate"
            
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{prompt}"
            
            payload = {
                "model": self.config.model_name,
                "prompt": full_prompt,
                "stream": False,
                "options": {
                    "temperature": kwargs.get("temperature", self.config.temperature),
                    "top_p": kwargs.get("top_p", self.config.top_p),
                    "num_predict": kwargs.get("max_tokens", self.config.max_tokens)
                }
            }
            
            logger.debug(f"Ollama request to {url}")
            response = self.requests.post(url, json=payload, timeout=60)
            response.raise_for_status()
            
            result = response.json()
            
            return LLMResponse(
                content=result.get("response", ""),
                model=self.config.model_name,
                provider="ollama",
                usage={
                    "prompt_tokens": result.get("prompt_eval_count", 0),
                    "completion_tokens": result.get("eval_count", 0),
                    "total_tokens": result.get("prompt_eval_count", 0) + result.get("eval_count", 0)
                },
                finish_reason="stop",
                metadata=result
            )
            
        except Exception as e:
            logger.error(f"Ollama generation error: {e}")
            logger.info("Make sure Ollama is running. Install from: https://ollama.ai")
            raise
    
    def stream_generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Iterator[str]:
        """Stream generate response using Ollama."""
        if not self.available:
            raise RuntimeError("Ollama LLM not available.")
        
        try:
            url = f"{self.config.api_base}/api/generate"
            
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{prompt}"
            
            payload = {
                "model": self.config.model_name,
                "prompt": full_prompt,
                "stream": True,
                "options": {
                    "temperature": kwargs.get("temperature", self.config.temperature),
                    "top_p": kwargs.get("top_p", self.config.top_p),
                    "num_predict": kwargs.get("max_tokens", self.config.max_tokens)
                }
            }
            
            response = self.requests.post(url, json=payload, stream=True, timeout=60)
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    chunk = json.loads(line)
                    if "response" in chunk:
                        yield chunk["response"]
                    if chunk.get("done", False):
                        break
                        
        except Exception as e:
            logger.error(f"Ollama streaming error: {e}")
            raise


class OpenAILLM(BaseLLM):
    """
    OpenAI LLM integration (GPT-3.5, GPT-4).
    Requires openai library and API key.
    """
    
    def __init__(self, config: LLMConfig):
        """Initialize OpenAI LLM."""
        super().__init__(config)
        try:
            import openai
            self.openai = openai
            self.client = openai.OpenAI(api_key=config.api_key or os.getenv("OPENAI_API_KEY"))
            self.available = True
        except ImportError:
            logger.warning("openai not installed. Install with: pip install openai")
            self.available = False
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate response using OpenAI."""
        if not self.available:
            raise RuntimeError("OpenAI LLM not available. Install openai library.")
        
        try:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            response = self.client.chat.completions.create(
                model=self.config.model_name,
                messages=messages,
                temperature=kwargs.get("temperature", self.config.temperature),
                max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
                top_p=kwargs.get("top_p", self.config.top_p)
            )
            
            return LLMResponse(
                content=response.choices[0].message.content,
                model=response.model,
                provider="openai",
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens
                },
                finish_reason=response.choices[0].finish_reason,
                metadata={}
            )
            
        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            raise


class AnthropicLLM(BaseLLM):
    """
    Anthropic LLM integration (Claude).
    Requires anthropic library and API key.
    """
    
    def __init__(self, config: LLMConfig):
        """Initialize Anthropic LLM."""
        super().__init__(config)
        try:
            import anthropic
            self.anthropic = anthropic
            self.client = anthropic.Anthropic(api_key=config.api_key or os.getenv("ANTHROPIC_API_KEY"))
            self.available = True
        except ImportError:
            logger.warning("anthropic not installed. Install with: pip install anthropic")
            self.available = False
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate response using Anthropic."""
        if not self.available:
            raise RuntimeError("Anthropic LLM not available. Install anthropic library.")
        
        try:
            response = self.client.messages.create(
                model=self.config.model_name,
                max_tokens=kwargs.get("max_tokens", self.config.max_tokens),
                temperature=kwargs.get("temperature", self.config.temperature),
                system=system_prompt if system_prompt else "",
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )
            
            return LLMResponse(
                content=response.content[0].text,
                model=response.model,
                provider="anthropic",
                usage={
                    "prompt_tokens": response.usage.input_tokens,
                    "completion_tokens": response.usage.output_tokens,
                    "total_tokens": response.usage.input_tokens + response.usage.output_tokens
                },
                finish_reason=response.stop_reason,
                metadata={}
            )
            
        except Exception as e:
            logger.error(f"Anthropic generation error: {e}")
            raise


class GeminiLLM(BaseLLM):
    """Google Gemini LLM implementation."""
    
    def __init__(self, config: LLMConfig):
        super().__init__(config)
        
        # Configure Gemini API
        api_key = os.getenv('GEMINI_API_KEY')
        if not api_key:
            raise ValueError("GEMINI_API_KEY environment variable is required for Gemini")
        
        # Initialize the client
        self.client = genai.Client(api_key=api_key)
        
        # Set generation config
        self.generation_config = {
            "temperature": config.temperature,
            "max_output_tokens": config.max_tokens,
            "top_p": 0.95,
            "top_k": 64
        }
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate text using Gemini."""
        try:
            # Prepare the prompt
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"System: {system_prompt}\n\nUser: {prompt}"
            
            # Generate response
            response = self.client.models.generate_content(
                model=self.config.model_name,
                contents=full_prompt,
                config=self.generation_config
            )
            
            return LLMResponse(
                content=response.text.strip(),
                model=self.config.model_name,
                provider="gemini",
                usage={
                    # If we have a token counting issue, we can come back here to change
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0
                },
                finish_reason="stop",
                metadata={}
            )
            
        except Exception as e:
            raise RuntimeError(f"Gemini generation failed: {e}")
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        **kwargs
    ) -> str:
        """Chat with Gemini using conversation history."""
        try:
            # Convert messages to Gemini format
            formatted_history = []
            for message in messages[:-1]:
                role = message.get('role', 'user')
                if role == 'assistant':
                    role = 'model'
                content = message.get('content', '')
                formatted_history.append({"role": role, "parts": [{"text": content}]})
            
            chat = self.client.chats.create(
                model=self.config.model_name,
                history=formatted_history,
                config=self.generation_config
            )
            
            # Send the final message
            last_message = messages[-1]
            response = chat.send_message(last_message.get('content', ''))
            
            return response.text.strip()
            
        except Exception as e:
            raise RuntimeError(f"Gemini chat failed: {e}")
    
    def get_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings using Gemini (if available)."""
        try:
            embeddings = []
            for text in texts:
                result = self.client.models.embed_content(
                    model="models/gemini-embedding-001",
                    contents=text
                )
                embeddings.append(result.embedding)
            return embeddings
        except Exception as e:
            raise RuntimeError(f"Gemini embeddings failed: {e}")



class LLMFactory:
    """Factory for creating LLM instances."""
    
    @staticmethod
    def create_llm(config: LLMConfig) -> BaseLLM:
        """
        Create LLM instance based on configuration.
        
        Args:
            config: LLM configuration
            
        Returns:
            LLM instance
        """
        provider = config.provider.lower()
        
        if provider == "ollama":
            return OllamaLLM(config)
        elif provider == "openai":
            return OpenAILLM(config)
        elif provider == "anthropic":
            return AnthropicLLM(config)
        elif provider == "gemini":
            return GeminiLLM(config)
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")
    
    @staticmethod
    def list_providers() -> List[str]:
        """List available LLM providers."""
        return ["ollama", "openai", "anthropic", "gemini"]


# Demo and testing
if __name__ == "__main__":
    print("=" * 80)
    print("Testing LLM Module")
    print("=" * 80)
    
    # Test Ollama (local) if available
    print("\n1. Testing Ollama LLM:")
    print("-" * 40)
    
    try:
        config = LLMConfig(
            provider="ollama",
            model_name="llama3.2",
            temperature=0.7,
            max_tokens=200
        )
        
        llm = LLMFactory.create_llm(config)
        
        test_prompt = "Explain what causes rain in simple terms for a 5th grader."
        system_prompt = PromptTemplate.SYSTEM_PROMPT
        
        print(f"Prompt: {test_prompt}")
        print("\nGenerating response...")
        
        response = llm.generate(test_prompt, system_prompt=system_prompt)
        
        print(f"\nModel: {response.model}")
        print(f"Provider: {response.provider}")
        print(f"Tokens used: {response.usage['total_tokens']}")
        print(f"\nResponse:\n{response.content}")
        
    except Exception as e:
        print(f"Ollama test failed: {e}")
        print("\nNote: To use Ollama:")
        print("1. Install Ollama from https://ollama.ai")
        print("2. Run: ollama pull llama3.2")
        print("3. Start Ollama service")
    
    # Test prompt templates
    print("\n\n2. Testing Prompt Templates:")
    print("-" * 40)
    
    rag_prompt = PromptTemplate.format_rag_prompt(
        question="What causes hurricanes?",
        context="Hurricanes form over warm ocean waters...",
        difficulty_level="intermediate"
    )
    
    print("RAG Prompt:")
    print(rag_prompt[:200] + "...")
    
    print("\n" + "=" * 80)
    print("LLM Module Ready!")
    print("Supported providers: Ollama (local), OpenAI, Anthropic, Gemini")
    print("=" * 80)
