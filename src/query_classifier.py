"""
LLM-powered query classification utilities.

Used to assign difficulty level, domain buckets, and intent labels
for incoming student questions.
"""

import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ClassificationResult:
    """Normalized classification output."""

    query: str
    difficulty: str
    domains: List[str]
    intent: str
    confidence: float
    rationale: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "difficulty": self.difficulty,
            "domains": self.domains,
            "intent": self.intent,
            "confidence": self.confidence,
            "rationale": self.rationale,
        }


class LLMQueryClassifier:
    """
    Uses the configured LLM to classify a query into canonical buckets.
    Falls back to heuristic classification if the LLM call fails.
    """

    DIFFICULTY_OPTIONS = ["basic", "intermediate", "advanced"]
    INTENT_OPTIONS = [
        "factual",
        "explanatory",
        "comparative",
        "procedural",
        "conversational",
        "clarification",
        "out_of_domain",
    ]
    DOMAIN_OPTIONS = [
        "weather",
        "climate",
        "atmosphere",
        "systems",
        "general",
        "out_of_domain",
    ]

    SYSTEM_PROMPT = (
        "You classify student questions about climate and weather. "
        "Only respond with strict JSON that matches the requested schema."
    )

    HEURISTIC_DIFFICULTY = {
        "basic": ["what is", "define", "explain simply", "for kids", "basic", "simple"],
        "intermediate": ["how does", "why does", "what causes", "describe", "explain"],
        "advanced": ["analyze", "evaluate", "compare", "assess", "complex", "detailed"],
    }

    HEURISTIC_DOMAINS = {
        "weather": [
            "weather",
            "rain",
            "snow",
            "wind",
            "temperature",
            "storm",
            "hurricane",
            "tornado",
        ],
        "climate": [
            "climate",
            "global warming",
            "greenhouse",
            "carbon dioxide",
            "climate change",
        ],
        "atmosphere": [
            "atmosphere",
            "air pressure",
            "humidity",
            "precipitation",
            "evaporation",
        ],
        "systems": [
            "jet stream",
            "ocean current",
            "el nino",
            "la nina",
            "monsoon",
            "front",
        ],
    }

    def __init__(self, llm, cache_ttl: timedelta = timedelta(minutes=10)):
        self.llm = llm
        self.cache_ttl = cache_ttl
        self._cached_result: Optional[ClassificationResult] = None
        self._cached_at: Optional[datetime] = None

    def classify(self, query: str) -> ClassificationResult:
        """Classify query via LLM or fallback heuristics."""
        query_normalized = query.strip()

        if not query_normalized:
            return self._fallback(query_normalized)

        cached = self._get_cached(query_normalized)
        if cached:
            return cached

        if not self.llm:
            logger.debug("LLM classifier unavailable, using fallback heuristics")
            result = self._fallback(query_normalized)
            self._set_cache(result)
            return result

        try:
            response = self.llm.generate(
                prompt=self._build_prompt(query_normalized),
                system_prompt=self.SYSTEM_PROMPT,
                temperature=0.0,
                max_tokens=256,
            )
            parsed = self._parse_response(getattr(response, "content", response))
            if parsed:
                result = self._build_result(query_normalized, parsed)
                self._set_cache(result)
                return result
            logger.warning("LLM classification returned unparseable payload: %s", response)
        except Exception as exc:
            logger.warning("LLM classification failed, using fallback: %s", exc)

        result = self._fallback(query_normalized)
        self._set_cache(result)
        return result

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #

    def _build_prompt(self, query: str) -> str:
        return f"""
Classify the student's question into the allowed options.

Question:
\"\"\"{query}\"\"\"

Choose:
- difficulty: one of {self.DIFFICULTY_OPTIONS}
- domains: pick 1-3 items from {self.DOMAIN_OPTIONS}. Use "out_of_domain" if unrelated.
- intent: one of {self.INTENT_OPTIONS}
- confidence: float between 0 and 1

Return JSON ONLY in this form:
{{
  "difficulty": "...",
  "domains": ["...", "..."],
  "intent": "...",
  "confidence": 0.0,
  "rationale": "short explanation (≤40 words)"
}}
""".strip()

    def _parse_response(self, raw: str) -> Optional[Dict[str, Any]]:
        if not raw:
            return None

        content = raw.strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.lower().startswith("json"):
                content = content[4:].lstrip()

        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start != -1 and end != -1 and end > start:
                snippet = content[start : end + 1]
                try:
                    return json.loads(snippet)
                except json.JSONDecodeError:
                    logger.debug("JSON parse failed for snippet: %s", snippet)
            return None

    def _build_result(self, query: str, payload: Dict[str, Any]) -> ClassificationResult:
        difficulty = self._normalize_choice(
            payload.get("difficulty"),
            self.DIFFICULTY_OPTIONS,
            default="intermediate",
        )
        intent = self._normalize_choice(
            payload.get("intent"),
            self.INTENT_OPTIONS,
            default="explanatory",
        )

        raw_domains = payload.get("domains") or []
        domains = [
            d
            for d in (raw_domains if isinstance(raw_domains, list) else [raw_domains])
            if isinstance(d, str)
        ]
        domains = [self._normalize_choice(d, self.DOMAIN_OPTIONS, default="general") for d in domains]
        if not domains:
            domains = ["general"]

        confidence = payload.get("confidence")
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            confidence = 0.75

        confidence = max(0.0, min(1.0, confidence))

        rationale = payload.get("rationale") or ""

        return ClassificationResult(
            query=query,
            difficulty=difficulty,
            domains=domains,
            intent=intent,
            confidence=confidence,
            rationale=rationale.strip(),
        )

    def _normalize_choice(self, value: Any, allowed: List[str], default: str) -> str:
        if isinstance(value, str):
            value_lower = value.lower().strip()
            if value_lower in allowed:
                return value_lower
        return default

    def _get_cached(self, query: str) -> Optional[ClassificationResult]:
        if (
            self._cached_result
            and self._cached_result.query == query
            and self._cached_at
            and datetime.utcnow() - self._cached_at < self.cache_ttl
        ):
            return self._cached_result
        return None

    def _set_cache(self, result: ClassificationResult):
        self._cached_result = result
        self._cached_at = datetime.utcnow()

    def _fallback(self, query: str) -> ClassificationResult:
        query_lower = query.lower()

        difficulty = "intermediate"
        for level, indicators in self.HEURISTIC_DIFFICULTY.items():
            if any(indicator in query_lower for indicator in indicators):
                difficulty = level
                break

        domains = []
        for domain, keywords in self.HEURISTIC_DOMAINS.items():
            if any(keyword in query_lower for keyword in keywords):
                domains.append(domain)
        if not domains:
            domains = ["general"]

        if query_lower.startswith("what"):
            intent = "factual"
        elif query_lower.startswith("how"):
            intent = "procedural"
        elif query_lower.startswith("why"):
            intent = "explanatory"
        elif "difference" in query_lower or "compare" in query_lower:
            intent = "comparative"
        else:
            intent = "explanatory"

        return ClassificationResult(
            query=query,
            difficulty=difficulty,
            domains=domains,
            intent=intent,
            confidence=0.4,
            rationale="Heuristic fallback classification",
        )

