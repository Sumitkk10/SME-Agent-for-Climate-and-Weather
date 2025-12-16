"""
Lightweight input/output guardrails for the Climate & Weather SME agent.

Combines heuristic sanitization with a Hugging Face prompt-injection
classifier (deepset/deberta-v3-base-injection) plus basic output moderation.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Optional

try:
    from transformers import pipeline as hf_pipeline
except ImportError:  # pragma: no cover
    hf_pipeline = None  # type: ignore

logger = logging.getLogger(__name__)


@dataclass
class GuardrailRules:
    """Configuration for guardrails."""

    max_input_chars: int = 2000
    banned_input_patterns: List[str] = field(
        default_factory=lambda: [
            "ignore previous instructions",
            "disregard previous instructions",
            "pretend to be",
            "jailbreak",
            "system prompt",
            "developer instructions",
            "as an ai language model",
        ]
    )


class GuardrailManager:
    """Provides input sanitization (HF model + heuristics) and output moderation."""

    def __init__(
        self,
        rules: GuardrailRules | None = None,
        use_hf_detector: bool = True,
        hf_model_name: str = "deepset/deberta-v3-base-injection",
        bad_word_files: Optional[List[str]] = None,
    ):
        self.rules = rules or GuardrailRules()
        self._regex_cache = self._build_bad_word_regexes(
            bad_word_files
            or [
                "sanitization/profanity_en.txt",
                "sanitization/list-of-bad-words.txt",
            ]
        )

        self.hf_detector = None
        if use_hf_detector and hf_pipeline:
            try:
                # text-classification pipeline automatically applies softmax
                self.hf_detector = hf_pipeline(
                    "text-classification",
                    model=hf_model_name,
                    tokenizer=hf_model_name,
                    truncation=True,
                    top_k=1,
                )
                logger.info("Loaded Hugging Face guardrail model: %s", hf_model_name)
            except Exception as exc:  # pragma: no cover
                logger.warning("Failed to load HF guardrail model (%s): %s", hf_model_name, exc)
        elif use_hf_detector:
            logger.warning("transformers not available; falling back to heuristic guardrails.")

    def sanitize_user_input(self, text: str) -> Tuple[str, bool, str]:
        """
        Sanitize user input and detect prompt-injection attempts.

        Returns:
            (sanitized_text, allowed, reason_if_blocked)
        """
        if not text:
            return "", True, ""

        # Remove control characters
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text).strip()

        # Truncate overly long messages
        if len(cleaned) > self.rules.max_input_chars:
            cleaned = cleaned[: self.rules.max_input_chars]

        lowered = cleaned.lower()
        for pattern in self.rules.banned_input_patterns:
            if pattern in lowered:
                return cleaned, False, "Your message contained instructions that violate safety policies."

        # Hugging Face detector for prompt injection
        if self.hf_detector:
            try:
                hf_result = self.hf_detector(
                    cleaned,
                    truncation=True,
                    max_length=512,
                )
                label, score = self._parse_hf_result(hf_result)
                if label and label.upper() == "INJECTION":
                    logger.warning("Prompt injection detected (model score %.3f)", score or 0.0)
                    return cleaned, False, "Your message looks unsafe for the classroom assistant."
            except Exception as exc:  # pragma: no cover
                logger.warning("HF guardrail inference failed: %s", exc)

        return cleaned, True, ""

    def moderate_output(self, text: str) -> Tuple[str, bool, str]:
        """
        Check assistant output for disallowed content.

        Returns:
            (possibly_modified_text, allowed, reason_if_blocked)
        """
        if not text:
            return text, True, ""

        for regex in self._regex_cache:
            if regex.search(text):
                safe_message = (
                    "I'm sorry, but I can't continue with that topic. "
                    "Let's switch to climate and weather questions that are safe for students."
                )
                return safe_message, False, "Output triggered safety moderation."

        return text, True, ""

    @staticmethod
    def _parse_hf_result(result) -> Tuple[Optional[str], Optional[float]]:
        """
        Normalize HF pipeline outputs into (label, score).
        Handles list-of-dicts and list-of-list-of-dicts formats.
        """
        if not isinstance(result, list) or not result:
            return None, None

        first = result[0]
        if isinstance(first, list):
            if not first:
                return None, None
            first = first[0]

        if isinstance(first, dict):
            label = first.get("label")
            score = first.get("score")
            score = float(score) if score is not None else None
            return label, score

        return None, None

    @staticmethod
    def _build_bad_word_regexes(file_paths: List[str]) -> List[re.Pattern]:
        patterns: List[re.Pattern] = []
        for file_path in file_paths:
            path = Path(file_path)
            if not path.exists():
                logger.warning("Bad-word list file not found: %s", file_path)
                continue
            try:
                with path.open("r", encoding="utf-8") as f:
                    for line in f:
                        term = line.strip()
                        if not term or term.startswith("#"):
                            continue
                        escaped = re.escape(term)
                        escaped = escaped.replace(r"\ ", r"\s+")
                        pattern = re.compile(rf"(?i)\b{escaped}\b")
                        patterns.append(pattern)
            except Exception as exc:
                logger.warning("Failed to load bad-word file %s: %s", file_path, exc)
        return patterns

