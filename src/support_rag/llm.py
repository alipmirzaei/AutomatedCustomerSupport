"""Unified LLM client supporting Gemini, OpenAI-compatible, Ollama, and Mock providers."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

import httpx

from support_rag.config import Settings


class LLMClient(Protocol):
    """Minimal interface required by Corrective RAG graph nodes."""

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...


class MockLLMClient:
    """Deterministic offline LLM for unit tests and local benchmark evaluation."""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        sys_lower = system_prompt.lower()

        if "triage" in sys_lower or "intent" in sys_lower:
            return self._mock_triage(user_prompt)

        if "grade" in sys_lower or "relevance" in sys_lower:
            return self._mock_grade(user_prompt)

        if "rewrite" in sys_lower:
            return self._mock_rewrite(user_prompt)

        return self._mock_answer(user_prompt)

    @staticmethod
    def _mock_triage(user_prompt: str) -> str:
        match = re.search(r"User Query:\s*(.+)", user_prompt, re.DOTALL | re.IGNORECASE)
        query = (match.group(1) if match else user_prompt).strip()
        q_lower = query.lower()

        greeting_tokens = {
            "سلام",
            "درود",
            "خسته نباشید",
            "مرسی",
            "ممنون",
            "hello",
            "hi",
            "hey",
            "thanks",
            "thank you",
        }
        cleaned = re.sub(r"[!.,،؟?\s]+", " ", q_lower).strip()
        if cleaned in greeting_tokens or len(cleaned.split()) <= 2 and cleaned in greeting_tokens:
            return json.dumps({"intent": "greeting", "rewritten_query": query})

        escalate_markers = [
            "اپراتور",
            "انسان",
            "پشتیبانی انسانی",
            "شکایت",
            "مدیر",
            "human",
            "agent",
            "representative",
            "manager",
            "refund dispute",
            "legal",
        ]
        if any(marker in q_lower for marker in escalate_markers):
            return json.dumps({"intent": "escalate", "rewritten_query": query})

        return json.dumps({"intent": "support_rag", "rewritten_query": query})

    @staticmethod
    def _mock_grade(user_prompt: str) -> str:
        q_match = re.search(r"Query:\s*(.+?)\nDocument:", user_prompt, re.DOTALL)
        d_match = re.search(r"Document:\s*(.+)", user_prompt, re.DOTALL)
        query = (q_match.group(1) if q_match else "").lower()
        doc = (d_match.group(1) if d_match else "").lower()

        q_tokens = {t for t in re.findall(r"[\w\u0600-\u06FF]+", query) if len(t) >= 2}
        d_tokens = set(re.findall(r"[\w\u0600-\u06FF]+", doc))
        stopwords = {
            "سلام",
            "لطفا",
            "چگونه",
            "چطور",
            "آیا",
            "است",
            "هست",
            "را",
            "به",
            "از",
            "در",
            "با",
            "من",
            "ما",
            "شما",
            "این",
            "آن",
            "the",
            "is",
            "are",
            "how",
            "can",
            "what",
            "to",
            "for",
            "of",
            "in",
            "on",
            "my",
            "do",
            "does",
            "and",
            "or",
            "should",
            "about",
            "with",
            "this",
            "that",
            "it",
            "i",
        }
        meaningful_q = q_tokens - stopwords
        overlap = meaningful_q & d_tokens
        is_relevant = len(overlap) >= 2 or (len(meaningful_q) <= 2 and len(overlap) >= 1)
        return json.dumps(
            {
                "relevant": is_relevant,
                "reason": f"Mock lexical overlap count={len(overlap)}",
            }
        )

    @staticmethod
    def _mock_rewrite(user_prompt: str) -> str:
        q_match = re.search(r"Original Query:\s*(.+)", user_prompt, re.DOTALL)
        query = (q_match.group(1) if q_match else user_prompt).strip()
        # Strip conversational filler to sharpen retrieval on retry
        cleaned = re.sub(
            r"\b(سلام|وقت بخیر|لطفاً|لطفا|ببخشید|hello|hi|please)\b",
            "",
            query,
            flags=re.IGNORECASE,
        ).strip()
        return cleaned or query

    @staticmethod
    def _mock_answer(user_prompt: str) -> str:
        # Extract first relevant context block and synthesize a grounded response
        ctx_match = re.search(r"Context:\s*(.+?)\n\nQuestion:", user_prompt, re.DOTALL)
        context = (ctx_match.group(1) if ctx_match else "").strip()
        if not context:
            return "متأسفانه اطلاعات کافی در پایگاه دانش یافت نشد. لطفاً با پشتیبانی انسانی در ارتباط باشید."

        # Extract doc_id and Support Response if present
        doc_ids = re.findall(r"\[([^\]]+)\]", context)
        citation = f" [{doc_ids[0]}]" if doc_ids else ""
        resp_match = re.search(r"Support Response:\s*(.+?)(?:\n\[|$)", context, re.DOTALL)
        if resp_match:
            snippet = resp_match.group(1).strip().splitlines()[0]
            return f"{snippet}{citation}"
        first_line = context.splitlines()[0].strip()
        return f"{first_line}{citation}"


class GeminiLLMClient:
    """Google Gemini client using the official `google-genai` SDK (lazy-initialized)."""

    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.gemini_api_key
        self._client: Any = None
        self._types: Any = None
        self._model = settings.model
        self._temperature = settings.temperature
        self._max_tokens = settings.max_tokens

    def ensure_configured(self) -> None:
        if not self._api_key:
            raise ValueError(
                "GEMINI_API_KEY or GOOGLE_API_KEY is required for provider='gemini'. "
                "Set it in .env or provide a session key in Settings."
            )
        if self._client is None:
            from google import genai
            from google.genai import types

            self._client = genai.Client(api_key=self._api_key)
            self._types = types

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.ensure_configured()
        response = self._client.models.generate_content(
            model=self._model,
            contents=user_prompt,
            config=self._types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self._temperature,
                max_output_tokens=self._max_tokens,
            ),
        )
        return (response.text or "").strip()


class OpenAICompatibleLLMClient:
    """OpenAI-compatible client (GitHub Models, OpenRouter, or OpenAI, lazy-initialized)."""

    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.openai_api_key
        self._base_url = settings.openai_base_url
        self._timeout = settings.request_timeout_s
        self._client: Any = None
        self._model = settings.model
        self._temperature = settings.temperature
        self._max_tokens = settings.max_tokens

    def ensure_configured(self) -> None:
        if not self._api_key:
            raise ValueError(
                "GITHUB_TOKEN or OPENAI_API_KEY is required for provider='openai_compatible'. "
                "Set it in .env or provide a session key in Settings."
            )
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self._api_key,
                base_url=self._base_url,
                timeout=self._timeout,
            )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.ensure_configured()
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self._temperature,
            max_tokens=self._max_tokens,
        )
        content = response.choices[0].message.content
        return (content or "").strip()


class OllamaLLMClient:
    """Local Ollama REST client via httpx."""

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.ollama_base_url.rstrip("/")
        self._model = settings.model
        self._temperature = settings.temperature
        self._timeout = settings.request_timeout_s

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {"temperature": self._temperature},
        }
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(f"{self._base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        return str(data.get("message", {}).get("content", "")).strip()


def build_llm_client(settings: Settings) -> LLMClient:
    """Instantiate the configured LLM client."""
    if settings.provider == "mock":
        return MockLLMClient()
    if settings.provider == "gemini":
        return GeminiLLMClient(settings)
    if settings.provider == "openai_compatible":
        return OpenAICompatibleLLMClient(settings)
    if settings.provider == "ollama":
        return OllamaLLMClient(settings)
    raise ValueError(f"Unsupported LLM provider: {settings.provider}")
