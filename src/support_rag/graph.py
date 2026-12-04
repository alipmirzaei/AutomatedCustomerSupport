"""Stateful LangGraph Corrective RAG workflow for automated customer support."""

from __future__ import annotations

import json
import logging
import re
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from support_rag.config import Settings
from support_rag.llm import LLMClient
from support_rag.models import IntentType, RetrievedDoc
from support_rag.retrieval import HybridRetriever, tokenize_bilingual

_GREETING_SYSTEM = (
    "You are a helpful bilingual (Persian/English) customer support assistant. "
    "Respond briefly and politely to the user's greeting or thanks."
)

_TRIAGE_SYSTEM = """You are a support triage and query-rewriting router.
Classify the user's latest message into one of three intents:
- "greeting": pure greeting, thanks, or goodbye with no support question.
- "escalate": explicit request for a human agent, legal complaint, or account dispute.
- "support_rag": any technical, billing, server, GPU, or product question.

Also rewrite the query into a standalone search query using the conversation history if it is a follow-up.
Return ONLY valid JSON: {"intent": "greeting|support_rag|escalate", "rewritten_query": "..."}."""

_GRADE_SYSTEM = """You are a strict relevance grader for Retrieval-Augmented Generation.
Determine whether the retrieved support document helps answer the user query.
Return ONLY valid JSON: {"relevant": true|false, "reason": "short explanation"}."""

_REWRITE_SYSTEM = """You are a search query optimizer for a bilingual Persian/English support knowledge base.
The previous search returned no relevant documents. Rewrite the query to be clearer,
remove conversational filler, and surface key technical terms (GPU, server, billing, DNS, etc.).
Return ONLY the rewritten query text."""

_ANSWER_SYSTEM = """You are a production customer support assistant.
Answer the user's question ONLY using the provided Support Context.
If the context is in Persian, answer in clear, polite Persian. If in English, answer in English.
Cite the supporting document IDs in brackets like [doc_id]. Never fabricate prices, policies, or credentials."""


class SupportState(TypedDict):
    """State persisted across turns by LangGraph MemorySaver."""

    messages: Annotated[list[BaseMessage], add_messages]
    user_query: str
    intent: IntentType
    rewritten_query: str
    retrieved_docs: list[RetrievedDoc]
    relevant_docs: list[RetrievedDoc]
    retry_count: int
    max_retries: int
    answer: str
    escalated: bool
    abstained: bool
    graph_path: list[str]
    citations: list[str]


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    """Best-effort JSON object extraction from LLM output."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


logger = logging.getLogger(__name__)

_FALLBACK_STOPWORDS = {
    "what",
    "is",
    "are",
    "the",
    "a",
    "an",
    "and",
    "or",
    "should",
    "how",
    "can",
    "do",
    "does",
    "to",
    "for",
    "of",
    "in",
    "on",
    "with",
    "about",
    "this",
    "that",
    "it",
    "my",
    "i",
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
}


def _lexical_relevance_fallback(query: str, doc: RetrievedDoc, min_score: float) -> bool:
    """Deterministic fallback grader when LLM grading fails or is unavailable."""
    q_tokens = {
        t for t in tokenize_bilingual(query) if len(t) >= 2 and t not in _FALLBACK_STOPWORDS
    }
    d_tokens = set(tokenize_bilingual(doc.content))
    if not q_tokens:
        return False
    matched = q_tokens & d_tokens
    if not matched:
        return False
    coverage = len(matched) / len(q_tokens)
    if len(q_tokens) <= 2:
        return len(matched) >= 1 and doc.dense_score >= min_score
    return len(matched) >= 2 and coverage >= 0.30


def _format_history(messages: list[BaseMessage], max_turns: int = 6) -> str:
    """Format recent conversation turns for triage and answer generation."""
    if not messages:
        return "(none)"
    recent = messages[-(max_turns * 2) :]
    lines: list[str] = []
    for msg in recent:
        role = "User" if isinstance(msg, HumanMessage) else "Assistant"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


def _is_persian(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text))


def build_corrective_rag_graph(
    settings: Settings,
    retriever: HybridRetriever,
    llm: LLMClient,
    checkpointer: MemorySaver | None = None,
) -> Any:
    """Build and compile the stateful LangGraph Corrective RAG workflow."""

    def triage_and_rewrite(state: SupportState) -> dict[str, Any]:
        query = state["user_query"].strip()
        history_text = _format_history(state.get("messages", [])[:-1], settings.max_history_turns)
        prompt = f"Conversation History:\n{history_text}\n\nUser Query: {query}"

        intent: IntentType = "support_rag"
        rewritten = query
        try:
            raw = llm.generate(_TRIAGE_SYSTEM, prompt)
            parsed = _extract_json_object(raw)
            if parsed:
                raw_intent = str(parsed.get("intent", "support_rag")).strip().lower()
                if raw_intent in ("greeting", "support_rag", "escalate"):
                    intent = raw_intent  # type: ignore[assignment]
                rewritten = str(parsed.get("rewritten_query") or query).strip() or query
        except Exception:
            intent = "support_rag"
            rewritten = query

        return {
            "intent": intent,
            "rewritten_query": rewritten,
            "retry_count": 0,
            "max_retries": settings.max_retries,
            "escalated": False,
            "abstained": False,
            "graph_path": ["triage_and_rewrite"],
            "retrieved_docs": [],
            "relevant_docs": [],
            "citations": [],
        }

    def handle_greeting(state: SupportState) -> dict[str, Any]:
        query = state["user_query"]
        if _is_persian(query):
            answer = (
                "سلام! وقت بخیر. چطور می‌تونم در مورد سرورها، GPU یا سرویس‌های پشتیبانی کمکتون کنم؟"
            )
        else:
            answer = "Hello! How can I help you with our cloud servers, GPUs, or billing today?"
        return {
            "answer": answer,
            "escalated": False,
            "abstained": False,
            "graph_path": [*state.get("graph_path", []), "handle_greeting"],
            "citations": [],
            "messages": [AIMessage(content=answer)],
        }

    def hybrid_retrieve(state: SupportState) -> dict[str, Any]:
        query = state.get("rewritten_query") or state["user_query"]
        docs = retriever.retrieve(query, top_k=settings.top_k)
        return {
            "retrieved_docs": docs,
            "graph_path": [*state.get("graph_path", []), "hybrid_retrieve"],
        }

    def grade_documents(state: SupportState) -> dict[str, Any]:
        query = state.get("rewritten_query") or state["user_query"]
        docs = state.get("retrieved_docs", [])
        graded_relevant: list[RetrievedDoc] = []

        for doc in docs:
            prompt = f"Query: {query}\nDocument:\n{doc.content}"
            is_rel = False
            reason = ""
            try:
                raw = llm.generate(_GRADE_SYSTEM, prompt)
                parsed = _extract_json_object(raw)
                if parsed is not None and "relevant" in parsed:
                    is_rel = bool(parsed["relevant"])
                    reason = str(parsed.get("reason", ""))
                else:
                    is_rel = _lexical_relevance_fallback(query, doc, settings.min_relevance_score)
                    reason = "Fallback lexical/score check"
            except Exception:
                is_rel = _lexical_relevance_fallback(query, doc, settings.min_relevance_score)
                reason = "Fallback lexical/score check (LLM error)"

            updated = doc.model_copy(update={"relevant": is_rel, "grade_reason": reason})
            if is_rel:
                graded_relevant.append(updated)

        return {
            "relevant_docs": graded_relevant,
            "graph_path": [*state.get("graph_path", []), "grade_documents"],
        }

    def rewrite_for_retry(state: SupportState) -> dict[str, Any]:
        original = state["user_query"]
        prev_rewritten = state.get("rewritten_query") or original
        retry_num = state.get("retry_count", 0) + 1
        prompt = f"Original Query: {original}\nPrevious Search Query: {prev_rewritten}"
        new_query = prev_rewritten
        try:
            candidate = llm.generate(_REWRITE_SYSTEM, prompt).strip()
            if candidate:
                new_query = candidate
        except Exception:
            new_query = original

        return {
            "rewritten_query": new_query,
            "retry_count": retry_num,
            "graph_path": [*state.get("graph_path", []), "rewrite_for_retry"],
        }

    def generate_answer(state: SupportState) -> dict[str, Any]:
        relevant_docs = state.get("relevant_docs", [])
        citations = [doc.doc_id for doc in relevant_docs]
        context_blocks = [
            f"[{doc.doc_id}] (category={doc.category}, source={doc.source})\n{doc.content}"
            for doc in relevant_docs
        ]
        context_str = "\n\n---\n\n".join(context_blocks)
        history_text = _format_history(state.get("messages", [])[:-1], settings.max_history_turns)
        prompt = (
            f"Conversation History:\n{history_text}\n\n"
            f"Context:\n{context_str}\n\n"
            f"Question: {state['user_query']}"
        )
        path = [*state.get("graph_path", []), "generate_answer"]
        try:
            answer = llm.generate(_ANSWER_SYSTEM, prompt)
        except Exception as exc:
            logger.warning("LLM answer generation failed: %s", exc)
            answer = (
                "در حال حاضر امکان تولید پاسخ وجود ندارد. لطفاً کمی بعد دوباره تلاش کنید یا با پشتیبانی انسانی تماس بگیرید."
                if _is_persian(state["user_query"])
                else "The support model is temporarily unavailable or rate-limited. Please try again shortly or contact human support."
            )
            return {
                "answer": answer,
                "escalated": True,
                "abstained": True,
                "graph_path": path,
                "citations": [],
                "messages": [AIMessage(content=answer)],
            }

        return {
            "answer": answer,
            "escalated": False,
            "abstained": False,
            "graph_path": path,
            "citations": citations,
            "messages": [AIMessage(content=answer)],
        }

    def escalate_to_human(state: SupportState) -> dict[str, Any]:
        query = state["user_query"]
        is_abstention = state.get("intent") != "escalate"
        if _is_persian(query):
            answer = (
                "متأسفانه اطلاعات دقیق و مطمئنی برای پاسخ به این مورد در پایگاه دانش یافت نشد "
                "یا درخواست شما نیاز به بررسی کارشناس دارد. لطفاً در ساعات اداری با پشتیبانی انسانی "
                "تماس بگیرید یا تیکت ثبت کنید تا همکاران ما شما را راهنمایی کنند."
            )
        else:
            answer = (
                "I could not find verified information in our knowledge base to answer this "
                "reliably, or your request requires specialist review. I am escalating this to "
                "our human support team—please open a support ticket or reach out during business hours."
            )
        return {
            "answer": answer,
            "escalated": True,
            "abstained": is_abstention,
            "graph_path": [*state.get("graph_path", []), "escalate_to_human"],
            "citations": [],
            "messages": [AIMessage(content=answer)],
        }

    def route_after_triage(
        state: SupportState,
    ) -> Literal["handle_greeting", "escalate_to_human", "hybrid_retrieve"]:
        intent = state.get("intent", "support_rag")
        if intent == "greeting":
            return "handle_greeting"
        if intent == "escalate":
            return "escalate_to_human"
        return "hybrid_retrieve"

    def route_after_grade(
        state: SupportState,
    ) -> Literal["generate_answer", "rewrite_for_retry", "escalate_to_human"]:
        if state.get("relevant_docs"):
            return "generate_answer"
        if state.get("retry_count", 0) < state.get("max_retries", settings.max_retries):
            return "rewrite_for_retry"
        return "escalate_to_human"

    builder = StateGraph(SupportState)
    builder.add_node("triage_and_rewrite", triage_and_rewrite)
    builder.add_node("handle_greeting", handle_greeting)
    builder.add_node("hybrid_retrieve", hybrid_retrieve)
    builder.add_node("grade_documents", grade_documents)
    builder.add_node("rewrite_for_retry", rewrite_for_retry)
    builder.add_node("generate_answer", generate_answer)
    builder.add_node("escalate_to_human", escalate_to_human)

    builder.add_edge(START, "triage_and_rewrite")
    builder.add_conditional_edges(
        "triage_and_rewrite",
        route_after_triage,
        {
            "handle_greeting": "handle_greeting",
            "escalate_to_human": "escalate_to_human",
            "hybrid_retrieve": "hybrid_retrieve",
        },
    )
    builder.add_edge("handle_greeting", END)
    builder.add_edge("hybrid_retrieve", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        route_after_grade,
        {
            "generate_answer": "generate_answer",
            "rewrite_for_retry": "rewrite_for_retry",
            "escalate_to_human": "escalate_to_human",
        },
    )
    builder.add_edge("rewrite_for_retry", "hybrid_retrieve")
    builder.add_edge("generate_answer", END)
    builder.add_edge("escalate_to_human", END)

    return builder.compile(checkpointer=checkpointer or MemorySaver())
