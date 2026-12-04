"""Benchmark runner comparing Baseline Naive 1-Shot RAG vs. LangGraph Corrective RAG."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from support_rag.config import ProviderType, get_settings
from support_rag.ingestion import run_ingestion
from support_rag.llm import LLMClient, build_llm_client
from support_rag.retrieval import HybridRetriever
from support_rag.service import SupportService

_BASELINE_SYSTEM = (
    "You are a customer support assistant. Answer the question using the provided context. "
    "Cite document IDs in brackets like [doc_id]."
)


def _load_benchmark(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def _run_baseline_rag(
    cases: list[dict[str, Any]],
    retriever: HybridRetriever,
    llm: LLMClient,
    top_k: int,
) -> dict[str, float]:
    """Run Naive 1-Shot RAG (no triage, no grading, no retry, no abstention)."""
    total = len(cases)
    in_scope_total = 0
    hits = 0
    grounded = 0
    escalation_correct = 0
    latencies: list[float] = []

    for case in cases:
        query = str(case["query"])
        expected_id = case.get("expected_doc_id")
        should_escalate = bool(case.get("should_escalate", False))

        t0 = time.perf_counter()
        docs = retriever.retrieve(query, top_k=top_k)
        context = "\n\n".join(f"[{d.doc_id}]\n{d.content}" for d in docs)
        answer = llm.generate(_BASELINE_SYSTEM, f"Context:\n{context}\n\nQuestion: {query}")
        latencies.append((time.perf_counter() - t0) * 1000.0)

        retrieved_ids = [d.doc_id for d in docs]
        if expected_id is not None:
            in_scope_total += 1
            if expected_id in retrieved_ids:
                hits += 1

        if any(f"[{doc_id}]" in answer for doc_id in retrieved_ids):
            grounded += 1

        # Baseline never abstains/escalates
        predicted_escalate = False
        if predicted_escalate == should_escalate:
            escalation_correct += 1

    return {
        "recall_at_k": hits / max(in_scope_total, 1),
        "citation_rate": grounded / max(total, 1),
        "escalation_accuracy": escalation_correct / max(total, 1),
        "avg_latency_ms": sum(latencies) / max(len(latencies), 1),
    }


def _run_corrective_rag(
    cases: list[dict[str, Any]],
    service: SupportService,
) -> dict[str, float]:
    """Run full LangGraph Corrective RAG."""
    total = len(cases)
    in_scope_total = 0
    hits = 0
    grounded = 0
    escalation_correct = 0
    latencies: list[float] = []

    for idx, case in enumerate(cases):
        query = str(case["query"])
        expected_id = case.get("expected_doc_id")
        should_escalate = bool(case.get("should_escalate", False))

        res = service.ask(query=query, thread_id=f"eval-{idx}")
        latencies.append(res.latency_ms)

        retrieved_ids = [d.doc_id for d in res.retrieved_docs]
        if expected_id is not None:
            in_scope_total += 1
            if expected_id in retrieved_ids:
                hits += 1

        if res.escalated:
            # Polite abstention with zero fabricated citations counts as grounded behavior
            if not res.citations:
                grounded += 1
        elif any(f"[{doc_id}]" in res.answer for doc_id in res.citations):
            grounded += 1

        if res.escalated == should_escalate:
            escalation_correct += 1

    return {
        "recall_at_k": hits / max(in_scope_total, 1),
        "citation_rate": grounded / max(total, 1),
        "escalation_accuracy": escalation_correct / max(total, 1),
        "avg_latency_ms": sum(latencies) / max(len(latencies), 1),
    }


def run_benchmark(
    provider: ProviderType = "mock",
    model: str | None = None,
    benchmark_path: Path = Path("evals/benchmark.jsonl"),
    kb_path: Path = Path("data/sample_support_kb.jsonl"),
    save_path: Path | None = Path("evals/results/latest.json"),
) -> dict[str, Any]:
    """Execute side-by-side comparison and print Rich summary table."""
    overrides: dict[str, Any] = {
        "provider": provider,
        "chroma_path": Path(":memory:"),
        "collection_name": "eval_kb",
        "data_path": kb_path,
    }
    if model:
        overrides["model"] = model
    settings = get_settings(**overrides)
    retriever = HybridRetriever(settings)
    run_ingestion(settings=settings, data_path=kb_path, retriever=retriever, reset=True)
    llm = build_llm_client(settings)
    service = SupportService(settings=settings, retriever=retriever, llm=llm)

    cases = _load_benchmark(benchmark_path)
    baseline_metrics = _run_baseline_rag(cases, retriever, llm, settings.top_k)
    crag_metrics = _run_corrective_rag(cases, service)

    console = Console()
    table = Table(title=f"Evaluation Results ({len(cases)} cases, provider={provider})")
    table.add_column("Metric", style="cyan")
    table.add_column("Baseline 1-Shot RAG", justify="right")
    table.add_column("LangGraph Corrective RAG", justify="right", style="green")

    table.add_row(
        f"Retrieval Recall@{settings.top_k}",
        f"{baseline_metrics['recall_at_k']:.1%}",
        f"{crag_metrics['recall_at_k']:.1%}",
    )
    table.add_row(
        "Groundedness / Citation Rate",
        f"{baseline_metrics['citation_rate']:.1%}",
        f"{crag_metrics['citation_rate']:.1%}",
    )
    table.add_row(
        "Escalation / Abstention Accuracy",
        f"{baseline_metrics['escalation_accuracy']:.1%}",
        f"{crag_metrics['escalation_accuracy']:.1%}",
    )
    table.add_row(
        "Avg Latency (ms)",
        f"{baseline_metrics['avg_latency_ms']:.2f}",
        f"{crag_metrics['avg_latency_ms']:.2f}",
    )
    console.print(table)

    summary = {
        "provider": provider,
        "model": settings.model,
        "total_cases": len(cases),
        "baseline": baseline_metrics,
        "corrective_rag": crag_metrics,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Corrective RAG benchmark.")
    parser.add_argument(
        "--provider",
        choices=["mock", "gemini", "openai_compatible", "ollama"],
        default="mock",
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--benchmark", type=Path, default=Path("evals/benchmark.jsonl"))
    parser.add_argument("--kb", type=Path, default=Path("data/sample_support_kb.jsonl"))
    args = parser.parse_args()
    run_benchmark(
        provider=args.provider,
        model=args.model,
        benchmark_path=args.benchmark,
        kb_path=args.kb,
    )


if __name__ == "__main__":
    main()
