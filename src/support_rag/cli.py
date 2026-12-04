"""Typer CLI (`support-rag`) for ingestion, querying, interactive chat, API, and Telegram."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from support_rag.config import ProviderType, get_settings
from support_rag.service import SupportService

app = typer.Typer(
    name="support-rag",
    help="LangGraph Corrective RAG CLI for bilingual automated customer support.",
    no_args_is_help=True,
)
console = Console()


def _build_service(provider: ProviderType | None = None) -> SupportService:
    overrides: dict[str, object] = {}
    if provider is not None:
        overrides["provider"] = provider
    settings = get_settings(**overrides)
    return SupportService(settings=settings)


@app.command()
def ingest(
    data_path: Annotated[
        Path | None,
        typer.Option("--data-path", "-d", help="Path to JSONL, JSON, or TXT chat logs."),
    ] = None,
    reset: Annotated[
        bool,
        typer.Option("--reset", help="Reset ChromaDB collection before indexing."),
    ] = False,
) -> None:
    """Ingest support knowledge base into ChromaDB + BM25."""
    svc = _build_service(provider="mock")
    result = svc.ingest(data_path=data_path, reset=reset)
    console.print(
        Panel.fit(
            f"[green]Indexed {result.chunks_indexed} chunks[/green] "
            f"from {result.documents_loaded} records.\n"
            f"Collection: [cyan]{result.collection_name}[/cyan] ({result.chroma_path})\n"
            f"Embeddings: [yellow]{result.embedding_backend}[/yellow]",
            title="Ingestion Complete",
        )
    )


@app.command()
def ask(
    query: Annotated[str, typer.Argument(help="User question to answer.")],
    thread_id: Annotated[str, typer.Option("--thread-id", "-t")] = "cli-single",
    provider: Annotated[ProviderType | None, typer.Option("--provider", "-p")] = None,
) -> None:
    """Ask a single question through the LangGraph Corrective RAG pipeline."""
    svc = _build_service(provider=provider)
    res = svc.ask(query=query, thread_id=thread_id)
    status_tag = "[red]ESCALATED[/red]" if res.escalated else f"[green]{res.intent}[/green]"
    console.print(
        Panel(
            f"{res.answer}\n\n"
            f"[dim]intent={status_tag} | retries={res.retry_count} | "
            f"citations={res.citations} | latency={res.latency_ms}ms[/dim]",
            title="Support RAG",
        )
    )


@app.command()
def chat(
    thread_id: Annotated[str, typer.Option("--thread-id", "-t")] = "cli-session",
    provider: Annotated[ProviderType | None, typer.Option("--provider", "-p")] = None,
) -> None:
    """Start an interactive multi-turn terminal chat session."""
    svc = _build_service(provider=provider)
    console.print(
        Panel.fit(
            f"Interactive Support Chat (thread={thread_id}, provider={svc.settings.provider}).\n"
            "Type [bold]exit[/bold] or [bold]quit[/bold] to leave.",
            title="support-rag chat",
        )
    )
    while True:
        try:
            user_input = console.input("[bold cyan]You>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "/exit", "/quit"}:
            break
        res = svc.ask(query=user_input, thread_id=thread_id)
        console.print(f"[bold green]Support>[/bold green] {res.answer}")
        console.print(
            f"[dim]  (intent={res.intent}, escalated={res.escalated}, "
            f"retries={res.retry_count}, citations={res.citations})[/dim]"
        )


@app.command()
def serve(
    host: Annotated[str | None, typer.Option("--host")] = None,
    port: Annotated[int | None, typer.Option("--port")] = None,
) -> None:
    """Run the FastAPI server."""
    settings = get_settings()
    uvicorn.run(
        "support_rag.api:app",
        host=host or settings.api_host,
        port=port or settings.api_port,
        reload=False,
    )


@app.command()
def telegram(
    provider: Annotated[ProviderType | None, typer.Option("--provider", "-p")] = None,
) -> None:
    """Start the Telegram bot adapter."""
    from support_rag.telegram_bot import run_telegram_bot

    overrides: dict[str, object] = {}
    if provider is not None:
        overrides["provider"] = provider
    run_telegram_bot(settings=get_settings(**overrides))


@app.command()
def stats() -> None:
    """Display knowledge base and configuration statistics."""
    svc = _build_service(provider="mock")
    st = svc.stats()
    table = Table(title="Support RAG System Stats")
    table.add_column("Field", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Provider", f"{st.provider} ({st.model})")
    table.add_row("Embedding Backend", st.embedding_backend)
    table.add_row("Collection", st.collection_name)
    table.add_row("Chroma Path", st.chroma_path)
    table.add_row("Indexed Chunks", str(st.indexed_chunks))
    table.add_row("BM25 Docs", str(st.bm25_docs))
    table.add_row("Top-K", str(st.top_k))
    table.add_row("Max Retries", str(st.max_retries))
    console.print(table)


if __name__ == "__main__":
    app()
