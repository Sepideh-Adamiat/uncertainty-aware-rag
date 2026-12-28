"""Command-line interface: ``uarag check``, ``uarag index`` and ``uarag ask``."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Annotated

import typer

from uarag.config import Settings
from uarag.index import build_index
from uarag.llm import OllamaClient, OllamaError, ResponseCache
from uarag.rag import RagPipeline

app = typer.Typer(help="Uncertainty-aware RAG on a local LLM.", no_args_is_help=True)


def _client(settings: Settings) -> OllamaClient:
    cache = ResponseCache(Path(settings.cache_dir) / "responses.sqlite")
    return OllamaClient(settings, cache=cache)


def _fail(message: str) -> typer.Exit:
    typer.secho(message, fg=typer.colors.RED)
    return typer.Exit(1)


def _dim(message: str) -> None:
    typer.secho(message, fg=typer.colors.BRIGHT_BLACK)


@app.command()
def check() -> None:
    """Check that Ollama is running and the configured models are installed."""
    settings = Settings.from_env()
    try:
        with OllamaClient(settings) as client:
            installed = client.list_models()
    except OllamaError as e:
        raise _fail(str(e)) from e

    ok = True
    for name in (settings.model, settings.embed_model):
        found = any(m == name or m == f"{name}:latest" for m in installed)
        ok &= found
        mark = "ok" if found else f"missing (run: ollama pull {name})"
        typer.echo(f"{name:<25} {mark}")
    raise typer.Exit(0 if ok else 1)


PdfArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="PDF to index.")]
PdfOpt = Annotated[
    Path | None, typer.Option(exists=True, dir_okay=False, help="Answer from this PDF (RAG).")
]


@app.command()
def index(
    pdf: PdfArg,
    rebuild: Annotated[bool, typer.Option(help="Ignore the cached index and rebuild it.")] = False,
) -> None:
    """Parse, chunk and embed a PDF (cached, so later questions start instantly)."""
    settings = Settings.from_env()
    start = time.perf_counter()
    try:
        with _client(settings) as client:
            store = build_index(pdf, client, rebuild=rebuild)
    except (OllamaError, ValueError) as e:
        raise _fail(str(e)) from e
    pages = store.meta.get("pages", "?")
    typer.echo(f"{pdf.name}: {pages} pages -> {len(store)} chunks")
    _dim(f"[{time.perf_counter() - start:.1f} s]")


@app.command()
def ask(
    question: str,
    pdf: PdfOpt = None,
    k: Annotated[int | None, typer.Option("-k", help="Number of passages to retrieve.")] = None,
    temperature: Annotated[float, typer.Option(help="Sampling temperature.")] = 0.0,
    show_passages: Annotated[bool, typer.Option(help="Print all retrieved passages.")] = False,
) -> None:
    """Ask a question, about a PDF if --pdf is given, otherwise to the model directly."""
    settings = Settings.from_env()
    try:
        with _client(settings) as client:
            if pdf is None:
                result = client.chat(
                    [{"role": "user", "content": question}], temperature=temperature
                )
                typer.echo(result.text)
                _dim(f"\n[{result.model} | {result.completion_tokens} tokens]")
                return
            store = build_index(pdf, client)
            answer = RagPipeline(store, client, k=k).answer(question, temperature=temperature)
    except (OllamaError, ValueError) as e:
        raise _fail(str(e)) from e

    typer.echo(answer.text)
    if answer.cited:
        typer.echo("\nSources:")
        for n in answer.cited:
            hit = answer.hits[n - 1]
            typer.echo(f"  [{n}] {hit.chunk.pages_label}: {hit.chunk.text[:90]}...")
    if show_passages:
        typer.echo("\nRetrieved passages:")
        for n, hit in enumerate(answer.hits, start=1):
            typer.echo(f"  [{n}] {hit.chunk.pages_label}  similarity {hit.score:.3f}")
    status = "abstained" if answer.abstained else f"{len(answer.cited)} cited"
    cached = " | cached" if answer.llm.cached else ""
    _dim(f"\n[{answer.llm.model} | {status} | {answer.llm.completion_tokens} tokens{cached}]")


if __name__ == "__main__":
    app()
