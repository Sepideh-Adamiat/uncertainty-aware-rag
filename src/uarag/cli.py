"""Command-line interface: ``uarag check`` and ``uarag ask``."""

from __future__ import annotations

import typer

from uarag.config import Settings
from uarag.llm import OllamaClient, OllamaError

app = typer.Typer(help="Uncertainty-aware RAG on a local LLM.", no_args_is_help=True)


@app.command()
def check() -> None:
    """Check that Ollama is running and the configured models are installed."""
    settings = Settings.from_env()
    try:
        with OllamaClient(settings) as client:
            installed = client.list_models()
    except OllamaError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(1) from e

    ok = True
    for name in (settings.model, settings.embed_model):
        found = any(m == name or m == f"{name}:latest" for m in installed)
        ok &= found
        mark = "ok" if found else f"missing (run: ollama pull {name})"
        typer.echo(f"{name:<25} {mark}")
    raise typer.Exit(0 if ok else 1)


@app.command()
def ask(
    question: str,
    temperature: float = typer.Option(0.0, help="Sampling temperature."),
) -> None:
    """Ask the local model a question directly (no retrieval yet)."""
    try:
        with OllamaClient() as client:
            result = client.chat([{"role": "user", "content": question}], temperature=temperature)
    except OllamaError as e:
        typer.secho(str(e), fg=typer.colors.RED)
        raise typer.Exit(1) from e
    typer.echo(result.text)
    typer.secho(
        f"\n[{result.model} | {result.completion_tokens} tokens | {result.tokens_per_s:.1f} tok/s]",
        fg=typer.colors.BRIGHT_BLACK,
    )


if __name__ == "__main__":
    app()
