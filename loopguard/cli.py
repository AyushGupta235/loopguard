"""
loopguard CLI — entrypoint for `loopguard audit` and friends.
"""

from __future__ import annotations

import os

import typer
from dotenv import load_dotenv

load_dotenv()
from rich.console import Console
from rich.table import Table

from loopguard.api import LoopGuard

app = typer.Typer(help="LoopGuard — agentic pipeline integrity monitoring")
console = Console()


@app.command()
def audit(
    run_id: str = typer.Argument(..., help="Pipeline run ID to audit"),
    generation: int = typer.Option(..., "--generation", "-g", help="Fine-tuning generation number"),
    db: str = typer.Option("loopguard.db", "--db", help="SQLite DB path"),
) -> None:
    """Run all integrity detectors against a completed training run."""
    lg = LoopGuard(config={"db_path": db})
    report = lg.audit(run_id=run_id, generation=generation)

    score_color = "green" if report.integrity_score < 0.3 else (
        "yellow" if report.integrity_score < 0.7 else "red"
    )

    console.print(f"\n[bold]LoopGuard Integrity Report[/bold]")
    console.print(f"Run: [cyan]{run_id}[/cyan]  Generation: [cyan]{generation}[/cyan]")
    console.print(
        f"Integrity score: [{score_color}]{report.integrity_score:.2f}[/{score_color}] "
        f"(0.0 = clean, 1.0 = critical)\n"
    )

    if not report.flags:
        console.print("[green]No flags — pipeline looks clean.[/green]")
        return

    for flag in report.flags:
        level = "red" if "critical" in flag else "yellow"
        console.print(f"[{level}]• {flag}[/{level}]\n")


@app.command("fetch-model")
def fetch_model(
    model_id: str = typer.Argument("google/gemma-3-1b-it", help="HuggingFace model ID to pre-download"),
    cache_dir: str = typer.Option(None, "--cache-dir", help="Override HF cache directory (default: ~/.cache/huggingface/hub)"),
) -> None:
    """Pre-download model weights to the HuggingFace cache so the pipeline starts instantly."""
    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN")
    resolved_cache = cache_dir or os.environ.get("HF_HOME") or "~/.cache/huggingface/hub"

    console.print(f"Fetching [cyan]{model_id}[/cyan] → [dim]{resolved_cache}[/dim]")
    if not token:
        console.print("[yellow]Warning: HF_TOKEN not set — gated models (e.g. Gemma) will fail.[/yellow]")

    path = snapshot_download(
        repo_id=model_id,
        cache_dir=cache_dir,
        token=token,
    )
    console.print(f"[green]Done.[/green] Cached at: {path}")


@app.command()
def info() -> None:
    """Print version and configuration info."""
    from loopguard import __version__
    console.print(f"LoopGuard v{__version__}")


if __name__ == "__main__":
    app()
