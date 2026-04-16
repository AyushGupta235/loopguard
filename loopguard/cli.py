"""
loopguard CLI — entrypoint for `loopguard audit` and friends.
"""

from __future__ import annotations

import typer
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


@app.command()
def info() -> None:
    """Print version and configuration info."""
    from loopguard import __version__
    console.print(f"LoopGuard v{__version__}")


if __name__ == "__main__":
    app()
