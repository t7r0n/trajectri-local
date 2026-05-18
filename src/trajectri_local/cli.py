from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from trajectri_local.dashboard import build_dashboard
from trajectri_local.runner import export_demo_pack, init_demo, predict_file, train_and_evaluate, verify_outputs


app = typer.Typer(help="Local synthetic RA response-trajectory workbench.")
console = Console()


@app.command("init-demo")
def init_demo_command(force: bool = typer.Option(False, "--force", help="Reset generated files.")) -> None:
    init_demo(force=force)
    console.print("[green]Initialized synthetic cohort and local run store.[/green]")


@app.command("train")
def train_command() -> None:
    metrics = train_and_evaluate()
    console.print_json(metrics.model_dump_json(indent=2))
    if not metrics.pass_gates:
        raise typer.Exit(1)


@app.command("predict")
def predict_command(patient_json: Path, horizon_weeks: int = typer.Option(36, "--horizon-weeks", min=4, max=52)) -> None:
    result = predict_file(patient_json, horizon_weeks=horizon_weeks)
    console.print_json(result.model_dump_json(indent=2))


@app.command("verify")
def verify_command() -> None:
    ok, checks = verify_outputs()
    table = Table(title="Verification")
    table.add_column("Gate")
    table.add_column("Status")
    for gate, status in checks.items():
        table.add_row(gate, "PASS" if status else "FAIL")
    console.print(table)
    if not ok:
        raise typer.Exit(1)


@app.command("dashboard")
def dashboard_command() -> None:
    path = build_dashboard()
    console.print(f"[green]Dashboard written:[/green] {path}")


@app.command("benchmark")
def benchmark_command(repeats: int = typer.Option(250, "--repeats", min=1)) -> None:
    init_demo(force=False)
    metrics = train_and_evaluate()
    table = Table(title="Benchmark")
    table.add_column("Metric")
    table.add_column("Value")
    table.add_row("repeats", str(repeats))
    table.add_row("cohort", str(metrics.cohort_size))
    table.add_row("C-index", str(metrics.c_index))
    table.add_row("baseline C-index", str(metrics.baseline_c_index))
    table.add_row("Brier 24w", str(metrics.brier_score_24w))
    table.add_row("ICI", str(metrics.integrated_calibration_index))
    table.add_row("p95 latency", f"{metrics.p95_latency_ms} ms")
    table.add_row("pass gates", str(metrics.pass_gates))
    console.print(table)
    if not metrics.pass_gates:
        raise typer.Exit(1)


@app.command("export-demo-pack")
def export_demo_pack_command() -> None:
    path = export_demo_pack()
    console.print(f"[green]Demo pack exported:[/green] {path}")


@app.command("serve")
def serve_command(port: int = typer.Option(8810, "--port", min=1024, max=65535)) -> None:
    import uvicorn

    uvicorn.run("trajectri_local.api:app", host="127.0.0.1", port=port, log_level="info")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
