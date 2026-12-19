"""`telltale` command-line interface."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.table import Table

from telltale.config import load_config

app = typer.Typer(add_completion=False, help="TELLTALE: multimodal deception-cue analysis.")
console = Console()


@app.command()
def devices():
    """List supported / planned wearables."""
    from telltale.devices import PROFILES

    t = Table("key", "device", "cam", "mic", "hud", "transport", "status")
    for p in PROFILES.values():
        t.add_row(p.key, p.name, "✓" if p.camera else "-", "✓" if p.microphone else "-",
                  "✓" if p.display else "-", p.transport, p.status)
    console.print(t)


@app.command()
def extract(raw: Path = typer.Argument(..., help="data/raw"),
            out: Path = typer.Option(Path("data/processed")),
            config: Path = typer.Option(Path("configs/default.yaml"))):
    """Extract per-answer feature sequences from recorded sessions."""
    from telltale.training.extract import extract_dataset

    manifest = extract_dataset(raw, out, load_config(config))
    console.print(f"[green]manifest written:[/] {manifest}")


@app.command()
def train(manifest: Path = typer.Argument(Path("data/processed/manifest.csv")),
          config: Path = typer.Option(Path("configs/train.yaml")),
          out: Path = typer.Option(Path("runs/latest"))):
    """Subject-grouped cross-validated training of CueFusionNet."""
    from telltale.training.train import cross_validate

    cfg = yaml.safe_load(config.read_text())
    report = cross_validate(str(manifest), cfg, str(out))
    console.print_json(json.dumps(report))


@app.command()
def live(device: str = "webcam", url: str = typer.Option(None),
         config: Path = typer.Option(Path("configs/default.yaml")),
         subject: str = typer.Option(..., help="Alias of the consenting participant"),
         context: str = typer.Option("research")):
    """Run live analysis on a webcam or a bridged glasses stream."""
    from telltale.devices import make_adapter
    from telltale.pipeline import TelltaleEngine
    from telltale.safety import ConsentRecord, Guardrails

    cfg = load_config(config)
    guard = Guardrails(cfg.safety)
    if not typer.confirm(f"Has '{subject}' given informed consent to be recorded and analysed?"):
        raise typer.Abort()
    guard.register_consent(ConsentRecord(subject, "verbal_recorded", context))
    dev = make_adapter(device, **({"url": url} if url else {}))
    engine = TelltaleEngine(cfg, dev, guard)

    async def go():
        console.print("[yellow]Calibrating baseline, ask neutral questions for ~60 s...[/]")
        loop = asyncio.get_running_loop()
        loop.call_later(60, engine.end_calibration)
        async for r in engine.run():
            bar = "█" * int(r.cue_score * 20)
            console.print(f"{r.t_start:7.1f}s  cue {r.cue_score:.2f} [{r.ci_low:.2f}-{r.ci_high:.2f}]"
                          f"  {bar:<20} {r.confidence:<12} {'; '.join(r.evidence[:2])}")

    asyncio.run(go())


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8080):
    """Start the API server for companion apps / HUD clients."""
    import uvicorn

    uvicorn.run("telltale.server.app:app", host=host, port=port)


if __name__ == "__main__":
    app()
