"""Command-line interface for diffuselab."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from .diffusion import DISTRIBUTIONS, SAMPLERS
from .presets import DEFAULT_PRESET, PRESET_KEYS, analysis_json, list_presets, simulate, telemetry
from .renderer import render_demo_gif, render_proof_sheet, render_run
from .studio import run_studio


def _sim_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default=DEFAULT_PRESET, choices=PRESET_KEYS, help="Generative preset")
    p.add_argument("--sampler", default=None, choices=SAMPLERS, help="Override the sampler")
    p.add_argument("--steps", type=int, default=None, help="Integration steps override")
    p.add_argument("--cfg", type=float, default=None, help="Select a guidance weight within the CFG sweep")
    p.add_argument("--particles", type=int, default=None, help="Number of particles")
    p.add_argument("--seed", type=int, default=None, help="Noise seed")


def _kw(args: argparse.Namespace) -> dict:
    return {"steps": args.steps, "cfg_scale": args.cfg, "particles": args.particles,
            "seed": args.seed, "sampler": args.sampler}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diffuselab",
        description="2D generative diffusion & flow-matching trajectory simulator (DDPM, DDIM, "
                    "Flow Matching, Rectified Flow, CFG).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_list = sub.add_parser("list", help="List the six generative presets and target distributions")
    p_list.add_argument("--distributions", action="store_true", help="List target distributions only")

    p_ren = sub.add_parser("render", help="Render a preset to PNG")
    _sim_args(p_ren)
    p_ren.add_argument("--width", type=int, default=960)
    p_ren.add_argument("--height", type=int, default=600)
    p_ren.add_argument("--progress", type=float, default=1.0, help="Reveal transport up to time t")
    p_ren.add_argument("-o", "--output", required=True, help="Output PNG path")

    p_smp = sub.add_parser("sample", help="Run a sampler and print or export metrics / trajectories as JSON")
    _sim_args(p_smp)
    p_smp.add_argument("--trajectory", action="store_true", help="Include full curves and indexed previews (up to 25 frames and 150 particles)")
    p_smp.add_argument("-o", "--output", default=None, help="Output JSON path (default: stdout)")

    p_sheet = sub.add_parser("sheet", help="Render the 3x2 proof sheet of all presets")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png")

    p_demo = sub.add_parser("demo", help="Render the DDPM vs Flow Matching demo GIF (480x270, 10 fps)")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif")

    p_studio = sub.add_parser("studio", help="Launch the dark-mode local web studio")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "render":
        if not math.isfinite(args.progress):
            parser.error("--progress must be finite")
        if args.width <= 0 or args.height <= 0:
            parser.error("render dimensions must be positive")
    if args.command in ("sample", "render"):
        try:
            run = simulate(args.preset, **_kw(args))
        except ValueError as exc:
            parser.error(str(exc))
    if args.command == "list":
        if args.distributions:
            for name in DISTRIBUTIONS:
                print(name)
            return 0
        for p in list_presets():
            print(f"{p.key:24s} | {p.sampler:14s} | {p.steps:3d} steps | {p.distribution:16s} | {p.title}")
        return 0
    if args.command == "render":
        img = render_run(run, args.width, args.height, progress=min(max(args.progress, 0.0), 1.0))
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out, format="PNG")
        print(f"Rendered PNG: {out} ({args.width}x{args.height}) {json.dumps(telemetry(run))}")
        return 0
    if args.command == "sample":
        data = analysis_json(run) if args.trajectory else telemetry(run)
        text = json.dumps(data, indent=1, allow_nan=False)
        if args.output:
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            print(f"Exported sample JSON: {out}")
        else:
            print(text)
        return 0
    if args.command == "sheet":
        print(f"Rendered proof sheet: {render_proof_sheet(args.output)}")
        return 0
    if args.command == "demo":
        print(f"Rendered demo GIF: {render_demo_gif(args.output)}")
        return 0
    if args.command == "studio":
        run_studio(args.host, args.port)
        return 0
    return 1


__all__ = ["build_parser", "main"]
