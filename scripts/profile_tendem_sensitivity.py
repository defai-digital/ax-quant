#!/usr/bin/env python3
"""Prepare and analyze a fixed-drafter CUDA target-sensitivity study."""

from __future__ import annotations

import argparse
import sys
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import ValidationError

from axquant.errors import AxquantError
from axquant.serde import load_model, read_data, write_data
from axquant.tendem_grid import GridGates, prepare_grid, rank_grid
from axquant.tendem_sensitivity import (
    Study,
    bind_capture,
    collect_serving,
    prepare_study,
    replay_report,
    serving_preflight,
    serving_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="write standard and layer-preserving CUDA plans")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--drafter", type=Path, required=True)
    prepare.add_argument("--model-id", required=True)
    prepare.add_argument("--revision", required=True)
    prepare.add_argument("--tap-layers", nargs="+", type=int, required=True)
    prepare.add_argument("--preserve-layer", type=int, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--allow-unmeasured", action="store_true", required=True)

    grid = commands.add_parser("prepare-grid", help="pre-register a fixed CUDA layer search")
    for key in ("source", "drafter", "gates", "prompts", "regime", "quality-protocol", "output"):
        grid.add_argument(f"--{key}", type=Path, required=True)
    grid.add_argument("--model-id", required=True)
    grid.add_argument("--revision", required=True)
    grid.add_argument("--tap-layers", nargs="+", type=int, required=True)
    grid.add_argument("--preserve-layers", nargs="+", type=int, required=True)
    grid.add_argument("--allow-unmeasured", action="store_true", required=True)
    rank = commands.add_parser("rank-grid", help="rank completed candidates under registered gates")
    for key in ("grid-dir", "prompts", "output"):
        rank.add_argument(f"--{key}", type=Path, required=True)
    preflight = commands.add_parser(
        "preflight-serving", help="check one target's direct and speculative repeatability"
    )
    for key in ("study", "prompts", "direct", "speculative", "output"):
        preflight.add_argument(f"--{key}", type=Path, required=True)

    bind = commands.add_parser("bind", help="bind captured data to verified local artifacts")
    bind.add_argument("--target", choices=("bf16", "baseline", "candidate"), required=True)
    bind.add_argument("--mode", choices=("replay", "direct", "speculative"), required=True)
    bind.add_argument("--drafter", type=Path)
    for key in ("study", "target-dir", "capture-dir", "regime", "workload"):
        bind.add_argument(f"--{key}", type=Path, required=True)

    replay = commands.add_parser("replay", help="score matched prefixes and draft path coverage")
    for key in ("study", "workload", "reference", "candidate", "output"):
        replay.add_argument(f"--{key}", type=Path, required=True)

    serving = commands.add_parser("serving", help="compare real serving passes and direct controls")
    for key in ("study", "prompts", "output"):
        serving.add_argument(f"--{key}", type=Path, required=True)
    serving.add_argument(
        "--captures",
        type=Path,
        nargs=4,
        metavar=("BASELINE_DIRECT", "BASELINE_SPEC", "CANDIDATE_DIRECT", "CANDIDATE_SPEC"),
        required=True,
    )
    collect = commands.add_parser("collect-serving", help="time a loopback SGLang launch")
    collect.add_argument("--port", type=int, required=True)
    collect.add_argument("--prompts", type=Path, required=True)
    collect.add_argument("--capture-dir", type=Path, required=True)
    collect.add_argument("--output-tokens", type=int, default=256)
    collect.add_argument("--concurrency", type=int, default=1)
    collect.add_argument("--repeats", type=int, default=5)
    collect.add_argument("--warmups", type=int, default=1)
    collect.add_argument("--timeout", type=float, default=300)
    collect.add_argument("--speculative", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "prepare-grid":
            prepare_grid(
                source=args.source,
                drafter=args.drafter,
                model_id=args.model_id,
                revision=args.revision,
                tap_layers=args.tap_layers,
                layers=args.preserve_layers,
                gates=GridGates.model_validate(read_data(args.gates)),
                prompts=args.prompts,
                regime=args.regime,
                quality_protocol=args.quality_protocol,
                output=args.output,
            )
            return 0
        if args.command == "rank-grid":
            output = args.output.resolve()
            if output.exists():
                raise ValueError("report output must be a new file")
            write_data(output, rank_grid(args.grid_dir, args.prompts))
            return 0
        if args.command == "collect-serving":
            output = args.capture_dir / "passes.json"
            if (
                output.exists()
                or output.is_symlink()
                or (args.capture_dir / "capture.json").exists()
            ):
                raise ValueError("serving capture needs a new output directory or an empty one")
            passes = collect_serving(
                args.prompts,
                port=args.port,
                timeout=args.timeout,
                length=args.output_tokens,
                concurrency=args.concurrency,
                repeats=args.repeats,
                warmups=args.warmups,
                speculative=args.speculative,
            )
            write_data(output, [item.model_dump(mode="json") for item in passes])
            return 0
        if args.command == "prepare":
            output = args.output.resolve()
            if output.exists() or any(
                output.is_relative_to(path.resolve()) for path in (args.source, args.drafter)
            ):
                raise ValueError("study output must be a new directory outside the inputs")
            study, baseline, candidate = prepare_study(
                args.source,
                args.drafter,
                args.model_id,
                args.revision,
                args.tap_layers,
                args.preserve_layer,
            )
            output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=output.parent, prefix=".axq-tendem-") as temporary:
                stage = Path(temporary) / "study"
                write_data(stage / "study.json", study)
                write_data(stage / "baseline-plan.json", baseline)
                write_data(stage / "candidate-plan.json", candidate)
                stage.rename(output)
            return 0

        study = load_model(args.study, Study)
        if args.command == "bind":
            output = args.capture_dir / "capture.json"
            if output.exists() or output.is_symlink():
                raise ValueError("capture binding already exists")
            if output.resolve().is_relative_to(args.target_dir.resolve()) or (
                args.drafter is not None and output.resolve().is_relative_to(args.drafter.resolve())
            ):
                raise ValueError("capture directory must be outside the model inputs")
            capture = bind_capture(
                study,
                target=args.target,
                target_dir=args.target_dir,
                mode=args.mode,
                capture_dir=args.capture_dir,
                regime=args.regime,
                workload=args.workload,
                drafter=args.drafter,
            )
            write_data(output, capture)
            return 0

        output = args.output.resolve()
        if output.exists():
            raise ValueError("report output must be a new file")
        if args.command == "replay":
            report = replay_report(study, args.workload, args.reference, args.candidate)
        elif args.command == "preflight-serving":
            report = serving_preflight(study, args.prompts, args.direct, args.speculative)
            write_data(output, report)
            return 0 if report["eligible"] else 1
        else:
            report = serving_report(study, args.prompts, args.captures)
        write_data(output, report)
    except ValidationError as exc:
        print(f"refused: malformed experiment input ({exc.error_count()} errors)", file=sys.stderr)
        return 2
    except (AxquantError, OSError, ValueError, HTTPException) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
