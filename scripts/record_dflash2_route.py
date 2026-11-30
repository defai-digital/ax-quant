#!/usr/bin/env python3
"""Validate and record normalized DFlash2 development captures."""

from __future__ import annotations

import argparse
import sys
from http.client import HTTPException
from pathlib import Path
from subprocess import SubprocessError

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from axquant.dflash2_evidence import assemble_dflash2_route, compare_dflash2_routes
from axquant.dflash2_live import LiveCaptureConfig, capture_dflash2_live
from axquant.errors import AxquantError
from axquant.serde import write_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("record", "compare"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--pack", type=Path, required=True)
        subparser.add_argument("--capture", type=Path, required=True)
        subparser.add_argument("--raw", type=Path, required=True)
        subparser.add_argument("--output", type=Path, required=True)
        if command == "compare":
            subparser.add_argument("--predecessor-pack", type=Path, required=True)
            subparser.add_argument("--predecessor-capture", type=Path, required=True)
            subparser.add_argument("--predecessor-raw", type=Path, required=True)
    capture = commands.add_parser("capture", help="run isolated native AX Engine measurements")
    for key in (
        "server",
        "mlx-lib",
        "drafter",
        "pack",
        "corpus",
        "output",
    ):
        capture.add_argument(f"--{key}", type=Path, required=True)
    capture.add_argument("--predecessor-pack", type=Path)
    for key in ("mlx-version", "engine-commit", "host-id", "suite-id"):
        capture.add_argument(f"--{key}", required=True)
    capture.add_argument("--concurrency", type=int, choices=(1, 4), required=True)
    capture.add_argument("--max-new-tokens", type=int)
    capture.add_argument("--repetitions", type=int)
    capture.add_argument("--timeout", type=int, default=300)
    capture.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        output = args.output.resolve()
        if args.command == "capture":
            settings = LiveCaptureConfig(
                server=args.server,
                mlx_lib=args.mlx_lib,
                mlx_version=args.mlx_version,
                engine_commit=args.engine_commit,
                drafter=args.drafter,
                host_id=args.host_id,
                suite_id=args.suite_id,
                concurrency=args.concurrency,
                max_new_tokens=args.max_new_tokens
                if args.max_new_tokens is not None
                else (64 if args.smoke else 256),
                repetitions=args.repetitions
                if args.repetitions is not None
                else (1 if args.smoke else 5),
                timeout=args.timeout,
                smoke=args.smoke,
            )
            capture_dflash2_live(
                settings,
                pack=args.pack,
                corpus=args.corpus,
                output=output,
                predecessor_pack=args.predecessor_pack,
            )
            return 0
        packs = [args.pack]
        if args.command == "compare":
            packs.append(args.predecessor_pack)
        if output.exists() or any(output.is_relative_to(pack.resolve()) for pack in packs):
            raise ValueError("output must be a new file outside the packs")
        current = assemble_dflash2_route(args.pack, args.capture, args.raw)
        if args.command == "record":
            write_data(output, current.evidence)
        else:
            previous = assemble_dflash2_route(
                args.predecessor_pack, args.predecessor_capture, args.predecessor_raw
            )
            write_data(output, compare_dflash2_routes(previous, current))
    except ValidationError as exc:
        print(
            f"refused: malformed capture or request observation ({exc.error_count()} errors)",
            file=sys.stderr,
        )
        return 2
    except (AxquantError, HTTPException, OSError, SubprocessError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
