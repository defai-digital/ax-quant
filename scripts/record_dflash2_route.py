#!/usr/bin/env python3
"""Validate and record normalized DFlash2 development captures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from axquant.dflash2_evidence import assemble_dflash2_route, compare_dflash2_routes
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
    args = parser.parse_args()
    try:
        output = args.output.resolve()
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
    except (AxquantError, OSError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
