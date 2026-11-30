#!/usr/bin/env python3
"""Check manifest-bound DFlash2 token accounting for one development run arm."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from axquant.dflash2_accounting import validate_dflash2_accounting
from axquant.errors import AxquantError
from axquant.serde import write_data


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--serving", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.output.exists() or args.output.resolve().is_relative_to(args.pack.resolve()):
            raise ValueError("the output must be a new file outside the pack")
        receipt = validate_dflash2_accounting(args.pack, args.summary, args.serving, arm=args.arm)
        write_data(args.output, receipt)
    except (AxquantError, OSError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
