"""Exercise the recorder and paired comparator with complete synthetic campaigns."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from axquant.dflash2_evidence import (
    assemble_dflash2_route,
    compare_dflash2_routes,
)
from axquant.dflash2_target import DECLARATION_NAME
from axquant.errors import ValidationGateError
from axquant.schema.dflash2_evidence import SpeculativeRouteEvidence
from axquant.serde import file_sha256, read_data, stable_sha256, write_data
from tests.test_dflash2_target import REVISION, _declare, _write_pack
from tests.test_publisher import _write_minimal_manifest

_CAPTURE_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "record_dflash2_route.py"


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _pack(directory: Path, *, candidate: bool) -> tuple[Path, str]:
    pack = _write_pack(directory)
    decl = _declare(pack, model_id="Qwen/Qwen3.8-27B", revision=REVISION)
    assert decl.drafter is not None
    path = pack / "axquant_manifest.json"
    original = read_data(path)
    _write_minimal_manifest(pack)
    manifest = read_data(path)
    manifest["source_model"] = original["source_model"]
    manifest["axquant_version"] = "candidate" if candidate else "predecessor"
    manifest["mtp_present"] = True
    manifest["files"] = [
        {"path": part.name, "size_bytes": part.stat().st_size, "sha256": file_sha256(part)}
        for part in pack.iterdir()
        if part != path
    ]
    write_data(path, manifest)
    pin = decl.drafter
    identity = (
        f"{pin.repo}@{pin.revision};config_sha256={pin.config_sha256};"
        f"weights_sha256={pin.weights_sha256};precision=Mxfp4"
    )
    return pack, identity


def _campaign(
    root: Path, *, candidate: bool = False, regress: bool = False
) -> tuple[Path, Path, Path]:
    root.mkdir()
    pack, identity = _pack(root / "pack", candidate=candidate)
    groups = ("code", "math", "chat")
    corpus = {_sha(f"{group}-{index}"): group for group in groups for index in range(16)}
    orders = ("direct", "dflash2", "mtp")
    windows = []
    raw = root / "raw.jsonl"
    with raw.open("w") as stream:
        for repetition in range(1, 6):
            order = orders[repetition % 3 :] + orders[: repetition % 3]
            for index, arm in enumerate(order):
                ordinal = 6 * (repetition - 1) + 2 * index + int(candidate == (repetition % 2 == 1))
                dflash = arm == "dflash2"
                native = arm == "mtp"
                accepted = 20 if regress else 40
                windows.append(
                    {
                        "ordinal": ordinal,
                        "repetition": repetition,
                        "arm": arm,
                        "process_dflash2_drafted": 80 * len(corpus) if dflash else 0,
                        "process_dflash2_accepted": accepted * len(corpus) if dflash else 0,
                    }
                )
                for prompt, category in corpus.items():
                    row = {
                        "window": ordinal,
                        "prompt_sha256": prompt,
                        "prompt_class": category,
                        "output_sha256": prompt,
                        "emitted_tokens": 100,
                        "decode_tokens": 99,
                        "decode_microseconds": 500_000 if dflash and not regress else 1_000_000,
                        "decode_rounds": 60 if dflash or native else 99,
                        "dflash2_rounds": 50 if dflash else 0,
                        "dflash2_drafted": 80 if dflash else 0,
                        "dflash2_accepted": accepted if dflash else 0,
                        "mtp_drafted": 70 if native else 0,
                        "mtp_accepted": 30 if native else 0,
                    }
                    stream.write(json.dumps(row) + "\n")
    capture = root / "capture.json"
    write_data(
        capture,
        {
            "session_id": _sha("one session"),
            "target_artifact_manifest_sha256": file_sha256(pack / "axquant_manifest.json"),
            "target_declaration_sha256": file_sha256(pack / DECLARATION_NAME),
            "raw_records_sha256": file_sha256(raw),
            "drafter_identity": identity,
            "drafter_precision": "Mxfp4",
            "regime": {
                "engine_version": "8.1.0",
                "engine_commit": "b" * 40,
                "engine_binary_sha256": _sha("binary"),
                "mlx_version": "0.32.4",
                "mlx_build_sha256": _sha("mlx"),
                "host_id": "fixture-m4-pro",
                "chip": "Apple M4 Pro",
                "memory_bytes": 64 * 1024**3,
                "macos": "27.0",
                "concurrency": 4,
            },
            "suite": {
                "suite_id": "fixture",
                "prompt_set_sha256": stable_sha256(corpus),
                "max_new_tokens": 256,
                "greedy": True,
                "prefix_reuse_disabled": True,
                "prompts_per_class": dict.fromkeys(groups, 16),
            },
            "windows": windows,
        },
    )
    return pack, capture, raw


def test_cli_records_valid_evidence(tmp_path: Path) -> None:
    pack, capture, raw = _campaign(tmp_path / "records")
    output = tmp_path / "evidence.json"
    result = subprocess.run(
        [
            sys.executable,
            str(_CAPTURE_SCRIPT),
            "record",
            "--pack",
            str(pack),
            "--capture",
            str(capture),
            "--raw",
            str(raw),
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    evidence = SpeculativeRouteEvidence.model_validate_json(output.read_bytes())
    assert evidence.repetitions == 5
    assert evidence.routing.dflash2_round_share == pytest.approx(5 / 6)
    assert evidence.per_class["code"].dflash2_acceptance == 0.5
    assert evidence.per_class["code"].greedy_match_rate == 1
    assert evidence.raw_records_sha256 == file_sha256(raw)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("process_delta", "process counters disagree"),
        ("stale_manifest", "does not bind the target manifest"),
        ("bad_pin", "identity does not match"),
        ("missing_arm", "precisely the required arms"),
        ("raw_digest", "raw record SHA-256"),
        ("mtp_in_direct", "native MTP ran in a direct window"),
        ("unbalanced", "balance arm positions"),
    ],
)
def test_rejects_invalid_campaign(tmp_path: Path, change: str, message: str) -> None:
    pack, capture, raw = _campaign(tmp_path / "run")
    metadata = read_data(capture)
    if change == "process_delta":
        metadata["windows"][0]["process_dflash2_accepted"] += 1
    elif change == "stale_manifest":
        metadata["target_artifact_manifest_sha256"] = _sha("incorrect")
    elif change == "bad_pin":
        metadata["drafter_identity"] = "different-drafter"
    elif change == "missing_arm":
        metadata["windows"].pop()
    elif change == "raw_digest":
        metadata["raw_records_sha256"] = _sha("incorrect")
    elif change == "mtp_in_direct":
        ordinal = next(w["ordinal"] for w in metadata["windows"] if w["arm"] == "direct")
        rows: list[dict[str, Any]] = [json.loads(line) for line in raw.read_text().splitlines()]
        next(row for row in rows if row["window"] == ordinal)["mtp_drafted"] = 1
        raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
        metadata["raw_records_sha256"] = file_sha256(raw)
    else:
        for i, window in enumerate(metadata["windows"]):
            window["arm"] = ("direct", "dflash2", "mtp")[i % 3]
    write_data(capture, metadata)
    with pytest.raises(ValidationGateError, match=message):
        assemble_dflash2_route(pack, capture, raw)


def test_pair_reports_regression_without_release_decision(tmp_path: Path) -> None:
    old = assemble_dflash2_route(*_campaign(tmp_path / "predecessor"))
    new = assemble_dflash2_route(*_campaign(tmp_path / "candidate", candidate=True, regress=True))
    comparison = compare_dflash2_routes(old, new)
    assert comparison["release_decision"] == "review_required"
    assert len(comparison["findings"]) == 6
    assert comparison["per_class"]["code"]["ratios"]["accepted_per_round"] == {
        "ratio": 0.5,
        "ci95_lower": 0.5,
        "ci95_upper": 0.5,
    }


def test_pair_rejects_mismatched_session_and_duplicate_ordinals(tmp_path: Path) -> None:
    old = assemble_dflash2_route(*_campaign(tmp_path / "predecessor"))
    pack, capture, raw = _campaign(tmp_path / "candidate")
    # Change only the immutable artifact identity. The windows still overlap.
    manifest_path = pack / "axquant_manifest.json"
    manifest = read_data(manifest_path)
    manifest["axquant_version"] = "candidate"
    write_data(manifest_path, manifest)
    meta = read_data(capture)
    meta["target_artifact_manifest_sha256"] = file_sha256(manifest_path)
    meta["session_id"] = _sha("other-session")
    write_data(capture, meta)
    with pytest.raises(ValidationGateError, match="differ in session_id"):
        compare_dflash2_routes(old, assemble_dflash2_route(pack, capture, raw))
    meta["session_id"] = old.evidence.session_id
    write_data(capture, meta)
    with pytest.raises(ValidationGateError, match="reuse a window ordinal"):
        compare_dflash2_routes(old, assemble_dflash2_route(pack, capture, raw))


def test_boolean_concurrency_is_not_a_measured_regime(tmp_path: Path) -> None:
    pack, capture, raw = _campaign(tmp_path / "run")
    meta = read_data(capture)
    meta["regime"]["concurrency"] = True
    write_data(capture, meta)
    with pytest.raises(ValidationError, match="expected an integer"):
        assemble_dflash2_route(pack, capture, raw)


def test_bootstrap_preserves_estimate_when_interval_is_undefined() -> None:
    from axquant.dflash2_evidence import _ratio

    score = _ratio([(0, 1), (0, 1), (4, 8), (4, 8)], "fixture")
    assert score == {"ratio": 2.25, "ci95_lower": None, "ci95_upper": None}


def test_manifest_file_change_invalidates_capture(tmp_path: Path) -> None:
    pack, capture, raw = _campaign(tmp_path / "run")
    # Add bytes to a bound metadata member that does not affect drafter admission.
    index = pack / "model.safetensors.index.json"
    index.write_text(index.read_text() + "\n")
    with pytest.raises(ValidationGateError, match="file bytes changed"):
        assemble_dflash2_route(pack, capture, raw)
