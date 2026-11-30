"""Development accounting must reject inconsistent or misbound DFlash2 evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from axquant.dflash2_accounting import validate_dflash2_accounting
from axquant.errors import ValidationGateError
from axquant.serde import file_sha256, write_data
from tests.test_dflash2_target import REVISION, _declare, _write_pack

ACCEPTED = "ax_mtp_accepted_source_dflash2_tokens"
METRIC_ACCEPTED = "ax_engine_speculative_accepted_tokens_total:dflash2"


@pytest.fixture
def run_artifacts(tmp_path: Path) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    pack = _write_pack(tmp_path / "pack")
    declaration = _declare(pack, model_id="Qwen/Qwen3.8-27B", revision=REVISION)
    assert declaration.drafter is not None
    corpus = "c" * 64
    summary = {
        "scope": "development_smoke",
        "identity": {
            "target_manifest_sha256": file_sha256(pack / "axquant_manifest.json"),
            "drafter": declaration.drafter.model_dump(),
            "corpus_sha256": corpus,
            "inference_runtime_files_sha256": {"bin/ax-engine-server": "e" * 64},
        },
        "arms": [
            {
                "arm": "default-c4",
                "concurrency": 4,
                "requests": 2,
                "ok_requests": 2,
                "output_tokens": 7,
                "native_speculative_metrics": {
                    "ax_engine_speculative_draft_tokens_total:dflash2": 9,
                    METRIC_ACCEPTED: 4,
                },
            }
        ],
    }
    serving = {
        "corpus": {"sha256": corpus},
        "load": {"concurrency": 4, "warmup_requests": 0},
        "observations": [
            {
                "request_id": request,
                "phase": "measured",
                "ok": True,
                "output_tokens": len(tokens),
                "output_token_ids": tokens,
                "route_decisions": {
                    "ax_mtp_draft_source_dflash2_tokens": drafted,
                    ACCEPTED: accepted,
                },
            }
            for request, tokens, drafted, accepted in [
                (1, [1, 2, 3, 4], 5, 3),
                (2, [5, 6, 7], 4, 1),
            ]
        ],
    }
    return pack, summary, serving


def _validate(
    tmp_path: Path, pack: Path, summary: dict[str, Any], serving: dict[str, Any]
) -> dict[str, Any]:
    summary_path = tmp_path / "summary.json"
    serving_path = tmp_path / "serving.json"
    write_data(serving_path, serving)
    summary["arms"][0].setdefault("serving_observations_sha256", file_sha256(serving_path))
    write_data(summary_path, summary)
    return validate_dflash2_accounting(pack, summary_path, serving_path, arm="default-c4")


def test_reconciles_counts_and_binds_inputs(
    tmp_path: Path, run_artifacts: tuple[Path, dict[str, Any], dict[str, Any]]
) -> None:
    pack, summary, serving = run_artifacts
    receipt = _validate(tmp_path, pack, summary, serving)
    assert receipt["emitted_tokens"] == 7
    assert receipt["dflash2_drafted_tokens"] == 9
    assert receipt["dflash2_accepted_tokens"] == 4
    assert receipt["serving_observations_sha256"] == file_sha256(tmp_path / "serving.json")
    assert receipt["target_artifact_manifest_sha256"] == file_sha256(pack / "axquant_manifest.json")
    assert "output_token_ids" not in receipt


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("batch_fanout", "accepted 6 DFlash2 drafts"),
        ("process_overcount", "do not match request totals"),
        ("missing_counter", "DFlash2 accepted drafts"),
        ("duplicate", "duplicate request ID"),
        ("warmup", "no warmup"),
        ("stale_manifest", "different target manifest"),
        ("wrong_observations", "does not bind these serving observations"),
        ("zero_dflash2", "did not propose any tokens"),
    ],
)
def test_refuses_invalid_accounting_evidence(
    tmp_path: Path,
    run_artifacts: tuple[Path, dict[str, Any], dict[str, Any]],
    change: str,
    message: str,
) -> None:
    pack, summary, serving = run_artifacts
    observations = serving["observations"]
    metrics = summary["arms"][0]["native_speculative_metrics"]
    if change == "batch_fanout":
        observations[0]["route_decisions"][ACCEPTED] = 6
    elif change == "process_overcount":
        metrics[METRIC_ACCEPTED] = 5
    elif change == "missing_counter":
        del observations[0]["route_decisions"][ACCEPTED]
    elif change == "duplicate":
        observations[1]["request_id"] = observations[0]["request_id"]
    elif change == "warmup":
        serving["load"]["warmup_requests"] = 1
    elif change == "stale_manifest":
        summary["identity"]["target_manifest_sha256"] = "0" * 64
    elif change == "wrong_observations":
        summary["arms"][0]["serving_observations_sha256"] = "0" * 64
    else:
        for item in observations:
            item["route_decisions"] = dict.fromkeys(item["route_decisions"], 0)
        metrics.update(dict.fromkeys(metrics, 0))
    with pytest.raises(ValidationGateError, match=message):
        _validate(tmp_path, pack, summary, serving)
