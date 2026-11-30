"""Reconcile completed DFlash2 serving observations before recording evidence."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from axquant.dflash2_target import DECLARATION_NAME, require_publication_declaration
from axquant.errors import ValidationGateError
from axquant.serde import file_sha256

_DRAFTED = "ax_mtp_draft_source_dflash2_tokens"
_ACCEPTED = "ax_mtp_accepted_source_dflash2_tokens"
_METRIC_DRAFTED = "ax_engine_speculative_draft_tokens_total:dflash2"
_METRIC_ACCEPTED = "ax_engine_speculative_accepted_tokens_total:dflash2"


def _document(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    return _object(json.loads(raw), path.name), hashlib.sha256(raw).hexdigest()


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationGateError(f"{label} must be an object")
    return value


def _count(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValidationGateError(f"{label} must be a non-negative integer")
    return value


def _digest(value: object, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[a-f0-9]{64}", value) is None:
        raise ValidationGateError(f"{label} must be a SHA-256 digest")
    return value


def _measured_counts(serving: dict[str, Any]) -> tuple[int, int, int, int]:
    observations = serving.get("observations")
    if not isinstance(observations, list) or not observations:
        raise ValidationGateError("serving observations are missing")
    emitted_total = drafted_total = accepted_total = 0
    request_ids: set[int] = set()
    for observation in observations:
        item = _object(observation, "request observation")
        if item.get("phase") != "measured" or item.get("ok") is not True:
            raise ValidationGateError(
                "the metrics window requires only successful measured requests"
            )
        request_id = _count(item.get("request_id"), "request ID")
        if request_id in request_ids:
            raise ValidationGateError(f"duplicate request ID: {request_id}")
        request_ids.add(request_id)
        emitted = _count(item.get("output_tokens"), "emitted token count")
        token_ids = item.get("output_token_ids")
        if (
            emitted == 0
            or not isinstance(token_ids, list)
            or len(token_ids) != emitted
            or any(type(token) is not int or token < 0 for token in token_ids)
        ):
            raise ValidationGateError(
                f"request {request_id}: emitted tokens do not match the stream"
            )
        route = _object(item.get("route_decisions"), "request route decisions")
        drafted = _count(route.get(_DRAFTED), f"request {request_id} DFlash2 drafts")
        accepted = _count(route.get(_ACCEPTED), f"request {request_id} DFlash2 accepted drafts")
        if accepted > min(emitted, drafted):
            raise ValidationGateError(
                f"request {request_id}: accepted {accepted} DFlash2 drafts "
                f"but emitted {emitted} tokens and proposed {drafted} drafts"
            )
        emitted_total += emitted
        drafted_total += drafted
        accepted_total += accepted
    return len(request_ids), emitted_total, drafted_total, accepted_total


def validate_dflash2_accounting(
    pack: Path, summary_path: Path, serving_path: Path, *, arm: str
) -> dict[str, Any]:
    """Return development preflight evidence for an isolated, warmup-free arm.

    The runner must bracket exactly the captured workload with process metric
    snapshots. Retaining request totals and the observation digest permits audit
    without copying token IDs into the receipt.
    """
    summary, summary_digest = _document(summary_path)
    serving, serving_digest = _document(serving_path)
    if summary.get("scope") != "development_smoke":
        raise ValidationGateError("expected a DFlash2 development smoke summary")
    identity = _object(summary.get("identity"), "run identity")
    manifest_digest = file_sha256(pack / "axquant_manifest.json")
    if identity.get("target_manifest_sha256") != manifest_digest:
        raise ValidationGateError("capture is bound to a different target manifest")
    declaration = require_publication_declaration(pack)
    if declaration is None or declaration.status != "target" or declaration.drafter is None:
        raise ValidationGateError("expected an admitted DFlash2 target pack")
    if identity.get("drafter") != declaration.drafter.model_dump():
        raise ValidationGateError("capture is bound to a different drafter pin")
    runtime = _object(identity.get("inference_runtime_files_sha256"), "runtime fingerprints")
    runtime_digest = _digest(runtime.get("bin/ax-engine-server"), "server binary")
    corpus = _object(serving.get("corpus"), "serving corpus")
    corpus_digest = _digest(corpus.get("sha256"), "serving corpus")
    if identity.get("corpus_sha256") != corpus_digest:
        raise ValidationGateError("summary and serving corpus digests differ")

    candidates = summary.get("arms")
    if not isinstance(candidates, list):
        raise ValidationGateError("summary arms are missing")
    matches = [row for row in candidates if isinstance(row, dict) and row.get("arm") == arm]
    if len(matches) != 1:
        raise ValidationGateError("exactly one summary row must match the selected arm")
    measured = matches[0]
    load = _object(serving.get("load"), "serving load")
    concurrency = _count(load.get("concurrency"), "concurrency")
    if (
        concurrency == 0
        or _count(load.get("warmup_requests"), "warmup requests") != 0
        or _count(measured.get("concurrency"), "summary concurrency") != concurrency
    ):
        raise ValidationGateError(
            "concurrency must match and the metrics window must have no warmup"
        )
    requests, emitted, drafted, accepted = _measured_counts(serving)
    reported_requests = _count(measured.get("requests"), "summary request count")
    reported_successes = _count(measured.get("ok_requests"), "summary successful request count")
    if not requests == reported_requests == reported_successes:
        raise ValidationGateError("summary and serving request counts differ")
    if emitted != _count(measured.get("output_tokens"), "summary emitted token count"):
        raise ValidationGateError("summary and serving output token counts differ")
    metrics = _object(measured.get("native_speculative_metrics"), "process metrics")
    metric_drafted = _count(metrics.get(_METRIC_DRAFTED), "process DFlash2 drafts")
    metric_accepted = _count(metrics.get(_METRIC_ACCEPTED), "process DFlash2 accepted drafts")
    if (metric_drafted, metric_accepted) != (drafted, accepted):
        raise ValidationGateError(
            f"DFlash2 process counters ({metric_drafted}, {metric_accepted}) "
            f"do not match request totals ({drafted}, {accepted})"
        )
    if drafted == 0:
        raise ValidationGateError("DFlash2 did not propose any tokens in the measured window")
    if measured.get("serving_observations_sha256") != serving_digest:
        raise ValidationGateError("summary arm does not bind these serving observations")

    return {
        "scope": "development_accounting_preflight",
        "target_artifact_manifest_sha256": manifest_digest,
        "target_declaration_sha256": file_sha256(pack / DECLARATION_NAME),
        "drafter": declaration.drafter.model_dump(mode="json"),
        "server_binary_sha256": runtime_digest,
        "summary_sha256": summary_digest,
        "serving_observations_sha256": serving_digest,
        "prompt_set_sha256": corpus_digest,
        "arm": arm,
        "concurrency": concurrency,
        "requests": requests,
        "emitted_tokens": emitted,
        "dflash2_drafted_tokens": drafted,
        "dflash2_accepted_tokens": accepted,
    }
