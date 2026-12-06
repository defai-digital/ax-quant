"""Development-only analysis of CUDA target precision with a fixed drafter."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, StrictInt, TypeAdapter, model_validator

from axquant.artifact_paths import artifact_member_path, artifact_tree_files
from axquant.cuda import (
    MANIFEST_NAME,
    PLAN_NAME,
    CudaNvfp4Planner,
    plan_cuda_nvfp4,
    prepare_cuda_nvfp4,
)
from axquant.errors import ValidationGateError
from axquant.schema._base import StrictModel
from axquant.schema.cuda import CudaPackManifest, CudaQuantizationPlan
from axquant.schema.dflash2_evidence import Sha256
from axquant.serde import file_sha256, load_model, read_data, stable_sha256

Token = Annotated[StrictInt, Field(ge=0, le=2**32 - 1)]
Tokens = Annotated[list[Token], Field(min_length=1)]
Positive = Annotated[StrictInt, Field(gt=0)]
Seconds = Annotated[float, Field(gt=0, strict=True)]
Revision = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
ModelId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")]
Target = Literal["bf16", "baseline", "candidate"]
Mode = Literal["replay", "direct", "speculative"]
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


class Study(StrictModel):
    schema_version: Literal["axquant.tendem-study.v1"] = "axquant.tendem-study.v1"
    source_model_id: ModelId
    source_revision: Revision
    source_sha256: Sha256
    drafter_sha256: Sha256
    tap_layers: list[Token] = Field(min_length=1)
    preserved_layer: Token
    baseline_plan_sha256: Sha256
    candidate_plan_sha256: Sha256
    preserved_tensors: list[str] = Field(min_length=1)
    baseline_estimated_weight_bytes: Positive
    candidate_estimated_weight_bytes: Positive

    @model_validator(mode="after")
    def validate_arms(self) -> Study:
        if self.baseline_plan_sha256 == self.candidate_plan_sha256:
            raise ValueError("baseline and candidate plans must differ")
        if self.tap_layers != sorted(set(self.tap_layers)):
            raise ValueError("tap layers must be sorted and unique")
        return self


def _drafter_identity(drafter: Path) -> str:
    draft_files = sorted(
        p for p in drafter.rglob("*") if p.is_file() and p.suffix in {".json", ".safetensors"}
    )
    if not (drafter / "config.json").is_file() or not any(
        p.suffix == ".safetensors" for p in draft_files
    ):
        raise ValidationGateError("drafter needs a local config and Safetensors weights")
    return stable_sha256({p.relative_to(drafter).as_posix(): file_sha256(p) for p in draft_files})


def prepare_study(
    source: Path,
    drafter: Path,
    model_id: str,
    revision: str,
    tap_layers: list[int],
    layer: int,
) -> tuple[Study, CudaQuantizationPlan, CudaQuantizationPlan]:
    """Build a matched baseline and one BF16-preservation ablation."""
    baseline, arms = prepare_layer_studies(source, drafter, model_id, revision, tap_layers, [layer])
    study, candidate = arms[0]
    return study, baseline, candidate


def prepare_layer_studies(
    source: Path,
    drafter: Path,
    model_id: str,
    revision: str,
    tap_layers: list[int],
    layers: list[int],
) -> tuple[CudaQuantizationPlan, list[tuple[Study, CudaQuantizationPlan]]]:
    """Prepare matched ablations using one baseline and one drafter identity."""
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValidationGateError("study requires an immutable 40-hex source revision")
    source_config = read_data(source / "config.json")
    if not isinstance(source_config, dict):
        raise ValidationGateError("source config must be a JSON object")
    text_config = source_config.get("text_config", source_config)
    layer_count = text_config.get("num_hidden_layers") if isinstance(text_config, dict) else None
    if (
        type(layer_count) is not int
        or not tap_layers
        or not layers
        or any(not 0 <= index < layer_count for index in [*layers, *tap_layers])
    ):
        raise ValidationGateError("preserved layer and tap layers must be inside the target")
    if tap_layers != sorted(set(tap_layers)):
        raise ValidationGateError("tap layers must be sorted and unique")
    if len(set(layers)) != len(layers):
        raise ValidationGateError("preserved layers must be unique")

    planner = prepare_cuda_nvfp4(
        source, model_id=model_id, revision=revision, allow_unmeasured=True
    )
    baseline = planner.plan()
    if any(item.dtype != "BF16" for item in baseline.allocations if item.method == "nvfp4"):
        raise ValidationGateError("the CUDA pilot requires BF16 source weights")
    drafter_sha256 = _drafter_identity(drafter)
    return baseline, [
        _prepare_layer(planner, model_id, revision, tap_layers, layer, baseline, drafter_sha256)
        for layer in layers
    ]


def _prepare_layer(
    planner: CudaNvfp4Planner,
    model_id: str,
    revision: str,
    tap_layers: list[int],
    layer: int,
    baseline: CudaQuantizationPlan,
    drafter_sha256: str,
) -> tuple[Study, CudaQuantizationPlan]:
    keep = [
        item.tensor_name
        for item in baseline.allocations
        if item.method == "nvfp4"
        and (match := _LAYER.search(item.tensor_name)) is not None
        and int(match[1]) == layer
    ]
    if not keep:
        raise ValidationGateError("selected layer has no eligible NVFP4 allocations")
    candidate = planner.plan(keep)
    preserved = []
    for before, after in zip(baseline.allocations, candidate.allocations, strict=True):
        if before == after:
            continue
        matches_layer = (match := _LAYER.search(before.tensor_name)) and int(match[1]) == layer
        unchanged_layout = before.model_dump(exclude={"method", "reason", "scale_group"}) == (
            after.model_dump(exclude={"method", "reason", "scale_group"})
        )
        if not (
            matches_layer
            and unchanged_layout
            and before.method == "nvfp4"
            and after.method == "preserve"
        ):
            raise ValidationGateError("candidate changed allocations outside the selected ablation")
        preserved.append(after.tensor_name)
    if set(keep) != set(preserved):
        raise ValidationGateError("candidate did not preserve the full selected layer")
    study = Study(
        source_model_id=model_id,
        source_revision=revision,
        source_sha256=stable_sha256([item.model_dump() for item in baseline.source_files]),
        drafter_sha256=drafter_sha256,
        tap_layers=tap_layers,
        preserved_layer=layer,
        baseline_plan_sha256=stable_sha256(baseline),
        candidate_plan_sha256=stable_sha256(candidate),
        preserved_tensors=preserved,
        baseline_estimated_weight_bytes=baseline.estimated_weight_bytes,
        candidate_estimated_weight_bytes=candidate.estimated_weight_bytes,
    )
    return study, candidate


class Capture(StrictModel):
    schema_version: Literal["axquant.tendem-capture.v1"] = "axquant.tendem-capture.v1"
    mode: Mode
    target: Target
    study_sha256: Sha256
    target_sha256: Sha256
    plan_sha256: Sha256 | None = None
    drafter_sha256: Sha256 | None = None
    regime_sha256: Sha256
    workload_sha256: Sha256
    data_sha256: Sha256


class ReplayAnchor(StrictModel):
    prefix: Tokens
    continuation: Tokens


class ReplayRow(StrictModel):
    prefix_sha256: Sha256
    logits: list[float] = Field(min_length=1)
    taps: dict[int, Annotated[list[float], Field(min_length=1)]]
    draft_paths: list[Tokens]


class Request(StrictModel):
    prompt_sha256: Sha256
    wall_s: Seconds
    output_ids: Tokens
    spec_verify_ct: Positive | None


class ServingPass(StrictModel):
    concurrency: Positive
    repeat: Annotated[StrictInt, Field(ge=0)]
    output_tokens: Positive
    wall_s: Seconds
    rows: list[Request] = Field(min_length=1)


def _prompt_ids(path: Path) -> list[list[int]]:
    return TypeAdapter(Annotated[list[Tokens], Field(min_length=1)]).validate_python(
        read_data(path)
    )


def _generate(
    prompt: list[int], port: int, timeout: float, length: int, speculative: bool
) -> Request:
    payload = {
        "input_ids": prompt,
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": length,
            "ignore_eos": True,
        },
    }
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    started = time.perf_counter()
    try:
        connection.request(
            "POST", "/generate", json.dumps(payload), {"Content-Type": "application/json"}
        )
        response = connection.getresponse()
        if response.status != 200:
            raise ValidationGateError(f"SGLang /generate returned HTTP {response.status}")
        result = json.loads(response.read())
    finally:
        connection.close()
    elapsed = time.perf_counter() - started
    if not isinstance(result, dict) or not isinstance(meta := result.get("meta_info"), dict):
        raise ValidationGateError("SGLang returned malformed generation metadata")
    finish = meta.get("finish_reason")
    if not isinstance(finish, dict) or finish.get("type") != "length":
        raise ValidationGateError("SGLang did not finish at the fixed generation length")
    verifies = meta.get("spec_verify_ct")
    if not speculative and verifies == 0:
        verifies = None
    row = Request(
        prompt_sha256=stable_sha256(prompt),
        wall_s=elapsed,
        output_ids=result.get("output_ids"),
        spec_verify_ct=verifies,
    )
    if len(row.output_ids) != length or (row.spec_verify_ct is not None) != speculative:
        raise ValidationGateError(
            "SGLang output length or verification counters do not match the lane"
        )
    return row


def collect_serving(
    prompts: Path,
    *,
    port: int,
    timeout: float,
    length: int,
    concurrency: int,
    repeats: int,
    warmups: int,
    speculative: bool,
) -> list[ServingPass]:
    """Collect SGLang requests from a separately launched loopback server."""
    if not 1 <= port <= 65535 or min(length, concurrency, repeats, warmups) < 1:
        raise ValidationGateError(
            "port, output length, concurrency, repeats and warmups must be valid"
        )
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValidationGateError("request timeout must be finite and positive")
    prompt_ids = _prompt_ids(prompts)
    if concurrency > len(prompt_ids):
        raise ValidationGateError("concurrency exceeds the number of prompts")

    def generate(prompt: list[int]) -> Request:
        return _generate(prompt, port, timeout, length, speculative)

    passes = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        for repeat in range(-warmups, repeats):
            started = time.perf_counter()
            rows = list(pool.map(generate, prompt_ids))
            elapsed = time.perf_counter() - started
            if repeat >= 0:
                passes.append(
                    ServingPass(
                        concurrency=concurrency,
                        repeat=repeat,
                        output_tokens=length * len(rows),
                        wall_s=elapsed,
                        rows=rows,
                    )
                )
    return passes


def _expected_plan(study: Study, target: Target) -> str | None:
    return {
        "bf16": None,
        "baseline": study.baseline_plan_sha256,
        "candidate": study.candidate_plan_sha256,
    }[target]


def bind_capture(
    study: Study,
    *,
    target: Target,
    target_dir: Path,
    mode: Mode,
    capture_dir: Path,
    regime: Path,
    workload: Path,
    drafter: Path | None,
) -> Capture:
    """Verify local artifacts and bind operator-captured replay or serving data."""
    plan_digest = _expected_plan(study, target)
    if target == "bf16":
        source = plan_cuda_nvfp4(
            target_dir,
            model_id=study.source_model_id,
            revision=study.source_revision,
            allow_unmeasured=True,
        )
        target_digest = stable_sha256([item.model_dump() for item in source.source_files])
        if target_digest != study.source_sha256:
            raise ValidationGateError("BF16 target does not match the prepared source")
    else:
        manifest_path = artifact_member_path(target_dir, MANIFEST_NAME)
        manifest_digest = file_sha256(manifest_path)
        manifest = load_model(manifest_path, CudaPackManifest)
        plan_path = artifact_member_path(target_dir, PLAN_NAME)
        plan = load_model(plan_path, CudaQuantizationPlan)
        if not (stable_sha256(plan) == manifest.plan_sha256 == plan_digest):
            raise ValidationGateError("CUDA pack plan does not match the prepared target arm")
        if set(manifest.quantized_tensors) != {
            item.tensor_name for item in plan.allocations if item.method == "nvfp4"
        }:
            raise ValidationGateError("CUDA pack tensor list does not match its plan")
        members = {member.path for member in manifest.files}
        if not {"config.json", "model.safetensors.index.json", PLAN_NAME} <= members or not any(
            name.endswith(".safetensors") for name in members
        ):
            raise ValidationGateError("CUDA pack manifest is missing required members")
        files = {
            path.relative_to(target_dir.resolve()).as_posix()
            for path in artifact_tree_files(target_dir)
        }
        if files != members | {MANIFEST_NAME}:
            raise ValidationGateError("CUDA pack contains an unbound or missing member")
        for member in manifest.files:
            path = artifact_member_path(target_dir, member.path)
            if path.stat().st_size != member.size_bytes or file_sha256(path) != member.sha256:
                raise ValidationGateError("CUDA pack member does not match its manifest")
        if file_sha256(manifest_path) != manifest_digest:
            raise ValidationGateError("CUDA pack manifest changed while binding capture")
        target_digest = manifest_digest

    if (mode == "direct") != (drafter is None):
        raise ValidationGateError("replay and speculative captures require the fixed drafter")
    draft_digest = _drafter_identity(drafter) if drafter is not None else None
    if draft_digest is not None and draft_digest != study.drafter_sha256:
        raise ValidationGateError("capture used a different drafter")
    return Capture(
        mode=mode,
        target=target,
        study_sha256=stable_sha256(study),
        target_sha256=target_digest,
        plan_sha256=plan_digest,
        drafter_sha256=draft_digest,
        regime_sha256=file_sha256(regime),
        workload_sha256=stable_sha256(read_data(workload)),
        data_sha256=file_sha256(_data_file(capture_dir, mode)),
    )


def _data_file(directory: Path, mode: Mode) -> Path:
    return directory / ("rows.jsonl" if mode == "replay" else "passes.json")


def _capture(directory: Path, study: Study, mode: Mode) -> tuple[Capture, Path]:
    capture = load_model(directory / "capture.json", Capture)
    if capture.mode != mode or capture.study_sha256 != stable_sha256(study):
        raise ValidationGateError("capture mode or study digest does not match")
    if capture.plan_sha256 != _expected_plan(study, capture.target):
        raise ValidationGateError("capture plan does not match the target arm")
    if capture.target == "bf16" and capture.target_sha256 != study.source_sha256:
        raise ValidationGateError("BF16 capture does not match the source digest")
    expected_draft = None if mode == "direct" else study.drafter_sha256
    if capture.drafter_sha256 != expected_draft:
        raise ValidationGateError("capture used a different drafter")
    return capture, _data_file(directory, mode)


def _match_regime(*captures: Capture) -> None:
    if len({(item.regime_sha256, item.workload_sha256) for item in captures}) != 1:
        raise ValidationGateError("captures must share the regime and workload")


def _replay_rows(path: Path, expected_digest: str) -> Iterator[ReplayRow]:
    digest = hashlib.sha256()
    with path.open("rb") as raw:
        for line in raw:
            digest.update(line)
            yield ReplayRow.model_validate_json(line)
    if digest.hexdigest() != expected_digest:
        raise ValidationGateError("capture data digest does not match")


def _rms_delta(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValidationGateError("replay vector dimensions differ")
    return math.hypot(*(a - b for a, b in zip(left, right, strict=True))) / math.sqrt(len(left))


def _covered_prefix(row: ReplayRow, continuation: list[int]) -> int:
    def matched(path: list[int]) -> int:
        return next(
            (i for i, (a, b) in enumerate(zip(path, continuation, strict=False)) if a != b),
            min(len(path), len(continuation)),
        )

    return max(map(matched, row.draft_paths), default=0)


def replay_report(study: Study, workload: Path, reference: Path, candidate: Path) -> dict[str, Any]:
    a, left = _capture(reference, study, "replay")
    b, right = _capture(candidate, study, "replay")
    _match_regime(a, b)
    workload_data = read_data(workload)
    if a.workload_sha256 != stable_sha256(workload_data):
        raise ValidationGateError("replay workload digest does not match")
    anchors = TypeAdapter(list[ReplayAnchor]).validate_python(workload_data)
    if a.target_sha256 == b.target_sha256 or a.target not in {"bf16", "baseline"}:
        raise ValidationGateError("replay needs distinct target snapshots and a reference arm")
    if b.target == "bf16" or a.target == b.target:
        raise ValidationGateError("replay needs a distinct quantized comparison arm")

    seen: set[str] = set()
    logits_rms: list[float] = []
    tap_rms: dict[int, list[float]] = {tap: [] for tap in study.tap_layers}
    reference_coverage: list[int] = []
    candidate_coverage: list[int] = []
    top1_matches = 0
    for anchor, x, y in zip(
        anchors, _replay_rows(left, a.data_sha256), _replay_rows(right, b.data_sha256), strict=True
    ):
        prefix = stable_sha256(anchor.prefix)
        if x.prefix_sha256 != prefix or y.prefix_sha256 != prefix:
            raise ValidationGateError("replay rows must match the frozen prefix sequence")
        if x.prefix_sha256 in seen:
            raise ValidationGateError("duplicate replay prefix")
        seen.add(x.prefix_sha256)
        if x.taps.keys() != tap_rms.keys() or y.taps.keys() != tap_rms.keys():
            raise ValidationGateError("replay must cover the declared feature taps")
        logits_rms.append(_rms_delta(x.logits, y.logits))
        top1_matches += x.logits.index(max(x.logits)) == y.logits.index(max(y.logits))
        for tap, results in tap_rms.items():
            results.append(_rms_delta(x.taps[tap], y.taps[tap]))
        reference_coverage.append(_covered_prefix(x, anchor.continuation))
        candidate_coverage.append(_covered_prefix(y, anchor.continuation))
    if not seen:
        raise ValidationGateError("replay has no matched prefixes")
    return {
        "schema_version": "axquant.tendem-replay-report.v1",
        "scope": "offline_replay_proxy",
        "reference": a.model_dump(mode="json"),
        "candidate": b.model_dump(mode="json"),
        "prefixes": len(seen),
        "mean_target_logit_rms": statistics.fmean(logits_rms),
        "target_top1_agreement": top1_matches / len(seen),
        "mean_tap_rms": {str(tap): statistics.fmean(values) for tap, values in tap_rms.items()},
        "mean_reference_oracle_path_coverage": statistics.fmean(reference_coverage),
        "mean_candidate_oracle_path_coverage": statistics.fmean(candidate_coverage),
    }


def _passes(path: Path, capture: Capture) -> dict[tuple[int, int], ServingPass]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != capture.data_sha256:
        raise ValidationGateError("capture data digest does not match")
    speculative = capture.mode == "speculative"
    entries = json.loads(raw)
    if not isinstance(entries, list) or not entries:
        raise ValidationGateError("serving capture needs at least one pass")
    runs = {}
    for entry in entries:
        # Tendem also emits derived metrics. Recalculate from the underlying rows.
        keys = ("concurrency", "repeat", "wall_s", "output_tokens", "rows")
        if not isinstance(entry, dict) or any(key not in entry for key in keys):
            raise ValidationGateError("serving pass is missing required fields")
        run = ServingPass.model_validate({key: entry[key] for key in keys})
        key = (run.concurrency, run.repeat)
        if key in runs or run.output_tokens != sum(len(r.output_ids) for r in run.rows):
            raise ValidationGateError("duplicate serving pass or inconsistent output token count")
        if any(
            (row.spec_verify_ct is not None) != speculative
            or (row.spec_verify_ct or 0) > len(row.output_ids)
            or row.wall_s > run.wall_s
            for row in run.rows
        ):
            raise ValidationGateError("serving request counters or timings are inconsistent")
        runs[key] = run
    return runs


def _matched_serving_runs(
    prompt_ids: list[list[int]], items: list[tuple[Capture, Path]]
) -> list[dict[tuple[int, int], ServingPass]]:
    prompt_digests = [stable_sha256(prompt) for prompt in prompt_ids]
    _match_regime(*(capture for capture, _ in items))
    if items[0][0].workload_sha256 != stable_sha256(prompt_ids):
        raise ValidationGateError("serving prompt digest does not match")
    runs = [_passes(path, capture) for capture, path in items]
    if any(run.keys() != runs[0].keys() for run in runs[1:]):
        raise ValidationGateError("serving passes must match by concurrency and repeat")
    lengths: set[int] = set()
    for lane in runs:
        for run in lane.values():
            if [row.prompt_sha256 for row in run.rows] != prompt_digests:
                raise ValidationGateError("serving rows must match the frozen prompt sequence")
            lengths.update(len(row.output_ids) for row in run.rows)
    if len(lengths) != 1:
        raise ValidationGateError("all serving lanes need the same fixed generation length")
    return runs


def serving_preflight(
    study: Study, prompts: Path, direct_dir: Path, speculative_dir: Path
) -> dict[str, Any]:
    """Compare outputs within and between routes for one bound target."""
    items = [_capture(direct_dir, study, "direct"), _capture(speculative_dir, study, "speculative")]
    direct, speculative = (capture for capture, _ in items)
    if (
        direct.target not in ("baseline", "candidate")
        or direct.target != speculative.target
        or direct.target_sha256 != speculative.target_sha256
    ):
        raise ValidationGateError("preflight needs one target and its own direct control")
    direct_runs, speculative_runs = _matched_serving_runs(_prompt_ids(prompts), items)
    return {
        "schema_version": "axquant.tendem-serving-preflight.v1",
        "target": direct.target,
        "captures": [capture.model_dump(mode="json") for capture, _ in items],
        **_repeat_diagnostics(direct_runs, speculative_runs),
    }


def _repeat_diagnostics(
    direct: dict[tuple[int, int], ServingPass],
    speculative: dict[tuple[int, int], ServingPass],
) -> dict[str, Any]:
    def differing_requests(first: ServingPass, second: ServingPass) -> list[dict[str, int]]:
        differences = []
        for index, (left, right) in enumerate(zip(first.rows, second.rows, strict=True)):
            if left.output_ids != right.output_ids:
                offset = next(
                    offset
                    for offset, (a, b) in enumerate(
                        zip(left.output_ids, right.output_ids, strict=True)
                    )
                    if a != b
                )
                differences.append({"prompt_index": index, "first_differing_token": offset})
        return differences

    first_by_concurrency: dict[int, int] = {}
    series = []
    for key in sorted(direct):
        concurrency, repeat = key
        first = (concurrency, first_by_concurrency.setdefault(concurrency, repeat))
        series.append(
            {
                "concurrency": concurrency,
                "repeat": repeat,
                "reference_repeat": first[1],
                "requests": len(direct[key].rows),
                "output_tokens_per_request": len(direct[key].rows[0].output_ids),
                "direct_drift": differing_requests(direct[first], direct[key]),
                "speculative_drift": differing_requests(speculative[first], speculative[key]),
                "direct_vs_speculative": differing_requests(direct[key], speculative[key]),
            }
        )
    repeated = min(Counter(concurrency for concurrency, _ in direct).values()) >= 2
    return {
        "eligible": repeated
        and not any(
            row["direct_drift"] or row["speculative_drift"] or row["direct_vs_speculative"]
            for row in series
        ),
        "repeated": repeated,
        "passes": series,
    }


def serving_report(study: Study, prompts: Path, captures: list[Path]) -> dict[str, Any]:
    """Compare standard NVFP4 and one ablation, each with its own direct control."""
    report, _ = serving_comparison(study, prompts, captures)
    return report


def serving_comparison(
    study: Study, prompts: Path, captures: list[Path]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the serving report and repeat diagnostics for both arms."""
    prompt_ids = _prompt_ids(prompts)
    modes: tuple[Mode, ...] = ("direct", "speculative", "direct", "speculative")
    items = [_capture(path, study, mode) for path, mode in zip(captures, modes, strict=True)]
    reference, ref_spec, candidate, cand_spec = (item[0] for item in items)
    if (
        (reference.target, ref_spec.target, candidate.target, cand_spec.target)
        != ("baseline", "baseline", "candidate", "candidate")
        or reference.target_sha256 != ref_spec.target_sha256
        or candidate.target_sha256 != cand_spec.target_sha256
        or reference.target_sha256 == candidate.target_sha256
    ):
        raise ValidationGateError(
            "serving needs a distinct target and its own direct control per arm"
        )
    runs = _matched_serving_runs(prompt_ids, items)

    def summarize(direct: ServingPass, spec: ServingPass) -> dict[str, Any]:
        latencies = sorted(row.wall_s for row in spec.rows)
        verifies = sum(row.spec_verify_ct or 0 for row in spec.rows)
        return {
            "direct_output_tokens_per_second": direct.output_tokens / direct.wall_s,
            "speculative_output_tokens_per_second": spec.output_tokens / spec.wall_s,
            "emitted_tokens_per_verify": spec.output_tokens / verifies,
            "speculative_p95_request_seconds": latencies[math.ceil(0.95 * len(latencies)) - 1],
            "exact_matches": sum(
                a.output_ids == b.output_ids for a, b in zip(direct.rows, spec.rows, strict=True)
            ),
        }

    series = []
    for concurrency, repeat in sorted(runs[0]):
        matched = [run[(concurrency, repeat)] for run in runs]
        baseline = summarize(matched[0], matched[1])
        candidate_metrics = summarize(matched[2], matched[3])
        baseline_speedup = (
            baseline["speculative_output_tokens_per_second"]
            / baseline["direct_output_tokens_per_second"]
        )
        candidate_speedup = (
            candidate_metrics["speculative_output_tokens_per_second"]
            / candidate_metrics["direct_output_tokens_per_second"]
        )
        series.append(
            {
                "concurrency": concurrency,
                "repeat": repeat,
                "requests": len(prompt_ids),
                "output_tokens_per_request": len(matched[0].rows[0].output_ids),
                "baseline": baseline,
                "candidate": candidate_metrics,
                "speculative_speedup_ratio_of_ratios": candidate_speedup / baseline_speedup,
            }
        )
    report = {
        "schema_version": "axquant.tendem-serving-report.v1",
        "scope": "serving_development_evidence",
        "captures": [capture.model_dump(mode="json") for capture, _ in items],
        "passes": series,
    }
    diagnostics = {
        "baseline": _repeat_diagnostics(runs[0], runs[1]),
        "candidate": _repeat_diagnostics(runs[2], runs[3]),
    }
    return report, diagnostics
