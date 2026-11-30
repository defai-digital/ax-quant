"""Assemble DF-2 captures and compare same-session runs for DF-3 review."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import median, quantiles
from typing import Any, Literal, TypedDict

from axquant.artifact_paths import artifact_member_path, artifact_tree_files
from axquant.dflash2_target import DECLARATION_NAME, require_publication_declaration
from axquant.errors import ValidationGateError
from axquant.schema.artifacts import ArtifactManifest
from axquant.schema.dflash2 import Dflash2DrafterPin
from axquant.schema.dflash2_evidence import (
    Arm,
    PromptClass,
    RouteCapture,
    RouteClassMetrics,
    RouteObservation,
    RouteTotals,
    RouteWindow,
    SpeculativeRouteEvidence,
)
from axquant.schema.loading import load_artifact_manifest
from axquant.serde import file_sha256, stable_sha256

_CLASSES: tuple[PromptClass, ...] = ("code", "math", "chat")


@dataclass(frozen=True)
class RouteMeasurement:
    evidence: SpeculativeRouteEvidence
    rows: dict[tuple[int, Arm, str], RouteObservation]


def _drafter_identity(pin: Dflash2DrafterPin, precision: str) -> str:
    return (
        f"{pin.repo}@{pin.revision};config_sha256={pin.config_sha256};"
        f"weights_sha256={pin.weights_sha256};precision={precision}"
    )


def _validate_windows(capture: RouteCapture, *, mtp: bool) -> dict[int, RouteWindow]:
    expected: set[Arm] = {"direct", "dflash2", "mtp"} if mtp else {"direct", "dflash2"}
    windows: dict[int, RouteWindow] = {}
    orders: dict[int, list[Arm]] = defaultdict(list)
    last_ordinal, last_rep = -1, 0
    for window in capture.windows:
        if window.ordinal <= last_ordinal or window.repetition < last_rep:
            raise ValidationGateError("capture windows must be chronological and unique")
        windows[window.ordinal] = window
        orders[window.repetition].append(window.arm)
        last_ordinal, last_rep = window.ordinal, window.repetition
    if list(orders) != list(range(1, last_rep + 1)) or last_rep < 5:
        raise ValidationGateError("at least five consecutive repetitions are required")
    if any(len(order) != len(expected) or set(order) != expected for order in orders.values()):
        raise ValidationGateError("each repetition must contain precisely the required arms")
    for arm in expected:
        positions = Counter(order.index(arm) for order in orders.values())
        counts = [positions[index] for index in range(len(expected))]
        if max(counts) - min(counts) > 1:
            raise ValidationGateError("balance arm positions across repetitions")
    return windows


def _read_rows(
    path: Path, capture: RouteCapture, windows: dict[int, RouteWindow]
) -> dict[tuple[int, Arm, str], RouteObservation]:
    digest = hashlib.sha256()
    indexed: dict[int, dict[str, RouteObservation]] = {ordinal: {} for ordinal in windows}
    with path.open("rb") as raw:
        for line in raw:
            digest.update(line)
            row = RouteObservation.model_validate_json(line)
            if row.window not in indexed:
                raise ValidationGateError("request references an undeclared measurement window")
            by_prompt = indexed[row.window]
            if row.prompt_sha256 in by_prompt:
                raise ValidationGateError("duplicate request for a prompt in one window")
            if row.emitted_tokens > capture.suite.max_new_tokens:
                raise ValidationGateError("request emitted more tokens than the suite budget")
            by_prompt[row.prompt_sha256] = row
    if digest.hexdigest() != capture.raw_records_sha256:
        raise ValidationGateError("raw record SHA-256 does not match the capture")

    first = next(iter(indexed.values()))
    cohort = {prompt: row.prompt_class for prompt, row in first.items()}
    if stable_sha256(dict(cohort)) != capture.suite.prompt_set_sha256:
        raise ValidationGateError("recorded prompt set does not match the suite digest")
    declared_counts = capture.suite.prompts_per_class
    if set(declared_counts) != set(_CLASSES) or Counter(cohort.values()) != declared_counts:
        raise ValidationGateError("prompt counts do not match the declared classes")

    rows: dict[tuple[int, Arm, str], RouteObservation] = {}
    for ordinal, by_prompt in indexed.items():
        window = windows[ordinal]
        if {key: row.prompt_class for key, row in by_prompt.items()} != cohort:
            raise ValidationGateError("every arm must cover the same prompts and classes")
        drafted = sum(row.dflash2_drafted for row in by_prompt.values())
        accepted = sum(row.dflash2_accepted for row in by_prompt.values())
        if (drafted, accepted) != (window.process_dflash2_drafted, window.process_dflash2_accepted):
            raise ValidationGateError(f"DFlash2 process counters disagree in window {ordinal}")
        if window.arm != "dflash2" and drafted:
            raise ValidationGateError(f"DFlash2 ran in a control window {ordinal}")
        if window.arm == "direct" and any(row.mtp_drafted for row in by_prompt.values()):
            raise ValidationGateError(f"native MTP ran in a direct window {ordinal}")
        if window.arm == "mtp" and not any(row.mtp_drafted for row in by_prompt.values()):
            raise ValidationGateError(f"no native MTP proposals in window {ordinal}")
        rows.update({(window.repetition, window.arm, key): row for key, row in by_prompt.items()})
    return rows


def _tps(row: RouteObservation) -> float:
    return 1_000_000 * row.decode_tokens / row.decode_microseconds


def _class_metrics(
    rows: dict[tuple[int, Arm, str], RouteObservation],
) -> tuple[dict[PromptClass, RouteClassMetrics], RouteTotals]:
    metrics: dict[PromptClass, RouteClassMetrics] = {}
    total_rounds = total_dflash2_rounds = 0
    handoffs: Counter[Literal["mtp", "direct"]] = Counter()
    declines: Counter[str] = Counter()
    for prompt_class in _CLASSES:
        selected = {key: row for key, row in rows.items() if row.prompt_class == prompt_class}
        draft = [row for (_, arm, _), row in selected.items() if arm == "dflash2"]
        rounds = sum(row.dflash2_rounds for row in draft)
        proposed = sum(row.dflash2_drafted for row in draft)
        accepted = sum(row.dflash2_accepted for row in draft)
        if not rounds or not proposed:
            raise ValidationGateError(f"no observed DFlash2 rounds for {prompt_class}")
        for row in draft:
            handoffs.update(row.handoffs)
            declines.update(row.declines)
        total_rounds += sum(row.decode_rounds for row in draft)
        total_dflash2_rounds += rounds
        times = [_tps(row) for row in draft]
        q1, _, q3 = quantiles(times, n=4, method="inclusive")
        direct = [_tps(row) for (_, arm, _), row in selected.items() if arm == "direct"]
        mtp = [_tps(row) for (_, arm, _), row in selected.items() if arm == "mtp"]
        greedy_matches = sum(
            row.output_sha256 == selected[repeat, "direct", prompt].output_sha256
            for (repeat, arm, prompt), row in selected.items()
            if arm == "dflash2"
        )
        metrics[prompt_class] = RouteClassMetrics(
            dflash2_acceptance=accepted / proposed,
            accepted_per_round=accepted / rounds,
            decode_tps_median=median(times),
            decode_tps_iqr=q3 - q1,
            direct_tps_median=median(direct),
            mtp_tps_median=median(mtp) if mtp else None,
            greedy_match_rate=greedy_matches / len(times),
        )
    return metrics, RouteTotals(
        dflash2_rounds=total_dflash2_rounds,
        decode_rounds=total_rounds,
        dflash2_round_share=total_dflash2_rounds / total_rounds,
        handoffs=dict(handoffs),
        declines=dict(declines),
    )


def _verify_pack_files(pack: Path, manifest: ArtifactManifest) -> None:
    if pack.is_symlink():
        raise ValidationGateError("the target pack root is a symlink")
    pack = pack.resolve()
    seen: set[str] = set()
    for item in manifest.files:
        path = artifact_member_path(pack, item.path)
        name = path.relative_to(pack).as_posix()
        if name in seen:
            raise ValidationGateError("target manifest repeats a file")
        seen.add(name)
        if path.stat().st_size != item.size_bytes or file_sha256(path) != item.sha256:
            raise ValidationGateError("target manifest file bytes changed")
    if "config.json" not in seen:
        raise ValidationGateError("target manifest does not bind config.json")
    physical = {
        path.relative_to(pack).as_posix()
        for path in artifact_tree_files(pack)
        if path.suffix.lower() == ".safetensors"
    }
    if not physical or physical != {name for name in seen if name.lower().endswith(".safetensors")}:
        raise ValidationGateError("target manifest does not cover every Safetensors file")


def assemble_dflash2_route(pack: Path, capture_path: Path, raw: Path) -> RouteMeasurement:
    """Check normalized, request-owned observations and produce DF-2 development evidence."""
    capture = RouteCapture.model_validate_json(capture_path.read_bytes())
    manifest_path = pack / "axquant_manifest.json"
    declaration_path = pack / DECLARATION_NAME
    if capture.target_artifact_manifest_sha256 != file_sha256(manifest_path):
        raise ValidationGateError("capture does not bind the target manifest")
    if capture.target_declaration_sha256 != file_sha256(declaration_path):
        raise ValidationGateError("capture does not bind the target declaration")
    declaration = require_publication_declaration(pack)
    if (
        declaration is None
        or declaration.status != "target"
        or declaration.source_model_id is None
        or declaration.source_revision is None
        or declaration.drafter is None
    ):
        raise ValidationGateError("route evidence requires an admitted DFlash2 target")
    if capture.drafter_identity != _drafter_identity(
        declaration.drafter, capture.drafter_precision
    ):
        raise ValidationGateError("observed drafter identity does not match the admitted pin")
    manifest = load_artifact_manifest(manifest_path)
    _verify_pack_files(pack, manifest)
    windows = _validate_windows(capture, mtp=manifest.mtp_present)
    rows = _read_rows(raw, capture, windows)
    per_class, routing = _class_metrics(rows)
    evidence = SpeculativeRouteEvidence(
        **capture.model_dump(),
        target_source_model_id=declaration.source_model_id,
        source_revision=declaration.source_revision,
        format_lane=declaration.format_lane,
        drafter=declaration.drafter,
        repetitions=max(window.repetition for window in windows.values()),
        per_class=per_class,
        routing=routing,
    )
    return RouteMeasurement(evidence, rows)


def _paired_order(old: SpeculativeRouteEvidence, new: SpeculativeRouteEvidence) -> None:
    sequence = sorted(
        [(window.ordinal, window.repetition, window.arm, False) for window in old.windows]
        + [(window.ordinal, window.repetition, window.arm, True) for window in new.windows]
    )
    if len({row[0] for row in sequence}) != len(sequence):
        raise ValidationGateError("paired captures reuse a window ordinal")
    orientation = set()
    for first, second in zip(sequence[::2], sequence[1::2], strict=True):
        if first[1:3] != second[1:3] or first[3] == second[3]:
            raise ValidationGateError("candidate and predecessor windows must be interleaved")
        orientation.add(first[3])
    if len(orientation) != 2:
        raise ValidationGateError("paired capture order must put each revision first at least once")


class _PairedRatio(TypedDict):
    ratio: float
    ci95_lower: float | None
    ci95_upper: float | None


def _ratio(pairs: list[tuple[float, float]], metric: str) -> _PairedRatio | None:
    if not pairs:
        return None

    def statistic(sample: list[tuple[float, float]]) -> float | None:
        old, new = zip(*sample, strict=True)
        denominator = median(old)
        return median(new) / denominator if denominator > 0 else None

    point = statistic(pairs)
    if point is None:
        return None
    rng = Random(metric)
    samples: list[float] = []
    for _ in range(2000):
        sample = statistic(rng.choices(pairs, k=len(pairs)))
        if sample is None:
            return {"ratio": point, "ci95_lower": None, "ci95_upper": None}
        samples.append(sample)
    lower, *_, upper = quantiles(samples, n=40, method="inclusive")
    return {"ratio": point, "ci95_lower": lower, "ci95_upper": upper}


def _prompt_metrics(measurement: RouteMeasurement, prompt: str) -> tuple[dict[str, float], bool]:
    values: dict[str, list[float]] = defaultdict(list)
    matched = True
    accepted = rounds = 0
    for repetition in range(1, measurement.evidence.repetitions + 1):
        row = measurement.rows[repetition, "dflash2", prompt]
        values["dflash2_decode_tps"].append(_tps(row))
        accepted += row.dflash2_accepted
        rounds += row.dflash2_rounds
        mtp = measurement.rows.get((repetition, "mtp", prompt))
        if mtp is not None:
            values["mtp_decode_tps"].append(_tps(mtp))
        matched &= row.output_sha256 == measurement.rows[repetition, "direct", prompt].output_sha256
    medians = {name: median(samples) for name, samples in values.items()}
    if rounds:
        medians["accepted_per_round"] = accepted / rounds
    return medians, matched


def compare_dflash2_routes(
    predecessor: RouteMeasurement, candidate: RouteMeasurement
) -> dict[str, Any]:
    """Score paired same-session repeats against the proposed DF-3 criteria for review."""
    old, new = predecessor.evidence, candidate.evidence
    for field in (
        "session_id",
        "regime",
        "suite",
        "target_source_model_id",
        "source_revision",
        "format_lane",
        "drafter_identity",
        "repetitions",
    ):
        if getattr(old, field) != getattr(new, field):
            raise ValidationGateError(f"paired captures differ in {field}")
    if old.target_artifact_manifest_sha256 == new.target_artifact_manifest_sha256:
        raise ValidationGateError("paired captures must use distinct pack manifests")
    if predecessor.rows.keys() != candidate.rows.keys():
        raise ValidationGateError("paired captures do not cover the same repetitions and arms")
    _paired_order(old, new)
    classes: dict[str, Any] = {}
    warnings: list[str] = []
    for category in _CLASSES:
        ratios: dict[str, list[tuple[float, float]]] = defaultdict(list)
        old_mismatches = new_mismatches = missing_rounds = 0
        for repeat, arm, prompt in sorted(predecessor.rows):
            if repeat != 1 or arm != "dflash2":
                continue
            if predecessor.rows[repeat, arm, prompt].prompt_class != category:
                continue
            before, old_matches = _prompt_metrics(predecessor, prompt)
            after, new_matches = _prompt_metrics(candidate, prompt)
            old_mismatches += not old_matches
            new_mismatches += not new_matches
            names = before.keys() & after.keys()
            missing_rounds += "accepted_per_round" not in names
            for name in sorted(names):
                ratios[name].append((before[name], after[name]))
        if missing_rounds:
            warnings.append(f"{category}: {missing_rounds} prompts lack paired DFlash2 rounds")
        scores = {name: _ratio(pairs, f"{category}:{name}") for name, pairs in ratios.items()}
        for name, score in scores.items():
            if score is None:
                warnings.append(f"{category}: {name} has an undefined baseline ratio")
            elif (upper := score["ci95_upper"]) is None:
                warnings.append(f"{category}: {name} has an undefined bootstrap interval")
            elif score["ratio"] < 0.97 and upper < 1.0:
                warnings.append(f"{category}: {name} crossed the proposed regression threshold")
        if new_mismatches - old_mismatches > 2:
            warnings.append(f"{category}: more than two additional greedy-mismatching prompts")
        classes[category] = {
            "ratios": scores,
            "predecessor_mismatching_prompts": old_mismatches,
            "candidate_mismatching_prompts": new_mismatches,
        }
    return {
        "scope": "development_comparison",
        "release_decision": "review_required",
        "session_id": old.session_id,
        "concurrency": old.regime.concurrency,
        "max_new_tokens": old.suite.max_new_tokens,
        "predecessor_manifest_sha256": old.target_artifact_manifest_sha256,
        "candidate_manifest_sha256": new.target_artifact_manifest_sha256,
        "predecessor_raw_sha256": old.raw_records_sha256,
        "candidate_raw_sha256": new.raw_records_sha256,
        "per_class": classes,
        "findings": warnings,
    }
