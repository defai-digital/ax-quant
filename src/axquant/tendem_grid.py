"""Pre-register and rank fixed-drafter CUDA layer ablations."""

from __future__ import annotations

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Annotated, Any, Literal

from pydantic import Field

from axquant.errors import ValidationGateError
from axquant.schema._base import StrictModel
from axquant.schema.dflash2_evidence import Sha256
from axquant.serde import file_sha256, load_model, stable_sha256, write_data
from axquant.tendem_sensitivity import (
    Capture,
    Positive,
    Seconds,
    Study,
    _prompt_ids,
    prepare_layer_studies,
    serving_comparison,
)


class GridGates(StrictModel):
    concurrency: Positive
    output_tokens: Positive
    repeats: Annotated[int, Field(ge=3, strict=True)]
    min_relative_throughput_gain: Annotated[float, Field(gt=0, strict=True)]
    max_p95_seconds: Seconds
    max_peak_vram_bytes: Positive
    quality_noninferiority_margin: Annotated[float, Field(ge=0, lt=1, strict=True)]


class Grid(StrictModel):
    schema_version: Literal["axquant.tendem-grid.v1"] = "axquant.tendem-grid.v1"
    studies: dict[Annotated[str, Field(pattern=r"^(0|[1-9][0-9]{0,9})$")], Sha256] = Field(
        min_length=2
    )
    gates: GridGates
    workload_sha256: Sha256
    regime_sha256: Sha256
    quality_protocol_sha256: Sha256


class GridAssessment(StrictModel):
    """Operator-supplied measurements for one candidate's serving and quality runs."""

    schema_version: Literal["axquant.tendem-grid-assessment.v1"] = (
        "axquant.tendem-grid-assessment.v1"
    )
    speculative_capture_sha256: Sha256
    quality_protocol_sha256: Sha256
    bf16_source_sha256: Sha256
    peak_vram_bytes: Positive
    quality_lower_bound_delta: Annotated[float, Field(ge=-1, le=1, strict=True)]


def prepare_grid(
    *,
    source: Path,
    drafter: Path,
    model_id: str,
    revision: str,
    tap_layers: list[int],
    layers: list[int],
    gates: GridGates,
    prompts: Path,
    regime: Path,
    quality_protocol: Path,
    output: Path,
) -> None:
    output = output.resolve()
    if output.exists() or any(output.is_relative_to(path.resolve()) for path in (source, drafter)):
        raise ValidationGateError("grid output must be a new directory outside the inputs")
    if len(layers) < 2 or len(set(layers)) != len(layers):
        raise ValidationGateError("grid needs at least two distinct layers")
    frozen = {
        "workload_sha256": stable_sha256(_prompt_ids(prompts)),
        "regime_sha256": file_sha256(regime),
        "quality_protocol_sha256": file_sha256(quality_protocol),
    }
    baseline, arms = prepare_layer_studies(
        source, drafter, model_id, revision, tap_layers, sorted(layers)
    )
    grid = Grid(
        studies={str(study.preserved_layer): stable_sha256(study) for study, _ in arms},
        gates=gates,
        **frozen,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".axq-tendem-grid-") as temporary:
        stage = Path(temporary) / "grid"
        write_data(stage / "grid.json", grid)
        write_data(stage / "baseline-plan.json", baseline)
        for study, plan in arms:
            arm = stage / f"layer-{study.preserved_layer}"
            write_data(arm / "study.json", study)
            write_data(arm / "candidate-plan.json", plan)
        stage.rename(output)


def rank_grid(directory: Path, prompts: Path) -> dict[str, Any]:
    """Rank a complete grid by median paired speculative throughput gain."""
    grid = load_model(directory / "grid.json", Grid)
    if stable_sha256(_prompt_ids(prompts)) != grid.workload_sha256:
        raise ValidationGateError("grid prompts differ from the registered workload")
    gates = grid.gates
    candidates = []
    common = None
    for layer_key in sorted(grid.studies, key=int):
        layer = int(layer_key)
        arm = directory / f"layer-{layer}"
        study = load_model(arm / "study.json", Study)
        if stable_sha256(study) != grid.studies[layer_key] or study.preserved_layer != layer:
            raise ValidationGateError("study does not match the registered grid arm")
        report, diagnostics = serving_comparison(
            study,
            prompts,
            [
                arm / "captures" / name
                for name in (
                    "baseline-direct",
                    "baseline-spec",
                    "candidate-direct",
                    "candidate-spec",
                )
            ],
        )
        baseline = Capture.model_validate(report["captures"][0])
        speculative = Capture.model_validate(report["captures"][3])
        identity = (
            study.source_model_id,
            study.source_revision,
            study.source_sha256,
            study.drafter_sha256,
            tuple(study.tap_layers),
            baseline.target_sha256,
            baseline.plan_sha256,
        )
        if common is None:
            common = identity
        if identity != common or speculative.regime_sha256 != grid.regime_sha256:
            raise ValidationGateError(
                "grid arms must share the baseline, source, drafter and regime"
            )
        runs = report["passes"]
        if [(run["concurrency"], run["repeat"]) for run in runs] != [
            (gates.concurrency, index) for index in range(gates.repeats)
        ] or any(run["output_tokens_per_request"] != gates.output_tokens for run in runs):
            raise ValidationGateError("serving passes differ from the registered trial settings")
        assessment = load_model(arm / "assessment.json", GridAssessment)
        if (
            assessment.speculative_capture_sha256 != stable_sha256(speculative)
            or assessment.bf16_source_sha256 != study.source_sha256
            or assessment.quality_protocol_sha256 != grid.quality_protocol_sha256
        ):
            raise ValidationGateError("assessment does not match the candidate or quality protocol")
        gain = median(
            run["candidate"]["speculative_output_tokens_per_second"]
            / run["baseline"]["speculative_output_tokens_per_second"]
            - 1
            for run in runs
        )
        p95 = max(run["candidate"]["speculative_p95_request_seconds"] for run in runs)
        failures = [
            label
            for passed, label in (
                (
                    all(
                        run[route]["exact_matches"] == run["requests"]
                        for run in runs
                        for route in ("baseline", "candidate")
                    ),
                    "exact_direct_output",
                ),
                (
                    not any(
                        row["direct_drift"] or row["speculative_drift"]
                        for arm_diagnostics in diagnostics.values()
                        for row in arm_diagnostics["passes"]
                    ),
                    "repeat_stability",
                ),
                (gain >= gates.min_relative_throughput_gain, "throughput"),
                (p95 <= gates.max_p95_seconds, "p95"),
                (assessment.peak_vram_bytes <= gates.max_peak_vram_bytes, "vram"),
                (
                    assessment.quality_lower_bound_delta >= -gates.quality_noninferiority_margin,
                    "quality",
                ),
            )
            if not passed
        ]
        candidates.append(
            {
                "layer": layer,
                "assessment_sha256": stable_sha256(assessment),
                "serving_report_sha256": stable_sha256(report),
                "median_relative_throughput_gain": gain,
                "worst_pass_p95_seconds": p95,
                "peak_vram_bytes": assessment.peak_vram_bytes,
                "quality_lower_bound_delta": assessment.quality_lower_bound_delta,
                "failed_gates": failures,
            }
        )
    candidates.sort(
        key=lambda row: (
            bool(row["failed_gates"]),
            -row["median_relative_throughput_gain"],
            row["layer"],
        )
    )
    return {
        "schema_version": "axquant.tendem-grid-ranking.v1",
        "scope": "development_search_evidence",
        "grid_sha256": stable_sha256(grid),
        "candidates": candidates,
        "shortlisted_layer": candidates[0]["layer"] if not candidates[0]["failed_gates"] else None,
    }
