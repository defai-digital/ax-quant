"""Development evidence for a DFlash2 measurement regime."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BeforeValidator, Field, StrictInt, model_validator

from axquant.schema._base import StrictModel, utc_now
from axquant.schema.dflash2 import Dflash2DrafterPin

Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Label = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")]
Count = Annotated[StrictInt, Field(ge=0, le=2**63 - 1)]
Positive = Annotated[StrictInt, Field(gt=0, le=2**63 - 1)]
Arm = Literal["direct", "mtp", "dflash2"]
PromptClass = Literal["code", "math", "chat"]
Precision = Literal["Mxfp4", "Bf16"]
Rate = Annotated[float, Field(ge=0, le=1)]


def _require_integer(value: object) -> int:
    if type(value) is not int:
        raise ValueError("expected an integer")
    return value


class RouteRegime(StrictModel):
    engine_version: Label
    engine_commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    engine_binary_sha256: Sha256
    mlx_version: Label
    mlx_build_sha256: Sha256
    host_id: Label
    chip: Annotated[str, Field(pattern=r"^Apple M[2-9]( (Pro|Max|Ultra))?$")]
    memory_bytes: Positive
    macos: Label
    concurrency: Annotated[Literal[1, 4], BeforeValidator(_require_integer)]
    switches: dict[
        Annotated[str, Field(pattern=r"^AX_(MLX|ENGINE)_[A-Z0-9_]+$")],
        Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.,+-]{0,95}$")],
    ] = Field(default_factory=dict)


class RouteSuite(StrictModel):
    suite_id: Label
    prompt_set_sha256: Sha256
    max_new_tokens: Annotated[Literal[256, 512], BeforeValidator(_require_integer)]
    greedy: Literal[True]
    prefix_reuse_disabled: Literal[True]
    prompts_per_class: dict[PromptClass, Annotated[StrictInt, Field(ge=16)]]


class RouteWindow(StrictModel):
    ordinal: Count
    repetition: Positive
    arm: Arm
    process_dflash2_drafted: Count
    process_dflash2_accepted: Count


class RouteCapture(StrictModel):
    """Operator capture description for one pack and one fixed regime."""

    session_id: Sha256
    target_artifact_manifest_sha256: Sha256
    target_declaration_sha256: Sha256
    raw_records_sha256: Sha256
    drafter_identity: Annotated[str, Field(max_length=320)]
    drafter_precision: Precision
    regime: RouteRegime
    suite: RouteSuite
    windows: list[RouteWindow] = Field(min_length=10)


class RouteObservation(StrictModel):
    """One completed request. Digest inputs and outputs before serialization."""

    window: Count
    prompt_sha256: Sha256
    prompt_class: PromptClass
    output_sha256: Sha256
    emitted_tokens: Positive
    decode_tokens: Positive
    decode_microseconds: Positive
    decode_rounds: Positive
    dflash2_rounds: Count
    dflash2_drafted: Count
    dflash2_accepted: Count
    mtp_drafted: Count
    mtp_accepted: Count
    handoffs: dict[Literal["mtp", "direct"], Count] = Field(default_factory=dict)
    declines: dict[Label, Count] = Field(default_factory=dict)

    @model_validator(mode="after")
    def counters_are_consistent(self) -> RouteObservation:
        if self.decode_tokens > self.emitted_tokens or self.decode_rounds > self.decode_tokens:
            raise ValueError("decode counters exceed the emitted token count")
        if self.dflash2_rounds > min(self.decode_rounds, self.dflash2_drafted):
            raise ValueError("DFlash2 rounds exceed decode rounds or drafts")
        if bool(self.dflash2_rounds) != bool(self.dflash2_drafted):
            raise ValueError("DFlash2 rounds and drafts must be present together")
        if self.mtp_accepted > self.mtp_drafted:
            raise ValueError("native MTP accepted drafts exceed proposals")
        if self.dflash2_accepted > self.dflash2_drafted:
            raise ValueError("DFlash2 accepted drafts exceed proposals")
        if self.dflash2_accepted + self.mtp_accepted > self.decode_tokens:
            raise ValueError("accepted drafts exceed decode tokens")
        if sum(self.handoffs.values()) > self.dflash2_rounds:
            raise ValueError("handoffs exceed DFlash2 rounds")
        return self


class RouteClassMetrics(StrictModel):
    dflash2_acceptance: Rate
    accepted_per_round: Annotated[float, Field(ge=0)]
    decode_tps_median: Annotated[float, Field(gt=0)]
    decode_tps_iqr: Annotated[float, Field(ge=0)]
    direct_tps_median: Annotated[float, Field(gt=0)]
    mtp_tps_median: Annotated[float, Field(gt=0)] | None = None
    greedy_match_rate: Rate


class RouteTotals(StrictModel):
    dflash2_rounds: Positive
    decode_rounds: Positive
    dflash2_round_share: Annotated[float, Field(gt=0, le=1)]
    handoffs: dict[Literal["mtp", "direct"], Count]
    declines: dict[Label, Count]


class SpeculativeRouteEvidence(RouteCapture):
    schema_version: Literal["axquant.speculative_route_evidence.v1"] = (
        "axquant.speculative_route_evidence.v1"
    )
    evidence_kind: Literal["development"] = "development"
    route: Literal["dflash2"] = "dflash2"
    target_source_model_id: str
    source_revision: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    format_lane: Label
    drafter: Dflash2DrafterPin
    repetitions: Annotated[StrictInt, Field(ge=5)]
    per_class: dict[PromptClass, RouteClassMetrics]
    routing: RouteTotals
    created_at: datetime = Field(default_factory=utc_now)
