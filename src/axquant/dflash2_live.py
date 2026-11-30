"""Drive isolated loopback AX Engine sessions for route evidence."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Any
from uuid import uuid4

from pydantic import Field, StrictInt

from axquant.dflash2_evidence import (
    _drafter_identity,
    _verify_pack_files,
    assemble_dflash2_route,
    compare_dflash2_routes,
)
from axquant.dflash2_target import DECLARATION_NAME, require_publication_declaration
from axquant.errors import ValidationGateError
from axquant.schema._base import StrictModel
from axquant.schema.dflash2 import Dflash2DrafterPin
from axquant.schema.dflash2_evidence import (
    Arm,
    PromptClass,
    RouteCapture,
    RouteObservation,
    RouteRegime,
    RouteSuite,
    RouteWindow,
)
from axquant.schema.loading import load_artifact_manifest
from axquant.serde import file_sha256, stable_sha256, write_data

_MODEL = "axq-route-evidence"
_SWITCHES = {
    "AX_MLX_ROUTE_EVIDENCE": "1",
    "AX_MLX_BATCHED_DECODE": "0",
    "AX_MLX_DFLASH2_COHORT": "1",
    "AX_ENGINE_PREFIX_REUSE_DISABLED": "1",
    "AX_MLX_PREFIX_CACHE_DISK_DISABLED": "1",
    "AX_MLX_MTP_RELAXED_TARGET_VERIFY": "1",
    "AX_MLX_MTP_LINEAR_PROJECTED_REPLAY": "1",
}
_METRIC = re.compile(
    r"^ax_engine_speculative_(draft|accepted)_tokens_total"
    r'\{draft_source="dflash2"\}\s+([0-9]+)$',
    re.MULTILINE,
)
_MLX_FILES = ("libmlx.dylib", "libjaccl.dylib", "mlx.metallib")


class CapturePrompt(StrictModel):
    prompt_class: PromptClass
    input_tokens: list[Annotated[StrictInt, Field(ge=0, le=2**32 - 1)]] = Field(min_length=1)


@dataclass(frozen=True)
class LiveCaptureConfig:
    server: Path
    mlx_lib: Path
    mlx_version: str
    engine_commit: str
    drafter: Path
    host_id: str
    suite_id: str
    concurrency: int
    max_new_tokens: int
    repetitions: int
    timeout: int
    smoke: bool = False


@dataclass(frozen=True)
class _Target:
    directory: Path
    manifest_sha256: str
    declaration_sha256: str
    model_id: str
    revision: str
    format_lane: str
    drafter: Dflash2DrafterPin
    mtp_present: bool


def _load_target(pack: Path) -> _Target:
    pack = pack.absolute()
    manifest_path = pack / "axquant_manifest.json"
    declaration_path = pack / DECLARATION_NAME
    manifest_sha256 = file_sha256(manifest_path)
    declaration_sha256 = file_sha256(declaration_path)
    declaration = require_publication_declaration(pack)
    if (
        declaration is None
        or declaration.status != "target"
        or declaration.source_model_id is None
        or declaration.source_revision is None
        or declaration.drafter is None
    ):
        raise ValidationGateError("live capture requires a declared DFlash2 target")
    manifest = load_artifact_manifest(manifest_path)
    _verify_pack_files(pack, manifest)
    return _Target(
        pack,
        manifest_sha256,
        declaration_sha256,
        declaration.source_model_id,
        declaration.source_revision,
        declaration.format_lane,
        declaration.drafter,
        manifest.mtp_present,
    )


def _token_digest(tokens: list[int]) -> str:
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValidationGateError(f"AX Engine did not report {label}")
    return value


def _count(value: object, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValidationGateError(f"AX Engine did not report a valid {label}")
    return value


def _request(port: int, path: str, timeout: int, payload: dict[str, Any] | None = None) -> bytes:
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if payload is None:
            connection.request("GET", path)
        else:
            connection.request(
                "POST", path, json.dumps(payload), {"Content-Type": "application/json"}
            )
        response = connection.getresponse()
        if response.status != 200:
            raise ValidationGateError(f"AX Engine returned HTTP {response.status} for {path}")
        return response.read()
    finally:
        connection.close()


def _metrics(port: int, timeout: int, *, fresh: bool = False) -> tuple[int, int]:
    raw = _request(port, "/metrics", timeout).decode()
    pairs = _METRIC.findall(raw)
    counts = {key: int(value) for key, value in pairs}
    if not pairs and fresh:
        return 0, 0
    if len(pairs) != 2 or counts.keys() != {"draft", "accepted"}:
        raise ValidationGateError("AX Engine did not report the two process DFlash2 counters")
    return counts["draft"], counts["accepted"]


def _environment(config: LiveCaptureConfig, home: Path, arm: Arm) -> dict[str, str]:
    env = {key: os.environ[key] for key in ("TMPDIR", "LANG") if key in os.environ}
    env.update(_SWITCHES)
    env.update(
        PATH="/usr/bin:/bin",
        HOME=str(home),
        HF_HOME=str(home),
        HF_HUB_OFFLINE="1",
        DYLD_LIBRARY_PATH=str(config.mlx_lib.resolve()),
        AX_MLX_DFLASH2="1" if arm == "dflash2" else "0",
    )
    if arm == "dflash2":
        env["AX_MLX_DFLASH2_DIR"] = str(config.drafter.resolve())
    return env


@contextmanager
def _server(config: LiveCaptureConfig, target: _Target, arm: Arm) -> Iterator[int]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = int(listener.getsockname()[1])
    policy = {"direct": "disabled", "mtp": "required", "dflash2": "auto"}[arm]
    command = [
        str(config.server.resolve()),
        "--mlx",
        "--model-id",
        _MODEL,
        "--mlx-model-artifacts-dir",
        str(target.directory),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--api-key",
        "",
        "--max-concurrent-requests",
        str(config.concurrency),
        "--mlx-mtp-policy",
        policy,
        "--mlx-mtp-disable-ngram-stacking",
    ]
    if arm != "dflash2":
        command.append("--disable-ngram-acceleration")
    with TemporaryDirectory(prefix="axq-route-home-") as home:
        process = subprocess.Popen(
            command,
            env=_environment(config, Path(home), arm),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
        )
        try:
            deadline = time.monotonic() + config.timeout
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    health = _object(json.loads(_request(port, "/health", 2)), "health")
                    if health.get("status") == "ok":
                        break
                except (OSError, HTTPException, ValidationGateError):
                    time.sleep(0.25)
            else:
                raise ValidationGateError(
                    f"the isolated AX Engine {arm} server did not become ready"
                )
            yield port
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def _observe(
    config: LiveCaptureConfig, port: int, window: int, prompt: CapturePrompt
) -> tuple[int, RouteObservation]:
    response = _object(
        json.loads(
            _request(
                port,
                "/v1/generate",
                config.timeout,
                {
                    "model": _MODEL,
                    "input_tokens": prompt.input_tokens,
                    "max_output_tokens": config.max_new_tokens,
                    "sampling": {
                        "temperature": 0,
                        "top_p": 1,
                        "top_k": 0,
                        "seed": 0,
                        "ignore_eos": True,
                    },
                },
            )
        ),
        "generation result",
    )
    if response.get("status") != "finished" or response.get("finish_reason") != "max_output_tokens":
        raise ValidationGateError("AX Engine did not finish the fixed-length request")
    if response.get("prompt_tokens") != prompt.input_tokens:
        raise ValidationGateError("AX Engine used different prompt token IDs")
    tokens = response.get("output_tokens")
    if (
        not isinstance(tokens, list)
        or len(tokens) != config.max_new_tokens
        or any(type(token) is not int or token < 0 or token > 2**32 - 1 for token in tokens)
    ):
        raise ValidationGateError("AX Engine did not emit the requested token budget")
    route = _object(response.get("route"), "request route")
    decisions = _object(route.get("crossover_decisions"), "request-owned counters")
    performance = _object(response.get("performance"), "decode timing")
    handoff_mtp = _count(decisions.get("axq_route_handoff_mtp"), "MTP handoff count")
    handoff_direct = _count(decisions.get("axq_route_handoff_direct"), "direct handoff count")
    return _count(response.get("request_id"), "request ID"), RouteObservation(
        window=window,
        prompt_sha256=_token_digest(prompt.input_tokens),
        prompt_class=prompt.prompt_class,
        output_sha256=_token_digest(tokens),
        emitted_tokens=len(tokens),
        decode_tokens=_count(performance.get("generation_token_count"), "decode token count"),
        decode_microseconds=_count(performance.get("generation_time_us"), "decode duration"),
        decode_rounds=_count(decisions.get("axq_route_decode_rounds"), "request decode rounds"),
        dflash2_rounds=_count(decisions.get("axq_route_dflash2_rounds"), "request DFlash2 rounds"),
        dflash2_drafted=_count(
            decisions.get("ax_mtp_draft_source_dflash2_tokens"), "DFlash2 proposals"
        ),
        dflash2_accepted=_count(
            decisions.get("ax_mtp_accepted_source_dflash2_tokens"), "DFlash2 accepts"
        ),
        mtp_drafted=_count(decisions.get("axq_route_mtp_drafted"), "native MTP proposals"),
        mtp_accepted=_count(decisions.get("axq_route_mtp_accepted"), "native MTP accepts"),
        handoffs={"mtp": handoff_mtp, "direct": handoff_direct},
        declines={
            key.removeprefix("axq_route_decline_"): _count(value, "decline count")
            for key, value in decisions.items()
            if key.startswith("axq_route_decline_")
        },
    )


def _window(
    config: LiveCaptureConfig,
    target: _Target,
    prompts: list[CapturePrompt],
    arm: Arm,
    repetition: int,
    ordinal: int,
) -> tuple[RouteWindow, list[RouteObservation], str | None]:
    with _server(config, target, arm) as port:
        info = _object(json.loads(_request(port, "/v1/runtime", config.timeout)), "runtime")
        if info.get("model_id") != _MODEL:
            raise ValidationGateError("the loopback server did not load the requested model")
        runtime = _object(info.get("runtime"), "native runtime")
        model = _object(runtime.get("mlx_model"), "native model")
        identity = model.get("drafter_identity")
        if arm == "dflash2":
            if identity not in {
                _drafter_identity(target.drafter, "Mxfp4"),
                _drafter_identity(target.drafter, "Bf16"),
            }:
                raise ValidationGateError("AX Engine did not load the admitted DFlash2 drafter")
        elif identity is not None:
            raise ValidationGateError("a control arm attached a DFlash2 drafter")
        before = _metrics(port, config.timeout, fresh=True)
        with ThreadPoolExecutor(max_workers=config.concurrency) as workers:
            futures = [
                workers.submit(_observe, config, port, ordinal, prompt) for prompt in prompts
            ]
            observations = [future.result() for future in futures]
        after = _metrics(port, config.timeout)
    if len({request for request, _ in observations}) != len(prompts):
        raise ValidationGateError("duplicate request ID in the isolated window")
    rows = [row for _, row in observations]
    totals = sum(row.dflash2_drafted for row in rows), sum(row.dflash2_accepted for row in rows)
    if totals != (after[0] - before[0], after[1] - before[1]):
        raise ValidationGateError("DFlash2 process counters disagree with request-owned totals")
    if arm != "dflash2" and totals[0]:
        raise ValidationGateError("DFlash2 ran in a control window")
    if arm == "direct" and any(row.mtp_drafted for row in rows):
        raise ValidationGateError("native MTP ran in a direct window")
    if arm == "mtp" and not any(row.mtp_drafted for row in rows):
        raise ValidationGateError("the native MTP control did not propose any drafts")
    return (
        RouteWindow(
            ordinal=ordinal,
            repetition=repetition,
            arm=arm,
            process_dflash2_drafted=totals[0],
            process_dflash2_accepted=totals[1],
        ),
        rows,
        identity if isinstance(identity, str) else None,
    )


def _regime(config: LiveCaptureConfig) -> RouteRegime:
    def command(*args: str, env: dict[str, str] | None = None) -> str:
        return subprocess.check_output(
            args,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
            env=env,
        ).strip()

    binary_version = command(
        str(config.server.resolve()),
        "--version",
        env={"DYLD_LIBRARY_PATH": str(config.mlx_lib.resolve())},
    )
    if not binary_version.startswith("ax-engine-server "):
        raise ValidationGateError("expected an AX Engine server executable")
    return RouteRegime(
        engine_version=binary_version.removeprefix("ax-engine-server "),
        engine_commit=config.engine_commit,
        engine_binary_sha256=file_sha256(config.server),
        mlx_version=config.mlx_version,
        mlx_build_sha256=stable_sha256(
            {name: file_sha256(config.mlx_lib / name) for name in _MLX_FILES}
        ),
        host_id=config.host_id,
        chip=command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"),
        memory_bytes=int(command("/usr/sbin/sysctl", "-n", "hw.memsize")),
        macos=platform.mac_ver()[0],
        concurrency=config.concurrency,
        switches=_SWITCHES,
    )


def capture_dflash2_live(
    config: LiveCaptureConfig,
    *,
    pack: Path,
    corpus: Path,
    output: Path,
    predecessor_pack: Path | None = None,
) -> None:
    """Collect one regime and atomically deliver transcript-free evidence."""
    if platform.system() != "Darwin":
        raise ValidationGateError("live AX Engine capture requires macOS")
    if config.timeout <= 0:
        raise ValidationGateError("timeout must be positive")
    packs = {"candidate": pack}
    if predecessor_pack is not None:
        if config.smoke:
            raise ValidationGateError("smoke mode measures one pack")
        packs["predecessor"] = predecessor_pack
    if output.exists() or any(output.resolve().is_relative_to(p.resolve()) for p in packs.values()):
        raise ValidationGateError("output must be a new directory outside the packs")
    with corpus.open("rb") as source:
        prompts = [CapturePrompt.model_validate_json(line) for line in source]
    prompt_set = {_token_digest(prompt.input_tokens): prompt.prompt_class for prompt in prompts}
    counts = dict(Counter(prompt_set.values()))
    if len(prompt_set) != len(prompts) or set(counts) != {"code", "math", "chat"}:
        raise ValidationGateError("corpus must contain distinct code, math and chat prompts")
    if config.smoke:
        if len(prompts) > 8 or config.repetitions != 1 or not 8 <= config.max_new_tokens <= 64:
            raise ValidationGateError(
                "smoke mode requires one repetition, at most eight prompts and 8-64 tokens"
            )
    elif config.repetitions < 5:
        raise ValidationGateError("at least five complete repetitions are required")
    suite_data = dict(
        suite_id=config.suite_id,
        prompt_set_sha256=stable_sha256(prompt_set),
        max_new_tokens=config.max_new_tokens,
        greedy=True,
        prefix_reuse_disabled=True,
        prompts_per_class=counts,
    )
    if not config.smoke:
        RouteSuite.model_validate(suite_data)
    regime = _regime(config)
    targets = {key: _load_target(path) for key, path in packs.items()}
    first = targets["candidate"]
    if "predecessor" in targets:
        old = targets["predecessor"]
        if old.manifest_sha256 == first.manifest_sha256 or (
            old.model_id,
            old.revision,
            old.format_lane,
            old.drafter,
            old.mtp_present,
        ) != (first.model_id, first.revision, first.format_lane, first.drafter, first.mtp_present):
            raise ValidationGateError(
                "paired capture requires distinct revisions of the same target"
            )
    if (
        file_sha256(config.drafter / "config.json") != first.drafter.config_sha256
        or file_sha256(config.drafter / "model.safetensors") != first.drafter.weights_sha256
    ):
        raise ValidationGateError("local drafter files do not match the pack declaration")
    arms: list[Arm] = ["direct", "dflash2"]
    if first.mtp_present:
        arms.append("mtp")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".axq-route-", dir=output.parent) as staging:
        staged = Path(staging) / "result"
        staged.mkdir()
        _collect(config, targets, prompts, arms, regime, suite_data, staged)
        if output.exists():
            raise ValidationGateError("output appeared while the capture was running")
        staged.rename(output)


def _collect(
    config: LiveCaptureConfig,
    targets: dict[str, _Target],
    prompts: list[CapturePrompt],
    arms: list[Arm],
    regime: RouteRegime,
    suite: dict[str, Any],
    output: Path,
) -> None:
    session_id = hashlib.sha256(uuid4().bytes).hexdigest()
    windows: dict[str, list[RouteWindow]] = {key: [] for key in targets}
    identities: dict[str, str] = {}
    raw_files = {key: (output / key / "requests.jsonl") for key in targets}
    for raw in raw_files.values():
        raw.parent.mkdir()
    ordinal = 0
    for repetition in range(1, config.repetitions + 1):
        start = (repetition - 1) % len(arms)
        order = list(targets) if repetition % 2 else list(reversed(targets))
        for arm in arms[start:] + arms[:start]:
            for key in order:
                window, rows, identity = _window(
                    config, targets[key], prompts, arm, repetition, ordinal
                )
                ordinal += 1
                windows[key].append(window)
                if identity is not None and identities.setdefault(key, identity) != identity:
                    raise ValidationGateError("AX Engine drafter identity changed between windows")
                with raw_files[key].open("a") as stream:
                    for row in rows:
                        stream.write(row.model_dump_json() + "\n")

    if _regime(config) != regime:
        raise ValidationGateError("the server or MLX build changed during capture")
    measurements = {}
    for key, target in targets.items():
        raw = raw_files[key]
        if sum(window.process_dflash2_drafted for window in windows[key]) == 0:
            raise ValidationGateError("no DFlash2 proposals were observed")
        identity = identities.get(key)
        if identity is None:
            raise ValidationGateError("no DFlash2 drafter identity was reported")
        description = dict(
            session_id=session_id,
            target_artifact_manifest_sha256=target.manifest_sha256,
            target_declaration_sha256=target.declaration_sha256,
            raw_records_sha256=file_sha256(raw),
            drafter_identity=identity,
            drafter_precision=identity.rsplit("=", 1)[-1],
            regime=regime.model_dump(mode="json"),
            suite=suite,
            windows=[window.model_dump(mode="json") for window in windows[key]],
        )
        if config.smoke:
            if _load_target(target.directory) != target:
                raise ValidationGateError("the target changed during capture")
            write_data(raw.parent / "smoke.json", {"scope": "development_smoke", **description})
        else:
            capture_path = raw.parent / "capture.json"
            write_data(capture_path, RouteCapture.model_validate(description))
            measurement = assemble_dflash2_route(target.directory, capture_path, raw)
            measurements[key] = measurement
            write_data(raw.parent / "route-evidence.json", measurement.evidence)
    if "predecessor" in measurements:
        write_data(
            output / "comparison.json",
            compare_dflash2_routes(measurements["predecessor"], measurements["candidate"]),
        )
