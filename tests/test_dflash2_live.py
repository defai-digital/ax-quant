"""Verify that live route capture requires request-local data and keeps only digests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from axquant import dflash2_live as live
from axquant.errors import ValidationGateError


def _settings() -> live.LiveCaptureConfig:
    return live.LiveCaptureConfig(
        server=Path("/runtime/bin/ax-engine-server"),
        mlx_lib=Path("/runtime/lib"),
        mlx_version="0.32.4",
        engine_commit="f" * 40,
        drafter=Path("/drafter"),
        host_id="fixture",
        suite_id="fixture",
        concurrency=4,
        max_new_tokens=8,
        repetitions=1,
        timeout=20,
        smoke=True,
    )


def _response() -> dict[str, Any]:
    return {
        "request_id": 1,
        "prompt_tokens": [99, 97],
        "output_tokens": list(range(8)),
        "status": "finished",
        "finish_reason": "max_output_tokens",
        "performance": {"generation_token_count": 7, "generation_time_us": 300},
        "route": {
            "crossover_decisions": {
                "axq_route_decode_rounds": 4,
                "axq_route_dflash2_rounds": 2,
                "axq_route_mtp_drafted": 3,
                "axq_route_mtp_accepted": 1,
                "axq_route_handoff_mtp": 1,
                "axq_route_handoff_direct": 0,
                "axq_route_decline_parked-on-handoff": 1,
                "ax_mtp_draft_source_dflash2_tokens": 4,
                "ax_mtp_accepted_source_dflash2_tokens": 2,
                "ax_mlx_decode_steps": 99,
            }
        },
    }


def test_observation_keeps_request_owned_counts_and_digests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def reply(port: int, path: str, timeout: int, payload: dict[str, Any]) -> bytes:
        assert (port, path, timeout) == (9001, "/v1/generate", 20)
        assert payload["input_tokens"] == [99, 97]
        assert payload["sampling"] == {
            "temperature": 0,
            "top_p": 1,
            "top_k": 0,
            "seed": 0,
            "ignore_eos": True,
        }
        return json.dumps(_response()).encode()

    monkeypatch.setattr(live, "_request", reply)
    prompt = live.CapturePrompt(prompt_class="code", input_tokens=[99, 97])
    request, row = live._observe(_settings(), 9001, 0, prompt)
    assert request == 1
    assert row.decode_rounds == 4
    assert row.mtp_accepted == 1 and row.dflash2_accepted == 2
    assert row.handoffs == {"mtp": 1, "direct": 0}
    assert row.declines == {"parked-on-handoff": 1}
    assert row.output_sha256 == live._token_digest(list(range(8)))
    assert "input_tokens" not in row.model_dump() and "output_tokens" not in row.model_dump()


@pytest.mark.parametrize(
    ("missing", "message"),
    [
        ("axq_route_decode_rounds", "request decode rounds"),
        ("axq_route_mtp_drafted", "native MTP proposals"),
        ("axq_route_handoff_direct", "direct handoff count"),
    ],
)
def test_old_or_partial_telemetry_cannot_be_recorded(
    monkeypatch: pytest.MonkeyPatch, missing: str, message: str
) -> None:
    response = _response()
    response["route"]["crossover_decisions"].pop(missing)
    monkeypatch.setattr(live, "_request", lambda *_args: json.dumps(response).encode())
    prompt = live.CapturePrompt(prompt_class="code", input_tokens=[99, 97])
    with pytest.raises(ValidationGateError, match=message):
        live._observe(_settings(), 9001, 0, prompt)


def test_runtime_subprocess_does_not_inherit_credential_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "fixture-secret")
    monkeypatch.setenv("HTTP_PROXY", "http://fixture.invalid")
    env = live._environment(_settings(), Path("/temporary"), "direct")
    assert "HF_TOKEN" not in env and "HTTP_PROXY" not in env
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["AX_MLX_DFLASH2"] == "0"


def test_live_capture_rotates_arms_and_pairs_revisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    from axquant.schema.dflash2_evidence import RouteObservation, RouteRegime, RouteWindow
    from tests.test_dflash2_evidence import _pack

    pack, identity = _pack(tmp_path / "candidate", candidate=True)
    previous, _ = _pack(tmp_path / "predecessor", candidate=False)
    pin = live._load_target(pack).drafter
    drafter = tmp_path / "drafter"
    drafter.mkdir()
    (drafter / "config.json").write_text("fixture config")
    (drafter / "model.safetensors").write_text("fixture weights")
    config = replace(
        _settings(),
        drafter=drafter,
        smoke=False,
        max_new_tokens=256,
        repetitions=5,
    )
    regime = RouteRegime(
        engine_version="8.1.0",
        engine_commit="b" * 40,
        engine_binary_sha256="c" * 64,
        mlx_version="0.32.4",
        mlx_build_sha256="d" * 64,
        host_id="fixture",
        chip="Apple M4 Pro",
        memory_bytes=64 * 1024**3,
        macos="27.0",
        concurrency=4,
    )
    monkeypatch.setattr(live.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(live, "_regime", lambda _config: regime)
    from axquant.serde import file_sha256

    def hash_file(path: Path) -> str:
        if path == drafter / "config.json":
            return pin.config_sha256
        if path == drafter / "model.safetensors":
            return pin.weights_sha256
        return file_sha256(path)

    monkeypatch.setattr(live, "file_sha256", hash_file)
    corpus = tmp_path / "suite.jsonl"
    with corpus.open("w") as stream:
        for group, prompt_class in enumerate(("code", "math", "chat")):
            for index in range(16):
                stream.write(
                    json.dumps({"prompt_class": prompt_class, "input_tokens": [group, index]})
                    + "\n"
                )

    tested: list[tuple[str, str, int]] = []

    def window(
        settings: live.LiveCaptureConfig,
        target: live._Target,
        prompts: list[live.CapturePrompt],
        arm: live.Arm,
        repetition: int,
        ordinal: int,
    ) -> tuple[RouteWindow, list[RouteObservation], str | None]:
        tested.append((target.directory.name, arm, repetition))
        draft = arm == "dflash2"
        mtp = arm == "mtp"
        rows = [
            RouteObservation(
                window=ordinal,
                prompt_class=prompt.prompt_class,
                prompt_sha256=live._token_digest(prompt.input_tokens),
                output_sha256="e" * 64,
                emitted_tokens=settings.max_new_tokens,
                decode_tokens=settings.max_new_tokens - 1,
                decode_microseconds=100_000,
                decode_rounds=100,
                dflash2_rounds=30 if draft else 0,
                dflash2_drafted=90 if draft else 0,
                dflash2_accepted=75 if draft else 0,
                mtp_drafted=75 if mtp else 0,
                mtp_accepted=50 if mtp else 0,
            )
            for prompt in prompts
        ]
        return (
            RouteWindow(
                ordinal=ordinal,
                repetition=repetition,
                arm=arm,
                process_dflash2_drafted=sum(row.dflash2_drafted for row in rows),
                process_dflash2_accepted=sum(row.dflash2_accepted for row in rows),
            ),
            rows,
            identity if draft else None,
        )

    monkeypatch.setattr(live, "_window", window)
    out = tmp_path / "results"
    live.capture_dflash2_live(
        config, pack=pack, predecessor_pack=previous, corpus=corpus, output=out
    )
    assert len(tested) == 30
    assert tested[:4] == [
        ("candidate", "direct", 1),
        ("predecessor", "direct", 1),
        ("candidate", "dflash2", 1),
        ("predecessor", "dflash2", 1),
    ]
    assert tested[6:8] == [("predecessor", "dflash2", 2), ("candidate", "dflash2", 2)]
    result = json.loads((out / "comparison.json").read_text())
    assert result["findings"] == []
    for variant in ("candidate", "predecessor"):
        raw = (out / variant / "requests.jsonl").read_text()
        assert len(raw.splitlines()) == 720
        assert '"input_tokens"' not in raw and '"output_tokens"' not in raw
