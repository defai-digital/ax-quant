from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import pytest

from axquant.cuda import MANIFEST_NAME, PLAN_NAME
from axquant.errors import ValidationGateError
from axquant.schema.cuda import CudaFileDigest, CudaPackManifest, CudaQuantizationPlan
from axquant.serde import file_sha256, read_data, stable_sha256, write_data
from axquant.tendem_sensitivity import (
    Study,
    bind_capture,
    collect_serving,
    prepare_study,
    replay_report,
    serving_report,
)
from scripts import profile_tendem_sensitivity

MODEL = "Qwen/Qwen3"
REVISION = "a" * 40


def _bf16_shard(path: Path, names: list[str]) -> None:
    tensor_bytes = 8 * 32 * 2
    header = json.dumps(
        {
            name: {
                "dtype": "BF16",
                "shape": [8, 32],
                "data_offsets": [i * tensor_bytes, (i + 1) * tensor_bytes],
            }
            for i, name in enumerate(names)
        }
    ).encode()
    header += b" " * (-len(header) % 8)
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"\x80\x3f" * 256 * len(names))


@pytest.fixture
def inputs(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "bf16"
    draft = tmp_path / "drafter"
    source.mkdir()
    draft.mkdir()
    write_data(source / "config.json", {"model_type": "qwen3", "num_hidden_layers": 2})
    names = [
        f"model.layers.{layer}.{projection}.weight"
        for layer in range(2)
        for projection in ("self_attn.q_proj", "self_attn.k_proj", "mlp.down_proj")
    ]
    _bf16_shard(source / "model.safetensors", names)
    write_data(draft / "config.json", {})
    _bf16_shard(draft / "model.safetensors", ["weight"])
    return source, draft


def _fixture_pack(path: Path, plan: CudaQuantizationPlan) -> Path:
    write_data(path / PLAN_NAME, plan)
    write_data(path / "config.json", {})
    write_data(path / "model.safetensors.index.json", {})
    weights = path / "model.safetensors"
    weights.write_bytes(b"fixture")
    files = [
        CudaFileDigest(path=file.name, size_bytes=file.stat().st_size, sha256=file_sha256(file))
        for file in path.iterdir()
    ]
    write_data(
        path / MANIFEST_NAME,
        CudaPackManifest(
            backend="numpy-reference",
            plan_sha256=stable_sha256(plan),
            quantized_tensors=[
                item.tensor_name for item in plan.allocations if item.method == "nvfp4"
            ],
            files=files,
        ),
    )
    return path


def test_prepare_cli_creates_a_single_layer_ablation(
    tmp_path: Path, inputs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    source, drafter = inputs
    output = tmp_path / "study"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "profile_tendem_sensitivity.py",
            "prepare",
            "--source",
            str(source),
            "--drafter",
            str(drafter),
            "--model-id",
            MODEL,
            "--revision",
            REVISION,
            "--tap-layers",
            "1",
            "--preserve-layer",
            "0",
            "--allow-unmeasured",
            "--output",
            str(output),
        ],
    )
    assert profile_tendem_sensitivity.main() == 0
    study = read_data(output / "study.json")
    assert len(study["preserved_tensors"]) == 3
    assert all(".layers.0." in name for name in study["preserved_tensors"])
    assert study["baseline_estimated_weight_bytes"] < study["candidate_estimated_weight_bytes"]
    for arm in ("baseline", "candidate"):
        payload = CudaQuantizationPlan.model_validate(read_data(output / f"{arm}-plan.json"))
        assert study[f"{arm}_plan_sha256"] == stable_sha256(payload)
        assert all(
            item.method == "nvfp4"
            for item in payload.allocations
            if ".layers.1." in item.tensor_name
        )
    assert profile_tendem_sensitivity.main() == 2


@pytest.fixture
def study_inputs(tmp_path: Path, inputs: tuple[Path, Path]) -> tuple[Study, dict[str, Path]]:
    source, drafter = inputs
    study, baseline, candidate = prepare_study(source, drafter, MODEL, REVISION, [1], 0)
    paths = {
        "bf16": source,
        "drafter": drafter,
        "baseline": _fixture_pack(tmp_path / "baseline", baseline),
        "candidate": _fixture_pack(tmp_path / "candidate", candidate),
        "regime": tmp_path / "regime.json",
        "workload": tmp_path / "workload.json",
    }
    write_data(paths["regime"], {"runtime": "synthetic"})
    return study, paths


def _bind(study: Study, paths: dict[str, Path], where: Path, target: Any, mode: Any) -> None:
    settings = bind_capture(
        study,
        capture_dir=where,
        target_dir=paths[target],
        target=target,
        mode=mode,
        regime=paths["regime"],
        workload=paths["workload"],
        drafter=paths["drafter"] if mode != "direct" else None,
    )
    write_data(where / "capture.json", settings)


@pytest.mark.parametrize("problem", [None, "different_prefix", "tampered", "wrong_drafter"])
def test_replay_binds_fixed_anchors_and_scores_contiguous_draft_paths(
    tmp_path: Path, study_inputs: tuple[Study, dict[str, Path]], problem: str | None
) -> None:
    study, paths = study_inputs
    prefix = [1, 2]
    write_data(paths["workload"], [{"prefix": prefix, "continuation": [3, 4, 5]}])
    ref, test = tmp_path / "replay-bf16", tmp_path / "replay-candidate"
    for directory, target, logits, taps, proposals in (
        (ref, "bf16", [2.0, 0.0], [1.0, 1.0], [[3, 1, 5], [2, 4]]),
        (test, "candidate", [0.0, 2.0], [2.0, 2.0], [[3, 4, 1], [1, 2, 5]]),
    ):
        directory.mkdir()
        data = dict(
            prefix_sha256=stable_sha256(
                [2, 1] if directory == test and problem == "different_prefix" else prefix
            ),
            logits=logits,
            taps={"1": taps},
            draft_paths=proposals,
        )
        (directory / "rows.jsonl").write_text(json.dumps(data) + "\n")
        if directory == test and problem == "wrong_drafter":
            write_data(paths["drafter"] / "config.json", {"changed": True})
            with pytest.raises(ValidationGateError, match="different drafter"):
                _bind(study, paths, directory, target, "replay")
            return
        _bind(study, paths, directory, target, "replay")
        if directory == test and problem == "tampered":
            (directory / "rows.jsonl").write_text(json.dumps(data) + " \n")
    if problem:
        with pytest.raises(ValidationGateError, match=r"frozen prefix|data digest"):
            replay_report(study, paths["workload"], ref, test)
        return
    result = replay_report(study, paths["workload"], ref, test)
    assert result["scope"] == "offline_replay_proxy"
    assert result["mean_target_logit_rms"] == pytest.approx(2)
    assert result["target_top1_agreement"] == 0
    assert result["mean_tap_rms"] == {"1": pytest.approx(1)}
    assert result["mean_reference_oracle_path_coverage"] == 1
    assert result["mean_candidate_oracle_path_coverage"] == 2
    assert "throughput" not in result


@pytest.mark.parametrize("problem", [None, "wrong_target", "wrong_prompt"])
def test_serving_compares_each_target_to_its_own_direct_control(
    tmp_path: Path, study_inputs: tuple[Study, dict[str, Path]], problem: str | None
) -> None:
    study, paths = study_inputs
    write_data(paths["workload"], [[8, 9]])
    directories = []
    for target, mode, tokens, wall_s in (
        ("baseline", "direct", [1, 2], 2.0),
        ("baseline", "speculative", [1, 2], 1.0),
        ("candidate", "direct", [2, 3], 3.0),
        ("candidate", "speculative", [2, 3], 0.5),
    ):
        directory = tmp_path / f"{target}-{mode}"
        directories.append(directory)
        verify = 1 if mode == "speculative" else None
        write_data(
            directory / "passes.json",
            [
                {
                    "concurrency": 1,
                    "repeat": 0,
                    "output_tokens": 2,
                    "wall_s": wall_s,
                    "tokens_per_verify": 1000,
                    "rows": [
                        {
                            "prompt_sha256": stable_sha256(
                                [9, 8]
                                if problem == "wrong_prompt" and target == "candidate"
                                else [8, 9]
                            ),
                            "wall_s": wall_s,
                            "output_ids": tokens,
                            "spec_verify_ct": verify,
                        }
                    ],
                }
            ],
        )
        _bind(study, paths, directory, target, mode)
    if problem == "wrong_target":
        path = directories[-1] / "capture.json"
        capture = read_data(path)
        write_data(path, {**capture, "target_sha256": "b" * 64})
    if problem:
        with pytest.raises(ValidationGateError, match=r"own direct control|frozen prompt sequence"):
            serving_report(study, paths["workload"], directories)
        return

    result = serving_report(study, paths["workload"], directories)
    record = result["passes"][0]
    assert record["baseline"]["exact_matches"] == record["candidate"]["exact_matches"] == 1
    assert record["candidate"]["emitted_tokens_per_verify"] == 2
    assert record["candidate"]["speculative_output_tokens_per_second"] == 4


def test_binding_checks_pack_contents(
    tmp_path: Path, study_inputs: tuple[Study, dict[str, Path]]
) -> None:
    study, paths = study_inputs
    write_data(paths["workload"], [[8]])
    capture = tmp_path / "capture"
    write_data(capture / "passes.json", [])
    (paths["baseline"] / "model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValidationGateError, match="member does not match"):
        _bind(study, paths, capture, "baseline", "direct")


def test_collect_serving_uses_loopback_and_keeps_only_timed_passes(tmp_path: Path) -> None:
    prompts = tmp_path / "prompts.json"
    prompt_ids = [[1, 2], [3, 4]]
    write_data(prompts, prompt_ids)
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            response = json.dumps(
                {
                    "output_ids": body["input_ids"],
                    "meta_info": {"finish_reason": {"type": "length"}, "spec_verify_ct": 1},
                }
            ).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(response)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            passes = collect_serving(
                prompts,
                port=server.server_port,
                timeout=5,
                length=2,
                concurrency=2,
                repeats=2,
                warmups=1,
                speculative=True,
            )
        finally:
            server.shutdown()
            worker.join()

    assert len(requests) == 6
    assert all(r["sampling_params"]["temperature"] == 0 for r in requests)
    assert [run.repeat for run in passes] == [0, 1]
    assert [row.prompt_sha256 for row in passes[0].rows] == list(map(stable_sha256, prompt_ids))
    assert [row.output_ids for row in passes[0].rows] == prompt_ids
