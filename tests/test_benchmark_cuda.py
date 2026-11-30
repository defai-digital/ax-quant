from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import benchmark_cuda


@pytest.fixture
def benchmark_args(tmp_path: Path) -> argparse.Namespace:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    return argparse.Namespace(
        runtime="sglang",
        checkpoint=checkpoint,
        triton_attention=True,
        output_tokens=2,
        context_length=128,
        warmups=1,
        runs=2,
    )


def test_sglang_plugin_isolation_and_matched_batch(
    benchmark_args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    registrations: list[str] = []
    invocations: list[tuple[str, dict]] = []

    class Engine:
        def __init__(self, **kwargs):
            invocations.append((os.environ["SGLANG_PLUGINS"], kwargs))

        def generate(self, *, input_ids, sampling_params):
            assert sampling_params["ignore_eos"]
            assert sampling_params["max_new_tokens"] == 2
            return [{"output_ids": row} for row in input_ids]

        def shutdown(self):
            pass

    monkeypatch.setenv("SGLANG_PLUGINS", "ax-engine,other")
    monkeypatch.delenv("SGLANG_PLATFORM", raising=False)
    monkeypatch.setitem(sys.modules, "sglang", SimpleNamespace(Engine=Engine))
    monkeypatch.setitem(
        sys.modules,
        "ax_engine_sglang.plugin",
        SimpleNamespace(register=lambda: registrations.append("ax-engine")),
    )

    for runtime in ("sglang", "ax-engine-sglang"):
        benchmark_args.runtime = runtime
        generate, shutdown = benchmark_cuda.load_sglang(benchmark_args, 2)
        assert generate([[7, 8], [9, 10]]) == [[7, 8], [9, 10]]
        shutdown()

    stock, plugin = invocations
    assert not stock[0].strip()
    assert plugin[0] == "ax-engine"
    assert registrations == ["ax-engine"]
    assert stock[1] == plugin[1]
    assert stock[1]["disable_radix_cache"]


@pytest.mark.parametrize("malformed", [False, True])
def test_report_uses_only_timed_batches_and_records_failures(
    benchmark_args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch, malformed: bool
) -> None:
    torch = SimpleNamespace(
        __version__="test",
        version=SimpleNamespace(cuda="13.0"),
        cuda=SimpleNamespace(
            device_count=lambda: 1,
            get_device_properties=lambda _: SimpleNamespace(
                name="GPU", major=12, minor=0, total_memory=96
            ),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(benchmark_cuda.importlib.metadata, "version", lambda _: "test")
    prompt_calls = []
    shutdowns = []

    def generate(prompts):
        prompt_calls.append(prompts)
        return [[20]] if malformed and len(prompt_calls) == 2 else [[20, 21]]

    monkeypatch.setitem(
        benchmark_cuda.RUNTIMES,
        "sglang",
        (lambda *_: (generate, lambda: shutdowns.append(True)), ("sglang",)),
    )
    clock = iter([1.0, 3.0, 4.0, 9.0, 10.0, 10.25, 12.0, 12.5])
    monkeypatch.setattr(benchmark_cuda, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    result = benchmark_cuda.benchmark(benchmark_args, [[1, 2]])
    assert shutdowns == [True]
    assert result["load_seconds"] == 2
    assert result["checkpoint"]["safetensors_bytes"] == 7
    if malformed:
        assert result["status"] == "failed"
        assert result["phase"] == "measure"
        assert "metrics" not in result
        return
    assert result["status"] == "passed"
    assert prompt_calls == [[[1, 2]]] * 3
    assert result["metrics"]["batch_latency_ms"] == [250, 500]
    assert result["metrics"]["p95_batch_latency_ms"] == 500
    assert result["metrics"]["output_tokens_per_second"] == pytest.approx(4 / 0.75)
    assert len(set(result["metrics"]["output_token_sha256_per_batch"])) == 1


@pytest.mark.parametrize("bad_checkpoint", [None, "missing", "invalid_config", "malformed_json"])
def test_failed_runtime_writes_cli_report(
    benchmark_args: argparse.Namespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_checkpoint: str | None,
) -> None:
    prompts = tmp_path / "prompts.json"
    prompts.write_text("[[10, 11]]")
    output = tmp_path / "result.json"
    checkpoint = benchmark_args.checkpoint
    if bad_checkpoint == "missing":
        checkpoint = tmp_path / "missing"
    elif bad_checkpoint == "invalid_config":
        (checkpoint / "config.json").write_text("[]")
    elif bad_checkpoint == "malformed_json":
        (checkpoint / "config.json").write_text("{")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_cuda.py",
            "--runtime",
            "tensorrt-llm",
            "--checkpoint",
            str(checkpoint),
            "--prompts",
            str(prompts),
            "--output",
            str(output),
        ],
    )

    def missing(name: str) -> str:
        raise benchmark_cuda.importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(benchmark_cuda.importlib.metadata, "version", missing)
    assert benchmark_cuda.main() == 1
    result = json.loads(output.read_text())
    assert result["runtime"] == "tensorrt-llm"
    assert result["status"] == "failed"
    if bad_checkpoint:
        assert result["phase"] == "checkpoint"
        assert "checkpoint" not in result
    else:
        assert result["phase"] == "environment"
        assert "checkpoint" in result
    assert "metrics" not in result


def test_tensorrt_uses_token_batches_and_disables_cache_reuse(
    benchmark_args: argparse.Namespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    class LLM:
        def __init__(self, **kwargs):
            assert kwargs["model"] == benchmark_args.checkpoint
            assert kwargs["max_batch_size"] == 2
            assert kwargs["dtype"] == "bfloat16"
            assert not kwargs["kv_cache_config"].enable_block_reuse

        def generate(self, prompts, *, sampling_params, use_tqdm):
            assert not use_tqdm
            assert sampling_params.max_tokens == 2
            assert sampling_params.ignore_eos
            assert sampling_params.top_k == 1
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=row)]) for row in prompts]

        def shutdown(self):
            pass

    monkeypatch.setitem(
        sys.modules, "tensorrt_llm", SimpleNamespace(LLM=LLM, SamplingParams=SimpleNamespace)
    )
    monkeypatch.setitem(
        sys.modules, "tensorrt_llm.llmapi", SimpleNamespace(KvCacheConfig=SimpleNamespace)
    )
    generate, shutdown = benchmark_cuda.load_tensorrt_llm(benchmark_args, 2)
    assert generate([[7, 8], [9, 10]]) == [[7, 8], [9, 10]]
    shutdown()
