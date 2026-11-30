#!/usr/bin/env python3
"""Measure one local text checkpoint with one CUDA runtime's offline API."""

from __future__ import annotations

import argparse
import importlib.metadata
import math
import os
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from axquant.serde import file_sha256, read_data, stable_sha256, write_data
from axquant.source_binding import source_binding_fingerprint

Generate = Callable[[list[list[int]]], list[list[int]]]
Shutdown = Callable[[], None]


def checkpoint_identity(checkpoint: Path) -> dict[str, Any]:
    config = read_data(checkpoint / "config.json")
    if not isinstance(config, dict):
        raise ValueError("checkpoint config.json must be a JSON object")
    config_sha256, index_sha256, members = source_binding_fingerprint(checkpoint)
    files = {path: file_sha256(checkpoint / path) for path, _ in members}
    files["config.json"] = config_sha256
    if index_sha256 is not None:
        files["model.safetensors.index.json"] = index_sha256
    for name in ("generation_config.json", "hf_quant_config.json"):
        if (checkpoint / name).is_file():
            files[name] = file_sha256(checkpoint / name)
    quantization = config.get("quantization_config")
    if (checkpoint / "hf_quant_config.json").is_file():
        quantization = read_data(checkpoint / "hf_quant_config.json")
    return {
        "checkpoint_sha256": stable_sha256(files),
        "safetensors_bytes": sum(size for _, size in members),
        "quantization_config": quantization,
    }


def load_vllm(args: argparse.Namespace, batch_size: int) -> tuple[Generate, Shutdown | None]:
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    from vllm import LLM, SamplingParams

    options = {}
    if args.triton_attention:
        options = {
            "attention_config": {"backend": "TRITON_ATTN"},
            "kernel_config": {"enable_flashinfer_autotune": False},
        }
    engine = LLM(
        model=str(args.checkpoint),
        dtype="bfloat16",
        trust_remote_code=False,
        max_model_len=args.context_length,
        max_num_seqs=batch_size,
        enable_prefix_caching=False,
        generation_config="vllm",
        **options,
    )
    params = SamplingParams(
        temperature=0, max_tokens=args.output_tokens, ignore_eos=True, detokenize=False
    )

    def generate(prompts: list[list[int]]) -> list[list[int]]:
        outputs = engine.generate(
            [{"prompt_token_ids": prompt} for prompt in prompts], params, use_tqdm=False
        )
        return [list(output.outputs[0].token_ids) for output in outputs]

    return generate, None


def load_sglang(args: argparse.Namespace, batch_size: int) -> tuple[Generate, Shutdown]:
    enabled = args.runtime == "ax-engine-sglang"
    # A nonempty allowlist restricts discovery in both the parent and the workers.
    os.environ["SGLANG_PLUGINS"] = "ax-engine" if enabled else " "
    os.environ.pop("SGLANG_PLATFORM", None)
    if enabled:
        from ax_engine_sglang.plugin import register

        register()
    from sglang import Engine

    engine = Engine(
        model_path=str(args.checkpoint),
        dtype="bfloat16",
        trust_remote_code=False,
        context_length=args.context_length,
        max_running_requests=batch_size,
        disable_radix_cache=True,
        skip_tokenizer_init=True,
        attention_backend="triton" if args.triton_attention else None,
    )
    params = {
        "temperature": 0,
        "max_new_tokens": args.output_tokens,
        "ignore_eos": True,
        "top_p": 1.0,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
    }

    def generate(prompts: list[list[int]]) -> list[list[int]]:
        outputs = engine.generate(input_ids=prompts, sampling_params=params)
        return [list(output["output_ids"]) for output in outputs]

    return generate, engine.shutdown


def load_tensorrt_llm(args: argparse.Namespace, batch_size: int) -> tuple[Generate, Shutdown]:
    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm.llmapi import KvCacheConfig

    engine = LLM(
        model=args.checkpoint,
        dtype="bfloat16",
        trust_remote_code=False,
        max_seq_len=args.context_length,
        max_batch_size=batch_size,
        kv_cache_config=KvCacheConfig(enable_block_reuse=False),
    )
    params = SamplingParams(
        top_k=1, max_tokens=args.output_tokens, ignore_eos=True, detokenize=False
    )

    def generate(prompts: list[list[int]]) -> list[list[int]]:
        outputs = engine.generate(prompts, sampling_params=params, use_tqdm=False)
        return [list(output.outputs[0].token_ids) for output in outputs]

    return generate, engine.shutdown


RUNTIMES = {
    "vllm": (load_vllm, ("vllm",)),
    "sglang": (load_sglang, ("sglang",)),
    "ax-engine-sglang": (load_sglang, ("sglang", "ax-engine-sglang")),
    "tensorrt-llm": (load_tensorrt_llm, ("tensorrt-llm",)),
}


def run_batch(
    generate: Generate, prompts: list[list[int]], output_tokens: int
) -> tuple[float, str]:
    started = time.perf_counter()
    outputs = generate(prompts)
    seconds = time.perf_counter() - started
    if len(outputs) != len(prompts) or any(
        len(row) != output_tokens or any(type(token) is not int or token < 0 for token in row)
        for row in outputs
    ):
        raise ValueError("runtime did not return the requested number of valid token IDs")
    return seconds, stable_sha256(outputs)


def benchmark(args: argparse.Namespace, prompts: list[list[int]]) -> dict[str, Any]:
    report: dict[str, Any] = {
        "scope": "CUDA text-generation development benchmark",
        "runtime": args.runtime,
        "workload": {
            "prompt_sha256": stable_sha256(prompts),
            "prompt_lengths": [len(prompt) for prompt in prompts],
            "batch_size": len(prompts),
            "output_tokens_per_prompt": args.output_tokens,
            "context_length": args.context_length,
            "warmup_batches": args.warmups,
            "timed_batches": args.runs,
            "sampling": "greedy, ignore EOS",
            "dtype": "bfloat16",
            "prefix_caching": False,
            "attention_backend": "triton" if args.triton_attention else "runtime_default",
        },
    }
    phase = "checkpoint"
    shutdown = None
    try:
        report["checkpoint"] = checkpoint_identity(args.checkpoint)
        phase = "environment"
        loader, packages = RUNTIMES[args.runtime]
        report["versions"] = {name: importlib.metadata.version(name) for name in packages}
        if args.runtime == "tensorrt-llm":
            # TensorRT-LLM sets up its CUDA library search paths before PyTorch imports.
            importlib.import_module("tensorrt_llm")
        import torch

        if torch.version.cuda is None or torch.cuda.device_count() != 1:
            raise RuntimeError("expose exactly one CUDA GPU with CUDA_VISIBLE_DEVICES")
        device = torch.cuda.get_device_properties(0)
        report["gpu"] = {
            "name": device.name,
            "memory_bytes": device.total_memory,
            "compute_capability": f"{device.major}.{device.minor}",
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
        phase = "load"
        started = time.perf_counter()
        generate, shutdown = loader(args, len(prompts))
        report["load_seconds"] = time.perf_counter() - started
        phase = "warmup"
        for _ in range(args.warmups):
            run_batch(generate, prompts, args.output_tokens)
        phase = "measure"
        samples = [run_batch(generate, prompts, args.output_tokens) for _ in range(args.runs)]
    except Exception as exc:
        report.update(status="failed", phase=phase, error=f"{type(exc).__name__}: {exc}")
    finally:
        if shutdown is not None:
            try:
                shutdown()
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if report.get("status") == "failed":
                    report["shutdown_error"] = error
                else:
                    report.update(status="failed", phase="shutdown", error=error)
    if report.get("status") == "failed":
        return report

    latencies, digests = zip(*samples, strict=True)
    total_tokens = len(prompts) * args.output_tokens * len(latencies)
    return {
        **report,
        "status": "passed",
        "metrics": {
            "batch_latency_ms": [latency * 1000 for latency in latencies],
            "median_batch_latency_ms": statistics.median(latencies) * 1000,
            "p95_batch_latency_ms": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1] * 1000,
            "output_tokens_per_second": total_tokens / sum(latencies),
            "output_token_sha256_per_batch": list(digests),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", choices=RUNTIMES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True, help="JSON array of token ID arrays")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--triton-attention", action="store_true", help="vLLM and SGLang only")
    args = parser.parse_args()
    if min(args.output_tokens, args.context_length, args.warmups, args.runs) < 1:
        parser.error("output tokens, context length, warmups, and runs must be positive")
    if args.runtime == "tensorrt-llm" and args.triton_attention:
        parser.error("TensorRT-LLM uses its default attention backend")
    args.checkpoint = args.checkpoint.expanduser().resolve()
    prompts = read_data(args.prompts)
    if (
        not isinstance(prompts, list)
        or not prompts
        or any(
            not isinstance(row, list)
            or not row
            or any(type(token) is not int or token < 0 for token in row)
            for row in prompts
        )
    ):
        parser.error("prompts must be a nonempty JSON array of nonempty arrays of token IDs")
    if max(map(len, prompts)) + args.output_tokens > args.context_length:
        parser.error("longest prompt plus output tokens exceeds the context length")
    if (
        args.output.resolve().is_relative_to(args.checkpoint)
        or args.output.resolve() == args.prompts.resolve()
    ):
        parser.error("output must be separate from the checkpoint and prompt file")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    report = benchmark(args, prompts)
    write_data(args.output, report)
    if report["status"] == "failed":
        print(f"{report['phase']}: {report['error']}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
