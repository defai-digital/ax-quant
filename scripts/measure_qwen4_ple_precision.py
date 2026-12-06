"""Measure Qwen4 PLE table precision at reached, held-out Tendem verifier prefixes."""

import argparse
import hashlib
import importlib.metadata
import json
import sys
from collections import defaultdict
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors import safe_open


def relative_rmse(predicted, reference):
    signal = reference.double().square().sum().item()
    error = (predicted.double() - reference.double()).square().sum().item()
    if not np.isfinite(error) or signal <= 0:
        raise ValueError("nonfinite reconstruction or zero reference energy")
    return (error / signal) ** 0.5


def reconstructed(rows, mode):
    if mode == "cuda_fp8_unit_scale":
        return rows.to(torch.float8_e4m3fn).float()
    # Scale each 128-channel head row separately, including all-zero rows.
    if mode == "int8_row_bf16_scale":
        heads = rows.reshape(-1, 128)
        scale = (heads.abs().amax(dim=1, keepdim=True) / 127).bfloat16().float()
        divisor = torch.where(scale > 0, scale, 1.0)
        codes = (heads / divisor).round().clamp(-127, 127).to(torch.int8)
        return (codes.float() * scale).bfloat16().float().reshape_as(rows)
    if mode == "mlx_affine8_group128":
        inputs = mx.array(rows.reshape(-1, 128).numpy()).astype(mx.bfloat16)
        packed, scales, biases = mx.quantize(inputs, group_size=128, bits=8, mode="affine")
        result = mx.dequantize(packed, scales, biases, group_size=128, bits=8, mode="affine")
        return torch.from_numpy(np.array(result.astype(mx.float32))).reshape_as(rows)
    # Each independently stored head row spans 128 channels.
    bits = {"mxfp4": 4, "mxfp8": 8}[mode]
    inputs = mx.array(rows.reshape(-1, 128).numpy()).astype(mx.bfloat16)
    packed, scales = mx.quantize(inputs, group_size=32, bits=bits, mode=mode)
    result = mx.dequantize(packed, scales, group_size=32, bits=bits, mode=mode)
    return torch.from_numpy(np.array(result.astype(mx.float32))).reshape_as(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tendem", "target", "capture", "calibration"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.tendem / "backends/sglang/benchmarks/qwen4_35b"))
    import panel
    from stable.fit_verify_norm import load_positions
    from stable.ple_selector import lookup_features, suffix_window

    torch.set_num_threads(4)
    provenance = json.loads((args.capture / "provenance.json").read_bytes())
    index = args.target / "model.safetensors.index.json"
    if provenance["target_index"] != panel.digest(index) or provenance[
        "calibration"
    ] != panel.digest(args.calibration):
        raise ValueError("target index or calibration differs from the verifier capture")
    weights = json.loads(index.read_bytes())["weight_map"]
    eos = json.loads((args.target / "config.json").read_bytes())["text_config"]["eos_token_id"]
    calibration = json.loads(args.calibration.read_bytes())["validation"]
    responses = {
        r["rid"]: r["output"] for r in json.loads((args.capture / "ranked.json").read_bytes())
    }
    starts = defaultdict(list)
    load_positions(args.capture, "cpu", round_starts=starts)
    windows = []
    for _, rid, offset in starts["validation"]:
        prompt = calibration[int(rid.rsplit("-", 1)[1])]["token_ids"]
        if hashlib.sha256(json.dumps(prompt).encode()).hexdigest() != provenance["cases"][rid]:
            raise ValueError("prompt differs from capture")
        windows.append(suffix_window(prompt, responses[rid], offset, eos))
    rows = lookup_features(args.target, weights, windows)
    by_request = defaultdict(list)
    for i, (_, rid, _) in enumerate(starts["validation"]):
        by_request[rid].append(i)
    projections = {}
    for name in ("key_proj", "value_proj"):
        key = "model.language_model.layers.1.ple." + name + ".weight"
        with safe_open(args.target / weights[key], framework="pt") as f:
            projections[name] = f.get_tensor(key).float()
    metrics = {}
    for mode in (
        "cuda_fp8_unit_scale",
        "mxfp8",
        "mxfp4",
        "int8_row_bf16_scale",
        "mlx_affine8_group128",
    ):
        estimate = reconstructed(rows, mode)
        metrics[mode] = {"lookup_relative_rmse": relative_rmse(estimate, rows)}
        metrics[mode]["nonzero_values_rounded_to_zero"] = int(((rows != 0) & (estimate == 0)).sum())
        metrics[mode]["per_request_lookup_relative_rmse"] = {
            rid: relative_rmse(estimate[indices], rows[indices])
            for rid, indices in by_request.items()
        }
        for name, w in projections.items():
            metrics[mode][name + "_relative_rmse"] = relative_rmse(estimate @ w.T, rows @ w.T)
    result = {
        "capture_sha256": panel.digest(args.capture / "ranked.json"),
        "target_index_sha256": panel.digest(index),
        "calibration_sha256": provenance["calibration"],
        "prefixes": len(windows),
        "lookup_elements": rows.numel(),
        "nonzero_lookup_elements": int(torch.count_nonzero(rows)),
        "maximum_absolute_lookup_value": float(rows.abs().max()),
        "unique_trigrams": len(set(map(tuple, windows))),
        "requests": len({rid for _, rid, _ in starts["validation"]}),
        "mlx_version": importlib.metadata.version("mlx"),
        "torch_version": torch.__version__,
        "metrics": metrics,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
