"""Qwen4 CUDA checkpoint and runtime selection contract."""

import re
from pathlib import Path

import numpy as np
import pytest

from axquant import cuda
from axquant.errors import ArtifactError, PlanningError
from axquant.nvfp4 import Nvfp4Tensor, dequantize_nvfp4
from axquant.schema.cuda import CudaQuantizationPlan
from axquant.schema.cuda_activation import CudaActivationCalibration
from axquant.serde import file_sha256, read_data, stable_sha256, write_data

MODEL = "Qwen/Qwen4-35B-A3B"
TRUNK = "model.language_model.layers"
UNIT = f"{TRUNK}.0.mlp.experts"
MAIN = "model-00001-of-00002.safetensors"
OTHER = "model-00002-of-00002.safetensors"


@pytest.fixture
def source(tmp_path: Path) -> Path:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    root = tmp_path / "source"
    root.mkdir()
    write_data(
        root / "config.json",
        {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "num_hidden_layers": 2,
                "num_experts": 2,
                "hidden_size": 128,
                "moe_intermediate_size": 64,
                "dtype": "bfloat16",
                "mtp_num_hidden_layers": 1,
            },
            "vision_config": {"depth": 1},
        },
    )
    generator = torch.Generator().manual_seed(762)

    def weights(shape):
        return torch.randn(shape, generator=generator).bfloat16()

    shards = {MAIN: {}, OTHER: {}}
    for layer in (0, 1):
        prefix = f"{TRUNK}.{layer}.mlp.experts"
        # Different ranges per half and per expert detect swapped rows or global scales.
        gate_up = weights((2, 128, 128))
        gate_up[:, 64:] *= 5
        gate_up[1] *= 3
        shards[MAIN][prefix + ".gate_up_proj"] = gate_up
        shards[OTHER][prefix + ".down_proj"] = weights((2, 128, 64))
    for name in (
        "mtp.layers.0.mlp.experts.gate_up_proj",
        "mtp.layers.0.mlp.experts.down_proj",
        f"{TRUNK}.0.mlp.shared_expert.down_proj.weight",
        f"{TRUNK}.0.mlp.gate.weight",
        f"{TRUNK}.0.self_attn.q_proj.weight",
        f"{TRUNK}.0.linear_attn.in_proj_qkv.weight",
        f"{TRUNK}.0.ple.ple_embedding.ngram_embedding.shard_0.weight",
        f"{TRUNK}.0.attn_hyper_connection.input_mix_weight_up.weight",
        "model.visual.blocks.0.attn.qkv.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
    ):
        shards[MAIN][name] = weights((2, 16, 16) if name.startswith("mtp.") else (16, 16))
    for file, tensors in shards.items():
        save_file(tensors, str(root / file))
    write_data(
        root / "model.safetensors.index.json",
        {"weight_map": {n: file for file, tensors in shards.items() for n in tensors}},
    )
    (root / "tokenizer-compat").mkdir()
    for name in (
        "LICENSE",
        "README-tokenizer.md",
        "tiktoken.model",
        "encoding_qwen4.py",
        "tokenization_qwen4.py",
        "tokenizer-compat/chat_template.jinja",
        "tokenizer-compat/merges.txt",
        "tokenizer-compat/vocab.json",
        "tokenizer-compat/tokenizer.json",
        "tokenizer-compat/tokenizer_config.json",
        "tokenizer_config.json",
    ):
        (root / name).write_bytes(b"fixture asset")
    return root


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_w4a16_export_and_index(source: Path, tmp_path: Path, device: str) -> None:
    import torch
    from safetensors.torch import load_file

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    output = tmp_path / "pack"
    plan = cuda.plan_cuda_nvfp4(
        source,
        model_id=MODEL,
        allow_unmeasured=True,
        keep_patterns=[f"{TRUNK}.1.mlp.experts.down_proj"],
    )
    assert plan == CudaQuantizationPlan.model_validate_json(plan.model_dump_json())
    selected = {item.tensor_name for item in plan.allocations if item.method == "nvfp4"}
    assert selected == {UNIT + ".gate_up_proj", UNIT + ".down_proj"}
    manifest = cuda.convert_cuda_nvfp4(source, plan, output, device=device, allow_unmeasured=True)
    assert set(manifest.quantized_tensors) == selected
    assert not manifest.runtime_verified
    expected_keys = set()
    size = 0
    index = read_data(output / "model.safetensors.index.json")
    for file in (MAIN, OTHER):
        original = load_file(str(source / file))
        saved = load_file(str(output / file))
        for name, stack in original.items():
            if name not in selected:
                expected_keys.add(name)
                assert torch.equal(saved[name], stack)
                assert saved[name].dtype == stack.dtype
                continue
            gate_up = name.endswith(".gate_up_proj")
            for expert, matrix in enumerate(stack):
                for proj, part in zip(
                    ("gate_proj", "up_proj") if gate_up else ("down_proj",),
                    matrix.chunk(2) if gate_up else (matrix,),
                    strict=True,
                ):
                    prefix = f"{UNIT}.{expert}.{proj}."
                    fields = [
                        prefix + suffix
                        for suffix in ("weight_packed", "weight_scale", "weight_global_scale")
                    ]
                    expected_keys.update(fields)
                    packed, scales, inv = (saved[key] for key in fields)
                    assert (packed.dtype, scales.dtype, inv.dtype) == (
                        torch.uint8,
                        torch.float8_e4m3fn,
                        torch.float32,
                    )
                    assert inv.item() == pytest.approx(2688 / matrix.float().abs().max().item())
                    decoded = dequantize_nvfp4(
                        Nvfp4Tensor(
                            packed.numpy(),
                            scales.view(torch.uint8).numpy(),
                            inv.item(),
                            tuple(part.shape),
                            "numpy-reference",
                        )
                    )
                    target = part.float().numpy()
                    assert np.linalg.norm(decoded - target) < 0.14 * np.linalg.norm(target)
        assert {name for name, shard in index["weight_map"].items() if shard == file} == set(saved)
        size += sum(t.numel() * t.element_size() for t in saved.values())
    assert expected_keys == set(index["weight_map"])
    assert plan.estimated_weight_bytes == size == index["metadata"]["total_size"]
    for path in source.rglob("*"):
        if path.is_file() and path.name not in (
            "config.json",
            "model.safetensors.index.json",
            MAIN,
            OTHER,
        ):
            assert file_sha256(output / path.relative_to(source)) == file_sha256(path)
    config = read_data(output / "config.json")
    assert config["text_config"] == read_data(source / "config.json")["text_config"]
    quant = config["quantization_config"]
    assert quant["config_groups"]["nvfp4"]["input_activations"] is None
    pattern = quant["ignore"][0].removeprefix("re:")
    for root in (TRUNK, "language_model.model.layers", "model.layers"):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            assert not re.match(pattern, f"{root}.0.mlp.experts.1.{projection}")
            assert re.match(pattern, f"{root}.1.mlp.experts.1.{projection}")
            assert re.match(pattern, f"{root}.0.mlp.shared_expert.{projection}")
    for name in (
        "mtp.layers.0.mlp.experts",
        "mtp.layers.0.mlp.experts.0.gate_proj",
        "model.mtp.layers.0.mlp.experts.1.down_proj",
    ):
        assert re.match(pattern, name), name


@pytest.mark.parametrize("damage", ["missing", "transpose", "wrong_dtype", "per_expert"])
def test_malformed_stack_rejected(source: Path, damage: str) -> None:
    from safetensors.torch import load_file, save_file

    file = source / OTHER
    weights = load_file(str(file))
    name = UNIT + ".down_proj"
    weight = weights.pop(name)
    if damage == "transpose":
        weights[name] = weight.transpose(1, 2).contiguous()
    elif damage == "wrong_dtype":
        weights[name] = weight.float()
    elif damage == "per_expert":
        weights[UNIT + ".0.down_proj.weight"] = weight[0]
    save_file(weights, str(file))
    index_path = source / "model.safetensors.index.json"
    index = read_data(index_path)
    index["weight_map"] = {n: f for n, f in index["weight_map"].items() if f != OTHER}
    index["weight_map"].update(dict.fromkeys(weights, OTHER))
    write_data(index_path, index)
    with pytest.raises(PlanningError, match="stack"):
        cuda.plan_cuda_nvfp4(source, model_id=MODEL, allow_unmeasured=True)


def test_qwen4_rejects_activation_plan(source: Path) -> None:
    plan = cuda.plan_cuda_nvfp4(source, model_id=MODEL, allow_unmeasured=True)
    calibration = CudaActivationCalibration(
        weight_plan_sha256=stable_sha256(plan),
        input_files=plan.source_files[:1],
        runtime="test",
        runtime_version="1",
        source_precision="bfloat16",
        statistics=[
            {
                "tensor_name": UNIT + ".down_proj",
                "input_columns": 64,
                "sample_count": 1,
                "absolute_maximum": 1,
            }
        ],
    )
    with pytest.raises(PlanningError, match="W4A16 only"):
        cuda.plan_cuda_nvfp4_w4a4(plan, calibration)


@pytest.mark.parametrize(
    "missing", ["LICENSE", "tiktoken.model", "tokenizer-compat/tokenizer.json"]
)
def test_partial_assets_fail_planning(source: Path, missing: str) -> None:
    (source / missing).unlink()
    with pytest.raises(ArtifactError, match="missing license or tokenizer"):
        cuda.plan_cuda_nvfp4(source, model_id=MODEL, allow_unmeasured=True)


def test_cache_snapshot_links_and_identity(source: Path, tmp_path: Path) -> None:
    repo = tmp_path / "models--Qwen--Qwen4-35B-A3B"
    snapshot = repo / "snapshots" / ("e" * 40)
    store = repo / "blobs"
    store.mkdir(parents=True)
    for file in source.rglob("*"):
        if not file.is_file():
            continue
        blob = store / file_sha256(file)
        if not blob.exists():
            if file.name == MAIN:
                shared = tmp_path / "blobs" / blob.name[:2] / blob.name
                shared.parent.mkdir(parents=True)
                shared.write_bytes(file.read_bytes())
                blob.symlink_to(shared)
            else:
                blob.write_bytes(file.read_bytes())
        target = snapshot / file.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(blob)
    plan = cuda.plan_cuda_nvfp4(snapshot, allow_unmeasured=True)
    assert (plan.model_id, plan.revision) == (MODEL, snapshot.name)
    with pytest.raises(PlanningError, match="identity"):
        cuda.plan_cuda_nvfp4(snapshot, revision="d" * 40, allow_unmeasured=True)
    (snapshot / "LICENSE").unlink()
    (snapshot / "LICENSE").symlink_to(source / "LICENSE")
    with pytest.raises(ArtifactError, match="regular files"):
        cuda.plan_cuda_nvfp4(snapshot, allow_unmeasured=True)
