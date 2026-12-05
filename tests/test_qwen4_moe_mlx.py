"""Offline qualification using a local Qwen4 snapshot's metadata and tokenizer assets."""

import os
import re
import shutil
from pathlib import Path

import pytest
from safetensors import safe_open

from axquant.analyzer import architecture_prior_report
from axquant.architectures import registry
from axquant.conversion_formats import format_ladder
from axquant.converter import (
    _complete_runtime_support_files,
    _extract_protected_integrated_mtp,
    convert_model,
)
from axquant.inspector import inspect_model
from axquant.ladders import plan_request_for_ladder
from axquant.multimodal_backend import _copy_qwen4_tokenizer, conversion_backend
from axquant.planner import plan_quantization
from axquant.schema import ProfileName, QuantizationPlan, SupportTier, TensorRole
from axquant.serde import file_sha256, read_data, write_data
from axquant.source_binding import build_source_plan_binding

MODEL_ID = "fixture/Qwen4-35B-A3B"
COMPAT = (
    "tokenizer.json",
    "tokenizer_config.json",
    "merges.txt",
    "vocab.json",
    "chat_template.jinja",
)
ASSETS = (
    "LICENSE",
    "README-tokenizer.md",
    "tiktoken.model",
    "encoding_qwen4.py",
    "tokenization_qwen4.py",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "generation_config.json",
    "processing_qwen4.py",
    "qwen4_detector.py",
)
TRUNK = "model.language_model"
SHARD = "model.safetensors"


@pytest.fixture(scope="module")
def snapshot() -> Path:
    location = os.environ.get("AXQUANT_QWEN4_SNAPSHOT")
    if not location:
        pytest.skip("set AXQUANT_QWEN4_SNAPSHOT to the local Qwen4-35B-A3B snapshot")
    path = Path(location)
    # Pin the qualification input even when the local snapshot has a different directory name.
    assert file_sha256(path / "config.json") == (
        "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba"
    )
    assert file_sha256(path / "model.safetensors.index.json") == (
        "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947"
    )
    return path


def _shapes(vocab_size: int) -> dict[str, tuple[int, ...]]:
    # Source coordinates: asymmetric expert stacks and unpermuted HF convolution kernels.
    mixer = {
        "hc_norm.weight": (256,),
        "input_mix_weight_down.weight": (32, 256),
        "input_mix_weight_up.weight": (256, 32),
    }
    common = {
        "mlp.experts.gate_up_proj": (4, 192, 64),
        "mlp.experts.down_proj": (4, 64, 96),
        "mlp.gate.weight": (4, 64),
        "mlp.shared_expert_gate.weight": (1, 64),
        "mlp.shared_expert.gate_proj.weight": (96, 64),
        "mlp.shared_expert.up_proj.weight": (96, 64),
        "mlp.shared_expert.down_proj.weight": (64, 96),
    }
    for branch in ("attn_hyper_connection", "mlp_hyper_connection"):
        common.update({f"{branch}.{key}": shape for key, shape in mixer.items()})
        common[f"{branch}.block_inject_weight.weight"] = (4, 256)
    linear = {
        "linear_attn.A_log": (2,),
        "linear_attn.dt_bias": (2,),
        "linear_attn.in_proj_a.weight": (2, 64),
        "linear_attn.in_proj_b.weight": (2, 64),
        "linear_attn.in_proj_qkv.weight": (128, 64),
        "linear_attn.in_proj_z.weight": (64, 64),
        "linear_attn.out_proj.weight": (64, 64),
        "linear_attn.conv1d.weight": (128, 1, 4),
        "linear_attn.norm.weight": (32,),
        "ple.key_proj.weight": (256, 64),
        "ple.value_proj.weight": (64, 64),
        "ple.norm_key.weight": (256,),
        "ple.norm_query.weight": (256,),
        "ple.norm_conv.weight": (256,),
        "ple.conv1d.weight": (256, 1, 4),
        "ple.ple_embedding.ngram_embedding.shard_0.weight": (48, 32),
        "ple.ple_embedding.ngram_embedding.shard_1.weight": (48, 32),
    }
    full = {
        "self_attn.q_proj.weight": (128, 64),
        "self_attn.o_proj.weight": (64, 64),
        "self_attn.k_proj.weight": (32, 64),
        "self_attn.v_proj.weight": (32, 64),
        "self_attn.q_norm.weight": (32,),
        "self_attn.k_norm.weight": (32,),
        "self_attn.indexer.index_qk_proj.weight": (96, 64),
        "self_attn.indexer.k_layernorm.weight": (32,),
        "self_attn.indexer.q_layernorm.weight": (32,),
    }
    shapes = {
        "lm_head.weight": (vocab_size, 64),
        f"{TRUNK}.embed_tokens.weight": (vocab_size, 64),
        "mtp.pre_fc_norm_hidden.weight": (256,),
        "mtp.pre_fc_norm_embedding.weight": (64,),
        "mtp.fc_hidden.weight": (64, 64),
        "mtp.fc_embedding.weight": (64, 64),
    }
    for root in (TRUNK, "mtp"):
        shapes.update({f"{root}.hyper_connection_mixer.{k}": v for k, v in mixer.items()})
    for prefix, attention in (
        (f"{TRUNK}.layers.0", linear),
        (f"{TRUNK}.layers.1", full),
        ("mtp.layers.0", full),
    ):
        shapes.update({f"{prefix}.{k}": v for k, v in (common | attention).items()})
    for module, weight in {
        "blocks.0.attn.proj": (32, 32),
        "blocks.0.attn.qkv": (96, 32),
        "blocks.0.norm1": (32,),
        "blocks.0.norm2": (32,),
        "blocks.0.mlp.linear_fc1": (64, 32),
        "blocks.0.mlp.linear_fc2": (32, 64),
        "merger.linear_fc1": (128, 128),
        "merger.linear_fc2": (64, 128),
        "merger.norm": (32,),
        "patch_embed.proj": (32, 3, 2, 16, 16),
    }.items():
        shapes[f"model.visual.{module}.weight"] = weight
        shapes[f"model.visual.{module}.bias"] = weight[:1]
    shapes["model.visual.pos_embed.weight"] = (16, 32)
    return shapes


def test_qwen4_protected_tensor_roles() -> None:
    adapter = registry.adapter_for(MODEL_ID, {"model_type": "qwen4_moe"})
    assert adapter and adapter.adapter_id == "qwen4-moe-v1"
    for name in _shapes(248320):
        role = adapter.classify_tensor(name, SHARD)
        assert role is not None and role != TensorRole.OTHER, name
        if name.startswith("model.visual."):
            assert role == TensorRole.VISION, name
        if name.startswith("mtp."):
            assert role.is_mtp, name


@pytest.fixture(scope="module")
def source(snapshot: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file

    target = tmp_path_factory.mktemp("qwen4-bf16")
    config = read_data(snapshot / "config.json")
    assert config["model_type"] == "qwen4_moe"
    text = config["text_config"]
    assert text["vocab_size"] == 248320
    text.update(
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        full_attention_interval=2,
        hidden_size=64,
        head_dim=32,
        num_attention_heads=2,
        num_key_value_heads=1,
        hc_lowrank=32,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=96,
        shared_expert_intermediate_size=96,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=1,
        linear_num_value_heads=2,
        indexer_head_dim=32,
        indexer_n_heads=2,
        indexer_budget=16,
        ple_layer_ids=[1],
        ple_embed_dim=64,
        heads_per_ngram=1,
        split_ngram_parts=2,
        ngram_vocab_size_base=31,
        make_ngram_vocab_size_divisible_by=32,
        max_position_embeddings=128,
        partial_rotary_factor=0.5,
    )
    text["rope_parameters"].update(partial_rotary_factor=0.5, mrope_section=[3, 3, 2])
    config["vision_config"].update(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=4,
        out_hidden_size=64,
        num_position_embeddings=16,
    )
    write_data(target / "config.json", config)
    shapes = _shapes(text["vocab_size"])
    rng = torch.Generator().manual_seed(7129)
    weights = {
        k: torch.randn(v, generator=rng, dtype=torch.bfloat16).mul_(0.02) for k, v in shapes.items()
    }
    ple = f"{TRUNK}.layers.0.ple.ple_embedding"
    for key, values in {
        "layer_multipliers": [1, 3, 5],
        "ngram_heads_offsets": [0, 31],
        "ngram_heads_vocab_sizes": [31, 37],
    }.items():
        weights[f"{ple}.{key}"] = torch.tensor(values, dtype=torch.int64)
    size = sum(t.numel() * t.element_size() for t in weights.values())
    assert size < 80_000_000
    save_file(weights, str(target / SHARD), metadata={"format": "pt"})
    write_data(
        target / "model.safetensors.index.json",
        {"metadata": {"total_size": size}, "weight_map": dict.fromkeys(weights, SHARD)},
    )
    shutil.copytree(snapshot / "tokenizer-compat", target / "tokenizer-compat")
    for name in ASSETS:
        shutil.copyfile(snapshot / name, target / name)
    return target


@pytest.fixture
def candidate(source: Path) -> QuantizationPlan:
    inventory = inspect_model(source, model_id=MODEL_ID)
    assert inventory.architecture_profile.support_tier is SupportTier.CONVERTIBLE
    report = architecture_prior_report(inventory, profile=ProfileName.GENERAL)
    # The full tokenizer vocabulary dominates this narrow model; its policy floor is 12.1095.
    request = plan_request_for_ladder(
        format_ladder("mxfp4"), profile=ProfileName.GENERAL, target_bpw=12.11, allow_unmeasured=True
    )
    plan = plan_quantization(report, request, allocation_units="fused-module")
    assert conversion_backend(plan) == "mlx-vlm"
    return plan


def test_qwen4_index_and_plan_coverage(
    snapshot: Path, source: Path, candidate: QuantizationPlan
) -> None:
    def families(index: dict[str, str]) -> set[str]:
        return {re.sub(r"(?<=layers\.)\d+|(?<=blocks\.)\d+|(?<=shard_)\d+", "#", k) for k in index}

    upstream = read_data(snapshot / "model.safetensors.index.json")["weight_map"]
    adapter = registry.adapter_for(MODEL_ID, read_data(source / "config.json"))
    assert adapter and all(
        adapter.classify_tensor(k, v) not in (None, TensorRole.OTHER) for k, v in upstream.items()
    )
    index = read_data(source / "model.safetensors.index.json")["weight_map"]
    assert families(index) == families(upstream)
    assert {a.tensor for a in candidate.assignments} == set(index)
    assert {a.bits for a in candidate.assignments} == {4, 8, 16}
    assert all(
        a.bits == 16 for a in candidate.assignments if a.role.is_mtp or a.role == TensorRole.VISION
    )
    assert any(a.role == TensorRole.EXPERT and a.bits == 4 for a in candidate.assignments)


def _check_mtp(source: Path, output: Path) -> None:
    import torch

    with (
        safe_open(source / SHARD, framework="pt") as original,
        safe_open(output / "mtp.safetensors", framework="pt") as saved,
    ):
        saved_names = set(saved.keys())
        original_names = original.keys()
        assert saved_names == {k for k in original_names if k.startswith("mtp.")}
        for k in saved_names:
            a, b = original.get_tensor(k), saved.get_tensor(k)
            assert a.dtype == b.dtype == torch.bfloat16
            assert torch.equal(a.view(torch.int16), b.view(torch.int16)), k
    contract = read_data(output / "mtplx_runtime.json")
    assert contract["arch_id"] == "qwen4-moe-mtp"
    assert contract["runtime_verified"] is False


def _check_fast_tokenizer(source: Path, output: Path) -> list[int]:
    from tokenizers import Tokenizer

    for name in COMPAT:
        assert file_sha256(output / name) == file_sha256(source / "tokenizer-compat" / name)
    tokenizer = Tokenizer.from_file(str(output / "tokenizer.json"))
    sample = "Local fixture"
    ids = tokenizer.encode(sample, add_special_tokens=False).ids
    assert len(ids) >= 2 and tokenizer.decode(ids) == sample
    return ids


def test_qwen4_protected_assets_before_runtime(
    source: Path, candidate: QuantizationPlan, tmp_path: Path
) -> None:
    pytest.importorskip("tokenizers")
    sidecar = _extract_protected_integrated_mtp(source, candidate, tmp_path)
    assert sidecar and sidecar.tensor_count == 31
    _check_mtp(source, tmp_path)
    _copy_qwen4_tokenizer(source, tmp_path)
    _complete_runtime_support_files(source, tmp_path)
    _check_fast_tokenizer(source, tmp_path)
    for name in ("tiktoken.model", "LICENSE"):
        assert file_sha256(tmp_path / name) == file_sha256(source / name)


def _check_vision(source: Path, output: Path, index: dict[str, str]) -> None:
    import torch

    with safe_open(source / SHARD, framework="pt") as original:
        original_names = original.keys()
        for name in original_names:
            if not name.startswith("model.visual."):
                continue
            key = name.replace("model.visual.", "vision_tower.", 1)
            value = original.get_tensor(name)
            if name.endswith("patch_embed.proj.weight"):
                value = value.permute(0, 2, 3, 4, 1)
            with safe_open(output / index[key], framework="pt") as saved:
                result = saved.get_tensor(key)
                assert result.dtype == value.dtype == torch.bfloat16
                assert torch.equal(result.view(torch.int16), value.view(torch.int16)), key


@pytest.fixture
def mlx_cpu(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AXQUANT_FORCE_CPU", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    try:
        mx = pytest.importorskip("mlx.core", exc_type=ModuleNotFoundError)
    except ImportError as exc:
        if "No Metal device available" in str(exc):
            pytest.skip(f"the installed MLX cannot initialize its CPU backend: {exc}")
        raise
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        pytest.importorskip("mlx_vlm.models.qwen4_moe", exc_type=ModuleNotFoundError)
        yield mx
    finally:
        mx.set_default_device(previous)


@pytest.mark.integration
def test_qwen4_cpu_mixed_convert_and_reopen(
    source: Path, candidate: QuantizationPlan, tmp_path: Path, mlx_cpu
) -> None:
    from mlx_vlm.utils import load_model
    from transformers import AutoTokenizer

    output = tmp_path / "pack"
    artifact = convert_model(
        model=str(source),
        plan=candidate,
        output=output,
        source_binding=build_source_plan_binding(candidate, source),
        allow_unmeasured=True,
        ax_engine_manifest="skip",
    )
    assert artifact.logical_parameters == sum(a.parameters for a in candidate.assignments)
    assert mlx_cpu.default_device() == mlx_cpu.Device(mlx_cpu.cpu)
    _check_mtp(source, output)
    config = read_data(output / "config.json")
    assert config["vision_config"] == read_data(source / "config.json")["vision_config"]
    index = read_data(output / "model.safetensors.index.json")["weight_map"]
    assert not any(k.startswith("mtp.") or v == "mtp.safetensors" for k, v in index.items())
    _check_vision(source, output, index)

    observed = set()
    for module, params in config["quantization"].items():
        if isinstance(params, dict):
            observed.add((params["bits"], params["mode"], params["group_size"]))
            for suffix, dtype in (("weight", "U32"), ("scales", "U8")):
                key = f"{module}.{suffix}"
                with safe_open(output / index[key], framework="numpy") as saved:
                    assert saved.get_slice(key).get_dtype() == dtype, key
    assert observed == {(4, "mxfp4", 32), (8, "mxfp8", 32)}
    ids = _check_fast_tokenizer(source, output)
    for name in set(ASSETS) - {"tokenizer_config.json"}:
        assert file_sha256(output / name) == file_sha256(source / name)
    tokenizer = AutoTokenizer.from_pretrained(
        output, local_files_only=True, trust_remote_code=False
    )
    assert tokenizer.encode("Local fixture", add_special_tokens=False) == ids
    model = load_model(output, lazy=False, strict=True)
    logits = model(mlx_cpu.array([ids])).logits
    assert logits.shape == (1, len(ids), config["text_config"]["vocab_size"])
    assert mlx_cpu.all(mlx_cpu.isfinite(logits)).item()
