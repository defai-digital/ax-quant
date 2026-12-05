"""Qwen4 BF16 routed stacks to per-expert compressed-tensors NVFP4A16 linears."""

from __future__ import annotations

import fnmatch
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from axquant.errors import ArtifactError, PlanningError
from axquant.schema import Inventory, TensorRole
from axquant.schema.cuda import QWEN4_ROUTED_STACK, CudaTensorAllocation

ADAPTER_ID = "qwen4-moe-v1"
_TOKENIZER_COMPAT = (
    "tokenizer-compat/chat_template.jinja",
    "tokenizer-compat/merges.txt",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/tokenizer_config.json",
    "tokenizer-compat/vocab.json",
)
_RUNTIME_ASSETS = (
    "LICENSE",
    "config.json",
    "encoding_qwen4.py",
    "tokenization_qwen4.py",
    "tokenizer_config.json",
    "tiktoken.model",
)
_OTHER_ASSETS = (
    "README-tokenizer.md",
    "configuration.json",
    "generation_config.json",
    "preprocessor_config.json",
    "processing_qwen4.py",
    "processor_config.json",
    "qwen4_detector.py",
    "video_preprocessor_config.json",
)


def source_assets(source: Path) -> set[str]:
    required = set(_RUNTIME_ASSETS)
    if (source / "tokenizer-compat").exists():
        required.update(_TOKENIZER_COMPAT)
    missing = sorted(name for name in required if not (source / name).is_file())
    if missing:
        raise ArtifactError(f"Qwen4 source is missing license or tokenizer assets: {missing}")
    return required | {name for name in _OTHER_ASSETS if (source / name).is_file()}


def expert_projections(stack_name: str, experts: int) -> Iterator[tuple[str, ...]]:
    unit, projection = stack_name.rsplit(".", 1)
    projections = ("gate_proj", "up_proj") if projection == "gate_up_proj" else ("down_proj",)
    for expert in range(experts):
        yield tuple(f"{unit}.{expert}.{proj}" for proj in projections)


def allocate_stacks(
    inventory: Inventory, config: dict[str, Any], patterns: list[str]
) -> tuple[list[CudaTensorAllocation], list[str], int]:
    text = config["text_config"]
    dimensions = [
        text.get(key)
        for key in ("num_hidden_layers", "num_experts", "hidden_size", "moe_intermediate_size")
    ]
    if not all(type(size) is int and size > 0 for size in dimensions):
        raise PlanningError("Qwen4 expert geometry requires positive integer dimensions")
    layers, experts, hidden, intermediate = dimensions
    if hidden % 128 or intermediate % 64:
        raise PlanningError("Qwen4 Marlin MoE requires hidden % 128 and intermediate % 64 == 0")
    shapes = {
        "gate_up_proj": (experts, 2 * intermediate, hidden),
        "down_proj": (experts, hidden, intermediate),
    }
    expected = {
        f"model.language_model.layers.{layer}.mlp.experts.{projection}": shape
        for layer in range(layers)
        for projection, shape in shapes.items()
    }
    stacks = {
        tensor.name: tensor
        for tensor in inventory.tensors
        if tensor.name.startswith("model.language_model.layers.") and ".mlp.experts." in tensor.name
    }
    if stacks.keys() != expected.keys():
        raise PlanningError("Qwen4 requires exactly one bare gate/up and down stack per MoE layer")
    keep_units = set()
    for name, tensor in stacks.items():
        if (
            tensor.shape != expected[name]
            or tensor.dtype != "BF16"
            or tensor.role != TensorRole.EXPERT
        ):
            raise PlanningError(f"Unexpected Qwen4 BF16 expert stack layout: {name}")
        if (
            not tensor.quantizable
            or tensor.protected_recommendation
            or tensor.tied_to is not None
            or any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)
            or (
                patterns
                and any(
                    fnmatch.fnmatchcase(prefix + ".weight", pattern)
                    for projections in expert_projections(name, experts)
                    for prefix in projections
                    for pattern in patterns
                )
            )
        ):
            keep_units.add(name.rsplit(".", 1)[0])
    allocations = []
    estimated_bytes = 0
    for tensor in sorted(inventory.tensors, key=lambda item: item.name):
        selected = tensor.name in stacks and tensor.name.rsplit(".", 1)[0] not in keep_units
        reason = "Source precision preserved outside selected Qwen4 routed expert tables"
        if selected:
            count = experts * (2 if tensor.name.endswith(".gate_up_proj") else 1)
            estimated_bytes += tensor.parameters * 9 // 16 + 4 * count
            reason = f"Unmeasured RTN of {count} expert matrices with per-expert global scales"
        else:
            estimated_bytes += tensor.storage_bytes
        allocations.append(
            CudaTensorAllocation(
                tensor_name=tensor.name,
                source_file=tensor.file,
                shape=tensor.shape,
                dtype=tensor.dtype,
                role=tensor.role,
                method="nvfp4" if selected else "preserve",
                reason=reason,
            )
        )
    if not any(item.method == "nvfp4" for item in allocations):
        raise PlanningError("No complete Qwen4 routed expert table selected for NVFP4")
    return allocations, patterns, estimated_bytes


def runtime_ignore(allocations: list[CudaTensorAllocation]) -> str:
    # SGLang probes the unfused expert projections when selecting the fused MoE scheme.
    # The unit must begin at a trunk `layers.` root: SGLang builds the native MTP
    # draft under the `mtp` prefix (qwen4_exp_mtp.py), so its BF16 experts stay ignored.
    layers = set()
    for item in allocations:
        if item.method == "nvfp4":
            match = QWEN4_ROUTED_STACK.fullmatch(item.tensor_name)
            if match is None:
                raise PlanningError(f"Unexpected Qwen4 NVFP4 target: {item.tensor_name}")
            layers.add(match[1])
    layer_ids = "|".join(sorted(layers, key=int))
    trunk = r"(?:model\.language_model\.|language_model\.model\.|model\.|language_model\.)?layers\."
    unit = rf"{trunk}(?:{layer_ids})\.mlp\.experts"
    projection = r"(?:\.[0-9]+\.(?:gate_proj|up_proj|down_proj)(?:\.linear)?)?"
    return rf"re:^(?!{unit}{projection}$).*"
