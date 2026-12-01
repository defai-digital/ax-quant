# AXQ formats and runtime targets

AX Quant is an independent Apache-2.0-licensed AutomatosX / DEFAI Digital product.
AXQ is the model-pack ecosystem: physical weights plus versioned, checksum-bound
metadata and evidence. It is not a single new tensor datatype. Producers and
readers can adopt the published contracts without depending on AX Engine.

## Install from source

Start with the [wheel quick start](../../README.md#install) for the published
`ax-quant` release. To run the current source with Python 3.12 or later,
create a virtual environment at the root of an AX Quant checkout:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[mlx]'
ax-quant --version
```

Use `python -m pip install .` for CPU-only inspection and planning. On
NVIDIA, select the CUDA extra and a matching CUDA-enabled PyTorch build.
[CUDA installation and conversion](cuda-nvfp4.md#install-and-convert)

## Choose an MLX format

AX Quant 3.0 writes MLX MXFP4, MXFP8 and BF16, and CUDA NVFP4 and BF16.

| MLX preset | Base representation | Default target BPW | Qualification limits |
| --- | --- | --- | --- |
| `mxfp4` | MXFP4 blocks | 4.8 | Protection floors are MXFP8 or BF16 |
| `mxfp8` | MXFP8 blocks | 8.8 | BF16 where policy requires; planning priors are not measured MXFP8 sensitivity |

Presets use group size 32. Protected tensors retain their applicable higher
floors, and the planner can raise the target to the policy minimum. Reported
BPW includes metadata and protected tensors. `--target-bpw` can override the
budget; an explicit preset fails if no base-bit allocation survives planning.
`--format` cannot combine with a recipe or measured ladder. Without it, the
prior planner targets 4.8 BPW over the same three formats. All presets
produce development evidence. Conversion does not prove quality or speed.

Check the family with `ax-quant support-matrix` and inspect the source before
running a conversion. For a model supported by MLX-LM, you can also run a
text-generation smoke on the output:

```bash
ax-quant inspect --model /path/to/model-bf16 --output inventory.json
ax-quant quantize /path/to/model-bf16 --format mxfp4 --output ./model-mxfp4
mlx_lm.generate --model ./model-mxfp4 --prompt "Hello" --max-tokens 64 --temp 0.0
```

Pin the exact source revision for measured studies. Local copies of
admitted DFlash2 targets also need the model identity and immutable source
revision when using the source checkout. [DFlash2 target identity](dflash2-targets.md)

## Runtime coverage

| Target | Implemented path | Evidence still required |
| --- | --- | --- |
| MLX-LM | Public conversion backend and text generation smoke | Exact model, format and version; vision/audio use their dedicated backends |
| MTPLX | Explicit export profiles and MTP sidecar conventions | Supported architecture profile plus load, generation and MTP off/on checks |
| oMLX | Explicit export profiles and compatibility metadata | Supported architecture profile plus load, generation and requested features |
| AX Engine | Manifest integration, runtime checks and existing certification tooling | Exact artifact/runtime binding; optimizations need separate performance evidence |
| vLLM | Primary CUDA NVFP4 target, compressed-tensors exports | GPU/kernel/version compatibility and model-specific execution evidence |

See [runtime exports](runtime-exports.md) for actual profile coverage. Unknown
peer profiles fail closed. A static compatibility receipt does not prove
execution. A runtime supporting the source model does not automatically mean
it supports every AXQ format, modality or MTP layout. Existing certificates
retain their original runtime scope; no cross-runtime certification is implied.

The [CUDA benchmark guide](cuda-nvfp4.md#compare-cuda-runtimes) compares vLLM,
stock SGLang, AX Engine for SGLang and TensorRT-LLM with matched token inputs.
Results cover the checkpoint, hardware and runtime settings named in each
run. The [Workstation Edition run](cuda-nvfp4.md#workstation-edition-development-run)
includes a TensorRT-LLM 1.3.0 load failure for the AX Quant W4A16 pack.

## Build an integration

Start with the [frozen pack interchange v1 contract](../contracts/axq-pack-interchange-v1.md)
and the [certification contract](../contracts/certification-spec-v1.0.md).
Interchange v1 covers its specified affine U32 packing, not every microscaling
or CUDA layout. Read the relevant manifest schema and physical quantization
configuration; reject unknown versions and unsupported layouts explicitly.
Keep immutable artifact digests and runtime evidence together. Layout or
precision changes require a new variant and new evidence.

Forks, independent readers, exporters, conformance fixtures and runtime tests
are welcome under the [Apache License 2.0](../../LICENSE). Open a focused issue or PR
with the model architecture, physical format, runtime version and reproducible
result. Start with [CONTRIBUTING](../../CONTRIBUTING.md); you do not need model
weights or accelerator hardware to improve docs, schemas or synthetic tests.
