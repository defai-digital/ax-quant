<div align="center">

<img src="docs/images/ax-quant-banner.svg" alt="" width="100%">

# AX Quant

[![CI](https://github.com/defai-digital/ax-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/defai-digital/ax-quant/actions/workflows/ci.yml)
[![Published release](https://img.shields.io/github/v/release/defai-digital/ax-quant?label=published%20release)](https://github.com/defai-digital/ax-quant/releases/latest)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

</div>

Convert supported Safetensors checkpoints into AXQ model packs for Apple
Silicon and NVIDIA GPUs. AX Quant chooses precision per tensor, keeps
sensitive weights at their protection floors, and records the source,
allocation plan and output checksums.

[Install](#install) · [Convert a checkpoint](#convert) · [Components and workflow](#components-and-workflow) · [Check the evidence](#validation-and-benchmarks) · [Documentation](docs/README.md)

If you already have a compatible model pack, load it with your inference
engine. Use [the model catalog](https://huggingface.co/AutomatosX) to find
published packs and check each card for its runtime and revision.

## Install

Use a Python 3.12 or later virtual environment. The official toolkit release
[`3.2.1`](https://github.com/defai-digital/ax-quant/releases/tag/v3.2.1) is
stable (not a prerelease). It provides the wheel, the source distribution
and `SHA256SUMS.txt` for verifying both. For Apple Silicon, install with the
MLX extra.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'ax-quant[mlx] @ https://github.com/defai-digital/ax-quant/releases/download/v3.2.1/ax_quant-3.2.1-py3-none-any.whl'
ax-quant --version
```

If this version is available on PyPI, install it with a version pin.

```bash
python -m pip install 'ax-quant[mlx]==3.2.1'
```

For CUDA conversion, install the `cuda` extra and a CUDA-enabled PyTorch
build. The base wheel suffices for CPU-only inspection and planning.
[CUDA installation](docs/guides/cuda-nvfp4.md#install-and-convert) · [Install from source](docs/guides/axq-ecosystem.md#install-from-source)

## Convert

### Apple Silicon with MLX

Inspect a local source checkpoint, then create a development pack.

```bash
ax-quant inspect --model /path/to/model-bf16 --output ./architecture_report.json
ax-quant quantize /path/to/model-bf16 --format mxfp4 --output ./model-mxfp4
```

Choose `--format mxfp8` for an MXFP8 trunk. MXFP4 plans target 4.8 bits
per weight by default, including higher-precision weights. Hub inputs
require `--allow-download`. [MLX format presets](docs/guides/axq-ecosystem.md#choose-an-mlx-format) · [DFlash2 target identity](docs/guides/dflash2-targets.md)

### NVIDIA with CUDA

Use a local unquantized Safetensors checkpoint.

```bash
ax-quant quantize-cuda /path/to/model-bf16 \
  --device cuda:0 --allow-unmeasured --output ./model-nvfp4
```

The default NVFP4 W4A16 route packs eligible weights in 4 bits and keeps
16-bit activations. The flag accepts an unmeasured round-to-nearest
allocation for development. The W4A4 route also quantizes activations and
requires calibration. [Review a CUDA plan or calibrate W4A4](docs/guides/cuda-nvfp4.md)

## Components and workflow

![AX Quant inspects a source checkpoint, plans tensor precision, converts through MLX or CUDA, and emits a pack for runtime checks.](docs/images/ax-quant-components.svg)

Use `quantize` or `quantize-cuda` to plan and convert in one command.
Use [the staged workflow](#cli-workflow) when you want to review the
precision plan first. After conversion, [check the exact pack in your
target runtime](#validation-and-benchmarks).

## Formats and runtimes

| Backend | Pack storage | Runtime targets |
| --- | --- | --- |
| MLX | MXFP4, MXFP8, BF16 | AX Engine, MLX-LM, MTPLX, oMLX |
| CUDA | NVFP4, BF16 | vLLM is the primary target |

Model support depends on the architecture, format, runtime and features you
intend to use. See [runtime coverage](docs/guides/axq-ecosystem.md#runtime-coverage)
and [runtime exports](docs/guides/runtime-exports.md) for compatibility checks
and MTP handling. For older affine packs and retired formats, see the
[3.0 migration guide](docs/migrations/migration-v3.0.md).

## Validation and benchmarks

A completed conversion gives you a pack to test. Its output is
development evidence, not a certificate. Check load and generation on the
exact model revision, runtime version and hardware you intend to deploy.

Certificates follow the frozen
[certification contract](docs/contracts/certification-spec-v1.0.md).
A Tier 1 certificate covers the named checkpoint.
A Tier 2 certificate records scoped MTP acceleration.
Publishing the toolkit does not extend this frozen certification contract
to new packs. A toolkit release grants no certificate, and each pack needs
its own. All per-pack certificate records were withdrawn in October 2026
pending re-certification, so the public index lists no active certificates.
[Certification index and withdrawal notice](docs/certifications/README.md) · [Certificate inventory](docs/certifications/full-list.md)

| Evidence | What it covers |
| --- | --- |
| [Qwen3.8-27B on MLX](docs/runbooks/qwen38-27b-mxfp4-flagship.md) | MXFP4 allocation with measured sensitivity and BF16 MTP weights. |
| [CUDA loading and token checks](docs/guides/cuda-nvfp4.md#workstation-edition-development-run) | On a synthetic Qwen3 fixture, vLLM, stock SGLang and AX Engine for SGLang produced identical tokens within each precision. TensorRT-LLM 1.3.0 generated BF16 tokens with a different digest and rejected the NVFP4 pack at load. |
| [Fixed-drafter target sensitivity](docs/guides/tendem-target-sensitivity.md) | A workflow for comparing matched NVFP4 target variants while the drafter stays fixed. The guide publishes no results. |

## CLI workflow

Run `ax-quant support-matrix` and `ax-quant support-policy` to check a model family
before converting. Use `inspect`, `plan` and `convert` for a reviewed MLX
allocation, or `plan-cuda` and `convert-cuda` for CUDA. The
[CLI reference](docs/cli-reference.md) lists the commands and their scope.

## Documentation

- [Documentation index](docs/README.md)
- [AXQ formats and integration guide](docs/guides/axq-ecosystem.md)
- [AXDocLayout development exporter](docs/guides/doclayout.md)
- [Release notes](docs/releases/README.md)

## Related projects

- [AX Engine](https://github.com/defai-digital/ax-engine) runs models with MLX on Apple Silicon.
- [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang) adds CUDA inference and speculative verification to SGLang.
- [AX Tendem](https://github.com/defai-digital/ax-tendem) develops speculative draft models and integrations for MLX and SGLang.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and run
`./scripts/ci-local.sh` to check the change locally.

## License

AutomatosX / DEFAI Digital maintains AX Quant. Current source is licensed
under [Apache 2.0](LICENSE). Published releases through 3.0.1 use MIT.
Dependencies, checkpoints and evaluation datasets retain their own licenses.
