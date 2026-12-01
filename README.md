# AX Quant

[![CI](https://github.com/defai-digital/ax-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/defai-digital/ax-quant/actions/workflows/ci.yml)
[![Published release](https://img.shields.io/github/v/release/defai-digital/ax-quant?label=published%20release)](https://github.com/defai-digital/ax-quant/releases/latest)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Build reproducible MXFP and NVFP model packs for Apple Silicon and NVIDIA GPUs.**

AX Quant converts supported Safetensors checkpoints into AXQ packs. It
allocates precision per tensor, protects sensitive weights, and records the
source, plan and output checksums so you can reproduce and verify a pack.

[Convert a model](#convert) · [Browse model packs](https://huggingface.co/AutomatosX) ·
[Read the documentation](docs/README.md)

## Install

Use Python 3.12 or later for the quick start. The official toolkit release
[`3.2.0`](https://github.com/defai-digital/ax-quant/releases/tag/v3.2.0) is stable
(not a prerelease) and uses the `ax-quant` package and CLI name. On Apple
Silicon, install the MLX extra in a virtual environment:

```bash
python3 --version
python3 -m venv .venv
source .venv/bin/activate
python -m pip install 'ax-quant[mlx] @ https://github.com/defai-digital/ax-quant/releases/download/v3.2.0/ax_quant-3.2.0-py3-none-any.whl'
ax-quant --version
```

When the release is available on PyPI, you can use the same version pin:

```bash
python -m pip install 'ax-quant[mlx]==3.2.0'
```

For NVIDIA GPUs, follow the [CUDA installation guide](docs/guides/cuda-nvfp4.md#install-and-convert).
For CPU-only inspection and planning, omit `[mlx]`.
For an editable or source installation, see the
[source checkout guide](docs/guides/axq-ecosystem.md#install-from-source).

## Convert

### Apple Silicon with MLX

Pass a local BF16 Safetensors checkpoint and an output path:

```bash
ax-quant quantize /path/to/model-bf16 --format mxfp4 --output ./model-mxfp4
```

Choose `--format mxfp8` for an MXFP8 trunk. With no format preset, the
planner targets 4.8 bits per weight while enforcing the model's protection
floors. Hub IDs require `--allow-download`. Conversion also checks the
identity of [DFlash2 targets](docs/guides/dflash2-targets.md).

### NVIDIA with CUDA

After installing the CUDA extra with a compatible CUDA-enabled PyTorch
build, convert a local unquantized checkpoint:

```bash
ax-quant quantize-cuda /path/to/model-bf16 \
  --device cuda:0 --allow-unmeasured --output ./model-nvfp4
```

This creates an NVFP4 W4A16 development pack. For staged planning or
calibrated W4A4, use the [CUDA conversion guide](docs/guides/cuda-nvfp4.md).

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

- **Model validation.** Conversion produces development evidence. Generation,
  quality and speed claims require evidence for the exact pack revision.
  Publishing the toolkit does not extend this frozen certification contract.
  See the [certification spec](docs/contracts/certification-spec-v1.0.md). The
  [certification index](docs/certifications/README.md) and
  [complete inventory](docs/certifications/full-list.md) track pack-level
  verdicts. Tier 1 covers the checkpoint. Tier 2 covers scoped MTP acceleration.
- **MLX development.** The [Qwen3.8-27B MXFP4 study](docs/runbooks/qwen38-27b-mxfp4-flagship.md)
  uses measured allocation and protects BF16 MTP weights. For speculative
  route checks, see [DFlash2 target identity](docs/guides/dflash2-targets.md).
- **CUDA development.** On the RTX PRO 6000 Blackwell Workstation Edition
  (96 GB), vLLM, stock SGLang and AX Engine for SGLang generated matching
  tokens for each precision of a synthetic Qwen3 fixture. TensorRT-LLM
  1.3.0 ran BF16 with different output tokens and failed to load the
  NVFP4 W4A16 pack. See the [measured results](docs/guides/cuda-nvfp4.md#workstation-edition-development-run)
  and [benchmark setup](docs/guides/cuda-nvfp4.md#compare-cuda-runtimes).
- **Fixed-drafter research.** Prepare NVFP4 target ablations with one layer
  retained in BF16 and compare matched replay and serving captures.
  [Tendem target sensitivity guide](docs/guides/tendem-target-sensitivity.md)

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
