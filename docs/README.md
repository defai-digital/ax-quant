# AX Quant documentation

## Start here

| Goal | Guide |
| --- | --- |
| Install the toolkit | [Wheel quick start](../README.md#install) or [install from source](guides/axq-ecosystem.md#install-from-source) |
| Convert a model on Apple Silicon | [MLX quick start](../README.md#apple-silicon-with-mlx), [format selection](guides/axq-ecosystem.md#choose-an-mlx-format) |
| Convert a model on NVIDIA | [CUDA NVFP4](guides/cuda-nvfp4.md), [embedding packs](guides/cuda-nvfp4-embeddings.md), [Nemotron MTP packs](guides/nemotron-mtp-packs.md) |
| Check model and runtime coverage | [CLI reference](cli-reference.md), [runtime coverage](guides/axq-ecosystem.md#runtime-coverage), [runtime exports](guides/runtime-exports.md), [known issues](guides/known-issues.md) |
| Compare CUDA runtimes | [Benchmark procedure](guides/cuda-nvfp4.md#compare-cuda-runtimes), [RTX PRO 6000 results](guides/cuda-nvfp4.md#workstation-edition-development-run) |
| Measure target sensitivity with Tendem | [Fixed-drafter CUDA study](guides/tendem-target-sensitivity.md) |
| Work with speculative decoding | [DFlash2 target identity](guides/dflash2-targets.md), [MTP model packs](guides/mtp-hub-models.md), [route evidence](guides/runtime-exports.md#capture-directly-from-ax-engine) |
| Verify an AXQ pack | [Schema catalog](guides/schema-catalog.md), [microscaling formats](guides/microscaling.md), [affine-U32 interchange v1](contracts/axq-pack-interchange-v1.md) |
| Check certification | [Current certificate index](certifications/README.md), [frozen contract](contracts/certification-spec-v1.0.md), [historical campaign procedures](guides/flagship-certification.md) |
| Contribute | [Contributor guide](../CONTRIBUTING.md), [CI troubleshooting](guides/ci-root-causes.md) |

## Project name and identifiers

AX Quant 3.1 and later use the `ax-quant` distribution and CLI, with
`axquant` as a CLI alias. Releases through 3.0.1 used the `axquant`
distribution. Python imports remain `axquant`.

AXQ names the model-pack format family. Artifacts keep their established
filenames and schema IDs, including `axquant_manifest.json` and
`axquant.artifact.v3`.

## Operators and integrators

- [AXQ integration guide](guides/axq-ecosystem.md)
- [Environment compatibility](guides/compatibility.md) and [D3 compatibility](guides/d3-runtime-compatibility.md)
- [Expert SSD streaming](guides/expert-ssd-stream.md)
- [Qwen3.8-27B MXFP4 study](runbooks/qwen38-27b-mxfp4-flagship.md) and [model-family runbooks](runbooks/)
- [AXDocLayout development storage](guides/doclayout.md)

## Releases and migrations

- [Release notes](releases/README.md)
- [3.0 format migration](migrations/migration-v3.0.md)
- [Runtime export schema migration](migrations/runtime-exports.md)
- [Historical affine six-bit catalog](guides/mlx-affine6-catalog.md) and [publication evidence](reports/mlx-affine6-catalog-2026-10-24.md)
- [Development reports](reports/), [evaluation data](eval/) and [model card drafts](hub-cards/)
