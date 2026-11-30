# AX Quant

[![CI](https://github.com/defai-digital/ax-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/defai-digital/ax-quant/actions/workflows/ci.yml)
[![Latest published release](https://img.shields.io/pypi/v/axquant.svg?label=published%20release)](https://pypi.org/project/axquant/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**The MXFP / NVFP toolkit: reproducible MXFP4, MXFP8 and NVFP4 model packs for MLX and CUDA.**

AX Quant is an independent, [Apache-2.0-licensed](LICENSE) product from **AutomatosX /
DEFAI Digital**. It allocates per-tensor precision, preserves sensitive model
components, and binds the source, plan and output bytes to reproducible
validation evidence. It does not train the source model or add capabilities.

The repository, Python distribution and primary command use `ax-quant`.
See [Install](#install) for the published release and the renamed source checkout.

We want **AXQ** model packs to be easy to produce, inspect and adopt across
inference tools. Independent producers, runtime integrations and community
forks are welcome. See [AXQ formats and runtime targets](docs/guides/axq-ecosystem.md)
for existing contracts, integration guidance and current limitations.

AX Quant writes exactly five storage formats and nothing else:

| Backend | Storage formats | Runtime targets | Support policy |
| --- | --- | --- | --- |
| MLX (Apple Silicon) | **MXFP4, MXFP8, BF16** | **MLX-LM, MTPLX, oMLX, AX Engine** | First-class compatibility targets where the runtime supports the model, physical format and requested features; each combination needs validation |
| CUDA (NVIDIA) | **NVFP4, BF16** | **vLLM** as the primary target | NVFP4 W4A16 and calibrated W4A4 development exports; qualification depends on the model, GPU, kernel and vLLM version |

Affine integer storage (2/3/4/6/8-bit), AWQ/GPTQ/DWQ refined affine packing,
FP8 and mixed budget lanes were removed in 3.0.0. Protection floors that used
to be affine 8-bit are MXFP8. AX Quant still inspects and validates existing
affine packs. See the [3.0 migration note](docs/migrations/migration-v3.0.md).

AX Engine is optimized for AXQ on Apple Silicon. Portable model loading does
not require AX Engine; its additional optimizations and performance claims
need their own evidence. Runtime targets are a product commitment, not a claim
that every model works in every runtime today.

The current development flagship is **Qwen3.8-27B MXFP4 with default-on MTP**.
Its [coding calibration study](docs/runbooks/qwen38-27b-mxfp4-flagship.md) uses
measured sensitivity, a matched storage budget, protected BF16 MTP weights,
and separate task-quality and runtime validation.

The latest official toolkit release is [`3.0.1`](https://pypi.org/project/axquant/3.0.1/)
(not a prerelease). The historical validated-toolkit pin is
`axquant[mlx]==1.8.1`. Toolkit versions and model certificates are tracked separately.
The 2.0 line opens the experimental
[native CUDA NVFP4 backend](docs/guides/cuda-nvfp4.md) — RTN NVFP4 W4A16 exports
plus an opt-in calibrated W4A4 path — alongside the MLX planning line and its
joint weight/KV diagnostics (`diagnose-joint`, `plan-joint`) as development
evidence. CUDA runtime and quality certification remain open. All per-pack
certificate records were withdrawn on 2026-10-03 pending re-certification, so
there is currently **no** certified pack revision on the live catalog; the
certification index is the source of truth for what is certified today.

The [CUDA benchmark guide](docs/guides/cuda-nvfp4.md#compare-cuda-runtimes)
compares vLLM, stock SGLang, AX Engine for SGLang and TensorRT-LLM using
matched token inputs. The RTX PRO 6000 Blackwell Workstation Edition
(96 GB) is the reference GPU for these development comparisons.

AXDocLayout RT-DETRv2 has a separate [development storage exporter](docs/guides/doclayout.md)
for NVFP4, MXFP4 and MXFP8, with FP32 reference execution.

Version 2.1 adds [explicit oMLX/MTPLX runtime exports](docs/guides/runtime-exports.md)
and manifest-bound compatibility checks for future MLX conversions. Unknown
peer profiles fail closed; static format checks do not establish generation
or certification. See the [installation instructions](#install) for the released toolkit.

Use the PyPI package for the published release. You do not need to clone this repository.

## Related projects

- [AX Engine](https://github.com/defai-digital/ax-engine) — Runs models on Apple Silicon with MLX.
- [AX Engine for SGLang](https://github.com/defai-digital/ax-engine-sglang) — Runs CUDA inference and speculative verification through SGLang.
- [AX Tendem](https://github.com/defai-digital/ax-tendem) — Develops speculative draft models and integrations for MLX and SGLang.

## Who it is for

- You ship or evaluate MLX models on Apple Silicon, or experimental CUDA
  models for vLLM, and need controlled precision allocation.
- You need reproducible artifacts: pinned source, exact plan, measured BPW,
  checksums, and runtime metadata in every output.
- You publish packs and want fail-closed gates between a development
  checkpoint and a public quality or speed claim.

The conversion workflow expects a supported checkpoint at the `convertible`
tier or above. Training, GGUF export and arbitrary model-family conversion
are outside this workflow. Inspection, planning and reporting work without MLX.

## How it compares

| Tool | Strength | What AX Quant adds |
| --- | --- | --- |
| `mlx_lm.convert` | Fast HF-to-MLX conversion, affine / MXFP recipes | Architecture roles, hard protection floors, budget allocation, coverage checks, provenance-bound artifacts |
| MLX learned quants | Dynamic per-layer bit selection, DWQ / AWQ / GPTQ | MXFP-only per-tensor planning under policy, replayable artifact graph, governed claim labels |
| Community MLX scripts | Speed of experimentation, broad coverage | Reproducibility, completeness checks, refusal of ambiguous success |
| llama.cpp quantize | GGUF breadth, cross-platform serving | Native Apple/MLX packs, AX Engine metadata, MTP and multimodal sidecar protection |

## Design beliefs

1. **Open formats and independent adoption.** MLX exports use public MLX
   packing; the CUDA exporter writes documented NVFP4 layouts for vLLM's
   compressed-tensors interface. AXQ adds precision policy and verifiable
   provenance. Format conformance and runtime execution are separate checks.
2. **Floors are constraints, not suggestions.** Sensitive components are
   never sacrificed to hit a pretty BPW number; infeasible budgets adjust
   or refuse, with a record.
3. **Prior, measurement, and certification are different things.**
   Architecture priors suit fast development; calibrated measurement
   supports allocation; only complete quality and hardware evidence
   supports a public claim.
4. **Success must be complete.** Every module a plan claims to quantize
   must actually be processed by the backend — no silent fallback.
5. **Claims follow artifact identity.** Quality, size, and speed claims
   belong to one source revision, one plan, one set of bytes, and one
   runtime and profile — never to a family by association.
6. **Certification aims at reproducibility, not universality.** A single
   factory host class keeps comparisons honest; checkpoint (Tier 1) and
   MTP acceleration (Tier 2) claims stay separate.

## Install

**Python 3.12 or later**, the same floor as
[AX Engine](https://github.com/defai-digital/ax-engine). The MLX quick start
below needs an Apple Silicon Mac and the `mlx` extra. For experimental CUDA
conversion targeting vLLM, use the separate
[CUDA installation and conversion guide](docs/guides/cuda-nvfp4.md).

Check `python3 --version` first. The macOS system `python3` is older than 3.12;
install Python 3.12 or 3.13 from [python.org](https://www.python.org/downloads/macos/)
or with `brew install python@3.13`, then create the venv with that interpreter
(for example `python3.13 -m venv .venv`).

**Always install into a virtual environment.** A bare system-wide install
fails with `externally-managed-environment`; do **not** pass
`--break-system-packages`. Copy the block as a whole (plain ASCII quotes;
single-quote the extra so zsh does not treat `[mlx]` as a glob):

### Published release from PyPI

Version 3.0.1 is published under the original PyPI name `axquant`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install 'axquant[mlx]==3.0.1'
axquant --help
```

Release 3.0.1 installs the `axquant` command. Use that spelling in the examples
below when running the published release. For inspection and planning without
Metal, install `axquant==3.0.1` without extras. For a global CLI, use
`brew install pipx` and `pipx install 'axquant[mlx]==3.0.1'`.

### Renamed source checkout

Install from a checkout containing the rebrand to use the `ax-quant` command
shown throughout these docs. Run these commands from the repository root in a
fresh virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install '.[mlx]'
ax-quant --version
```

For CPU-only inspection and planning, run `python -m pip install .`. The
`ax-quant` distribution also provides the `axquant` command for existing
scripts, and Python code still imports `axquant`. See the
[documentation index](docs/README.md#project-name-and-identifiers) for AXQ pack
and schema identifiers.

Wheels and checksums also ship on
[GitHub Releases](https://github.com/defai-digital/ax-quant/releases).

## Convert

Point `quantize` at a local BF16 Safetensors directory. `--target-bpw`
defaults to 4.8. The result is a **development** checkpoint — good for
trying the model locally, not a public quality or speed claim.

```bash
ax-quant quantize /path/to/model-bf16
```

### Choose an MLX format

```bash
ax-quant --version
ax-quant formats --backend mlx
ax-quant quantize /path/to/model-bf16 --format mxfp4
ax-quant quantize /path/to/model-bf16 --format mxfp8
```

`mxfp4` is an MXFP4 trunk with MXFP8 and BF16 protection floors; `mxfp8` is
an MXFP8 trunk. Storage follows allocation bits: 4-bit is MXFP4, 8-bit is
MXFP8 (both group 32), 16-bit is BF16. Omitting `--format` keeps the mixed
4.8-BPW prior planner over the same three formats. Packs are named
`AX-<model>-MLX-AXQ-MXFP4`, `-MXFP4-attn8` (attention raised to MXFP8 after a
measured study) or `-MXFP8`. Presets use architecture priors and remain
development evidence. See [format behavior and runtime coverage](docs/guides/axq-ecosystem.md).

```bash
# Choose the bit budget and output folder
ax-quant quantize /path/to/model-bf16 --target-bpw 4.8 --output ./ax-quant-output

# Hugging Face id (downloads only when you pass --allow-download)
ax-quant quantize Qwen/Qwen3.6-27B --allow-download --revision COMMIT_SHA

# Confirm the family is convertible before spending the convert
ax-quant inspect --model /path/to/model-bf16 --output inventory.json
```

For a model and physical format supported by MLX-LM, load the output with:

```bash
python -m pip install -U mlx-lm
mlx_lm.generate --model ./ax-quant-output --prompt "Hello" --max-tokens 64 --temp 0.0
```

For MTPLX, oMLX and AX Engine, check the exact pack's runtime requirements in
the [runtime guide](docs/guides/axq-ecosystem.md#runtime-coverage).
Some models need a distinct [runtime export](docs/guides/runtime-exports.md).
Text generation does not establish vision, audio or MTP support.

Prefer a ready-made pack? The live catalog is on
[AutomatosX on Hugging Face](https://huggingface.co/AutomatosX) — packs,
model cards, and certification status. This README deliberately does not
mirror the pack list.

Conversion needs enough unified memory for the source model. Not every
Hugging Face model is convertible: run `ax-quant support-matrix` and
`ax-quant support-policy` for the registry-derived tier
(`certified` / `convertible` / `inspect-only`) before beginning work.

## How it works

```text
BF16 Safetensors checkpoint (pin a revision for measured/release evidence)
                         |
                         v
        inspect -> plan -> convert -> runtime-check / validate
           |                |
           |                +-- mixed-precision MLX checkpoint
           |                    + plan, manifest, checksums, provenance
           |                    + AX Engine / MLX runtime metadata
           +-- inventory with protection boundaries
```

Most users only need [Install](#install) and [Convert](#convert). The
staged journey (inspect → plan → convert → validate → publish) is for
measured releases and public claims; see the
[certification operator guide](docs/guides/flagship-certification.md).

## Input and output

For the MLX workflow above, **input** is an unquantized Safetensors checkpoint of a family at the
`convertible` tier or above, converted through the promoted public backend
(MLX-LM for text, MLX-VLM / MLX-Audio with BF16-protected modality towers
for vision and audio). A pinned source revision is mandatory for measured
sensitivity and release evidence; an unpinned local source is permitted
only for development.

**Output:** a portable MLX model directory with mixed-precision weights,
the exact quantization plan, a checksum-bound artifact manifest recording
authoritative parameters and measured BPW, runtime metadata for the
supported runtimes, and byte-preserved MTP / modality sidecars unless an
explicit validated transform is selected. The language-model output stays
usable as a standard MLX checkpoint; AX Engine reads the extra metadata.

CUDA exports have separate versioned plans and manifests targeting vLLM;
see [CUDA NVFP4](docs/guides/cuda-nvfp4.md). MLX and CUDA packs have distinct
physical layouts and are not interchangeable just because both use four-bit
values. AXDocLayout uses a separate custom development storage format.

## CLI workflow

Run `ax-quant COMMAND --help` for the full options of any command. The main
entry points are `quantize` (one-command development conversion), `inspect`,
`analyze`, `plan`, `convert`, and `verify-cert` (offline certificate
check). The complete command table lives in the
[CLI reference](docs/cli-reference.md).

## Certification

The existing certification workflow is AX Engine-bound and separates
checkpoint claims from acceleration claims. Making other runtimes first-class
compatibility targets does not extend this frozen certification contract:

- **Tier 1 (checkpoint):** size, matched quality, conversion integrity,
  and standard-runtime compatibility for one exact revision.
- **Tier 2 (MTP, scoped):** greedy exactness plus token-weighted ≥1.20×
  and prompt-median ≥1.10× decode speedup on named authorizing workloads —
  measured evidence for that pack, engine build, and host only.

Official MLX conversion, Tier 1, and Tier 2 evidence are produced on one factory
host class: **Mac Studio, M2 Ultra, 192 GB unified memory**. Records name
the hardware spec, never a machine identity.

The rules are frozen in the
[Certification Spec v1.0](docs/contracts/certification-spec-v1.0.md); the
verdicts live in [docs/certifications/](docs/certifications/README.md),
including the [full list](docs/certifications/full-list.md) of every
record. A certificate never promotes a family by association.

## Documentation

Index: [docs/README.md](docs/README.md).

| I want to … | Start with |
| --- | --- |
| Quantize a model | [Convert](#convert), then the [CLI reference](docs/cli-reference.md) |
| Adopt AXQ or integrate a runtime | [AXQ formats and runtime targets](docs/guides/axq-ecosystem.md), [environment compatibility](docs/guides/compatibility.md) |
| Understand or verify an artifact | [Affine-U32 v1 contract](docs/contracts/axq-pack-interchange-v1.md), [certification status](docs/certifications/README.md) |
| Operate certification | [Certification operator guide](docs/guides/flagship-certification.md), [Certification Spec v1.0](docs/contracts/certification-spec-v1.0.md) |
| Contribute code | [Development](#development), [CONTRIBUTING.md](CONTRIBUTING.md), [CI root causes](docs/guides/ci-root-causes.md) |

Product requirements, the architecture decision register, technical
specifications, and the independent-implementation policy are maintained
internally and are not published in this repository.

## Development

CI splits surfaces on purpose: Ubuntu runs the non-MLX gate, macOS runs
the MLX suite. Prefer the local CI mirror:

```bash
./scripts/ci-local.sh
```

```bash
.venv/bin/pytest
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/mypy src
```

Tests use small synthetic Safetensors fixtures and do not require real
model weights. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Contributing

**Developers are welcome to help build AX Quant and grow the AXQ ecosystem.**
[Fork AX Quant](https://github.com/defai-digital/ax-quant/fork), try a focused
change, and open a pull request against `main`. First-time contributors and
independent runtime or model-tool authors are welcome.

Useful starting points include documentation, reproducible bug reports,
synthetic tests, CLI usability, MLX-LM / MTPLX / oMLX / AX Engine integrations,
and vLLM compatibility. Many contributions need no Apple hardware, GPU or
model downloads. Share the checks you can run; maintainers can help identify
the additional evidence needed for hardware-specific work.

Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup and the fork-to-PR workflow.
Small fixes can go straight to a PR. For a new architecture, format or major
API change, start a [GitHub issue](https://github.com/defai-digital/ax-quant/issues/new/choose)
to agree on scope and validation. Draft PRs are welcome for early feedback.

## License

AX Quant source in this checkout is licensed under the [Apache License 2.0](LICENSE).
Previously published releases through 3.0.1 were distributed under MIT. Dependencies, model
checkpoints, calibration datasets, and external tools retain their own
licenses.
