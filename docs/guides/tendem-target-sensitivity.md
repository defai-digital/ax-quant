# Fixed-drafter CUDA target sensitivity

This development workflow measures how one target precision change affects a
fixed drafter. Start with an unquantized BF16 Qwen3.8-27B source and an exact
local Tendem checkpoint. The Tendem source release does not contain that
checkpoint. Use a CUDA runtime that can load both models and record the
runtime revision, GPU SKU, driver and routes.
Run the commands from the AX Quant source archive or a repository checkout
at the matching release tag. The profiler script is included in the source
archive.

## Prepare the two target packs

Before looking at results, record the source revision, the drafter's actual
feature-tap indices, the ablation layer and the workload. To test an
upstream layer, use the same tap indices and change only the ablation layer.
The example uses the public 27B DFlash2 tap indices. Confirm that the pinned
Tendem checkpoint uses them before running the study.

```bash
python scripts/profile_tendem_sensitivity.py prepare \
  --source /path/to/27b-bf16 --drafter /path/to/tendem \
  --model-id Qwen/Qwen3.8-27B --revision SOURCE_COMMIT_SHA \
  --tap-layers 5 19 33 47 61 --preserve-layer 19 \
  --allow-unmeasured --output study

ax-quant convert-cuda /path/to/27b-bf16 --device cuda:0 \
  --plan study/baseline-plan.json --allow-unmeasured --output baseline
ax-quant convert-cuda /path/to/27b-bf16 --device cuda:0 \
  --plan study/candidate-plan.json --allow-unmeasured --output candidate
```

The baseline is the standard NVFP4 W4A16 plan. The candidate preserves
otherwise quantizable projections in the selected layer in their original
BF16. Plan generation applies the normal CUDA fused-unit constraints, and
`study.json` records the actual set of changed tensors and both estimated
weight sizes. The existing protections for the embedding, output head and
native MTP remain in force.

## Collect serving runs

Use four separate launches in a pinned CUDA regime. Run each target in
direct mode and with the same fixed Tendem drafter and speculative profile.
Use the same GPU, ordered token prompts, generation length, launch flags that
apply to both routes, and repetition counts. Disable prefix reuse. Repeat
with different launch orders to account for warm caches and thermal effects.
Keep any instrumented replay server out of this timing comparison.

The collector uses SGLang's loopback `/generate` API. The prompt file is a
JSON array of token ID arrays. The example captures the candidate speculative lane
from an already running server.

```bash
python scripts/profile_tendem_sensitivity.py collect-serving \
  --port 30000 --prompts prompts.json --capture-dir captures/candidate-spec \
  --concurrency 1 --output-tokens 256 --repeats 5 --speculative
```

Repeat with the other three launches, omitting `--speculative` for both
direct controls. The collector checks the returned generation length and
verification counters and records a digest of each requested prompt in
`passes.json`. Use the prompt digest order when adapting an existing
Tendem capture. Request counts alone cannot establish prompt pairing.

Use one operator-written `regime.json` for the matched four lanes. Record
the engine build, GPU, driver, attention and GEMM backends, shared launch
settings and both route profiles in that file. Confirm the actual target,
drafter, route and launch settings from the server logs. `bind` verifies the
local model files and binds the supplied data and configuration. The
binding records operator-supplied provenance for the external runtime.

```bash
python scripts/profile_tendem_sensitivity.py bind \
  --study study/study.json --target candidate --target-dir candidate \
  --mode speculative --drafter /path/to/tendem \
  --capture-dir captures/candidate-spec --regime regime.json --workload prompts.json

python scripts/profile_tendem_sensitivity.py serving \
  --study study/study.json --prompts prompts.json \
  --captures captures/baseline-direct captures/baseline-spec \
             captures/candidate-direct captures/candidate-spec \
  --output serving.json
```

Bind all four captures before running `serving`. Select the actual
`--target` and `--mode` for each capture and omit `--drafter` for direct mode.
The report counts each speculative lane's exact output matches against its
own target's direct lane. It records output tokens per wall second,
nearest-rank P95 request latency, and emitted tokens per reported verify.
The emitted-token metric includes target tokens. Measure task quality
against the BF16 direct reference and record peak GPU memory separately.

## Analyze fixed-prefix replay

Create `anchors.json` before capture, as a JSON array of objects with
`prefix` and `continuation` token arrays. Use continuations from a fixed,
declared direct reference. Feed the same complete prefixes to the
instrumented runtime for each target and capture separate `rows.jsonl`
files. The profiler consumes this normalized format. Instrumented runtime
hooks are responsible for producing the data.

Each line needs these fields.

| Field | Meaning |
| --- | --- |
| `prefix_sha256` | SHA-256 of the compact JSON prefix array. For example, hash the UTF-8 bytes of `[1,2]`. |
| `logits` | Target logits at the next-token position, in vocabulary order |
| `taps` | Map from the declared tap layer IDs to the feature vectors used by the drafter |
| `draft_paths` | Root-to-leaf candidate token lists after that prefix, excluding the anchor token. An empty list means the drafter proposed no path. |

Use the same tap boundary and candidate selection settings in every replay.
Set `--mode replay`, `--workload anchors.json` and the fixed `--drafter` when
binding each capture. For a BF16 reference, pass `--target bf16` and the original
source directory as `--target-dir`.

```bash
python scripts/profile_tendem_sensitivity.py replay \
  --study study/study.json --workload anchors.json \
  --reference captures/replay-bf16 --candidate captures/replay-candidate \
  --output replay.json
```

Replay measures logit drift, top-one agreement and tap drift. Oracle path
coverage counts the longest uninterrupted match to the frozen continuation
among the supplied paths. It is an offline upper bound on path coverage for
those candidates. Serving acceptance and end-to-end latency require separate
runs. These results support development comparisons. Planner promotion and
certification have their own evidence requirements.
