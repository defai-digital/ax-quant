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
Each matched pass also reports `speculative_speedup_ratio_of_ratios`.
Divide speculative throughput by direct throughput on each target, then
divide the candidate speedup by the baseline speedup. A value of 1.0 means
the two targets receive the same proportional benefit from drafting.
Read it alongside absolute throughput, output agreement and task quality.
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

## Screen a fixed set of layers

Start with the five actual feature taps and two nearby GDN layers. Verify
the tap IDs in the drafter config and the GDN layer IDs in the source config.
Use one GPU, a fixed drafter and a route known to reproduce direct output
under the chosen launch flags. Record the driver, exact engine revision,
backend and flags in `regime.json`. Keep search prompts separate from the
holdout prompts used to confirm the result.

AX Engine–SGLang's `verified` profile requires a qualified checkpoint format.
Both `verified` and `AX_NVFP4_VERIFY_PARITY=1` require ModelOpt NVFP4 on the
RTX PRO 6000 development stack. For a compressed-tensors W4A16 pack, use a
separately registered development route supported by the runtime. Collect
both direct controls and check exact output agreement on the actual packs
and prompts before accepting a candidate.

Put the screening conditions in `gates.json`. The values below are example
conditions. Select thresholds for the deployment before measuring.

```json
{
  "concurrency": 1,
  "output_tokens": 128,
  "repeats": 3,
  "min_relative_throughput_gain": 0.03,
  "max_p95_seconds": 12.0,
  "max_peak_vram_bytes": 91268055040,
  "quality_noninferiority_margin": 0.03
}
```

Define the independent task evaluation in `quality-protocol.json`, including
dataset revisions, scoring, generation settings, and the method for the
one-sided confidence bound. The quality comparison is candidate direct
against the matching original BF16 direct reference. Use natural stop
conditions for this quality run.

```bash
python scripts/profile_tendem_sensitivity.py prepare-grid \
  --source /path/to/27b-bf16 --drafter /path/to/tendem \
  --model-id Qwen/Qwen3.8-27B --revision SOURCE_COMMIT_SHA \
  --tap-layers 5 19 33 47 61 --preserve-layers 5 18 19 33 46 47 61 \
  --prompts search-prompts.json --regime regime.json --gates gates.json \
  --quality-protocol quality-protocol.json --output grid --allow-unmeasured
```

Convert `grid/baseline-plan.json` once. Collect and bind baseline direct and
speculative captures using any registered layer's `study.json`. Run the
preflight on the registered workload before converting the candidates.

```bash
python scripts/profile_tendem_sensitivity.py preflight-serving \
  --study grid/layer-19/study.json --prompts search-prompts.json \
  --direct captures/baseline-direct --speculative captures/baseline-spec \
  --output baseline-preflight.json
```

Use the registered number of repeats. Preflight requires at least two repeats
per concurrency. It writes the first differing token offset for each prompt
that changes between paired routes or between repeats of the same route.
Indexes start at zero. It exits with status 1 when the comparison fails and
status 2 when the captures are invalid.

Convert each `grid/layer-N/candidate-plan.json` separately. Collect and bind
a matched set of four launches per candidate, using that candidate's
`grid/layer-N/study.json`. Put the captures in `grid/layer-N/captures/` as
`baseline-direct`, `baseline-spec`, `candidate-direct`, and
`candidate-spec`. Follow the serving procedure above for each set, with
the registered concurrency, output length and repeat count. Alternate
launch order between sets to balance warm caches and thermal effects.

Create `grid/layer-N/assessment.json` from the observed speculative peak
VRAM and the independent quality comparison. Use the following fields.
Retain the underlying memory samples and scored outputs with the study.

| Field | Value |
| --- | --- |
| `schema_version` | `axquant.tendem-grid-assessment.v1` |
| `speculative_capture_sha256` | Canonical AX Quant digest of `captures/candidate-spec/capture.json`, using `axquant.serde.stable_sha256(read_data(path))` |
| `quality_protocol_sha256` | File SHA-256 of the registered quality protocol |
| `bf16_source_sha256` | `source_sha256` from the candidate's `study.json` |
| `peak_vram_bytes` | Highest observed device memory usage across the candidate's speculative runs, in bytes |
| `quality_lower_bound_delta` | One-sided lower confidence bound on candidate direct minus BF16 direct pass rate, as a fraction |

```bash
python scripts/profile_tendem_sensitivity.py rank-grid \
  --grid-dir grid --prompts search-prompts.json --output ranking.json
```

Ranking recomputes throughput, output identity and repeat stability from the
captured tokens.
It ranks eligible candidates by the median paired throughput gain over
their baseline and applies the P95 limit to every candidate pass. The
assessment supplies operator-recorded memory and quality evidence. A
`null` shortlist means every candidate failed at least one gate.
Repeat the shortlisted plan and baseline on the untouched holdout before
using the result. Consider Optuna TPE for combining layers once this screen
identifies useful groups. Compare TPE with simple search under the same GPU
time budget.

## Qwen4-35B PLE table precision

Qwen4 hashes token pairs and triples into a learned table at layer two. On
the tested CUDA BF16 and AX Quant NVFP4-expert targets, all 137 PLE tensors
had identical payloads. The 128 lookup shards alone occupied 38.15 GiB in
BF16. Both targets used pinned host memory. The compatible drafter receives
five later target features, at taps 19, 23, 27, 31 and 35. The published MLX
MXFP4 pack stores all 128 lookup shards in MXFP8. The MXFP8 pack stores 120
in MXFP8 and eight in BF16. Read the actual table and scales when comparing
pack sizes. [Pack inspection and GPU placement results](https://github.com/defai-digital/ax-tendem/blob/v0.3.57/backends/sglang/benchmarks/qwen4_35b/stable/README.md#ple-table-placement-on-the-rtx-pro-6000)

For an offline precision screen, run
`scripts/measure_qwen4_ple_precision.py --tendem TENDEM --target TARGET --capture CAPTURE --calibration CALIBRATION`
with a matching verifier capture, its original split, and the corresponding
target checkpoint. This measures the reconstructed lookup and its key and
value projections on the reached prefixes. With one BF16 scale per
128-channel INT8 row, lookup error was 0.663% on 377 positions compared
with 2.663% for unit-scale FP8. Before choosing a serving format, compare
direct target scores at identical token prefixes and grade generated answers.
Then measure both public DFlash2 and Tendem against the same target table.
[Reconstruction study and method](https://github.com/defai-digital/ax-tendem/blob/v0.3.57/backends/sglang/benchmarks/qwen4_35b/stable/README.md#ple-table-reconstruction-on-reached-prefixes)

On the same NVFP4-expert target, four RTX PRO 6000 launches scored 30
identical prefixes from eight development requests. Relative to the BF16
PLE table, unit-scale FP8 preserved the next-token choice on 28/30 and
row-scaled INT8 preserved it on 26/30. The BF16 repeat reproduced all
queried scores. The mean top-32-plus-tail total variation was 0.06638
for FP8 and 0.08525 for INT8. Each compressed format had lower mean
variation on four of the eight requests. Use pinned BF16 as the fidelity
reference when comparing joint target and drafter changes.
[CUDA scores and method](https://github.com/defai-digital/ax-tendem/blob/v0.3.60/backends/sglang/benchmarks/qwen4_35b/stable/README.md#target-predictions-at-identical-prefixes)

For paired width-eight top-32 teacher captures, run
`scripts/compare_qwen4_draft_teachers.py --tendem TENDEM --bf16 BF16_CAPTURE --nvfp4 NVFP4_CAPTURE --calibration CALIBRATION`
in the Tendem replay environment. A match requires the entire committed
prefix through the anchor plus all seven proposed IDs. In the 24-request
mixed-domain development split, 40 blocks from 13 requests matched.
Of the 210 positions actually reached by both targets, the two teachers
selected the same next token on 204. The mean full-vocabulary total
variation lay between 0.03300 and 0.03305, using the mass on shared top-32
IDs to bound the contribution of the rest. These are conditional results
on overlapping trajectories. Retain the deployment target's labels for
precision-specific adaptation.
