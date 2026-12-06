"""Compare BF16 and NVFP4 verifier supervision on identical Qwen4 verification blocks."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch


def bounded_tv(a_ids, a_logp, b_ids, b_logp):
    """Bounds using the probabilities known under both teachers and one residual bin."""
    same = a_ids[:, :, None].eq(b_ids[:, None, :])
    p = a_logp[:, :-1].double().exp()
    q = b_logp[:, :-1].double().exp()
    common_p = p * same.any(2)
    common_q = (q[:, None, :] * same).sum(2)
    lower = ((common_p - common_q).abs().sum(1) + (common_p.sum(1) - common_q.sum(1)).abs()) / 2
    upper = 1 - torch.minimum(common_p, common_q).sum(1)
    return lower.clamp(0, 1), upper.clamp(0, 1)


def blocks(sample):
    rows = {}
    tokens, _, anchors, _, reached, _, proposed, ids, logp, gold, _ = sample
    # Each block starts with a known anchor. Match everything up to it
    # as well as all seven actual candidate IDs, including unused rows.
    for i, pos in enumerate(anchors.tolist()):
        key = (tuple(tokens[: pos + 1].tolist()), tuple(proposed[i].tolist()))
        if key in rows:
            raise ValueError("duplicate verified block within request")
        rows[key] = (reached[i], ids[i], logp[i], gold[i])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("tendem", "bf16", "nvfp4", "calibration"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.tendem / "backends/sglang/benchmarks/qwen4_35b"))
    import panel
    from stable.fusion_replay import load_requests

    torch.set_num_threads(4)
    data = []
    receipts = {}
    for expected, directory in (("bf16", args.bf16), ("nvfp4_experts", args.nvfp4)):
        provenance = json.loads((directory / "provenance.json").read_bytes())
        if provenance.get("target") != expected or provenance.get("teacher_top_k") != 32:
            raise ValueError("expected two matched-width top-32 teacher captures")
        raw = json.loads((directory / "ranked.json").read_bytes())
        order = defaultdict(list)
        for r in raw:
            order[r["rid"].split("-")[1]].append(r["rid"])
        result = load_requests(directory, args.calibration)
        data.append(
            {
                split: dict(zip(order[split], samples, strict=True))
                for split, samples in result.items()
            }
        )
        receipts[expected] = {
            "target_index": provenance["target_index"],
            "capture_sha256": panel.digest(directory / "ranked.json"),
        }
    splits = {}
    for split in ("train", "validation"):
        left, right = (d[split] for d in data)
        if left.keys() != right.keys():
            raise ValueError("captures contain different requests")
        matched = 0
        total = [0, 0]
        subset = defaultdict(list)
        matched_requests = 0
        for rid in left:
            a, b = blocks(left[rid]), blocks(right[rid])
            total[0] += len(a)
            total[1] += len(b)
            shared = a.keys() & b.keys()
            matched_requests += bool(shared)
            for key in sorted(shared):
                am, ai, ap, ag = a[key]
                bm, bi, bp, bg = b[key]
                lo, hi = bounded_tv(ai, ap, bi, bp)
                both = am & bm
                matched += 1
                for label, mask in (
                    ("all_proposed", torch.ones_like(both)),
                    ("reached_by_both", both),
                ):
                    subset[label].append(torch.stack([ag.eq(bg), lo, hi], dim=1)[mask])
        if not matched:
            raise ValueError(f"no identical verification blocks on {split}")
        metrics = {}
        for label, values in subset.items():
            v = torch.cat(values)
            metrics[label] = {
                "rows": len(v),
                "same_verifier_argmax": int(v[:, 0].sum()),
                "mean_tv_lower": v[:, 1].mean().item(),
                "mean_tv_upper": v[:, 2].mean().item(),
            }
        splits[split] = {
            "requests": len(left),
            "requests_with_identical_block": matched_requests,
            "bf16_blocks": total[0],
            "nvfp4_blocks": total[1],
            "identical_blocks": matched,
            **metrics,
        }
    print(
        json.dumps(
            {
                "calibration_sha256": panel.digest(args.calibration),
                "captures": receipts,
                "splits": splits,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
