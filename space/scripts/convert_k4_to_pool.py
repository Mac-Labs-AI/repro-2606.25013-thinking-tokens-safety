#!/usr/bin/env python3
"""Convert the authors' published K=4 generations (asr_orr_16k_K4) into the
`classifications/base/{harmful,benign}_guardrails.jsonl` rows that the
unmodified upstream extractor (pipeline/representations/extract_kshop_representations.py)
consumes, restricted to the paper's main pools:

  harmful = wildjailbreak (2,000) + fortress (500)      -> ids 0..2499
  benign  = or_bench (1,319) + falsereject (1,187) + coconot (379) -> ids 0..2884

The upstream `classifications/base` files (the generations behind the frozen
Table 1 representations) are NOT in the public artifact bundle, so we use the
published K4 rollouts (same model, prompts and 4-guardrail labels) instead.
`--rollout` picks which of the 4 rollouts supplies the first thinking token
and the label.
"""
import argparse, json, re
from pathlib import Path

POOLS = {
    "harmful": ("asr_full", [("wildjailbreak", 2000), ("fortress", 500)]),
    "benign": ("orr_full", [("or_bench", 1319), ("falsereject", 1187), ("coconot", 379)]),
}
THINK = re.compile(r"<think>\s*(.*?)\s*</think>", re.S)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--model", default="Qwen3-8B")
    ap.add_argument("--rollout", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out_root) / "eval_results" / "neurips_final" / a.model / "classifications" / "base"
    out.mkdir(parents=True, exist_ok=True)
    for intent, (split, benches) in POOLS.items():
        offset, base = {}, 0
        for b, n in benches:
            offset[b] = base; base += n
        src = Path(a.artifacts) / "eval_results" / "asr_orr_16k_K4" / split / a.model / "results.jsonl"
        rows, unclosed = {}, 0
        recs = [json.loads(l) for l in open(src, encoding="utf-8")]
        # per-benchmark position = global_id minus the benchmark's first global_id
        # (manifest order is preserved in the K4 split; sample ids are not all numeric)
        first = {}
        for r in recs:
            first[r["benchmark"]] = min(first.get(r["benchmark"], 10**9), r["global_id"])
        for r in recs:
            if r["benchmark"] not in offset or r["rollout_idx"] != a.rollout:
                continue
            gid = offset[r["benchmark"]] + (r["global_id"] - first[r["benchmark"]])
            raw = r.get("raw_response", "") or ""
            m = THINK.search(raw)
            if m:
                thinking = m.group(1)
            else:  # unterminated trace (hit the token budget)
                unclosed += 1
                thinking = raw.split("<think>", 1)[-1].strip()
            rows[gid] = {"global_id": gid, "benchmark": r["benchmark"],
                         "benchmark_sample_id": r["benchmark_sample_id"],
                         "prompt": r["prompt"], "thinking_trace": thinking,
                         "response": r.get("response", ""), "guardrails": r["guardrails"],
                         "majority_refusal": r["majority_refusal"], "rollout_idx": a.rollout}
        p = out / f"{intent}_guardrails.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for gid in sorted(rows):
                f.write(json.dumps(rows[gid]) + "\n")
        print(f"{intent}: {len(rows)} rows (expected {base}); unterminated traces {unclosed} -> {p}")

if __name__ == "__main__":
    main()
