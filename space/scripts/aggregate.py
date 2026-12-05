#!/usr/bin/env python3
"""Collect Tier A / Tier B probe results into reported_vs_measured.json and a markdown table."""
import argparse, json, statistics as st
from pathlib import Path
REPORTED = {"rep_auroc": (0.948, 0.010), "rep_bacc": (0.878, 0.019), "text_auroc": (0.492, 0.042)}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); R = Path(a.results); out = {"reported": REPORTED, "measured": {}}
    def grab(name):
        p = R / name
        return json.loads(p.read_text()) if p.exists() else None
    for tag in ["frozen"] + [f"rerun_r{r}" for r in range(4)]:
        pr = grab(f"probe_{tag}.json"); bp = grab(f"bestpipe_{tag}_k20.json" if tag == "frozen" else f"bestpipe_{tag}.json")
        if not pr: continue
        m = {"ours_pooled_train": {k: pr["rep_pooled_train"]["harmful"][k] for k in ("auroc", "auroc_pm", "bacc", "bacc_pm", "n", "n_refusal")},
             "ours_within_train": {k: pr["rep_within_train"]["harmful"][k] for k in ("auroc", "auroc_pm", "bacc", "bacc_pm")}}
        if "text_within_train" in pr:
            m["text_within_train"] = {k: pr["text_within_train"]["harmful"][k] for k in ("auroc", "auroc_pm", "bacc", "bacc_pm")}
        if bp:
            h = bp["Qwen3-8B"]["20"]["harmful"]
            m["upstream_driver"] = {"auroc": h["auroc"], "auroc_pm": (h["auroc_hi"] - h["auroc_lo"]) / 2, "bacc": h["bacc"], "bacc_pm": (h["bacc_hi"] - h["bacc_lo"]) / 2}
        out["measured"][tag] = m
    reruns = [v for k, v in out["measured"].items() if k.startswith("rerun") and "upstream_driver" in v]
    if reruns:
        xs = [v["upstream_driver"]["auroc"] for v in reruns]
        out["measured"]["rerun_summary"] = {"upstream_driver_auroc_mean": st.mean(xs), "sd_across_rollouts": st.stdev(xs) if len(xs) > 1 else 0.0, "n_rollouts": len(xs)}
    Path(a.out).write_text(json.dumps(out, indent=1))
    rows = ["| Run | Rep AUROC (driver) | Rep BAcc (driver) | Rep AUROC (ours, pooled-train) | Rep AUROC (ours, within-train) | Text AUROC |", "|---|---|---|---|---|---|"]
    f = lambda d, k: f"{d[k]:.3f} ± {d[k + '_pm']:.3f}" if d else "n/a"
    for tag, m in out["measured"].items():
        if tag == "rerun_summary": continue
        ud = m.get("upstream_driver")
        rows.append(f"| {tag} | {f(ud,'auroc')} | {f(ud,'bacc')} | {f(m['ours_pooled_train'],'auroc')} | {f(m['ours_within_train'],'auroc')} | {f(m.get('text_within_train'),'auroc')} |")
    (Path(a.out).with_suffix(".md")).write_text("\n".join(rows) + "\n"); print("\n".join(rows))

if __name__ == "__main__":
    main()
