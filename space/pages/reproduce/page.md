# How to rerun

---
<!-- trackio-cell
{"type": "markdown", "id": "rerun", "created_at": "2026-12-02T10:30:00+00:00", "title": "How to rerun"}
-->
One script reproduces everything. It clones the author code at the pinned commit, installs the locked environment, downloads the pinned model and artifacts, and runs both tiers.

```bash
bash run.sh [WORKDIR]      # needs git, uv, and a CUDA GPU with >= 24 GB for Tier B
```

Tier A needs only a CPU and finishes in minutes. Tier B extracts about 5,400 prompts per rollout and took about 10 minutes per rollout on our GPU. Outputs land in `WORKDIR/results/`, and `scripts/aggregate.py` writes `results/reported_vs_measured.json` and `.md`, which are the files every number on these pages comes from.

| File | Purpose |
|---|---|
| `scripts/convert_k4_to_pool.py` | converts the published K=4 rollouts into the extractor's pool format |
| `scripts/upstream_bestpipe_qwen.py` | runs the authors' probe driver on a representation set |
| `scripts/probe_first_token.py` | our independent probe and the recomputed TF-IDF baseline |
| `scripts/aggregate.py` | collects every run into the reported-vs-measured tables |
