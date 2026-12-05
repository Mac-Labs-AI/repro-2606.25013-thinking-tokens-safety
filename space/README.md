---
title: "Reproduction: Do Thinking Tokens Help with Safety?"
emoji: 🧠
colorFrom: indigo
colorTo: purple
sdk: static
app_file: index.html
pinned: false
short_description: "Verified: first-thinking-token probe, Qwen3-8B"
tags:
  - reproduction
  - trackio-logbook
  - open-experiment
  - arxiv:2606.25013
  - ai-safety
  - probing
  - reasoning-models
models:
  - Qwen/Qwen3-8B
datasets:
  - narutatsuri/lrm_safety-artifacts
---
# Reproduction: Do Thinking Tokens Help with Safety?

Reproduction by Mackenzie Arevalo, Mac Labs AI. Status: **VERIFIED**.

Paper: [arXiv:2606.25013](https://arxiv.org/abs/2606.25013) ([PDF](https://arxiv.org/pdf/2606.25013), [Hugging Face paper page](https://huggingface.co/papers/2606.25013)) by Narutatsu Ri, Abhishek Panigrahi, Sanjeev Arora. Author code: [princeton-pli/lrm_safety_deliberation](https://github.com/princeton-pli/lrm_safety_deliberation/tree/975d2d22e2e4716569e186fa38891be012f0c5ab) at `975d2d2`.

The Space is a static experiment logbook (layout after the author's ICML 2026 reproduction Space, built on the [Trackio](https://github.com/gradio-app/trackio) logbook viewer). Open the App tab for the write-up: executive summary, claim and method, setup, reported vs. measured results with charts, deviations, failed runs, verdict and limitations, and how to rerun.

| Path | Contents |
|---|---|
| `pages/` | the write-up, one Markdown page per section (rendered by `logbook.js`) |
| `run.sh` | single entry point for the reproduction |
| `scripts/` | our helper scripts and patches (author code is cloned at the pinned commit, not vendored) |
| `env/` | environment lock (`uv pip freeze`) and platform notes |
| `results/` | reported-vs-measured JSON and raw metric files |
| `logs/` | full stdout/stderr of every run, including failures (redacted) |
| `DEVIATIONS.md` | every difference from the paper's protocol |

Agent trace: [mackenzietechdocs/repro-2606.25013-thinking-tokens-safety-traces](https://huggingface.co/datasets/mackenzietechdocs/repro-2606.25013-thinking-tokens-safety-traces). Personal data (usernames, host names, home paths, network addresses, credentials) is removed from logs and traces before publishing.
