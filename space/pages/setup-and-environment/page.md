# Setup and environment

---
<!-- trackio-cell
{"type": "markdown", "id": "setup", "created_at": "2026-12-02T10:30:00+00:00", "title": "Setup and environment"}
-->
All runs used one NVIDIA GB10 (aarch64, unified memory) with CUDA 13 wheels, torch 2.10.0+cu130 in bf16 and transformers 4.57.6, instead of the paper's H100 stack. Tier A is CPU-only. Tier B needs about 17 GB of GPU memory and took about 10 minutes per rollout.

| Component | Pin |
|---|---|
| Author code | `princeton-pli/lrm_safety_deliberation` at `975d2d2` |
| Model | `Qwen/Qwen3-8B` at `b968826d` |
| Frozen representations and rollouts | `narutatsuri/lrm_safety-artifacts` at `47c636e5` |
| Python environment | `env/requirements.lock.txt` (`uv pip freeze`), Python 3.12 |
| Platform notes | `env/PLATFORM.md` |

Pools match the paper's main setting: 2,500 harmful prompts (WildJailbreak and FORTRESS), of which 2,498 have usable labels, and 2,885 benign prompts (OR-Bench, FalseReject and CoCoNot). The frozen harmful pool has 180 refusals, so the positive class is about 7%. No API keys, judges or paid services were used.
