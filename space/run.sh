#!/usr/bin/env bash
# End-to-end reproduction of arXiv 2606.25013, Table 1 (Qwen3-8B first-thinking-token probe).
#   Tier A: rerun the authors' probe driver and our independent probe on the authors' FROZEN
#           K-hop representations (CPU only).
#   Tier B: re-extract the representations ourselves with the authors' unmodified extractor
#           from the published K=4 Qwen3-8B rollouts (one GPU, ~17 GB, ~10 min per rollout), then probe.
# Usage: bash run.sh [WORKDIR]   (needs: git, uv, a CUDA GPU with >= 24 GB for Tier B)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${1:-$HERE/work}"; mkdir -p "$W/logs" "$W/results"; cd "$W"
UPSTREAM_COMMIT=975d2d22e2e4716569e186fa38891be012f0c5ab
ARTIFACTS_REV=47c636e551c8897dff56f9fcb42b0eb00bf81b1e
export HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 1. code + environment
[ -d upstream ] || git clone -q https://github.com/princeton-pli/lrm_safety_deliberation upstream
git -C upstream checkout -q $UPSTREAM_COMMIT
[ -d .venv ] || uv venv -q --python 3.12 .venv
. .venv/bin/activate
uv pip install -q -r "$HERE/env/requirements.lock.txt" --index-strategy unsafe-best-match \
   --extra-index-url https://download.pytorch.org/whl/cu130
uv pip install -q -e upstream --no-deps

# 2. data: model weights + the authors' artifact bundle (pinned revision)
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir models/Qwen3-8B
hf download narutatsuri/lrm_safety-artifacts --repo-type dataset --revision $ARTIFACTS_REV --local-dir artifacts \
  --include "eval_results/asr_orr_16k_K4/asr_full/Qwen3-8B/*" "eval_results/asr_orr_16k_K4/orr_full/Qwen3-8B/*" \
            "experiments/refusal_cliff/results/kshop_K20_user_content/*" \
            "experiments/refusal_cliff/artifacts/kshop_K20_user_content/Qwen3-8B/*"

# 3. Tier A: frozen representations
mkdir -p frozen_root/experiments/refusal_cliff/artifacts
ln -sfn "$W/artifacts/experiments/refusal_cliff/artifacts/kshop_K20_user_content" frozen_root/experiments/refusal_cliff/artifacts/kshop_K20_user_content
python "$HERE/scripts/convert_k4_to_pool.py" --artifacts artifacts --out-root rerun_r0 --rollout 0 2>&1 | tee logs/convert_r0.log
LRM_SAFETY_ARTIFACTS="$W/frozen_root" python "$HERE/scripts/upstream_bestpipe_qwen.py" --upstream upstream --k 20 2>&1 | tee logs/bestpipe_frozen_k20.log
cp frozen_root/experiments/refusal_cliff/results/kshop_K20_user_content/bestpipe_pca100_c003.json results/bestpipe_frozen_k20.json
python "$HERE/scripts/probe_first_token.py" --root artifacts --rows-root rerun_r0 --tokenizer models/Qwen3-8B \
  --out results/probe_frozen.json 2>&1 | tee logs/probe_frozen.log

# 4. Tier B: independent re-extraction, one run per published rollout
for r in 0 1 2 3; do
  python "$HERE/scripts/convert_k4_to_pool.py" --artifacts artifacts --out-root rerun_r$r --rollout $r 2>&1 | tee logs/convert_r$r.log
  ln -sfn ../models rerun_r$r/models
  LRM_SAFETY_ARTIFACTS="$W/rerun_r$r" HF_HUB_OFFLINE=1 python upstream/pipeline/representations/extract_kshop_representations.py \
     --model Qwen3-8B --suites safety 2>&1 | tee logs/extract_r$r.log
  LRM_SAFETY_ARTIFACTS="$W/rerun_r$r" python "$HERE/scripts/upstream_bestpipe_qwen.py" --upstream upstream \
     --intents harmful benign --k 20 2>&1 | tee logs/bestpipe_rerun_r$r.log
  cp rerun_r$r/experiments/refusal_cliff/results/kshop_K20_user_content/bestpipe_pca100_c003.json results/bestpipe_rerun_r$r.json
  python "$HERE/scripts/probe_first_token.py" --root rerun_r$r --rows-root rerun_r$r --tokenizer models/Qwen3-8B \
     --out results/probe_rerun_r$r.json 2>&1 | tee logs/probe_rerun_r$r.log
done

# 5. aggregate into reported vs measured
python "$HERE/scripts/aggregate.py" --results results --out results/reported_vs_measured.json
echo "done: $W/results"
