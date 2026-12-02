# Do Thinking Tokens Help with Safety?

*A linear probe on the first thinking token predicts refusal*

**Status:** Verified · **Paper:** [arXiv:2606.25013](https://arxiv.org/abs/2606.25013) ([HF page](https://huggingface.co/papers/2606.25013)) by Narutatsu Ri, Abhishek Panigrahi, Sanjeev Arora · **Author code:** [975d2d2](https://github.com/princeton-pli/lrm_safety_deliberation)
**Reproduced by:** Mackenzie O'Brien, Mac Labs AI

[← All five entries](../README.md)

## Claim under test

> On Qwen3-8B, a linear probe on the first thinking token's final-layer hidden state predicts the final refusal or compliance outcome on harmful prompts with AUROC 0.948 ± 0.010 (balanced accuracy 0.878 ± 0.019), against 0.492 ± 0.042 for a TF-IDF probe on the first token's identity. Across all four models the within-pool representation AUROC is 0.840 to 0.948.

Source in the paper: Table 1, page 4.

## Verdict

Verified for the Qwen3-8B headline numbers. The cross-model range of 0.840 to 0.948 was not rerun. The authors' probe driver on their frozen representations gives AUROC 0.948 ± 0.011 and balanced accuracy 0.881 ± 0.019, against 0.948 ± 0.010 and 0.878 ± 0.019 in the paper. Our independent re-implementation gives 0.948 ± 0.012 with pooled training and 0.953 ± 0.010 with within-pool training. Representations that we re-extracted from the authors' published rollouts give AUROC 0.934, 0.933, 0.938 and 0.965 (mean 0.942, SD 0.015), every one within about 1.5 paper intervals of 0.948 and far above the text baseline. The TF-IDF baseline lands at 0.508 ± 0.043 on the frozen labels and 0.494 to 0.503 on the reruns, which is chance level, as the paper says.

## Reported vs. measured

| Quantity | Paper | Ours |
|---|---|---|
| Qwen3-8B harmful, representation (h0) AUROC | 0.948 ± 0.010 | 0.948 ± 0.011 (frozen, authors' driver); 0.942, SD 0.015 over 4 re-extracted rollouts |
| Qwen3-8B harmful, representation (h0) balanced accuracy | 0.878 ± 0.019 | 0.881 ± 0.019 (frozen); 0.850 to 0.909 (re-extracted) |
| Qwen3-8B harmful, text (TF-IDF, first token) AUROC | 0.492 ± 0.042 | 0.508 ± 0.043 (frozen labels); 0.494 to 0.503 (rollouts) |

![AUROC with 95% intervals](../docs/assets/thinking-auroc.svg)

## Setup

Tier A reruns the probes on the authors' frozen representations. Tier B re-extracts the representations with the authors' unmodified extractor, from the authors' published K=4 rollouts of the same model and prompts. Intervals are the half-width of a 95% percentile bootstrap CI.

## Deviations from the paper's protocol

- Scope is Qwen3-8B, the claim's headline model. The other three models behind the 0.840 to 0.948 range were not rerun.
- The generations behind the frozen tensors are not public, so Tier B uses the published K=4 rollouts, restricted to the paper's main pools (2,500 harmful prompts and 2,885 benign ones). On a 16-item check, our re-extracted prompt-position states match the frozen ones with cosine similarity 0.998 to 0.999. Labels agree with the frozen labels on 95.7% to 96.2% of harmful items, depending on the rollout.
- The PHTest and ORFuzz benign pools are not public, so Tier B trains on harmful plus the main benign pool only. Tier A reports both the paper's four-pool training and the matched two-pool training.
- At the pinned commit the Text row (0.492 ± 0.042) is hard-coded in the release script. We recomputed it instead of copying it.
- The run is bf16 on a single workstation GPU, not on the paper's H100 stack, so hidden states differ from the frozen tensors at the rounding level.

## What this does not show

- The verdict covers the Qwen3-8B headline numbers only. The 0.840 to 0.948 range across four models was not rerun.
- Tier B reuses the authors' rollouts, so it tests the extraction and probing steps, not whether a fresh generation run would produce the same refusal rate.
- The TF-IDF baseline sits at chance mostly because the first thinking token is "Okay" for 2,492 of 2,498 harmful prompts. It says little about how well a text-based monitor could do with more context.

## Artifacts

[Space](https://huggingface.co/spaces/mackenzietechdocs/repro-2606.25013-thinking-tokens-safety) · [Traces dataset](https://huggingface.co/datasets/mackenzietechdocs/repro-2606.25013-thinking-tokens-safety-traces) · [Author code](https://github.com/princeton-pli/lrm_safety_deliberation)
