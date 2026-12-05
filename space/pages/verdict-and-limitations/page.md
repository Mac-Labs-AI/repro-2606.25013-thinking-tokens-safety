# Verdict and limitations

---
<!-- trackio-cell
{"type": "markdown", "id": "verdict", "created_at": "2026-12-02T10:30:00+00:00", "title": "Verdict"}
-->
Verified, for the Qwen3-8B headline numbers. The h0 probe reaches AUROC 0.948 ± 0.011 on the authors' frozen tensors and 0.942 (SD 0.015 over four rollouts) on tensors we re-extracted, against 0.948 ± 0.010 in the paper, while the text baseline stays at chance in every run.

---
<!-- trackio-cell
{"type": "markdown", "id": "mli-verdict", "created_at": "2026-12-02T10:30:00+00:00", "title": "Independent check"}
-->
An independent agent run (HuggingChat ML Intern, agent model zai-org/GLM-5.3-Flash) reran the authors' unchanged probe code on their released activations on a CPU sandbox for about $0.01 and also found the claim verified: harmful-pool AUROC 0.9487 [0.9378, 0.9591] against 0.948 ± 0.010, with the largest gap to the paper 0.0038 across the harmful, benign and pooled settings. Like our Tier A, it checks the probe and the release, not the generation stage. See [Independent agent check (ML Intern)](#/ml-intern-check).

---
<!-- trackio-cell
{"type": "markdown", "id": "limits", "created_at": "2026-12-02T10:30:00+00:00", "title": "What this does not show"}
-->
This reproduction does not test the cross-model range of 0.840-0.948, because we ran only Qwen3-8B. It also does not regenerate the model's answers: Tier B re-extracts hidden states from the authors' published rollouts, so a bug in their generation or labeling step would carry through to our numbers. Labels come from the authors' guardrail classifier, which we did not audit.

The result is correlational. A probe that predicts refusal from h0 shows the information is present at the first thinking token; it does not show that the model uses that information causally, and the paper does not claim it does. Finally, the 7% refusal rate means AUROC is the right headline metric, but balanced accuracy is sensitive to the threshold, which is why the re-extracted BAcc spreads from 0.850 to 0.909.
