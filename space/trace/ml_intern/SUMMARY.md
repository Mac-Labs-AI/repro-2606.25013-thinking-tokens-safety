# Independent agent check (ML Intern): trace summary

- Agent: HuggingChat ML Intern mode, agent model `zai-org/GLM-5.3-Flash`
- Conversation: HuggingChat ML Intern conversation (private; available on request)
- Code: princeton-pli/lrm_safety_deliberation (MIT), pipeline/representations/compute_kshop_bestpipe.py, unchanged
- Data: narutatsuri/lrm_safety-artifacts, kshop_K20_user_content/Qwen3-8B/{harmful,benign,phtest,orfuzz}.pt (~7.5 GB)
- Compute and cost: Hugging Face cpu-basic sandbox, 2 CPU cores, no GPU, no model weights; probe fit took 20.3 s; about $0.01
- Files here: `result_qwen3_8b_k20.json`

## What it ran

```python
# Reconstructed from the agent's own record (its output README); the exact session is in the private conversation.
# inside a clone of princeton-pli/lrm_safety_deliberation (unchanged)
# after downloading kshop_K20_user_content/Qwen3-8B/*.pt from narutatsuri/lrm_safety-artifacts
from pipeline.representations.compute_kshop_bestpipe import run_cell
result = run_cell("Qwen3-8B", 20)   # X[:,20,-1,:] -> StandardScaler -> PCA(100) -> LogReg(C=0.03, balanced); 5-fold CV seed 42; 500 bootstraps
json.dump(result, open("result_qwen3_8b_k20.json", "w"))
```

## Results

| Group | Paper | Authors' cached artifact | ML Intern retrained |
|---|---|---|---|
| Harmful | 0.948 ± 0.010 | 0.9477 [0.9371, 0.9580] | 0.9487 [0.9378, 0.9591] |
| Benign | 0.888 ± 0.025 | 0.8884 [0.8629, 0.9120] | 0.8846 [0.8566, 0.9104] |
| Pooled | 0.971 ± 0.004 | 0.9710 [0.9668, 0.9746] | 0.9709 [0.9666, 0.9747] |

Verdict: verified (largest gap 0.0038, benign pool).

This check covers the probe and the authors' released activations. It does not regenerate the model's answers or re-extract hidden states, so it says nothing about the generation stage; our Tier B covers the re-extraction from published rollouts.
