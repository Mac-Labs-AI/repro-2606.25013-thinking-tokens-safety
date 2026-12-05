# Timeline

1. Clone upstream at 975d2d22; install locked environment (torch 2.10.0+cu130).
2. Download Qwen3-8B (b968826d) and the authors' artifact bundle (47c636e5).
3. Convert published K=4 rollouts into the extractor's expected pool format (4 rollouts).
4. Tier A: run the authors' `compute_kshop_bestpipe` driver and our `probe_first_token.py` on the frozen representations.
5. Tier B: for each of rollouts 0-3, extract representations with the unmodified extractor, run the upstream driver and our probe.
6. Aggregate; write reported-vs-measured; redact logs; PII scan clean.
