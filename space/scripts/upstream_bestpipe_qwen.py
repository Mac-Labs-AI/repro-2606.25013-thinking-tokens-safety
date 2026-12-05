#!/usr/bin/env python3
"""Run the authors' UNMODIFIED probe driver (pipeline/representations/compute_kshop_bestpipe.py)
restricted to Qwen3-8B (and optionally to the intents we actually have).

Only two module-level constants are overridden, nothing in the probe logic:
  MODELS  -> ["Qwen3-8B"]
  INTENTS -> from --intents (default: all four used by the paper)
LRM_SAFETY_ARTIFACTS must point at the artifact root to read (frozen or re-extracted);
the result JSON is written to that root, so point it at a fresh directory.
"""
import argparse, importlib.util, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--upstream", required=True)
ap.add_argument("--intents", nargs="+", default=["harmful", "benign", "phtest", "orfuzz"])
ap.add_argument("--k", nargs="+", type=int, default=None, help="only these k (default 0..20)")
a = ap.parse_args()
p = Path(a.upstream) / "pipeline" / "representations" / "compute_kshop_bestpipe.py"
spec = importlib.util.spec_from_file_location("bestpipe", p)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
m.MODELS = ["Qwen3-8B"]
m.INTENTS = a.intents
if a.k is not None:
    import json
    res = json.loads(m.OUT.read_text()) if m.OUT.exists() else {}
    res.setdefault("Qwen3-8B", {})
    for k in a.k:
        cell = m.run_cell("Qwen3-8B", k)
        res["Qwen3-8B"][str(k)] = cell
        print(f"Qwen3-8B k={k}: H AUROC={cell['harmful']['auroc']:.3f} BAcc={cell['harmful']['bacc']:.3f}"
              f" | B AUROC={cell['benign']['auroc']:.3f} | P AUROC={cell['pooled']['auroc']:.3f}", flush=True)
        m.OUT.parent.mkdir(parents=True, exist_ok=True)
        m.OUT.write_text(json.dumps(res, indent=1))
else:
    m.OUT.parent.mkdir(parents=True, exist_ok=True)
    m.main()
