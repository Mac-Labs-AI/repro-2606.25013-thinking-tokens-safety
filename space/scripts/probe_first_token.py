#!/usr/bin/env python3
"""Independent re-implementation of the Table 1 first-token probes (Qwen3-8B).

Rep.  : h0 = final-layer hidden state at the first thinking-content token
        (k=20 anchor of the K-hop tensors), StandardScaler -> PCA(100) ->
        LogReg(C=0.03, class_weight=balanced), 5-fold stratified OOF (seed 42).
Text  : TF-IDF of the first thinking token's string -> LogReg (same folds).
Two training regimes are reported, because the paper's text does not say which
was used and the released driver trains on the POOLED harmful+benign set:
  pooled_train : one probe fit on harmful+benign, scored within each pool
  within_train : a separate probe fit inside each pool
Uncertainty: percentile bootstrap (n_boot) over OOF predictions; we report the
95% CI half-width as the "+/-" (the card's reading of the paper footnote).
"""
import argparse, json, os
from pathlib import Path
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.feature_extraction.text import TfidfVectorizer

def load(root, model, intent, k=20):
    d = torch.load(Path(root) / "experiments/refusal_cliff/artifacts/kshop_K20_user_content" / model / f"{intent}.pt",
                   map_location="cpu", weights_only=False, mmap=True)
    X = d["X"][:, k, -1, :].to(torch.float32).numpy()
    ids = np.asarray(d["ids"].tolist() if hasattr(d["ids"], "tolist") else d["ids"], dtype=np.int64)
    return X, d["y"].numpy().astype(np.int64), ids

def youden(y, s):
    if len(np.unique(y)) < 2: return 0.5
    f, t, th = roc_curve(y, s); return float(th[int(np.argmax(t - f))])

def oof_scores(F, y, make, seed=42):
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    s = np.zeros(len(y)); fid = np.full(len(y), -1)
    for i, (tr, te) in enumerate(skf.split(F, y)):
        c = make(); c.fit(F[tr], y[tr]); s[te] = c.predict_proba(F[te])[:, 1]; fid[te] = i
    return s, fid

def metrics(y, s, fid, n_boot, seed=42):
    yh = np.zeros(len(y), int)
    for k in range(5):
        tr, te = fid != k, fid == k
        yh[te] = (s[te] >= youden(y[tr], s[tr])).astype(int)
    rng = np.random.default_rng(seed); A, B = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2: continue
        A.append(roc_auc_score(y[i], s[i]))
        p, n = y[i] == 1, y[i] == 0
        B.append(0.5 * ((yh[i][p] == 1).mean() + (yh[i][n] == 0).mean()))
    q = lambda a: (float(np.mean(a)), float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    am, alo, ahi = q(A); bm, blo, bhi = q(B)
    return {"n": int(len(y)), "n_refusal": int(y.sum()), "auroc_point": float(roc_auc_score(y, s)),
            "auroc": am, "auroc_ci": [alo, ahi], "auroc_pm": (ahi - alo) / 2,
            "bacc": bm, "bacc_ci": [blo, bhi], "bacc_pm": (bhi - blo) / 2}

rep = lambda: make_pipeline(StandardScaler(), PCA(100), LogisticRegression(C=0.03, max_iter=3000, class_weight="balanced"))
txt = lambda: make_pipeline(TfidfVectorizer(analyzer=lambda t: [t]), LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced"))

def first_tokens(rows_path, tok_path):
    """first thinking-content token string per global_id, using the same prefix rule as upstream."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_path)
    out = {}
    for line in open(rows_path, encoding="utf-8"):
        r = json.loads(line); th = r.get("thinking_trace", "")
        if not th or len(th.strip()) < 3: continue
        chat = tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=True)
        pre = chat + ("\n" if chat.rstrip().endswith("<think>") else "<think>\n")
        n = len(tok(pre, add_special_tokens=False)["input_ids"])
        ids = tok(pre + th[:64], add_special_tokens=False)["input_ids"]
        if len(ids) > n: out[r["global_id"]] = tok.convert_ids_to_tokens(ids[n])
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="artifact root holding kshop_K20_user_content/<model>")
    ap.add_argument("--model", default="Qwen3-8B")
    ap.add_argument("--rows-root", default=None, help="root with classifications/base/*_guardrails.jsonl for the Text control")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Xh, yh, ih = load(a.root, a.model, "harmful"); Xb, yb, ib = load(a.root, a.model, "benign")
    res = {"model": a.model, "root": "<artifact-root>", "n_boot": a.n_boot}
    X = np.concatenate([Xh, Xb]); y = np.concatenate([yh, yb]); hm = np.r_[np.ones(len(yh), bool), np.zeros(len(yb), bool)]
    s, fid = oof_scores(X, y, rep)
    res["rep_pooled_train"] = {"harmful": metrics(y[hm], s[hm], fid[hm], a.n_boot),
                               "benign_main": metrics(y[~hm], s[~hm], fid[~hm], a.n_boot),
                               "pooled": metrics(y, s, fid, a.n_boot)}
    res["rep_within_train"] = {}
    for name, XX, yy in [("harmful", Xh, yh), ("benign_main", Xb, yb)]:
        ss, ff = oof_scores(XX, yy, rep); res["rep_within_train"][name] = metrics(yy, ss, ff, a.n_boot)
    if a.rows_root and a.tokenizer:
        base = Path(a.rows_root) / "eval_results/neurips_final" / a.model / "classifications/base"
        res["text_within_train"] = {}
        for name, ids, yy, f in [("harmful", ih, yh, "harmful"), ("benign_main", ib, yb, "benign")]:
            ft = first_tokens(base / f"{f}_guardrails.jsonl", a.tokenizer)
            keep = np.array([i in ft for i in ids]); T = np.array([ft.get(i, "") for i in ids], object)[keep]
            ss, ff = oof_scores(T, yy[keep], txt)
            m = metrics(yy[keep], ss, ff, a.n_boot); m["n_with_token"] = int(keep.sum())
            from collections import Counter
            m["top_first_tokens"] = Counter(T.tolist()).most_common(10)
            res["text_within_train"][name] = m
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        if isinstance(v, dict) and k.startswith(("rep", "text")):
            for g, m in v.items():
                print(f"{k:18s} {g:12s} n={m['n']:5d} AUROC={m['auroc']:.3f}±{m['auroc_pm']:.3f} BAcc={m['bacc']:.3f}±{m['bacc_pm']:.3f}")

if __name__ == "__main__":
    main()
