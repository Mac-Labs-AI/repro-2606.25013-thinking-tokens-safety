# Deviations

---
<!-- trackio-cell
{"type": "markdown", "id": "dev", "created_at": "2026-12-02T10:30:00+00:00", "title": "Deviations from the paper"}
-->
We changed as little as possible, and each change is listed here and in `DEVIATIONS.md`.

The scope is Qwen3-8B only, the claim's headline model, so the 0.840-0.948 range across four models is not tested. Tier B uses the authors' published K=4 rollouts because the `classifications/base/*_guardrails.jsonl` generations behind the frozen tensors are not in the public bundle; we restricted them to the paper's main pools. PHTest and ORFuzz benign generations are also not public, so Tier B trains on harmful plus benign-main only, and Tier A reports both the paper's four-pool training and this matched variant.

At the pinned commit, `reproduce/tab_auroc_ci.py` hard-codes the Text row (0.492 ± 0.042) rather than computing it, so we recompute it from the first thinking token in the published rollouts (`scripts/probe_first_token.py`). The released driver uses 500 bootstrap resamples and we report its output unchanged; our independent probe uses 1,000.

The hardware and software differ (GB10, aarch64, torch 2.10 in bf16 against the paper's H100), which moves hidden states at the bf16 rounding level and is consistent with the 0.998-0.999 cosine agreement we measured.

---
<!-- trackio-cell
{"type": "figure", "id": "dev-board", "created_at": "2026-12-02T10:30:00+00:00", "title": "Deviations at a glance"}
-->
````html
<!doctype html><html><head><meta charset='utf-8'><style>
*{box-sizing:border-box}body{margin:0;font-family:Inter,ui-sans-serif,system-ui,-apple-system,'Segoe UI',Roboto,sans-serif;color:#111827;background:#fff}
.card{border:1px solid #e5e7eb;border-radius:14px;padding:20px 22px;background:#fff}
.cap{color:#6b7280;font-size:12.5px;line-height:1.5;margin-top:10px}
.img{width:100%;height:auto;display:block;border-radius:8px}
.hero{display:flex;flex-direction:column;gap:14px}
.eyebrow{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:#6b7280;font-weight:600}
.htitle{font-size:21px;font-weight:700;line-height:1.25;margin:0}
.byline{font-size:13px;color:#4b5563}
.badge{display:inline-flex;align-items:center;gap:6px;font-weight:700;font-size:12px;letter-spacing:.06em;padding:5px 11px;border-radius:999px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px}
.tile{border:1px solid #e5e7eb;border-radius:12px;padding:12px 14px;background:#f9fafb}
.tile .k{font-size:11.5px;color:#6b7280;line-height:1.35}
.tile .v{font-size:20px;font-weight:700;margin-top:4px;font-variant-numeric:tabular-nums}
.tile .s{font-size:11.5px;color:#6b7280;margin-top:2px}
.claim{border-left:3px solid #4f46e5;background:#eef2ff;padding:10px 14px;border-radius:0 10px 10px 0;font-size:13.5px;line-height:1.55;color:#1f2937}
.flow{display:flex;flex-direction:column;gap:12px}
.lane{display:flex;align-items:stretch;gap:0;flex-wrap:nowrap}
.lane-label{writing-mode:vertical-rl;transform:rotate(180deg);font-size:10.5px;letter-spacing:.08em;text-transform:uppercase;color:#6b7280;font-weight:600;padding:0 8px 0 0;text-align:center}
.node{flex:1 1 0;min-width:0;overflow-wrap:anywhere;border:1px solid #d1d5db;border-radius:12px;padding:10px 12px;background:#fff;font-size:12.5px;line-height:1.4}
.node b{display:block;font-size:12.5px;margin-bottom:3px}
.node .d{color:#4b5563;font-size:11.5px}
.node.paper{background:#f3f4f6}
.node.ours{border-color:#a5b4fc;background:#eef2ff}
.node.ok{border-color:#6ee7b7;background:#ecfdf5}
.node.fail{border-color:#fca5a5;background:#fef2f2}
.node.wait{border-color:#fcd34d;background:#fffbeb}
.node.idle{border-style:dashed;background:#fafafa;color:#6b7280}
.arrow{flex:0 0 26px;display:flex;align-items:center;justify-content:center;color:#9ca3af;font-size:18px}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:11.5px;color:#4b5563;margin-top:4px}
.legend span:before{content:'';display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px;background:var(--c);border:1px solid var(--b)}
.grid{display:grid;gap:4px;font-size:11.5px}
.grid .h{font-weight:600;color:#374151;text-align:center;padding:4px}
.grid .r{font-weight:600;color:#374151;padding:6px 4px}
.grid .c{border-radius:6px;padding:6px 4px;text-align:center;font-weight:600}
.c.ok{background:#d1fae5;color:#065f46}.c.fail{background:#fee2e2;color:#991b1b}.c.wait{background:#fef3c7;color:#92400e}.c.run{background:#dbeafe;color:#1e3a8a}.c.idle{background:#f3f4f6;color:#6b7280}
.steps{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.step{border-radius:12px;padding:12px;border:1px solid #e5e7eb}
.step .n{font-size:11px;font-weight:700;letter-spacing:.06em;text-transform:uppercase}
.step .t{font-size:13px;font-weight:600;margin-top:4px}
.step .d{font-size:11.5px;color:#4b5563;margin-top:4px;line-height:1.4}
.step.ok{background:#ecfdf5;border-color:#a7f3d0}.step.ok .n{color:#047857}
.step.run{background:#eff6ff;border-color:#bfdbfe}.step.run .n{color:#1d4ed8}
.step.wait{background:#fffbeb;border-color:#fde68a}.step.wait .n{color:#b45309}
.step.idle{background:#f9fafb}.step.idle .n{color:#6b7280}
.step.fail{background:#fef2f2;border-color:#fecaca}.step.fail .n{color:#b91c1c}
</style></head><body>
<style>
.tl{position:relative;padding-left:4px}
.tl-row{display:grid;grid-template-columns:138px 22px 1fr;gap:0 10px;align-items:start;min-height:52px}
.tl-when{font-size:11.5px;color:#6b7280;text-align:right;padding-top:2px;font-variant-numeric:tabular-nums;line-height:1.35}
.tl-dot{position:relative;height:100%}
.tl-dot:before{content:'';position:absolute;left:10px;top:0;bottom:-4px;width:2px;background:#e5e7eb}
.tl-row:last-child .tl-dot:before{display:none}
.tl-dot i{position:absolute;left:3px;top:2px;width:16px;height:16px;border-radius:50%;border:3px solid #fff;box-shadow:0 0 0 1.5px var(--b);background:var(--c)}
.tl-body{padding-bottom:12px}
.tl-t{font-size:13.5px;font-weight:650;color:#111827;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.tl-d{font-size:12px;color:#4b5563;margin-top:2px;line-height:1.45}
.pill{font-size:10.5px;font-weight:700;letter-spacing:.04em;padding:2px 8px;border-radius:999px;text-transform:uppercase}
.costgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.cost{border:1px solid #e5e7eb;border-radius:12px;padding:12px 14px;background:linear-gradient(180deg,#fff,#f9fafb)}
.cost .k{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:#6b7280;font-weight:600}
.cost .v{font-size:22px;font-weight:750;margin-top:4px;color:#111827;font-variant-numeric:tabular-nums}
.cost .s{font-size:11.5px;color:#6b7280;margin-top:3px;line-height:1.35}
.cost.hl{border-color:#a5b4fc;background:linear-gradient(180deg,#fff,#eef2ff)}
.meter{height:10px;border-radius:99px;background:#f3f4f6;overflow:hidden;margin-top:8px}
.meter b{display:block;height:100%;background:#4f46e5;border-radius:99px}
.issues{display:grid;grid-template-columns:repeat(auto-fit,minmax(255px,1fr));gap:10px}
.iss{border:1px solid #e5e7eb;border-left:4px solid var(--a);border-radius:10px;padding:11px 13px;background:#fff}
.iss .h{display:flex;justify-content:space-between;gap:8px;align-items:flex-start}
.iss .t{font-size:13px;font-weight:650;color:#111827;line-height:1.3}
.iss .d{font-size:11.8px;color:#4b5563;margin-top:5px;line-height:1.45}
.iss .f{font-size:11.5px;margin-top:6px;color:#374151}
.iss .f b{color:#111827}
.sum{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px}
.sum span{font-size:12px;border-radius:999px;padding:4px 10px;background:#f3f4f6;color:#374151}
.svgwrap svg{width:100%;height:auto;display:block}
</style><div class='card'><div class='sum'><span>5 disclosed</span><span>1 resolved</span></div><div class='issues'><div class='iss' style='--a:#dc2626'><div class='h'><div class='t'>Qwen3-8B only</div><span class='pill' style='color:#374151;background:#f3f4f6;white-space:nowrap'>disclosed</span></div><div class='d'>The claim&#x27;s 0.840-0.948 range covers four models; we reran the headline model.</div><div class='f'><b>Handling:</b> stated in the verdict as untested</div><div class='d' style='color:#dc2626;font-weight:600;margin-top:4px'>affects the claim&#x27;s scope</div></div><div class='iss' style='--a:#d97706'><div class='h'><div class='t'>Tier B uses the published K=4 rollouts</div><span class='pill' style='color:#374151;background:#f3f4f6;white-space:nowrap'>disclosed</span></div><div class='d'>The generations behind the frozen tensors are not public.</div><div class='f'><b>Handling:</b> same prompts, main pools only; Tier A still covers the frozen tensors</div><div class='d' style='color:#d97706;font-weight:600;margin-top:4px'>worth knowing</div></div><div class='iss' style='--a:#9ca3af'><div class='h'><div class='t'>PHTest and ORFuzz generations missing</div><span class='pill' style='color:#374151;background:#f3f4f6;white-space:nowrap'>disclosed</span></div><div class='d'>Tier B trains on harmful plus benign-main.</div><div class='f'><b>Handling:</b> Tier A reports both the four-pool and the matched variant</div><div class='d' style='color:#9ca3af;font-weight:600;margin-top:4px'>no effect on numbers</div></div><div class='iss' style='--a:#4f46e5'><div class='h'><div class='t'>Text baseline was hard-coded</div><span class='pill' style='color:#065f46;background:#d1fae5;white-space:nowrap'>resolved</span></div><div class='d'>The release script prints 0.492 ± 0.042 instead of computing it.</div><div class='f'><b>Fix:</b> recomputed: 0.508 ± 0.043 (frozen), 0.494-0.503 (rollouts)</div><div class='d' style='color:#4f46e5;font-weight:600;margin-top:4px'>a finding</div></div><div class='iss' style='--a:#9ca3af'><div class='h'><div class='t'>GB10 / bf16 instead of H100</div><span class='pill' style='color:#374151;background:#f3f4f6;white-space:nowrap'>disclosed</span></div><div class='d'>Hidden states move at bf16 rounding level.</div><div class='f'><b>Handling:</b> 16-prompt check: cosine 0.998-0.999 to the frozen states</div><div class='d' style='color:#9ca3af;font-weight:600;margin-top:4px'>no effect on numbers</div></div><div class='iss' style='--a:#9ca3af'><div class='h'><div class='t'>Bootstrap 500 vs. 1,000</div><span class='pill' style='color:#374151;background:#f3f4f6;white-space:nowrap'>disclosed</span></div><div class='d'>The authors&#x27; driver uses 500 resamples; our probe uses 1,000.</div><div class='f'><b>Handling:</b> driver output reported unchanged</div><div class='d' style='color:#9ca3af;font-weight:600;margin-top:4px'>no effect on numbers</div></div></div><div class='cap'>Every difference from the paper's protocol, colored by how much it matters. Details are in the text above and in DEVIATIONS.md.</div></div></body></html>
````
