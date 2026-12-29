
"""Analyze docs/validation/V0_8_0_PHASE5C2_DEV_RESULTS.json (seeds 811-815)."""
from __future__ import annotations

import json
import pathlib
from collections import defaultdict
import numpy as np

P = pathlib.Path("docs/validation/V0_8_0_PHASE5C2_DEV_RESULTS.json")
data = json.loads(P.read_text(encoding="utf-8"))
recs = data["records"]

by_pair_model = defaultdict(list)
for k, r in recs.items():
    pair, model, _ = k.split("::")
    by_pair_model[(pair, model)].append(r)

pairs = sorted({p for p, _ in by_pair_model})
print(f"Total records: {len(recs)} | Pairs: {pairs}")

for pair in pairs:
    print(f"\n==================== {pair} (seeds 811-815) ====================")
    print(f"{'Model':36s} {'N':>2s} {'A0':>5s} {'B_ab':>5s} {'B_sc':>5s} {'A_af':>5s} {'Jnt':>5s} {'Fgt':>6s} {'VL':>6s} {'Lim':>6s} {'Full':>6s} {'B_frz':>5s} | {'pL1a':>5s} {'pCos':>5s} {'bAdp':>5s} {'wDrf':>5s} {'wSat':>5s}")
    models = sorted({m for p, m in by_pair_model if p == pair})
    for m in models:
        rs = by_pair_model[(pair, m)]
        mean = lambda fn: float(np.mean([fn(r) for r in rs]))
        a0 = mean(lambda r: r["acc_a_before"])
        bab = mean(lambda r: r["acc_b_ab"])
        bsc = mean(lambda r: r["acc_b_scratch"])
        aaf = mean(lambda r: r["acc_a_after"])
        jnt = mean(lambda r: r["joint"])
        fgt = mean(lambda r: r["forgetting"])
        vl = mean(lambda r: r["ladder"]["very_limited"]["delta_aulc"])
        lm = mean(lambda r: r["ladder"]["limited"]["delta_aulc"])
        fl = mean(lambda r: r["delta_aulc"])
        frz = mean(lambda r: r["acc_b_frozen_shared"])
        if "routing_metrics" in rs[0] and "protected_l1_drift_a" in rs[0]["routing_metrics"]:
            pl1 = f"{mean(lambda r: r['routing_metrics']['protected_l1_drift_a']):5.3f}"
            pcos = f"{mean(lambda r: r['routing_metrics']['protected_cosine_a']):5.3f}"
            badp = f"{mean(lambda r: r['routing_metrics']['task_b_adaptation_l1']):5.3f}"
        else:
            pl1 = pcos = badp = "    -"
        if "weight_metrics" in rs[0]:
            wdrf = f"{mean(lambda r: r['weight_metrics']['w_l1_drift_ab']):5.3f}"
            wsat = f"{mean(lambda r: r['weight_metrics']['w_saturation_frac']):5.2f}"
        else:
            wdrf = wsat = "    -"
        print(f"{m:36s} {len(rs):2d} {a0:5.3f} {bab:5.3f} {bsc:5.3f} {aaf:5.3f} {jnt:5.3f} {fgt:+6.3f} {vl:+6.3f} {lm:+6.3f} {fl:+6.3f} {frz:5.3f} | {pl1} {pcos} {badp} {wdrf} {wsat}")

if data.get("oracle_diagnostics"):
    print("\n=== ORACLE DIAGNOSTICS (NOT A LEARNED MECHANISM) ===")
    for k, v in data["oracle_diagnostics"].items():
        print(k, v)

