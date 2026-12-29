"""Cross-check sample remediated configs on cpu_float64 vs batched cuda_float64 records."""
import json, math, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from run_v080_phase5_remediation import declared_remediation_candidates
from unified_neuron_synapse.network.phase5_transfer import SeedBundle, run_uan_transfer_seed

rem = json.loads(Path("docs/validation/V0_8_0_PHASE5_REMEDIATION_RESULTS.json").read_text(encoding="utf-8"))["records"]
cands = {c.name: c for c in declared_remediation_candidates("cpu_float64")}
checks = [
    ("P3_TemporalSequence_OrderTransfer", "R4_U4_BranchSpecific_2W", 601),
    ("P1_NonlinearXOR_TemporalShift", "R2C_K2_GidonDCaAP_2W", 601),
    ("P2_Cap7_PartialConflict_Reuse", "R3E_U6_Combined_DCaAP_2W", 601),
]
keys = ["acc_a_before", "acc_a_after", "acc_b_ab", "acc_b_scratch", "acc_b_frozen_shared", "delta_aulc", "joint"]
out = []
for pair_id, cname, s in checks:
    rec_cpu = run_uan_transfer_seed(cands[cname], pair_id, SeedBundle.from_sweep_seed(s))
    rec_gpu = rem[f"{pair_id}::{cname}::cuda_float64::seed_{s}"]
    md = max(abs(float(rec_cpu[k]) - float(rec_gpu[k])) for k in keys)
    out.append({"pair": pair_id[:2], "cand": cname, "seed": s, "max_abs_diff": md, "cpu_joint": rec_cpu["joint"], "gpu_joint": rec_gpu["joint"]})
    print(f"[CPU REF] {pair_id[:2]} | {cname:<26} | s{s} | max_diff={md:.3e} | cpu_joint={rec_cpu['joint']:.4f} gpu_joint={rec_gpu['joint']:.4f}", flush=True)
Path("docs/validation/V0_8_0_PHASE5_REMEDIATION_CPU_REF.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
