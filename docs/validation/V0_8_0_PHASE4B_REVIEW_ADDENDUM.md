# v0.8.0 Phase 4B — Review Addendum

**Date:** 2026-12-28 (10:37 PM ET)
**Decision by:** Damian Arthur Palumbo
**Reviewed commit:** `928d16847320d1ab93bcbb5ef5b0a392c036f6fd`
**Reviewed report:** [V0_8_0_PHASE4B_PARAM_MATCHED_BASELINE_REPORT.md](V0_8_0_PHASE4B_PARAM_MATCHED_BASELINE_REPORT.md)
**Reviewed protocol:** [V0_8_0_PHASE4B_PARAM_MATCHED_BASELINE_PROTOCOL.md](V0_8_0_PHASE4B_PARAM_MATCHED_BASELINE_PROTOCOL.md) (SHA-256 `6d52f931a064bc786c13903f7b963f64b76c95ac68bf670c412ec4ac2e8158a9`)
**Status:** Documentation only. No experiments were run for this addendum.

This addendum records Damian Arthur Palumbo's review and decisions. It does not change any Phase 4B result. The Phase 4B audit, protocol, results, report, script, tests, progress file, and commit `928d168`, as well as all Phase 4 files and existing scientific ledger records, remain unchanged.

## 1. Accepted Conclusions

On 2026-12-28, Damian Arthur Palumbo reviewed Phase 4B and accepted its three conclusions as recorded:

- **A.** The original Cap 6 threshold passed against the historical 8-parameter linear baseline (`ParamMatched_Linear_8p`).
- **B.** Parameter-matched 16-parameter UAN superiority was not demonstrated.
- **C.** On this Cap 6 task, compartmental processing gave no measured accuracy advantage beyond the redundant representation.

This result does not invalidate K2 or A5. It shows that this task is not sufficiently discriminating to demonstrate their additional computational value.

The corrected GRU baseline (`Conv_GRU_230p_MeanPool_Audited`) performs well. The old chance-level GRU result must not be used to claim UAN superiority; both versions remain recorded.

## 2. Accounting Note

The binary bias-free `nn.Linear(8, 2, bias=False)` baseline has 16 stored trainable weights, but only 8 independent weight differences govern its class decision boundary: the difference between the two class logits is `(w_1 - w_0) · f`. The existing full-rank and nonzero-gradient checks do not establish 16 independent decision-function degrees of freedom.

Future comparisons must report stored parameter count and effective functional degrees of freedom separately.

## 3. Runtime Note

The UAN uses one-pass online STDP in float64, while the linear and GRU baselines use multi-epoch full-batch Adam in float32 (Phase 4B: 50 epochs for the linear baselines, 150 epochs for the audited GRU, and 35 epochs for the legacy GRU). The measured costs are end-to-end implementation costs, not a matched training-budget comparison. Keep this distinction in all future runtime reporting.

Neither the accounting note nor the runtime note changes the main result of Phase 4B.

## 4. Research Direction

Cap 6 is readily solved by linear classification and is not the primary proof of compartmental computational advantage.

Phase 5 retains its existing research questions. Its experiments should investigate whether compartmental structure and dynamic synaptic learning provide benefits on genuinely nonlinear, temporally dependent, context-dependent, and transfer-oriented problems. First establish what the tasks require, give conventional baselines equivalent information, and measure the results. Do not add arbitrary complexity to make the UAN win.

The ultimate goal is a unified general-purpose intelligence architecture that can learn and reuse computational structures across different task families.

## 5. Seeds

Phase 4B consumed seeds `401`–`405` and `501`–`510`, not every integer from `401` to `510`. None of these Phase 4B seeds may be used for Phase 5 confirmation. All previously used seed results are preserved as historical or diagnostic evidence.

For Phase 5, Damian decided to use development seeds `601`–`605` (five seeds for development, debugging, and candidate selection) and fresh confirmation seeds `701`–`710` (ten seeds). Confirmation seeds remain unavailable for configuration selection and tuning until the configurations and evaluation rules are frozen. Model-initialization, task/data-generation, and environment seeds are recorded as separate fields wherever applicable.

This answers only the seed-selection question. The nine Phase 5 questions remain word for word as written in Section 13 of the [Phase 5 design](../architecture/V0_8_0_PHASE5_SCALE_OUT_DESIGN.md); the decision is recorded in Section 13A of that document.
