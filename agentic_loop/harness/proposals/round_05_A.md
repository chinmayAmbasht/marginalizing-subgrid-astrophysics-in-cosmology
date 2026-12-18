# Round 05 — lane A proposal

parent: T03

idea: Keep T03's expression unchanged and widen the prior range of the ejection scale k0 from [0.01, 10] to [0.003, 30] (log).
  The range is the only change, and it touches only the k0 grid. With the wider range, Stage-1 boxes whose k0 sat near a bound
  can move, so the training population's A/B/C covariance changes. No improving siblings were named, so there is no combination
  and lane A proposed freely. This does not overlap B (first-term prefactor exponent) or C (sigma_8 on the onset scale).

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.003, hi 30, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0 is the same as T03, because the expression is identical.)
  Probe JSON: agentic_loop/scratch/A/r5/k0wide.json

prediction: logZ_box ~ 154000 (parent 152753.1). Marginalized set {C, B} (or {C, A}). Worst suite SIMBA. chi2 mean ~0.84.
  logZ({}) ~ +6000 over the parent. Single-best via C is ~142000.
  Main risk (T04/T09): the ladder stops at {C} if the second step's gain is below sigma_fold, which would give ~142000.

evidence: These come from real-engine dry runs (scratch/A/dry3.py: fit_form, chi2, and per-box evidence on every 30th complete box, scaled).
  The parent at stride 30 gave {} 76785, {B} 123990, {k1} 117101, {C} 90426, chi2 0.891.
  This proposal (k0 in [0.003, 30]) gave {} 83226 (+6441), {B} 92166, {k1} 85637, {C} 131067 (+7077 over the parent's best single).
  Its chi2 was 0.843 (TNG 0.26, SIMBA 2.30, Astrid 0.49, Swift 0.32). The {C} folds were TNG 42456, SIMBA 7730 (parent {B} 651),
  Astrid 38905, Swift 41976. These folds are more even than the parent's {B}, so sigma_fold should be lower. The second step was not probed.
  These directions failed (best single at stride 30):
  - C*D -> C*D*(D/f_b)**0.5: 86430.
  - y exponent 0.75 -> 1.0: 74929.
  - y = k*(D/f_b)**0.75/k1: 83717.
  - k1 range [2, 30]: 107977 via k1.
  - k1 range [0.01, 30]: {B} 121360, about neutral.
  Lesson: SIMBA's per-box gain changes sharply with the training population's prior. Even small range changes (k1 [2, 30]) that
  leave the fold means almost unchanged flip the SIMBA-fold mu_B sign and remove the {B} gain. Score R={C} as well as R={B}.

runner-up: Widen only the upper bound of k0, to [0.01, 30] (log), to see whether the gain comes from the high-k0 or the low-k0 side (not probed).
decision: kept
