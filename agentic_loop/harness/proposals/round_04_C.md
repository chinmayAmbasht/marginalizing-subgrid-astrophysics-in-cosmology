# Round 04 — lane C proposal

parent: T03

idea: Change the saturation of the ejection-term onset: x^3/(1+x^2)^1.5 becomes x^3/(1+x^3) (same k^3 rise at low k, a
sharper knee into the A + B x/(1+x) plateau). Touches only the onset (saturation) factor of the first term; x = k*(D/f_b)**0.5/k0,
the B tilt x/(1+x) (load-bearing per T01/T05), the k1 term (E*f_b - C*D, y = k*(D/0.05)**0.75/k1, y^2 onset) are unchanged; 6 coefficients.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5/k0)**3))*(A + B*(k*(D/f_b)**0.5/k0)/(1 + k*(D/f_b)**0.5/k0)) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0 as T03: k^2 leading term from the k1 term, k^3 from the first; x^3/(1+x^3) -> 1 and x/(1+x) -> 1, so bounded.)

prediction: logZ_box ~ 154000 (parent 152753.1), marginalized {B, A}; worst suite SIMBA; chi2 mean ~0.87.

evidence: Real-engine dry run (scratch/C/dry4.py: v4_engine fit_form + chi2 per suite + fold mu; the per-box evidence step
  did not finish within the 10-min tool limit, so no logZ numbers):
  this form: chi2 mean 0.873 (parent 0.891), TNG 0.339, SIMBA 2.271 (parent 2.461), Astrid 0.480, Swift 0.402; fold mu stable
  across folds (A 0.28-0.66, B 0.01-0.51, C 1.36-1.71, E -0.31..-0.74, log10 k0 -0.13..0.00, log10 k1 0.62-0.72; no bimodality).
  Failed: softer knee x^3/(1+x)^3: chi2 0.944 (SIMBA 2.73), fold mu swing (A -1.9..-0.1, B 2.4-4.8, C changes sign) -> T02-like.
  Crude diag proxy (scratch/C/r2probe.py) for this form: R0 145.3 / B-free 62.1 / B,A-free 15.9 (parent 142.4/67.1/13.5).
  Risk: like T07 (also SIMBA 2.27), a coefficient other than B (k1 or C) may become first in the ladder with a large sigma_fold.

runner-up: Keep T03's form but narrow the k1 range to [1, 30] (log) to pin the retained-gas scale near its fold-mean mode (log10 k1 0.76-0.90) and stop k1/C from taking the first per-box step.
decision: kept
