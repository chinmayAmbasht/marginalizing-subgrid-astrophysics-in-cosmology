# Round 04 — lane B proposal

parent: T03

idea: Give the ejection (first) term's amplitude prefactor the ejected-to-retained ratio: -D -> -D*(D/f_b)**0.5, so the
ejection suppression grows faster than linearly with the deficit (gas-poor, strongly ejecting boxes such as SIMBA get deeper
suppression at the fold mean). Touches only the overall amplitude prefactor of the first term; x = k*(D/f_b)**0.5/k0, its x^3
onset, the A + B x/(1+x) tilt and the whole k1 term are unchanged; 6 coefficients, no new feature.

expression:
  expr: -D*(D/f_b)**0.5*((k*(D/f_b)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0 as T03: k-dependence unchanged, k^2 leading term from the k1 term, k^3 from the first; both saturate, so bounded.)

prediction: logZ_box ~ 157500 (parent 152753.1), marginalized {B, A}; worst suite SIMBA; chi2 mean ~1.00 (chi2 worsens, evidence improves).

evidence: Real-engine dry run of the cheap pass (scratch/B/dry3.py, reproduces T03 exactly: {} 91575.9, {B} 135617.3; full box set):
  this form: logZ({}) 96430.6 (+4855), R={B} 142257.7 (+6640; per fold TNG 42412, SIMBA 19144 (parent 12019), Astrid 39180, Swift 41522);
  chi2 mean 1.002 (TNG 0.36, SIMBA 2.85, Astrid 0.45, Swift 0.35), L_zero 46.57 (parent 49.2); fold mu stable (A 0.62-1.30, B -1.03..-0.25,
  log10 k0 -0.14..0.05, log10 k1 0.67-0.71). R={C} and {B,A} not probed: T04/T09-like risk that C goes first (their {C} 140-143k ~ this {B}).
  Failed (same engine): prefactor -(D/f_b) instead: {} 90923, {B} 132401, chi2 1.26. Tilt variable without D (B*(k/k0)/(1+k/k0)): {} 96271 but
  {B} 105754 (SIMBA fold -18128). Tilt variable with (D/f_b)**1.0: {} 72715, {B} 79823, chi2 2.03; with (D/f_b)**0.75: {} 89551, {B} 136197 (+580 only)
  -> the tilt's (D/f_b)**0.5 is near optimal.
  For lane C: onset x^3/(1+x^3) (lane C's idea) in this engine gave logZ({}) 79717.8 (parent 91575.9, -11858), chi2 0.873, L_zero 55.7; {B} did not finish.

runner-up: Tilt-only deficit exponent: inside B's factor only, x -> k*(D/f_b)**0.75/k0 (onset keeps **0.5); probed: {B} +580, {} -2025 (weak).
decision: kept
