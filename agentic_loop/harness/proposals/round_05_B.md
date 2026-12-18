# Round 05 — lane B proposal

parent: T03

idea: Give the ejection (first) term's amplitude prefactor a weak ejected-to-retained dependence: -D -> -D*(D/f_b)**0.25
(half of T10's exponent). T10's (D/f_b)**0.5 raised the {B} step (+6640) but over-deepened the fold mean so that A no longer
promoted (gain 7679 < 11032); the quarter power keeps most of the SIMBA gain in the {B} step while staying close enough to
T03 that the second (A) step should still clear sigma_fold. Touches only the overall amplitude prefactor of the first term;
x = k*(D/f_b)**0.5/k0, the x^3 onset, the A + B x/(1+x) tilt and the whole k1 term are unchanged; 6 coefficients, no new feature.

expression:
  expr: -D*(D/f_b)**0.25*((k*(D/f_b)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0 as T03: k-dependence unchanged, k^2 leading term from the k1 term, k^3 from the first; both saturate, so bounded.)

prediction: logZ_box ~ 154000 (parent 152753.1), marginalized {B, A}; worst suite SIMBA; chi2 mean ~0.94.
  If A fails to promote (as in T10) the score falls back to the {B} step, ~140800.

evidence: Real-engine dry runs of the cheap pass (scratch/B/dry3.py, reproduces T03 exactly: {} 91575.9, {B} 135617.3; full box set).
  This form: logZ({}) 91688.0 (+112), R={B} 140820.2 (+5203; folds TNG 42590, SIMBA 17103 (parent 12019), Astrid 39403, Swift 41724),
  R={A} 93619.9 (SIMBA -30554, so B is first); chi2 0.938 (TNG 0.32, SIMBA 2.66, Astrid 0.45, Swift 0.32), L_zero 49.16; fold mu stable
  (A 0.73-1.37, B -0.62..0.04, log10 k0 -0.14..0.02, log10 k1 0.74-0.81). sigma_fold of {B} ~ 10.5-12.1k (T03: 14.6k), so A needs a smaller gain.
  {B,A} not probed (time). Failed (same engine): ejection x variable D/Omega_b_over_Omega_m: {} 69804, {B} 77563 (SIMBA -46220);
  k1-term knee y^2/(1+y)^2: {} 90885, {B} 105098 (SIMBA -17692); neutral: k1 amplitude E*f_b**2/Omega_b_over_Omega_m: {} 91424, {B} 135571 (-46).
  Lesson: the SIMBA fold is the whole game; x's scaling variable and the y^2/(1+y^2) knee are local optima, softer/bounded variants collapse SIMBA.

runner-up: Retained-gas amplitude with a retained-fraction weight, E*f_b -> E*f_b**2/Omega_b_over_Omega_m (probed: neutral, {B} 135571 vs 135617).
decision: kept
