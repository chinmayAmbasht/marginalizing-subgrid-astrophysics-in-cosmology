# Round 06 — lane B proposal

parent: T03

idea: Scale the retained-gas (k1) term's wavenumber by the same ejected-to-retained ratio as the ejection term:
y = k*(D/0.05)**0.75/k1 -> k*(D/f_b)**0.75/k1. T03 gained from moving x from D to D/f_b; this does the same for y, so both scales
follow one physical variable. Only the scaling variable inside y changes; the 0.75 exponent, the y^2/(1+y^2) knee, the E*f_b - C*D
amplitude and the whole first term stay as T03. 6 coefficients, no new feature (D, f_b).

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + k*(D/f_b)**0.5/k0)) + (E*f_b - C*D)*((k*(D/f_b)**0.75/k1)**2/(1 + (k*(D/f_b)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0 as T03: k^2 leading term from the k1 term, k^3 from the first; both saturate, so S is bounded.)

prediction: logZ_box ~ 151000 (parent 152753.1), marginalized {B, A}; worst suite SIMBA; chi2 mean ~0.87.
  Low confidence: the fold mean is unchanged, so the score depends on whether B stays the first coefficient and on how even the folds are.

evidence: I ran the real engine's cheap pass (scratch/B/dry3.py, full box set; it reproduces T03 exactly).
  This form gives logZ({}) 91611.4 (parent 91575.9, +36) and chi2 0.869 (parent 0.891): TNG 0.24, SIMBA 2.46, Astrid 0.48, Swift 0.29.
  L_zero is 49.19 (parent 49.22).
  Risk: the fold mu of A and B swing. In the TNG, SIMBA and Swift folds A is about 2.5 and B about -2.5; in the Astrid fold A is 0.95 and B 0.06.
  T03's spread was A 0.6-1.5 and B -0.33..0.27. Fold mu log10 k1 is 0.62-0.71, not bimodal.
  The wide B prior could help the per-box step or inflate sigma_fold, as the T02-like A-B degeneracy did. Both probe attempts hit the 10-minute
  shell limit, so the R={B} and R={C} singles were not scored.

runner-up: Linearly reparametrise the retained-gas amplitude as E*Omega_b_over_Omega_m - C*D (the same span as E*f_b - C*D, since
  Omega_b/Omega_m = D + f_b). R={} and {B,A} stay unchanged, but the single and pair sets involving C/E move, which may open a better pair after B.

decision: changed to "ejection onset x^3/(1+x^2)^1.5 -> x^4/(1+x^2)^2 (steeper k^4 onset, same saturation)" because it overlapped A (both change the scaling of the k1-term wavenumber y). Runner-up (E*Omega_b_over_Omega_m reparam) not used: lane A's probe showed it neutral at {} / {B} / {B,A}.
  pass-2 probes (scratch/B/dry3.py, full box set): onset x^4/(1+x^2)^2: chi2 0.765 (SIMBA 1.96), {} 96282 (+4706), {B} 142213 (SIMBA 20955), {k1} 148552 (folds 41804/26809/39517/40421), {C} 131264; fold mu log10 k1 ~0.30 except Astrid 0.76 (bimodal). Onset x^2/(1+x^2) (k^2): {} 89117, {B} 92167 (SIMBA -31719) -> bad. Pair sets exceeded the 10-min probe limit.
