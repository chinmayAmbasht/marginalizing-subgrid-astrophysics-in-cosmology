# Round 03 — lane B proposal

parent: T03

idea: Soften the deficit scaling of the second (retained-gas, k1) term's wavenumber: y = k*(D/0.05)**0.75/k1 becomes
y = k*(D/0.05)**0.5/k1, the same D**0.5 dependence the ejection-term scale had in S3 (a gas-profile scale ~ sqrt of the
displaced fraction). Touches only the exponent of D inside y; the first term (x = k*(D/f_b)**0.5/k0, x^3 onset,
A + B x/(1+x)), the amplitudes (E*f_b - C*D) and the y^2/(1+y^2) shape are unchanged; 6 coefficients, no new feature.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + k*(D/f_b)**0.5/k0)) + (E*f_b - C*D)*((k*(D/0.05)**0.5/k1)**2/(1 + (k*(D/0.05)**0.5/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0 as T03: k^2 leading term from the k1 term, k^3 from the first; both saturate, so bounded.)

prediction: logZ_box ~ 155000 (parent 152753.1), marginalized {B, A} as in the parent; worst suite SIMBA; chi2 mean ~0.86.

evidence: Real-engine dry run of the cheap pass (scratch/B/dry3.py: v4_engine fit_form + chi2 + L_zero + logZ_pred R={} +
  per-box score of R={B}; caches in scratch/B/dry; reproduces T03 exactly: logZ({}) 91575.9, chi2 0.891, L_zero 49.22, R={B} 135617.3).
  This form: logZ({}) 95296.3 (+3720), chi2 mean 0.859 (TNG 0.28, SIMBA 2.35, Astrid 0.47, Swift 0.34), L_zero 47.19;
  R={B} 138422.0 (+2805 vs parent; SIMBA fold 12019 -> 15647, others -100..-470). Fold mu stable in sign (A 0.95-2.31,
  B -1.66..-0.37, k1 0.69-0.78). R={C} and R={B,A} not probed (time): risk that, as in T04, C overtakes B as first coefficient.
  Failed direction: x exponent (D/f_b)**0.75: logZ({}) 94681 but chi2 1.011 (SIMBA 2.85) and a T02-like fold-mean swing
  (k1 0.35-0.60, A changes sign); (D/f_b)**0.3 did not finish in the time limit. (Lane C also changes x's scaling variable; B avoids that part.)

runner-up: Give the retained-gas amplitude a matter-density factor on the displaced-mass part, (E*f_b - C*D*(Omega_m/0.3)), leaving both wavenumbers unchanged.

decision: kept
