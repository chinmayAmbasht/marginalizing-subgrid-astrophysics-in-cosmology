# Round 02 — lane C proposal

parent: T03

idea: Soften the onset of the tilt factor that multiplies B in the first (ejection) term: x/(1+x) becomes
x**0.5/(1+x**0.5), with x = k*(D/f_b)**0.5/k0 unchanged. B then acts over a broader k range (a gentle, log-like rise),
so a per-box B moves the whole mid-to-high-k suppression level instead of only its high-k end. This is the opposite
direction of T01 (sharper x^2 onset, which failed). The x^3 onset, A, k0 and the second (k1) term are unchanged; 6 coefficients.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.5/k0)**0.5/(1 + (k*(D/f_b)**0.5/k0)**0.5)) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0: leading small-k term k^2 from the k1 term, first term ~k^3; tilt and both onsets saturate, so bounded.)

prediction: logZ_box ~ 154500 (parent 152753.1), marginalized {B, A} as in the parent; worst suite SIMBA.

evidence: Crude LOSO proxy (scratch/C/r2probe.py: diag sigma ~ sqrt(C_fv/h + V_bcemu) sizes, 200 boxes/suite, pooled
  6-coef fit on 3 suites with 4 starts, held-out per-box chi2 summed over folds at fold mean / B free / B,A free):
  parent 142.4 / 67.1 / 13.5 -> tilt x^0.5 141.4 / 59.5 / 13.3 (RB better in TNG 4.9->4.0, SIMBA 48.3->42.1, Swift 6.2->5.6);
  x^(1/3) similar (141.2 / 57.9 / 13.6); sharper x/(1+x^2)^0.5 worse (77.7 RB). Fold means stable across folds (A ~ -1.1, B ~ 3.5).
  Caveat: softer tilt makes A and B more collinear (A goes negative in the proxy); watch for T02-like fold-mean swings.
  Neutral/failed: k1 variable y scaled by (D/f_b)^0.75 (63 RBA, bad) or ^0.5 (19.6); Om^(1/3) on y (66.0/12.3, small gain), Om^(2/3)
  or Om^1 worse; sigma_8^(+-1) on y, amplitude *(Om/0.3), *sigma_8, C*D*Om, E*Omega_b/Omega_m (identical reparam) all neutral or worse;
  tilt * f_b/(Omega_b/Omega_m) worse (RB 77.7); tilt using D**0.5 instead of D/f_b worse (95); x^3/(1+x^3) or x^3/(1+x)^3 onset, y^2/(1+y)^2 worse.

runner-up: Scale the k1-term wavenumber by the matter density, y = k*(D/0.05)**0.75*(Omega_m/0.3)**(1/3)/k1 (proxy 145.2 / 66.0 / 12.3,
  small gain in the per-box columns).
decision: kept
