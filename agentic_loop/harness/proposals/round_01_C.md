# Round 01 — lane C proposal

parent: S3

idea: Give the second (retained-gas / k1) term the same sharp k^3 onset as the first (ejection) term: its shape
y^2/(1+y^2) becomes y^3/(1+y^2)^1.5 (y = k*(D/0.05)**0.75/k1 unchanged). Touches only the k-shape of the second term;
the first term (x, tilt, A, B, k0) and the amplitudes (E*f_b - C*D) are unchanged; 6 coefficients as before.

expression:
  expr: -D*((k*D**0.5/k0)**3/(1 + (k*D**0.5/k0)**2)**1.5)*(A + B*(k*D**0.5/k0)/(1 + k*D**0.5/k0)) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**3/(1 + (k*(D/0.05)**0.75/k1)**2)**1.5)
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0: both terms now start as k^3 at small k, so G0_1/G0_2 hold; both saturate, so bounded.)

prediction: logZ_box ~ 152500 (parent 151161.8), marginalized {k0, A} as in the parent; worst suite SIMBA.

evidence: Crude LOSO proxy (diag sigma ~ C_fv/h + V_bcemu sizes, 200 boxes/suite, pooled 6-coef fit on 3 suites with
  3 starts, held-out per-box chi2 at fold mean / with k0 free / with k0,A free; scratch/C/probe5.py):
  parent 175.6 / 42.3 / 10.4 -> y3 173.7 / 40.9 / 10.3 (small but in every column; TNG, SIMBA, Astrid, Swift all <= parent).
  Failed / not chosen: x = k*D**p/k0 with p = 0.75, 1.0, 1.5 (looked good from one start, but with the 3-start fit p=0.5
  is as good: 0.75 gives 165/38/12.5, 1.0 gives 171/118/24); tilt tied to the k1 scale, y/(1+y) in place of x/(1+x),
  is neutral (176/45/9.8). Per-box k0 of the parent correlates with log D (rho -0.74) and Omega_m (+0.39), but changing
  the x scaling overlaps lane B. Fits are strongly multi-modal (k1 ~ 7 vs ~ 2 modes); the mode, not the form, moved the proxy most.

runner-up: Scale the k1 variable by the ejected-to-retained ratio instead of D alone, y = k*(D/f_b)**0.75/k1 (proxy:
  fold mean 175.6 -> 153.0, best of all variants, but per-box k0 / k0,A 54 / 21, worse than the parent: risky).
decision: kept
