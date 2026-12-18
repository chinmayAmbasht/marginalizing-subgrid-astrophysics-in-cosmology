# Round 01 — lane B proposal

parent: S3

idea: Change the feature scaling of the first (ejection) term's wavenumber variable only: x = k*D**0.5/k0 becomes
x = k*(D/f_b)**0.5/k0. The suppression scale then tracks the ratio of ejected to retained baryons (D/f_b) rather than
the deficit D alone, so boxes that have lost most of their gas (SIMBA-like) are suppressed out to larger scales at the
same D. The functional shape (x^3 onset, A + B x/(1+x) tilt) and the second (k1) term are unchanged; 6 coefficients as before.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + k*(D/f_b)**0.5/k0)) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0: small-k leading term is k^2 from the second term, k^3 from the first; both terms saturate, so bounded.)

prediction: logZ_box ~ 156000 (parent 151161.8), marginalized {k0, A} as in the parent; worst suite SIMBA.

evidence: Own crude probe (diag sigma ~ C_fv/h + V_bcemu sizes, LOSO lstsq on a k0/k1 grid; scratch/B/run3.py):
  fold-mean chi2/bin (mean of 4 folds) 2.78 -> 2.18 (TNG 1.90->1.47, SIMBA 5.98->4.77, Astrid 1.27->1.09, Swift 1.98->1.40);
  per-box (k0, A) refit proxy 0.31 -> 0.14 (all four suites improve; TNG 0.23->0.06). Exponent 0.5 on D/f_b beats 0.33
  and 0.75 (0.157, 0.148). Directions that did not help: x*sigma_8^{+-1}, y*Omega_m^{-1/3}, k1-term exponent u3,
  y-scaling D^0.5 or D^1.0 instead of D^0.75; x*Omega_m^{-1/3} improves the fold mean (2.35) but hurts the per-box proxy.
  f_b_M_* features have NaNs in 5-95 % of boxes per bin, so they are unusable.

runner-up: Modulate the tilt coefficient by the retained gas fraction, B -> B*f_b/Omega_b_over_Omega_m (fold 2.40,
  per-box single-lin proxy 0.93 vs 1.12), or scale the k1 variable by (Omega_m/0.3)**(1/3) (fold 2.32).
decision: kept
