# Round 05 — lane C proposal

parent: T03

idea: Make the ejection onset scale depend on the amplitude of fluctuations: in the onset factor only, x_on = x*(sigma_8/0.8)**0.5
(x = k*(D/f_b)**0.5/k0), so the k^3 rise sits at smaller k in high-sigma_8 boxes (earlier, more massive halos push gas farther out).
Touches only the wavenumber of the onset x^3/(1+x^2)^1.5 of the first term; the A + B x/(1+x) tilt keeps T03's x (load-bearing per
T01/T05/A-R4), the amplitude prefactor (lane B) and the whole k1 term are unchanged; 6 coefficients, new feature sigma_8.

expression:
  expr: -D*((k*(D/f_b)**0.5*(sigma_8/0.8)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5*(sigma_8/0.8)**0.5/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + k*(D/f_b)**0.5/k0)) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b, sigma_8]
  (Gate 0 as T03: only a positive per-box factor on the onset wavenumber; k^2 leading term from the k1 term, both terms saturate.)

prediction: logZ_box ~ 151500 (parent 152753.1; low confidence, unprobed on the real engine), marginalized {B, A}; worst suite SIMBA; chi2 mean ~0.88.

evidence: Real-engine stride-30 dry runs (scratch/C/dry5.py; every 30th complete box, x30 is ~ the full score):
  parent T03: {} 2601.8, {B} 4195.9 (sigma 688), {B,A} 4856.5 (gain 660 < 688 at this stride; full run promotes), {B,k1} 4871.9 (gain 676);
  SIMBA fold dominates everything ({} -1565 vs ~+1400 for the others).
  Failed: k1-term knee y^2/(1+y)^2: chi2 0.982, {B} 2856 (SIMBA -1330), {B,C} gain 1231 < 1364 (agrees with lane B's full-set probe).
  Failed: E*f_b -> E*f_b_M_3 (f_b_M_3 correlates 0.75-0.96 with the high-k tilt in TNG/SIMBA/Astrid): chi2 0.673 but f_b_M_3 is missing for
  about half the boxes, so the complete-box set halves and logZ_box drops; avoid f_b_M_* features.
  The sigma_8 onset form itself timed out in the 10-min probe (no numbers); the R3 diagonal proxy for sigma_8 on the whole x gave
  R0 148.5 / B-free 65.4 / B,A-free 13.8 (parent 142.4/67.1/13.5): slightly better per-box B, slightly worse fold mean.
  Risk: like T07/T12, a new x dependence can make k1 first with a large sigma_fold; pass 2 should dry-run {B},{k1} if time allows.

runner-up: Keep T03 but narrow the k1 prior range to [1, 30] (log), pinning the retained-gas scale to its fold-mean mode (log10 k1 0.76-0.90 in all folds) so k1/C cannot take the first per-box step.
decision: kept
