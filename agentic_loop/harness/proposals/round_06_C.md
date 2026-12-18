# Round 06 — lane C proposal

parent: T03

idea: Give the retained-gas (k1) term's wavenumber a sigma_8 dependence, y = k*(D/0.05)**0.75/k1 -> k*(D/0.05)**0.75*(sigma_8/0.8)/k1
(in high-sigma_8 boxes halos are more massive and more concentrated, so the retained hot gas sits at a different scale). Touches only
the k1 term's scale variable y; the ejection term (prefactor -D, x = k*(D/f_b)**0.5/k0, x^3/(1+x^2)^1.5 onset, A + B x/(1+x) tilt),
the k1 term's amplitude (E*f_b - C*D) and its y^2/(1+y^2) knee are unchanged; 6 coefficients, new feature sigma_8.
(Distinct from T04, which put Omega_m**(1/3) on y, and from T14, which put sigma_8 on the ejection onset x.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*f_b - C*D)*((k*(D/0.05)**0.75*(sigma_8/0.8)/k1)**2/(1 + (k*(D/0.05)**0.75*(sigma_8/0.8)/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b, sigma_8]
  (Gate 0 as T03: only a positive per-box factor on y; k^2 leading term from the k1 term, both terms saturate, so bounded.)

prediction: logZ_box ~ 147000 (parent 152753.1; low confidence, likely below the parent), marginalized {B, A}; worst suite SIMBA; chi2 mean ~0.93.

evidence: Real-engine stride-30 dry runs (scratch/C/dry6.py, every 30th complete box; x30 ~ full score; parent T03 at this stride:
  {} 2601.8, {B} 4195.9 (sigma 688), {B,A} 4856.5, gain 660 < 688).
  This form: chi2 0.931 (TNG 0.33, SIMBA 2.49, Astrid 0.51, Swift 0.39); {} 2564.8, {B} 3045.7 (sig 1270), {C} 2674.5, {k1} 2930.1;
  {B,A} 4678.6 (gain 1633 > 1270, promotes at this stride, unlike the parent), {B,k1} 4646.9. Net -178 x30 ~ -5k vs parent; SIMBA {B} fold weak (-1142 vs others ~+1400).
  Failed: sharper k1 knee y^2/(1+y^4)**0.5: chi2 1.20 (SIMBA 3.62), {} 2220.5, best single {C} 2292, {C,A} 3051 (gain 759 < 1650). With lane B R5's
    softer knee failure, y^2/(1+y^2) is a local optimum on both sides.
  Failed: Omega_m**(-1/3) on the ejection onset x only (halo-radius scaling): chi2 0.838 (best), {} 2700.8 (+99), but {B} 2928.7, {B,A} 3367.3 (gain 439 < 1333):
    better fold mean, per-box SIMBA B gain lost (same pattern as T13: R={} up, per-box step down).
  Lesson: every change probed this round that moves the fold mean leaves the per-box SIMBA B step much weaker than T03's; T03's {B} SIMBA gain looks fragile.

runner-up: Omega_m**(-1/3) on the ejection onset wavenumber only (probed above: best chi2 and R={}, but {B,A} -1490 x30 below the parent).
decision: changed to retained-gas amplitude C*D -> C*D*(D/f_b) because it overlapped A (both put a factor on the k1-term wavenumber y)
