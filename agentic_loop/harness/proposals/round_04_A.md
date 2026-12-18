# Round 04 — lane A proposal

parent: T03

idea: No combination (no round-3 trial improved on T03: T07 148464.8, T08 91495.9, T09 140709.2), so lane A proposes freely.
Take T07's fix: soften the deficit scaling of the ejection-term wavenumber, x = k*(D/f_b)**0.5/k0 -> k*(D/f_b)**0.35/k0
(all four places x appears), AND confine k1 to its low mode, k1 range [0.05, 30] -> [0.05, 3] (log10 k1 <= 0.48). In T07 three
folds put log10 k1 at ~0.11 and the Astrid fold at 0.78 (bimodal fold mean, R={} 71486, uneven folds); the per-box k1 freedom
was what gave T07 its single-best 148464.8 (+12847 over T03's B step) and {k1, k0} 154817.2 missed promotion by only 224 nats.
Pinning all folds to the low-k1 mode should lift R={} in the Astrid-held-out fold and shrink sigma_fold so |R|=2 promotes.
Touches x's exponent and the k1 prior range; A, B, C, E, k0 and the functional shape of both terms unchanged; 6 coefficients.

expression:
  expr: -D*((k*(D/f_b)**0.35/k0)**3/(1 + (k*(D/f_b)**0.35/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.35/k0)/(1 + (k*(D/f_b)**0.35/k0))) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 3, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0 as T03/T07: k^2 leading term from the k1 term, k^3 from the first; both saturate, so bounded.)

prediction: logZ_box ~ 156000 (parent 152753.1), marginalized {k1, k0} (or {k1, B}); worst suite SIMBA; chi2 mean ~0.88;
  logZ_box({}) above T07's 71486 (Astrid fold no longer on the other k1 mode); single-best ~148000 via k1.

evidence: Real-engine dry runs (scratch/A/dry3.py: v4_engine fit_form + chi2 + engine per-box evidence for R={}, {B}, {k1}, {C} on
  every 30th complete box, scaled; same boxes for every form; SIMBA's tail makes absolute values low, compare pairwise).
  Parent T03 (stride 30): {} 76785, {B} 123990, {k1} 117101, {C} 90426; chi2 0.891.
  Failed: x035 with k1 confined to the HIGH mode [2, 30]: fold mean returns to T03-like (log10 k1 0.76-0.87) but {B} 69787,
  {k1} 90015, {C} 80010 (per-box B loses all its SIMBA gain) -> the high mode is the wrong one, hence the low-mode range here.
  Failed: x exponent 0.42 (orig ranges): {} 78126 but {B} 95023, {k1} 102036, {C} 113151 (C first = T04/T09 failure mode).
  Failed: onset x^3/(1+x^2)^1.5 -> x^2/(1+x^2): chi2 1.013, best single {k1} 78406.
  The proposed low-mode form itself was not probed (time); its case rests on T07's harness ladder ({k1} 148464.8, {k1,k0} 154817.2).

runner-up: Leave both wavenumbers alone and give the retained-gas term's f_b amplitude a retained-fraction weight,
  E*f_b -> E*f_b**2/Omega_b_over_Omega_m (not probed).
decision: kept (refined in pass 2: proposed k1 range [0.05,3] failed in a probe, so the 0.35 exponent was kept in the onset only, tilt back at (D/f_b)**0.5 per B's finding) -> T12
