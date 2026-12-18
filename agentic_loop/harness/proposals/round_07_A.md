# Round 07 — lane A proposal

parent: T18

idea: Combine rule. Take T18 (ejection onset x^4/(1+x^2)^2) and add T16's change to T03: the D exponent in the retained-gas (k1) wavenumber,
  y = k*(D/0.05)**0.75/k1 -> k*(D/0.05)**0.6/k1. Only that exponent inside y changes. T18's onset, tilt, x scaling and prefactor stay, and so do
  the k1 term's E*f_b - C*D amplitude and its y^2/(1+y^2) knee. 6 coefficients, features D and f_b.
  I keep it nominally, but the probes say it does NOT stack (see evidence). Pass 2 should weigh this.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*f_b - C*D)*((k*(D/0.05)**0.6/k1)**2/(1 + (k*(D/0.05)**0.6/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0 as T18: the k1 term leads with k^2 and the ejection term with k^4. Both saturate, so S stays bounded.)
  Probe JSON: agentic_loop/scratch/A/r7/comb.json

prediction: logZ_box ~ 155900 (parent 156571.0, so likely slightly below), marginalized {k1, k0}; worst suite SIMBA; chi2 mean ~0.77.
  Risk: the {k1} folds are slightly less even (SIMBA 17991 vs 18827). If the {k1,k0} step misses sigma_fold, the score is ~147-148k.

evidence: Real-engine dry runs on every 30th complete box, scaled, with T18 and the combination run side by side (scratch/A/r7/dry5.py).
  T18 at this stride: chi2 0.765 (SIMBA 1.965); {} 91004; {k1} 141121; {B} 136783; {k0} 126270; {k1,k0} 149852; {k1,B} 146205.
  Combination (y exponent 0.6): chi2 0.769 (SIMBA 1.938). Every set scores lower than T18's: {} 88351 (-2653), {k1} 139782 (-1339), {B} 131800 (-4983),
    {k0} 124214, {k1,k0} 149216 (-636), {k1,B} 145462. Under the new k^4 onset, T16's y gain does not stack.
    The k1 term now leads the per-box step, and a shallower y lowers the SIMBA fold mean.
  Failed, opposite direction: y exponent 0.9 on T18. chi2 0.952 (SIMBA 2.57), {} 70125, {k1} 74573 (SIMBA -49785), {k1,k0} 135149. Steeper y is bad.
  Failed: onset x^5/(1+x^2)^2.5 on T18. chi2 0.854 (SIMBA 2.21), {} 89365, {k1} 140676, {k1,k0} 147828 (-2.0k). The steepening stops paying at k^4,
    so lanes B/C should avoid x^5 and x^6.
  Conclusion: 0.75 in y and k^4 at the onset are both local optima on T18. Of the probed changes, the combination loses least (-0.6k at {k1,k0},
    about the stride noise).

runner-up: Retune the ejection tilt on T18 to B*x^2/(1+x^2) (a sharper switch of the extra deepening, now that the onset is k^4). Not probed.
decision: kept (no overlap: B reparametrises the k1 amplitude basis, C moves the tilt knee; submitted as T21, logZ_box 156263.4)
