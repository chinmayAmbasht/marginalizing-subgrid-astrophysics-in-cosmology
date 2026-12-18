# Round 10 — lane A proposal

parent: T25

idea: Combination (combine rule): T25 (ejection tilt fixed at B = 1) plus T27's change (sharper retained-gas knee y^2/(1+y^4)**0.5 -> y^2/(1+y^6)**(1/3))
  plus T26's change (displaced-mass amplitude of the k1 term C*D -> C*D**2/Omega_b_over_Omega_m). Both siblings' changes touch only the retained-gas (k1) term;
  the ejection term (x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + x/(1+x) with fixed unit tilt, -D prefactor), y = k*(D/0.05)**0.75/k1 and both ranges stay as T25. 5 coefficients.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + (k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**2/Omega_b_over_Omega_m)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0: leading k^2 from the k1 term, the ejection term starts at k^4; y^2/(1+y^6)^(1/3) -> 1 and the ejection envelope saturates, so S is bounded.
   G0_U not checked in the dry run; T25, T26 and T27 all passed it.)
  Ready-to-submit JSON (probe copy): agentic_loop/scratch/A/r10/combo.json

prediction: logZ_box ~ 159600 (parent T25 159035.4; low-moderate confidence, +0.3 to +1.5k), marginalized {k1, E}; worst suite SIMBA;
  chi2 mean ~1.08 (SIMBA ~3.1). Stride-30 estimates overstated T27's gain (+1.1k est vs +0.15k actual), so I discount the +1.45k below.
  Floor if the {k1,E} pair misses sigma_fold: the {k1} level, ~145k.

evidence: Real-engine dry runs, every 30th complete box, scaled (scratch/A/r10/dry10.py; logs scratch/A/r10/{t25,combo,env6,cd2}.log).
  T25 (reference): chi2 0.864, {} 64379, {k1} 146594, {k1,E} 153698, {k1,k0} 153421 (SIMBA {k1,E} 31263).
  Combo (this): chi2 1.080 (SIMBA 3.12), {} 39274, {k1} 142212, {k1,E} 155152 (+1454; SIMBA 32437), {k1,k0} 148860. Pair gain 12.9k vs ~10.7k {k1} fold std (T25 at this stride 7.1k vs 8.3k, yet promoted at full scale).
  T25 + env6 only: chi2 1.128, {k1} 139366, {k1,E} 154975 (+1277). T25 + C*D**2/Obm only: chi2 0.790 (SIMBA 1.95, best fold mean), {} 72300, {k1} 148601, {k1,E} 153663 (-35).
  So the y^6 knee carries most of the gain on T25; C*D**2/Obm alone is neutral on T25 but adds ~+0.18k on top of y^6 (and lifts R={} by 5k and {k1} by 2.8k), so both changes are kept: they stack, mildly.
  As in R9, the sharper knee trades the {k1} step for the E step; with B = 1 the net is positive at this stride.

runner-up: T25 + y^6 knee only (drop C*D**2/Obm, which is neutral alone on T25): stride-30 {k1,E} 154975, nearly the same as the combination.
decision: kept
