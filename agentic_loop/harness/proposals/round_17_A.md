# Round 17 — lane A proposal

parent: T47

idea: Weaken the deficit dependence of the amplitude of T47's fixed-k high-k deepening term: -G*D*(k/5)^4/(1+(k/5)^4) -> -G*(0.06*D)**0.5*(k/5)^4/(1+(k/5)^4)
  (same value at D = 0.06, i.e. a sqrt(D) amplitude). It touches only the amplitude feature of the G term; its knee (k/5) and shape, the whole ejection term and the
  whole k1 term are unchanged. No combine rule this round (no sibling named). Physically: the inner-halo (k > 5) redistribution saturates with ejection strength;
  T47's residuals show TNG/Swift (mid D) under-suppressed at k >= 6 while SIMBA (high D) is over-suppressed there, which a sub-linear D dependence moves the right way.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - G*(0.06*D)**0.5*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E, G]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E, G amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T47: the G term is k^4 at small k and bounded. End step of the G term ~ -0.039*G*(0.06*D)^0.5 ~ -0.002 at fold-mean G ~1.1, inside G0_U.
   Probe JSON: agentic_loop/scratch/A/r17/GsqD.json.)

prediction: logZ_box ~ 160100 (parent T47 159902.5; +0.2k, low confidence, within dry-run noise), marginalized {k1, E}; worst suite SIMBA;
  chi2 mean ~0.80 (SIMBA ~1.76). Floor if the pair misses sigma_fold: the {k1} level, ~148k.

evidence: Real-engine dry runs, stride 30, full-scale estimates (mean x n_boxes; scratch/A/r17/*.log). T47 ref (ref47.log): chi2 0.823, {} 79213, {k1} 148757, {k1,E} 157000 (actual 159902.5).
  G amplitude power scan on D (k/5 fixed): D^1 (T47) {k1,E} 157000; D^0.5 (this, GsqD.log) 157274 (+274; {k1} 147490 -1.3k, pair gain 9.8k vs T47 8.2k so a safer promotion;
  Astrid +382, SIMBA -48; fold mu G 0.98-1.17); D^0.25 (GqD.log) 157117 (+117); D^0 (G0D.log) 156128 (-872, Astrid -1.2k). Peak near D^0.5; C's D^2/Obm probe (-42 at stride 60) agrees.
  Failed: onset k/4 (hk4.log; C's lane idea): chi2 0.804 but {k1} 144059 (-4.7k), {k1,E} 156478 (-522). Feature D*f_b/Obm (GDfb.log): best chi2 0.788 and {k1} +2.3k, but {k1,E} 156961 (-39, Astrid -660): the E-gives-it-back pattern.

runner-up: Same G term but with feature D*f_b/Omega_b_over_Omega_m (retained-gas weighted deficit; best chi2 and {k1} of the probes, {k1,E} tie -39), or, if that overlaps, fix G's amplitude at the fold mean to save a coefficient: -0.8*D*(k/5)**4/(1+(k/5)**4).
decision: kept
