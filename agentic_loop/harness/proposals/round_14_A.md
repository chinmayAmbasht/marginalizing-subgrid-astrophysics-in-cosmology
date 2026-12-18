# Round 14 — lane A proposal

parent: T38

idea: No combine rule this round: of round 13 only T38 (this round's parent) improved on T34, so no improving siblings; lane A proposes freely.
  The change makes the retained-gas knee wavenumber depend a little less steeply on the deficit: in y, (D/0.05)**0.75 -> (D/0.05)**0.65, so
  y = k*(D/0.05)**0.65/k1, in both the k^2 rise and the y^6 knee. It touches only the D exponent inside y of the k1 term (the untested side named in T37's lesson; 0.85 lost -324 in T37).
  Unchanged from T38: E*Obm - C*D**3/Obm**2, the y^2/(1+y^6)^(1/3) shape, the whole ejection term (x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset,
  A + 1.15*x/(1+x) tilt, -D prefactor) and both ranges. 5 coefficients, no new feature.
  (Lane C changes the D/f_b exponent inside x of the ejection term: x, not y, so no overlap.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.65/k1)**2/(1 + (k*(D/0.05)**0.65/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T38: the k1 term gives the leading k^2, the ejection term starts at k^4, both envelopes saturate. G0_U not checked in the dry run.)
  Ready-to-submit JSON (probe copy): agentic_loop/scratch/A/r14/y065.json

prediction: logZ_box ~ 159600 (parent T38 159782.2; near-neutral to slightly down, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.95 (SIMBA ~2.45).
  Floor if the pair misses sigma_fold: the {k1} level, ~149k.

evidence: Real-engine dry runs, every 30th complete box, scaled, all single sets scored (scratch/A/r14/dry14.py; logs scratch/A/r14/*.log).
  T38 ref (ref38.log): chi2 0.882, {} 58481, {k1} 145701 (A 142448, E 136293, k0 136037, C 107993), {k1,E} 155265.
  y exponent 0.65 (this, y065.log): chi2 0.954 (SIMBA 2.45), {} 54001 (-4.5k), {k1} 146176 (+475; k1 first: A 143122, E 138454, k0 135976, C 80189 -> no hijack), {k1,E} 155160 (-105, noise; SIMBA +75).
  Failed: x exponent 0.55 (x055.log, same direction as lane C's 0.6): chi2 0.964 (SIMBA 2.68), {} 28153 (-30k), {k1} 137112 (-8.6k), {k1,E} 154695 (-570). Data for C: x steeper loses on the fold mean and {k1}.
    k1-term rise y^3/(1+y^6)^(1/2) (steeper k^3 rise, same knee; y3.log): chi2 0.953, {} 21521, {k1} 136013, {k1,E} 153927 (-1.3k). The y^2 rise is right.
  Honest note: no probe beats T38 at stride 30; y065 is the closest (within noise) and the only one that raises {k1}. T38 looks like a local optimum in x, y and the tilt.

runner-up: Steepen the k1-term rise to y^3/(1+y^6)^(1/2) (probed: {k1,E} -1.3k at stride 30, so a weak fallback); alternative unprobed: put the ejection wavenumber on the massive-halo gas fraction (f_b_M) instead of global f_b.
decision: kept
