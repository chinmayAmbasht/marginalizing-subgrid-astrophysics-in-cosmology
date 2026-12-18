# Round 15 — lane B proposal

parent: T38

idea: Put the retained-gas knee on the same ejected-to-retained ratio as the ejection wavenumber: in the k1 term, y = k*(D/0.05)**0.75/k1 ->
  y = k*(D/f_b/0.5)**0.75/k1 (D/f_b replaces D; 0.5 is a typical D/f_b, so k1 stays in range). Boxes that eject a large share of the gas they
  started with (SIMBA-like, low f_b at high D) move the retained-gas suppression to larger scales (SIMBA residual -1.0 sigma at k = 0.36).
  Touches only the feature inside y of the k1 term (not its exponent 0.75, which T37/T40 showed optimal). Unchanged from T38: E*Obm - C*D**3/Obm**2,
  the y^2/(1+y^6)^(1/3) shape, the whole ejection term (-D prefactor, x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + 1.15*x/(1+x)) and both ranges.
  5 coefficients, no new feature.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/f_b/0.5)**0.75/k1)**2/(1 + (k*(D/f_b/0.5)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T38: D/f_b is a positive box constant, so the k^2 lead, the k^4 ejection onset and boundedness are unchanged.)

prediction: logZ_box ~ 159500 (parent T38 159782.2; low confidence, unprobed), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~1.0. Floor ~145k at {k1} if the pair misses sigma_fold.

evidence: Real-engine dry runs, every 30th complete box, not scaled (x~30.4 for full scale; scratch/B/dry11.py, logs scratch/B/r15/*.log).
  T38 ref (scratch/B/r13/t1.15.log): chi2 0.882, {k1} 4928.4, {A} 4818.5, {C} 3654.8, {k1,E} 5251.5 (TNG 1421, SIMBA 1101, Astrid 1318, Swift 1412).
  Failed: onset x^4/(1+x^4) (on44): chi2 1.164, {k1} 4470, best pair {k1,k0} 5206.6 (-45, ~-1.4k; second step switches to k0). Onset x^4/(1+x^3)^(4/3) (on43): chi2 1.117 (SIMBA 3.25), ladder timed out.
  Failed: -D*(sigma_8/0.8)**0.5 (s8; data for lane C, whose runner-up this is): chi2 0.895, {k1} 4913.9, {k1,E} 5240.5 (-11, ~-0.3k; every suite -1 to -9). So power 0.5 is no better than C's power 1.
  Failed: -D*(0.3/Omega_m)**0.5 (om): chi2 1.293 (SIMBA 4.04), {k1,E} 5166.6 (-85; TNG +12, Swift +21, SIMBA -114). With C's (Omega_m/0.3)**0.5 also collapsing, Omega_m on the ejection amplitude loses at both signs.
  The y D/f_b idea itself is NOT probed (time). Pass 2: run a stride-30 dry run against the 5251.5 ref and check that {k1} stays the first step (C hijack risk); if it loses by more than ~20, switch to the runner-up.

runner-up: Retained-gas knee on the ejected share of the cosmic budget instead, y = k*(D/Omega_b_over_Omega_m/0.4)**0.75/k1 (T22-type, last tested on the T18 family, never on T38's amplitude), unprobed; the probed onset x^4/(1+x^4) is a known ~-1.4k loss and should not be used.
decision: kept (no overlap with A or C; same part: feature inside the k1-term wavenumber y), refined after pass-2 stride-30 probes to y = k*(D/0.05)**0.75*(f_b/0.1)**0.25/k1 because D/f_b (-388) and the runner-up D/Obm (-1.0k) both broke SIMBA; submitted as R15_B_yfb025.json
