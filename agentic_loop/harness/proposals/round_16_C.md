# Round 16 — lane C proposal

parent: T38

idea: Add a sixth, linear coefficient G for a new small-scale deepening term at a fixed wavenumber: + (- G*D*(k/5)**4/(1 + (k/5)**4)).
  In T38's residual table all four held-out suites sit below the prediction at k >= 6 (TNG -0.25..-0.57, Swift -0.22..-0.60, SIMBA -0.45, Astrid -0.10..-0.13 sigma),
  so the model is too shallow at the smallest scales everywhere. The new term is a deficit-scaled (D) suppression that switches on near k ~ 5 h/Mpc
  (inner-halo gas redistribution) and does not move with the per-box k0/k1, so the fold mean learns it (fold mu G = 0.73-0.90 in all four folds, consistent sign).
  It adds a new term; it does not touch the existing ones. Unchanged from T38: the whole ejection term (-D, x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset,
  A + 1.15*x/(1+x)) and the whole k1 term (E*Obm - C*D**3/Obm**2, y^2/(1+y^6)^(1/3), y = k*(D/0.05)**0.75/k1) and both ranges. 6 coefficients (4 lin, 2 nl), no new feature.
  (Lane A changes the E-amplitude feature of the k1 term, so no overlap.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - G*D*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E, G]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E, G amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0: new term is k^4 at small k and saturates to -G*D, so the k^2 lead from the k1 term and boundedness are unchanged. G0_U: the new term changes the end step
   S(9.92)-S(8.67) by only -0.039*G*D ~ -0.002 at fold-mean G, well inside -0.040..+0.036. Not run in the dry run.)
  Probe copy: agentic_loop/scratch/C/r16/hk2.expr has the k/8 k^2 variant; this one is the hk4p run (scratch/C/r16/hk4p.txt, expression in hk4.expr).

prediction: logZ_box ~ 160300 (parent T38 159782.2; +0.5k, low confidence, the pair promotion is knife-edge), marginalized {k1, E}; worst suite SIMBA;
  chi2 mean ~0.82 (SIMBA ~1.75). Floor if the {k1,E} pair misses sigma_fold: the {k1} level, ~150k.

evidence: Real-engine dry runs at stride 60 (scratch/C/dry16.py; outputs scratch/C/r16/*.txt; x~30 for full scale), all single sets scored incl. G. T38 ref (r14/ref38.txt):
  chi2 0.882, {} 898.8, {k1} 2354.6, {k1,E} 2564.3, gain/need 1.02.
  (k/5)^4 (this, hk4p.txt): chi2 0.823 (SIMBA 1.746, best SIMBA of the T38 family), {} 870 (-28), {k1} 2419.8 (+65; k1 first: A 2352, G 2331, k0 2313, C 2296, E 2289, no hijack
    but the singles are closer together than in T38), {k1,E} 2608.5 (+44; TNG 708, SIMBA 506, Astrid 685, Swift 709 — Astrid +26, SIMBA +13), gain/need 0.9995 (188.7/188.8) — knife-edge.
  (k/7)^4 (hk47.txt): chi2 0.827, {k1} 2390.4, {k1,E} 2574.7 (+10), gain/need 0.96. Later onset is weaker.
  Failed: (k/8)^2 shape (hk2.txt): chi2 0.813 but {k1} 2220 (-134), E becomes first step; the k^2 shape leaks to mid k and fights the k1 term.
  Caveats: stride dry runs have overstated gains ~3x before; at full scale T38 promoted with stride-60 gain/need 1.02, this one is 1.00, so the pair could miss
  (then the score falls to ~150k). Pass 2 may want a check of (k/4)^4 or (k/6)^4 for a safer margin. Procedural note: my probes ran detached (nohup) with 2 processes, 2 threads, and I waited for them in the foreground.

runner-up: Same high-k deepening with its amplitude fixed at the fold mean instead of a sixth coefficient, -0.8*D*(k/5)**4/(1+(k/5)**4) (5 coefficients; unprobed), or, if that counts as the same idea, trim the k1 prior to [0.05, 12] is A's runner-up, so use: replace the E*Obm plateau feature by E*Obm*(sigma_8/0.8)**0.5 (unprobed).
decision: kept
