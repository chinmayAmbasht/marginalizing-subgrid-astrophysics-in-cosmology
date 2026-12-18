# Round 17 — lane B proposal

parent: T47

idea: Weaken the deficit dependence of the amplitude of T47's high-k deepening term: -G*D*(k/5)^4/(1+(k/5)^4) -> -G*(D*Omega_b_over_Omega_m)**0.5*(k/5)^4/(1+(k/5)^4).
  The inner-halo deepening then grows like sqrt(D) (geometric mean of the deficit and the cosmic baryon fraction), so the strongly ejecting boxes (SIMBA, high D) get less
  extra small-scale suppression relative to TNG/Swift, which T47's residual table asks for (k >= 6: TNG/Swift -0.2..-0.46 sigma, SIMBA/Astrid +0.2..+0.35).
  It touches only the amplitude feature of the G term. Unchanged from T47: the G term's fixed knee k/5 and x^4/(1+x^4) shape, the whole ejection term
  (-D, x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + 1.15*x/(1+x)), the whole k1 term (E*Obm - C*D**3/Obm**2, y^2/(1+y^6)^(1/3), y = k*(D/0.05)**0.75/k1) and both ranges.
  6 coefficients (4 lin, 2 nl), no new feature. (Lane C moves the G knee k/5 -> k/4, a wavenumber change; this is an amplitude-feature change in the opposite direction to C's runner-up D**2/Obm.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - G*(D*Omega_b_over_Omega_m)**0.5*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E, G]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E, G amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T47: the G term is k^4 at small k and saturates at -G*sqrt(D*Obm); k^2 lead from the k1 term, bounded. End step of the G term ~ -0.039*G*sqrt(D*Obm) ~ -0.004 at fold-mean G 0.53-0.63, inside G0_U. Probe copy: scratch/B/r17/gsq.expr.)

prediction: logZ_box ~ 159950 (parent T47 159902.5; tie to small gain, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.81 (SIMBA ~1.71).
  Floor if the pair misses sigma_fold: the {k1} level, ~152k.

evidence: Real-engine dry runs, stride 30, not scaled (x~30.4 for full scale), sets k1, E, k1+E (scratch/B/dry11.py; logs scratch/B/r17/*.log).
  T47 ref (ref.log): chi2 0.823, {k1} 5031.5, {E} 4849.1, {k1,E} 5309.9 (TNG 1422, SIMBA 1128, Astrid 1343, Swift 1417), gain/need 1.03 (full scale promoted at 1.56).
  sqrt(D*Obm) (this, gsq.log): chi2 0.813 (SIMBA 1.71), {k1} 5107.4 (+76), {E} 5000.9 (k1 stays first), {k1,E} 5320.0 (+10.1; SIMBA +10, TNG +1, Swift +2, Astrid -3), gain/need 0.91 (scaled ~1.38 full). Fold mu G 0.53-0.63, same sign all folds.
  D*(f_b/Obm) (gfb.log): chi2 0.788 (best), {k1} 5108.8, {k1,E} 5308.8 (-1; Astrid -22), gain/need 0.87. D*(f_b/Obm)**2 (gfb2.log): chi2 0.788, {k1} 5122.0, but {E} 5098 nearly ties k1 (hijack risk), {k1,E} 5292.8 (-17).
  Pattern: every softening of the G-term deficit dependence lifts {k1} (+76..+90) and helps SIMBA, and E gives most of it back; sqrt(D*Obm) is the only one that keeps Astrid. The promotion margin is thinner than T47's (main risk).

runner-up: Fix the G term at its fold mean to free the sixth coefficient, -0.8*D*(k/5)**4/(1 + (k/5)**4) with lin A, C, E (5 coefficients; unprobed).
decision: changed to fixing the G term at its T47 fold mean (-0.83*D*(k/5)**4/(1+(k/5)**4), lin A,C,E; 5 coefficients) because it overlapped A (both soften the G-term amplitude feature D -> sqrt)
