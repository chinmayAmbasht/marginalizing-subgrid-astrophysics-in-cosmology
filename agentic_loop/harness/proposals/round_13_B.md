# Round 13 — lane B proposal

parent: T34

idea: Retune the fixed tilt amplitude of the ejection term from 1 to 1.15: A + x/(1+x) -> A + 1.15*x/(1+x), with x = k*(D/f_b)**0.5/k0.
  The deepening on small scales becomes a little stronger relative to the onset plateau A (T24's free tilt B had fold means of 0.86-1.30, mean about 1.08).
  It touches only the fixed tilt constant in the ejection term. Unchanged from T34: the -D prefactor, x and its sqrt(D/f_b) scaling, the x^4/(1+x^2)^2 onset,
  the whole k1 term (E*Obm - C*D**3/Obm**2, the y^2/(1+y^6)^(1/3) knee, y = k*(D/0.05)**0.75/k1) and both ranges. 5 coefficients, no new feature.
  (Lane A changes the D exponent in y (k1 term); lane C changes the E feature (k1-term amplitude). Neither touches the ejection tilt, so there is no overlap.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T34: the k1 term gives the leading k^2, the ejection term starts at k^4, and both envelopes saturate. G0_U was not checked in the dry run.)

prediction: logZ_box ~ 159750 (parent T34 159707.0; near-neutral, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.88 (SIMBA ~2.25).
  Floor if the pair misses sigma_fold: the {k1} level, ~149k.

evidence: Real-engine dry runs, every 30th complete box, not scaled (x30.4 for full scale; scratch/B/dry11.py, logs scratch/B/r13/*.log). All single sets scored.
  T34 ref at this stride (scratch/B/r12/cd3.log): chi2 1.038, {} 1575, {k1} 4890.7 (sig 324), {A} 4694, {C} 3318, {k1,E} 5253.0, {k1,k0} 5221.8.
  Tilt 1.15 (this): chi2 0.882 (SIMBA 2.25), {} 1982 (+407, ~+12k full), {k1} 4928.4 (+38; k1 first, A 4818, E 4611, k0 4602, C 3655), {k1,E} 5251.5 (-1.5, a tie), gain/need 1.06 (T34 1.12 here, 1.66 full).
  Tilt scan: 0.75 -> chi2 1.040, {k1} 4559, {k1,E} 5204.6 (-48); 1.0 = T34 5253.0; 1.15 -> 5251.5; 1.3 -> chi2 1.000, {k1} 4864, {k1,E} 5244.0 (-9). Pair total flat over 1.0-1.15; fold mean/chi2 best near 1.15.
  Failed: ejection prefactor -D -> -D*(D/Obm/0.4)**(-0.25) (opposite of T33): chi2 1.146, {k1,E} 5215.1 (-38). y D-exponent 1.25 on T34: chi2 5.50 (SIMBA 20.8), {k1,k0} 4803.8 (-449), do not steepen y that far.
    Sixth lin coefficient F*D in the k1 plateau (E*Obm - F*D - C*D**3/Obm**2): chi2 1.294, {k1,E} 5238.4 (-15), {F} 4295 (no hijack). Agrees with C's G*D probe (-9 at stride 60).
  Honest note: no probe beats T34 at stride 30; this is the best fold-mean/chi2 improvement at a tied pair total. Stride-30 signs have flipped before (T32, T36).

runner-up: Make the ejection amplitude a little shallower in the deficit, -D -> -D*(D/Omega_b_over_Omega_m/0.4)**(-0.25) (probed: {k1,E} -38 at stride 30, chi2 1.146).
decision: kept
