# Round 09 — lane C proposal

parent: T24

idea: Make the displaced-mass part of the retained-gas (k1) term amplitude grow with the ejected fraction of the cosmic baryon budget:
  C*D -> C*D**2/Omega_b_over_Omega_m (= C*D*(D/Obm)). Touches only the C amplitude of the k1 term. Unchanged from T24: E*Omega_b_over_Omega_m,
  the y scaling (D/0.05)**0.75, the sharp knee y^2/sqrt(1+y^4), the k1/k0 ranges, and the whole ejection term.
  Data motivation: the large-scale share of the suppression, S(0.36)/S(2.9), is 0.17 in SIMBA and 0.02-0.05 elsewhere. Within suites it
  correlates with D/Obm (r = 0.64 in SIMBA and Astrid). So boxes that eject most of their baryons should put more of their suppression into the
  low-knee k1 term. (f_b_M_3/4 correlate a bit better, r ~ 0.7, but they are NaN in more than 50% of boxes, so they are unusable.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**2/Omega_b_over_Omega_m)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**4)**0.5)
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as for T24: k^2 is the leading term (k1 term), the ejection term starts at k^4, and both envelopes saturate. Only a positive per-box amplitude feature changes.)

prediction: logZ_box ~ 159000 (parent 158731.9; near-neutral to slightly up), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~1.16 (parent 1.32,
  SIMBA 4.07 -> ~3.4). Risk: the {k1,E} gain/need at stride 60 is 0.90 (parent 1.02, which was 1.51 at full scale). If the pair misses
  sigma_fold, the score is the {k1} level, ~150k.

evidence: Real-engine dry runs, every 60th complete box (scratch/C/dry9.py, outputs scratch/C/r9/).
  Parent T24 at this stride: chi2 1.323, {} 494, {k1} 2271.1 (sig 248.2), {E} 1658, {k0} 1904, {k1,E} 2524.8 (gain 253.7 / need 248.2), {k1,k0} 2508.8.
  C*D**2/Obm (this): chi2 1.162 (SIMBA 3.40), {} 679, {k1} 2335.0 (+64, ~+3.8k at full scale; sig 215.1), {E} 1833, {k0} 2017, {k1,E} 2528.5 (+3.7; gain 193.5 / need 215.1).
  A monotonic family: C*D**1.5/Obm**0.5: chi2 1.18, {k1} 2311.9, {k1,E} 2527.1 (gain/need 0.95). C*D**3/Obm**2: chi2 1.02 (SIMBA 2.80, best fold mean
    of the sharp-knee family), {} 898, {k1} 2382.0 (+111), {k1,E} 2529.7 (+5) but gain/need only 0.78. A steeper D power improves the fold mean
    and the single {k1} step, keeps the {k1,E} total about the same (+4-5 x60), and makes the pair step riskier. I pick D**2 as the balance between gain and safety.
  Not usable: the halo-mass-bin gas fractions f_b_M_3..5 (more than 50% NaN).

runner-up: The same change with the steeper power, C*D**3/Omega_b_over_Omega_m**2: best fold mean (chi2 1.02) and best {k1} (+6.7k at full scale), but the pair promotion is less safe (gain/need 0.78 at stride 60).
decision: kept
