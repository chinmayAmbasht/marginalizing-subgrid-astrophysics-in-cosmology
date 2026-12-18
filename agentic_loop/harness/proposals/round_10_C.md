# Round 10 — lane C proposal

parent: T25

idea: Make T25's fixed unit tilt of the ejection term scale with the box's ejected share of the cosmic baryon budget:
  A + x/(1+x) -> A + (D/Omega_b_over_Omega_m/0.4)**0.5 * x/(1+x). 0.4 is the median D/Obm, so a typical box keeps T25's B = 1.
  Boxes that eject more of their baryons get more extra deepening at high k. No new coefficient (still 5). This touches only the tilt
  amplitude of the ejection term. Unchanged: x = k*(D/f_b)**0.5/k0, the x^4/(1+x^2)^2 onset, A, the -D prefactor, the whole retained-gas (k1) term and both ranges.
  (Lane A's combination changes only the k1 term (y^6 knee, C*D**2/Obm), so the two do not overlap.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + (D/Omega_b_over_Omega_m/0.4)**0.5*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**4)**0.5)
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T25: leading k^2 from the k1 term, the ejection term starts at k^4, and both envelopes saturate. The new factor is a finite per-box constant. G0_U was not checked in the dry run.)

prediction: logZ_box ~ 159000 (parent 159035.4; neutral, low confidence), marginalized {k1, k0} or {k1, E} (nearly tied); worst suite SIMBA; chi2 mean ~0.89.
  Floor if the pair misses sigma_fold: the {k1} level, ~144-147k.

evidence: Real-engine dry runs, every 60th complete box, not scaled (scratch/C/dry10.py, outputs scratch/C/r10/).
  T25 ref: chi2 0.864, {} 847.6, {k1} 2372.8 (sig 192.1), {k1,E} 2536.7 (gain 164 / need 192, yet promoted at full scale with 1.48), {k1,k0} 2529.6.
  This (tilt x (D/Obm/0.4)**0.5): chi2 0.887 (SIMBA 2.42), {} 631.8, {k1} 2292.8 (-80), {k1,E} 2534.8, {k1,k0} 2536.5 (-0.2 vs ref best); the pair gain/need is 1.01 vs the ref's 0.85, so promotion is safer, but the total is neutral.
  Failed: tilt x (D/Obm/0.4) linear: chi2 1.13 (SIMBA 3.47), {k1} 1583.7 (-790), so killed. Adding a 6th coefficient also failed:
    + G*D*x^2/(1+x^2) inside the ejection term: best chi2 (0.69), but {k1} 1720 and best single {k0} 1987 (SIMBA collapses at R={}).
    - G*D*y^2/(1+y^2) (soft-knee copy of the displaced-mass term): {k1} 1043, best single {k0} 2057. Both killed before the pair steps.
  Lesson: the freed sixth slot does not help as an extra amplitude; extra lin terms in either envelope break the per-box k1 mode in SIMBA.

runner-up: Retune the k0 prior range on T25 (k0 not marginalized; e.g. lo 0.1, hi 3 around the fold means log10 k0 -0.25 to -0.175) to tighten the population prior. Not probed.
decision: kept
