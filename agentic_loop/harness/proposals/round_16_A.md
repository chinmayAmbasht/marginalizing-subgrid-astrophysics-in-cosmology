# Round 16 — lane A proposal

parent: T38

idea: No improving siblings were named (round 15's T43-T45 all lost to T38), so there is no combination and lane A proposes freely.
  The change puts the retained-gas plateau on the mean of the cosmic and the retained baryon fraction: E*Omega_b_over_Omega_m -> E*(Omega_b_over_Omega_m + f_b)/2.
  This is the same as E*Obm - E*D/2, so the plateau the per-box E sets is a little shallower for boxes that have already lost more gas.
  It touches only the feature on the E amplitude of the k1 (retained-gas) term. Unchanged from T38: -C*D**3/Obm**2, the y^2/(1+y^6)^(1/3) shape,
  y = k*(D/0.05)**0.75/k1, the whole ejection term (-D prefactor, x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + 1.15*x/(1+x) tilt) and both ranges.
  5 coefficients, no new feature (f_b is already used).

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*(Omega_b_over_Omega_m + f_b)/2 - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T38: (Obm + f_b)/2 is a positive box constant, so the k^2 lead, the k^4 ejection onset and boundedness are unchanged. G0_U was not checked in the dry run.)
  Ready-to-submit JSON (probe copy): agentic_loop/scratch/A/r16/Eavg.json (set hypothesis/prediction before submitting).

prediction: logZ_box ~ 159550 (parent T38 159782.2; a tie to a small loss, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.87 (SIMBA ~2.21).
  Floor if the pair misses sigma_fold: the {k1} level, ~150k.

evidence: Real-engine dry runs, every 30th complete box, scaled totals (scratch/A/r16/dry16.py; logs scratch/A/r16/*.log), against the T38 ref at the same stride (r14/ref38.log: chi2 0.882, {} 58481, {k1} 145701, {A} 142448, {E} 136293, {C} 107993, {k1,E} 155265).
  Eavg (this, Eavg.log): chi2 0.871 (SIMBA 2.21, best of the run), {} 55953 (-2.5k), {k1} 147709 (+2.0k; k1 stays first: A 144969, E 142235, C 122954, no hijack), {k1,E} 155032 (-233; SIMBA -89, TNG -12, Astrid -141, Swift +8).
    Same pattern as T38's other retunes: the {k1} step gains, and E gives most of it back. Fold mu C rises to 0.29-0.67 (T38 0.005-0.40) to compensate.
  Failed, structural: one shared scale, k0 = 0.35*k1 (4 coefficients, shared.log): chi2 1.84 (SIMBA 5.92), {k1} 80397 (-65k), best pair {k1,E} 117387 (-38k), SIMBA collapses (-5.6k).
    The ejection and retained-gas scales must stay independent; per-box adaptation of a common halo scale does not work.
  Not usable: f_b_M_<i> features. f_b_M_0 is NaN for 4.7 % of the TNG boxes and the high-mass bins are 33-94 % NaN, so no mass-bin feature can replace D or f_b.
  Honest note: neither probe beats T38. Eavg is the near-tie with the best chi2 and {k1} step; expect neutral to slightly negative.

runner-up: Trim the k1 prior range on T38 to [0.05, 12] (range only, expression unchanged; on T28 the same trim, T31, was neutral at -13), unprobed on T38.
decision: kept
