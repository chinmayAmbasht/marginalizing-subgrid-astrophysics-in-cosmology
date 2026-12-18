# Round 21 — lane C proposal

parent: T56

idea: Give the retained-gas plateau of T56's k1 term a weak sigma_8 weight: (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2) ->
  (E*Omega_b_over_Omega_m*(sigma_8/0.8)**0.5 - C*D**3/Omega_b_over_Omega_m**2). In higher-sigma_8 boxes, halos at a given mass form earlier and are more concentrated,
  so the retained-gas suppression plateau should scale with clustering amplitude. It touches only the feature of the E (plateau) amplitude in the
  k1 term. The C piece, the y knee and its (1+y^6)^(1/3) saturation, the whole ejection term (1.15 tilt), the fixed G deepening (-0.55*D*(k/5)^4/(1+(k/5)^4))
  and both nl ranges are unchanged. 5 coefficients, plus one new feature (sigma_8).
  Distinct from A and B: both change the amplitude feature of the fixed G deepening term (A: *sqrt(f_b/Obm), B: *(D/0.05)^0.25). C touches a different term (the k1-term plateau).

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m*(sigma_8/0.8)**0.5 - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.55*D*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m, sigma_8]
  (Gate 0 as for T56: the k-dependence is unchanged, with a k^2 lead from the k1 term, and the expression is bounded. sigma_8 only rescales a per-box amplitude. Probe copy: scratch/C/r21/es8.expr.)

prediction: logZ_box ~ 160700 (parent T56 160525.7; small gain to tie, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.745 (SIMBA ~1.59).
  Floor if the pair misses sigma_fold: the {k1} level, ~150k (gain/need 1.08 at stride 60 vs T56's 1.05, which promoted at 1.62 at full scale).

evidence: Real-engine dry runs at stride 60 (about x62 to full scale; scratch/C/dry21.py, outputs in scratch/C/r21/*.txt). T56 reference r20/ref.txt: {} 1152.3, {k1} 2398.9, {k1,E} 2600.6, chi2 0.721.
  es8 (this proposal): chi2 0.746 (TNG 0.43 and Swift 0.47 worse; Astrid 0.50 better). {} 1198.4 (+46, SIMBA +61), {k1} 2395.7 (-3), {A} and {E} below {k1} (no hijack), {k1,E} 2607.0 (+6.4, ~+0.4k scaled; Astrid +9, SIMBA -2), gain/need 1.08.
  Failed: E*Obm*(Omega_m/0.3)^0.5 (eom): SIMBA collapses (chi2 3.04; {k1,E} -31.5). Failed: an ejection prefactor -D*(D/0.05)^(+0.25) (ej25: SIMBA chi2 2.59, pair -15) and ^(-0.25) (ejm25: chi2 1.34, pair -600).
  G-amplitude features (shared with A/B, for their use): *(Obm/0.16)^0.5 has {k1} +56 (~+3.5k) and pair +1.1 (tie), but gain/need is 0.91. *(Obm/0.16)^1 has pair -18. *(f_b/Obm)/0.7 (power 1, cf. A's ret1) has pair -22 and SIMBA chi2 1.74.
    *(D/0.05)^0.25 (= B's idea, independently) has pair +12.7 (~+0.8k), gain/need 1.08, and Astrid +23, so it agrees with B.
  Honest note: +6 at stride 60 is inside the ~0.3k noise. Better chi2 has not meant better logZ_box, and es8 has worse chi2 with a better pair, so treat it as a tie to a small gain.

runner-up: Give the fixed G deepening a cosmic-baryon-budget weight, -0.55*D -> -0.55*D*(Omega_b_over_Omega_m/0.16)**0.5 (probed: pair +1.1 at stride 60, {k1} +56). Use it only if lanes A and B both leave the G-term amplitude.
decision: kept
