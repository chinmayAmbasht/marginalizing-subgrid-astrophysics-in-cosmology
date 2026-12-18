# Round 21 — lane A proposal

parent: T56

idea: No combine rule this round (T58, T59 and T60 all lost to T56), so A proposes freely. Give the fixed high-k deepening a retained-gas-fraction
  weight: -0.55*D*(k/5)^4/(1+(k/5)^4) -> -0.72*D*(f_b/Omega_b_over_Omega_m)**0.5*(k/5)^4/(1+(k/5)^4). The inner-halo deepening then scales as
  (ejected fraction) x sqrt(retained fraction). Gas that is pushed out but partly kept rearranges the inner profile, while near-total ejection
  (SIMBA, f_b/Obm ~ 0.35) gives less inner deepening. The 0.72 keeps a TNG/Swift-like box (f_b/Obm ~ 0.58-0.62) at the parent's ~0.55*D.
  This touches only the amplitude feature of the G term. Its knee k/5, its x^4/(1+x^4) shape, the ejection term (with the 1.15 tilt), the k1 term
  and both nl ranges are unchanged. 5 coefficients, no new feature.
  Motivation (scratch/A/r21/feat.py): at the T56 fold means, the (k>=6 minus k~3-4) residual is -0.049 in TNG and Swift (they want more deepening)
  and +0.01 in SIMBA and Astrid. Plain D gives SIMBA (D 0.094) the most deepening, so D*sqrt(f_b/Obm) moves the weight toward TNG/Swift.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.72*D*(f_b/Omega_b_over_Omega_m)**0.5*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as for T56: the G term goes as k^4 at small k and saturates at -0.72*D*sqrt(f_b/Obm), which is no larger than T56's for f_b/Obm < 0.58. The k^2 lead
   comes from the k1 term, and the expression is bounded. Probe copy: agentic_loop/scratch/A/r21/ret05.json. Set the hypothesis and prediction before submitting.)

prediction: logZ_box ~ 160550 (parent T56 160525.7; a tie, low confidence, |delta| < 0.3k), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.713 (SIMBA ~1.556).
  Floor if the pair misses sigma_fold: the {k1} level, ~151k.

evidence: Real-engine dry runs at stride 30, sets {k1} and {k1,E} (scratch/A/r21/dry21.py, a copy of r20/dry20.py; logs in scratch/A/r21/*.log). Reference: T56 = r20/G055.log, with {k1} 147759, {k1,E} 156823 and chi2 0.721.
  ret05, 0.72*D*(f_b/Obm)^0.5 (this proposal): chi2 0.713 (TNG 0.354, SIMBA 1.556, Astrid 0.519, Swift 0.423; every suite better than T56), {k1} +912 and {k1,E} -254 (scaled, inside the ~0.3-0.5k stride noise).
    SIMBA keeps T56's mode (k0 mu -0.15). C's fold means rise (e.g. TNG 0.10 -> 0.18), so the retained-gas term takes up part of the change.
  Power scan: ret1 (0.9*D*f_b/Obm): {k1} +1507, pair -545. ret025 (0.63*(...)^0.25): {k1} +459, pair -178, chi2 0.713. ret05b (0.62, same power): {k1} +822, pair -404, chi2 0.720.
    The usual {k1}-versus-E trade grows with the power. 0.5 with 0.72 is the best balance (best chi2, a large {k1} gain, a small pair loss).
  Honest note: as with B's x^6 in R20 ({k1} +1k and pair -0.47k scaled; -70 at full scale), the pair change is below the stride-30 resolution, so expect a near tie.

runner-up: Give the fixed G deepening an Omega_b/Omega_m (cosmic baryon budget) weight instead, -0.55*D -> -0.55*D*(Omega_b_over_Omega_m/0.157)**1, so the inner deepening follows the total available gas rather than the deficit alone (unprobed).
decision: kept
