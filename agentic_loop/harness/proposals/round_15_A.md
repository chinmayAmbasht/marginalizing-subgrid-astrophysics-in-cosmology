# Round 15 — lane A proposal

parent: T38

idea: No improving siblings were named (round 14's T40-T42 all lost to T38), so lane A proposes freely.
  The change makes the saturation of the ejection onset slightly sharper: x^4/(1+x^2)^2 -> x^4/(1+x^2.4)^(5/3), so the onset
  still rises as x^4 and still saturates to 1, but turns over a little more abruptly around x ~ 1. It touches only the saturation
  sharpness of the onset envelope in the ejection term. Unchanged from T38: x = k*(D/f_b)**0.5/k0, -D prefactor, A + 1.15*x/(1+x) tilt,
  the whole k1 term (E*Obm - C*D**3/Obm**2, y^2/(1+y^6)^(1/3), y = k*(D/0.05)**0.75/k1) and both ranges. 5 coefficients, no new feature.
  (Lane C changes the ejection prefactor -D -> -D*(sigma_8/0.8): amplitude, not the onset envelope, so no overlap.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2.4)**(5/3))*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T38: k1 term gives the leading k^2, ejection term starts at k^4, envelope saturates to 1. G0_U not checked in the dry run.)
  Ready-to-submit JSON (probe copy): agentic_loop/scratch/A/r15/on424.json

prediction: logZ_box ~ 158400 (parent T38 159782.2; a loss of ~1.4k expected, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.95 (SIMBA ~2.6).
  Floor if the pair misses sigma_fold: the {k1} level, ~139k.

evidence: Real-engine dry runs, every 30th complete box, scaled (scratch/A/r15/dry15.py; logs scratch/A/r15/*.log). T38 ref (r14/ref38.log): chi2 0.882, {} 58481, {k1} 145701, {k1,E} 155265.
  Onset sharpness scan x^4/(1+x^s)^(4/s): s=1 (on41) chi2 2.06 (SIMBA 7.2), {k1,E} 132657 (-22.6k); s=1.5 (on415) chi2 2.18, {k1,E} 143300 (-12.0k);
    s=2.4 (this, on424) chi2 0.954 (SIMBA 2.60), {} 7320, {k1} 134678 (k1 first; A 108011, C 38180, no hijack), {k1,E} 153906 (-1.4k);
    s=2.5 (on425) chi2 1.25 (SIMBA 3.84), {k1} 126617, {k1,E} 154164 (-1.1k); s=3 (on43) chi2 1.12, {k1,E} 151619 (-3.6k); s=inf-like x^4/(1+x^4) (on44) chi2 1.16, {k1,E} 141911 (-13.4k).
  Finding: softer onsets (s<2) gain ~+0.5-1k per non-SIMBA suite at {k1,E} (TNG 42.4k, Astrid 40.2k, Swift 42.3k vs T38 41.9/39.4/41.4k) but SIMBA collapses (chi2 7+);
    sharper onsets lose on SIMBA too. T38's s=2 is the optimum of the onset sharpness; this is the near-tie member, proposed to settle the shape. Its fold mu jumps around (C 0.2-0.5 vs T38 0.0-0.4).
  Honest note: no probe beats T38; T38 looks locally optimal in onset shape, tilt, x and y exponents. Expect a small loss.

runner-up: Make the retained-gas plateau use the mean of cosmic and retained baryon fractions, E*Omega_b_over_Omega_m -> E*(Omega_b_over_Omega_m + f_b)/2 (k1-term amplitude feature; unprobed).
decision: kept
