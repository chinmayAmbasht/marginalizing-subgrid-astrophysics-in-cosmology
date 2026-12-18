# Round 10 — lane B proposal

parent: T25

idea: Change the shape of T25's fixed unit tilt in the ejection term from x/(1+x) to x^2/(1+x^2): A + x/(1+x) -> A + x^2/(1+x^2).
  The extra deepening starts later and turns on more sharply around x ~ 1. It still saturates at +1, and there is still no tilt coefficient (5 coefficients).
  Touches only the tilt's k-shape. Unchanged: the tilt amplitude (fixed 1, no feature), x = k*(D/f_b)**0.5/k0, the x^4/(1+x^2)^2 onset, A, the -D prefactor,
  the whole retained-gas (k1) term and both ranges.
  (Lane A changes only the k1 term. Lane C multiplies the tilt amplitude by (D/Obm/0.4)**0.5, an amplitude feature, and leaves the shape as is. This lane changes the k-shape of the tilt and adds no feature.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + (k*(D/f_b)**0.5/k0)**2/(1 + (k*(D/f_b)**0.5/k0)**2)) + (E*Omega_b_over_Omega_m - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**4)**0.5)
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T25: the leading k^2 term comes from the k1 term, the ejection term starts at k^4, and both envelopes saturate. G0_U was not checked in the dry run.)

prediction: logZ_box ~ 159150 (parent 159035.4; neutral to slightly up, low confidence), marginalized {k0, k1} (k0 is now the first step, as in T22); worst suite SIMBA;
  chi2 mean ~1.6 (SIMBA ~5.2, worse fold mean than T25). Main point: the pair promotion is safer than T25's.
  Floor if the pair misses sigma_fold: the {k0} level, ~145k.

evidence: Real-engine dry runs, every 30th complete box, not scaled (scratch/B/dry10.py, logs scratch/B/r10/*.log). Multiply by ~30.6 for full scale (T25 {k1,E} 5198.8 -> 159035).
  T25 ref: chi2 0.864, {} 2181.9, {k1} 4958.9 (sig 284), {E} 4210, {k0} 4527, {k1,E} 5198.8 (gain 240 / need 284 = 0.85; it promoted at full scale with 1.48), {k1,k0} 5189.4.
  This (tilt x^2/(1+x^2)): chi2 1.601 (SIMBA 5.24), {} 648, {k0} 4735.1 (+208 over T25's best single; sig 403), {k1} 4162, {k1,k0} 5202.8 (+4.0 vs ref best, ~+120 full scale;
    gain 468 / need 403 = 1.16, safer than the parent's 0.85 at the same stride), {k1,E} 4935.
  Tilt amplitude x D/Obm (no 0.4 normalisation, so a weaker tilt ~0.4): chi2 0.987, {k1} 4939.5, {k1,E} 5205.2 (+6.4, ~+0.2k), gain/need 266/310 = 0.86 as the parent. Neutral; same part as lane C's idea, so not chosen.
  Failed: sharper ejection onset x^4/(1+x^4): chi2 2.45 (SIMBA 8.7), {k1,k0} 4423 (-775, ~-24k). Softer onset x^4/(1+x)^4: chi2 1.90, {k1,k0} 4637 (-562).
    Tilt amplitude x (Omega_m/0.3): chi2 2.60 (SIMBA 9.2), {k1,k0} 4635 (-564). The ejection onset envelope and a cosmology factor on the tilt are dead ends on T25.
  Caveat: stride-30 estimates have overstated gains before (T27: +1.1k estimated, +0.15k actual), so +4 x30 is within noise. The robust gain is the promotion margin, not the total.

runner-up: Retune the k1 prior on T25 to [0.05, 10] (log), a milder cap than T23's 4 that broke on the sharp knee. It trims the empty high-k1 tail of the population prior. Not probed.
decision: kept
