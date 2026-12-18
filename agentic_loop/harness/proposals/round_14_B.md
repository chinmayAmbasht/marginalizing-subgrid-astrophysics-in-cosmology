# Round 14 — lane B proposal

parent: T38

idea: Move the knee of the ejection-term tilt to later in x: A + 1.15*x/(1 + x) -> A + 1.15*x/(1.5 + x). The deepening at small scales then
  switches on at x ~ 1.5 instead of 1, at the same 1.15 asymptote. It touches only the knee constant of the fixed tilt in the ejection term.
  Unchanged from T38: tilt asymptote 1.15, x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, -D prefactor, and the whole k1 term
  (E*Obm - C*D**3/Obm**2, y^2/(1+y^6)^(1/3), y = k*(D/0.05)**0.75/k1). Both ranges are unchanged. 5 coefficients, no new feature.
  Motivation: in T38's residuals TNG and Swift-EAGLE show +0.4 sigma at k~1-3 and -0.5 to -0.6 at k~8-10. The model is too deep at mid k and
  too shallow at high k, which a later tilt knee addresses.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1.5 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T38: the k1 term gives the leading k^2, the ejection term starts at k^4, and both envelopes saturate. G0_U was not checked in the dry run.)

prediction: logZ_box ~ 159700 (parent T38 159782.2; near-neutral, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.88 (SIMBA ~2.26).
  Floor ~147k at {k1} if the pair misses sigma_fold.

evidence: Real-engine dry runs, every 30th complete box, not scaled (x30 for full scale; scratch/B/dry11.py, logs scratch/B/r14/*.log). All single sets scored.
  T38 ref (scratch/B/r13/t1.15.log): chi2 0.882, {} 1982, {k1} 4928.4, {A} 4818, {C} 3655, {k1,E} 5251.5, {k1,k0} 5196.4.
  Knee 1.5 (this, kn15.log): chi2 0.881, {} 2020 (+38), {k1} 4860.3 (k1 still first; A 4756, C 4635, k0 4504, E 4494), {k1,E} 5248.4 (-3, a tie), gain/need ~1.3.
  Knee 2 (kn2.log): {k1,E} 5256.0 (+4.5), chi2 0.958, but {C} 4834.4 > {k1} 4802.2. That is a C first-step hijack (as in T33), so I rejected it.
    As the knee moves later, the {C} single grows (3655 -> 4635 -> 4834) and takes the first step between 1.5 and 2.
  Failed: knee 0.5 (kn05.log): chi2 1.127, {k1,E} 5235.3 (-16), {} -786. Onset x^5/(1+x^2)^2.5 (on5.log): chi2 0.968, {} 495 (-1487), {k1,E} 5213.2 (-38).
  Honest note: no probe clearly beats T38 at stride 30. Knee 1.5 is the safe tie, and the knee 1-2 direction is flat to slightly positive on the pair.
  (Procedural note: I started my first pair of probes in the background by mistake and waited for them in the foreground. Both ran at 2 threads, 2 processes.)

runner-up: Sharpen the saturation of the ejection onset, x^4/(1+x^2)^2 -> x^4/(1+x^4), with the same x, 1.15 tilt and k1 term (unprobed). I dropped my first runner-up, y exponent 0.65, because it is lane A's idea this round.
  Note for C: my kn2 probe agrees with C's note that a later knee x/(2+x) gives a {C} hijack.
decision: kept
