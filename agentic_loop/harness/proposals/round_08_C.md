# Round 08 — lane C proposal

parent: T19

idea: Sharpen the retained-gas (k1) term's saturation knee: y^2/(1+y^2) -> y^2/(1+y^4)**0.5 (y = k*(D/0.05)**0.75/k1).
  Same k^2 start and same plateau, but the term turns over more abruptly at y ~ 1, so the per-box k1 moves a cleaner step.
  Touches only the envelope function of y. The scaling inside y (D/0.05, exponent 0.75), the E*Omega_b_over_Omega_m - C*D amplitude
  and the whole ejection term (x^4/(1+x^2)^2 onset, A + B x/(1+x) tilt, x = k*(D/f_b)**0.5/k0, -D prefactor) stay as T19.
  (Distinct from lane A, which changes the scaling variable inside y, not the envelope shape.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**4)**0.5)
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0: leading k^2 from the k1 term, k^4 from the ejection term; y^2/sqrt(1+y^4) -> 1 and the ejection envelope saturates, so S is bounded.
   G0_U not checked in the dry run; the sharper knee flattens the k1 term faster at high k, so the end step should if anything shrink.)

prediction: logZ_box ~ 159000 (parent 156574.7), marginalized {k1, k0}; worst suite SIMBA; chi2 mean ~1.3 (worse than parent: SIMBA ~4.0).
  Risk: the k0 step is marginal at stride 60 (gain/need 0.96 vs parent's 0.88, and the parent did promote at full scale, 1.15).
  If it misses, the score is the {k1} level, ~152k.

evidence: Real-engine dry runs, every 60th complete box (scratch/C/dry8.py, outputs scratch/C/r8/). Parent T18/T19 at this stride (R7): chi2 0.765,
  {} 1200.3, {k1} 2209.8 (sig 275.5), {k1,k0} 2451.3 (gain 241.5/need 275.5).
  y^2/sqrt(1+y^4) (this): chi2 1.32 (SIMBA 4.07), {} 494, {k1} 2271.1 (+61, ~+3.7k full scale; sig 248.2), {k1,k0} 2508.8 (+57.5, ~+3.4k; gain 237.7/need 248.2), {k1,B} 2496.9.
  Even sharper y^2/(1+y^6)**(1/3): chi2 1.21, {} -215, {k1} 2099, {k1,k0} 2498.6 (+47, ~+2.8k) with gain 399.6 > need 336.1 (safest promotion; fallback).
  Intermediate y^2/(1+y^3)**(2/3): chi2 0.93, {k1} 2306.4 (best single), but {k1,k0} only 2457.4 (gain 151 < 232): likely stops at {k1} ~ +5.8k over T19's {k1}, i.e. ~152k.
  Failed: softer y^2/(1+y)^2: chi2 0.89, {k1} 608 (SIMBA -1493), k0 becomes first coefficient, {k0,A} 2318. Softening the knee collapses the k1 step.
  Lesson: a sharper k1 knee trades fold-mean chi2 (SIMBA) for a stronger per-box k1/k0 adaptation; the score is driven by the per-box steps.

runner-up: Drop E (5 coefficients: retained-gas amplitude -C*D only, the Omega_b/Omega_m part absorbed by the per-box k1 and the ejection term); not probed.
decision: kept
