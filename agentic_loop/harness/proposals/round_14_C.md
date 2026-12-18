# Round 14 — lane C proposal

parent: T38

idea: Make the ejection wavenumber depend more steeply on the ejected-to-retained ratio: in x, (D/f_b)**0.5 -> (D/f_b)**0.6, in both the x^4/(1+x^2)^2 onset
  and the A + 1.15*x/(1+x) tilt. This is the untested side of the x deficit exponent (B's 0.4/0.45 side lost: T35 -320 on T28).
  It touches only the D/f_b exponent inside x of the ejection term. Unchanged from T38: -D prefactor, the onset shape, the fixed 1.15 tilt, the whole k1 term
  (E*Obm - C*D**3/Obm**2, y^2/(1+y^6)^(1/3), y = k*(D/0.05)**0.75/k1) and both ranges. 5 coefficients, no new feature.

expression:
  expr: -D*((k*(D/f_b)**0.6/k0)**4/(1 + (k*(D/f_b)**0.6/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.6/k0)/(1 + (k*(D/f_b)**0.6/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T38: k1 term gives the leading k^2, ejection term starts at k^4, both envelopes saturate. G0_U not checked in the dry run.)
  Probe copy: agentic_loop/scratch/C/r14/x06.expr

prediction: logZ_box ~ 159300 (parent T38 159782.2; slightly down, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.95 (SIMBA ~2.55).
  Floor if the pair misses sigma_fold: the {k1} level, ~145k.

evidence: Real-engine dry runs at stride 60, all single sets scored (scratch/C/dry14.py; outputs scratch/C/r14/*.txt; x30 roughly for full scale).
  T38 ref (r14/ref38.txt): chi2 0.882, {} 898.8, {k1} 2354.6 (A 2281, E 2143, k0 2134, C 1652), {k1,E} 2564.3, gain/need only 1.02 (209.6/205.1), {k1,k0} 2536.5.
  x exponent 0.6 (this, r14/x06.txt): chi2 0.947 (SIMBA 2.55), {} 259.8 (-639), {k1} 2237.9 (k1 first; A 2030, k0 1875, E 1685, C 794: no hijack),
    {k1,E} 2548.0 (-16, ~-0.5k full scale) with a safer promotion, gain/need 1.23 (310/252); {k1,k0} 2540.2.
  Failed (tilt knee scale, fixed constant inside the tilt only): 1.15*(2x)/(1+2x) (r14/tk2.txt): chi2 1.13 (SIMBA 3.31), {k1,E} 2550.2 (-14), {k1,k0} collapses.
    1.15*(x/2)/(1+x/2) (r14/tk05.txt): {C} 2307.7 beats {k1} 2259.5 -> ladder hijack into {C,E} 2526.5 (-38). So the tilt knee at x = 1 is optimal.
  Honest note: no probe beats T38 at stride 60. T38's x exponent 0.5 and tilt knee look like a local optimum (0.4/0.45 lost in T35, 0.6 -16 here).
    x06 is proposed only for its safer pair promotion (T38's stride-60 margin is 1.02); expect neutral to slightly negative.

runner-up: Move the tilt knee earlier, A + 1.15*(2x)/(1+2x) (stride 60 {k1,E} -14, chi2 1.13; k1 stays first). Note a later knee (x/2) causes a {C} hijack, avoid it.
decision: kept
