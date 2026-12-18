# Round 18 — lane B proposal

parent: T50

idea: Retune the fixed amplitude of T50's high-k deepening term from its T47 fold mean to a slightly weaker value: -0.83*D*(k/5)^4/(1+(k/5)^4) -> -0.7*D*(k/5)^4/(1+(k/5)^4).
  It touches only the fixed constant of the G term (now refit-free); the knee k/5, the x^4/(1+x^4) shape, the D feature, the whole ejection term
  (-D, x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + 1.15*x/(1+x)) and the whole k1 term (E*Obm - C*D**3/Obm**2, y^2/(1+y^6)^(1/3)) and both ranges are unchanged.
  Rationale: 0.83 was the fold mean of the free G in T47's 6-coefficient fit; with G fixed, A and C re-fit (A up, C down), so the best fixed value may sit a little lower.
  5 coefficients (A, C, E lin; k0, k1 nl). Distinct from C (A-feature change; C's runner-up changes the G shape, not its constant).

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.7*D*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T50: G term is k^4 at small k and saturates at -0.7*D; k^2 lead from the k1 term; end step of the G term ~ -0.039*0.7*D ~ -0.002, inside G0_U. Probe copy: scratch/B/r18/g07.expr.)

prediction: logZ_box ~ 159950 (parent T50 160150.1; tie to small loss, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.73 (SIMBA ~1.60).
  Floor if the pair misses sigma_fold: the {k1} level, ~149k.

evidence: Real-engine dry runs, stride 30 (x~30.4 for full scale), sets k1, E, k1+E (scratch/B/dry12.py = dry11.py with a configurable nl list; logs scratch/B/r18/*.log).
  T50 ref (= r17/gfix.log): chi2 0.715, {k1} 5071.7, {k1,E} 5320.5 (TNG 1417, SIMBA 1138, Astrid 1352, Swift 1414); full scale promoted at gain/need 1.54.
  Fixed-G scan: 0.7 (g07.log) chi2 0.725, {k1} 4992 (-80), {k1,E} 5313.1 (-7, ~-0.2k scaled; Astrid +3, TNG +2, SIMBA -9), gain/need 2.4 (safer); 0.83 (T50) best; 1.0 (g10.log) {k1,E} 5306.2 (-14). Optimum is ~0.8: expect a near tie.
  Failed: fixing k0 at its fold mean 0.631 (k0fix.log; 4 coefficients, nl k1 only): TNG/Astrid/Swift +20/+3/+26 at {k1,E} but SIMBA collapses (chi2 13.3, {k1,E} -1204 in SIMBA) -> k0 must stay free.
  Failed: fixed tilt 1.15 -> 1.3 (b13.log) {k1,E} -15; narrowed k0 range [0.2,2] (k0nar.log) -16 (SIMBA -31); narrowed k1 range [0.1,10] (k1nar.log) -15.
  Honest note: no probe beats T50; T50 is locally optimal in G constant, tilt constant, nl ranges, and k0 cannot be fixed. G=0.7 is the closest and has the safest promotion.

runner-up: Narrow the k1 prior range to [0.1, 10] (k1nar.log: {k1,E} -15 at stride 30, gain/need 1.74), a prior-range change that touches no part of the expression.
decision: changed to narrowing the k1 prior range to [0.1, 10] (runner-up) because it overlapped A (identical fixed-G 0.83 -> 0.7 retune)
