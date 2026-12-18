# Round 20 — lane C proposal

parent: T56

idea: Re-tune the fixed asymptote of the ejection tilt from 1.15 to unit amplitude, (A + 1.15*x/(1+x)) -> (A + x/(1+x)), x = k*(D/f_b)**0.5/k0.
  The 1.15 was set on T34 before the fixed high-k deepening term existed; with that term now down to 0.55 the ejection term's A fold means fell
  (0.09..0.42), so the tilt is retuned on the current base (and becomes a parameter-free unit tilt). It touches only the fixed tilt constant of the
  ejection term; the onset x^4/(1+x^2)^2, the x deficit exponent, the whole k1 term, the G term (-0.55*D*(k/5)^4/(1+(k/5)^4)) and both nl ranges
  are unchanged. 5 coefficients. (Not a G-term change, so it should not overlap a lane that lowers G further.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + (k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.55*D*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T56: same onset and k1 term, k^2 lead from the k1 term, bounded. Probe copy: scratch/C/r20/t10.expr, written there with "1.0*".)

prediction: logZ_box ~ 160550 (parent T56 160525.7; a tie, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.73 (SIMBA ~1.64).
  Floor if the pair misses sigma_fold: the {k1} level, ~150k.

evidence: Real-engine dry runs, stride 60 (x~62 full scale; scratch/C/dry20.py, outputs scratch/C/r20/*.txt). T56 ref (ref.txt) matches the
  harness chi2 exactly (0.721): {} 1152.3, {k1} 2398.9, {k1,E} 2600.6 (gain/need 1.05; full scale 1.62).
  Tilt 1.0 (t10.txt): chi2 0.728 (TNG/Swift better, SIMBA 1.64 worse), {} 1158.1 (+6), {k1} 2397.6 (-1), {k1,E} 2601.9 (+1.3, ~+0.08k), gain/need 1.06.
  Tilt 1.3 (t13.txt): {k1} 2352.6 (-46), {k1,E} 2598.3 (-2.3), SIMBA worse (chi2 1.67): the higher side loses, so the optimum is at or below 1.15.
  Failed: softer k1-term knee y^2/(1+y^4)^(1/2) (y4.txt): {k1} 2459.8 (+61, ~+3.8k) but {k1,E} 2584.6 (-16, ~-1k) and the E step misses sigma_fold
  (gain/need 0.77), {} collapses (SIMBA -1485). Honest note: tilt 1.0 is a tie inside the ~0.3k stride noise; past tilt retunes were flat (1.0-1.3).

runner-up: Lower the fixed high-k deepening further, -0.55*D*(k/5)^4/(1+(k/5)^4) -> -0.4*D*(k/5)^4/(1+(k/5)^4) (T56 lesson; unprobed by C), or, if that is taken, the softer k1 knee y^2/(1+y^4)^(1/2) only with its pair-promotion risk stated.
decision: kept
