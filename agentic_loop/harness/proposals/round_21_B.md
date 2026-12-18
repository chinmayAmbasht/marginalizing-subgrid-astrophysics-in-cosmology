# Round 21 — lane B proposal

parent: T56

idea: Make the fixed high-k deepening scale a little more steeply with the halo deficit: -0.55*D*(k/5)^4/(1+(k/5)^4) ->
  -0.55*D*(D/0.05)**0.25*(k/5)^4/(1+(k/5)^4) (amplitude ~ D^1.25, pivot D = 0.05, so a typical box is unchanged). Strong-feedback boxes
  get more inner-halo deepening and weak-feedback boxes get less. It touches only the amplitude feature of the G term; the G constant (0.55),
  its knee (k/5) and shape, the ejection term, the k1 term and both nl ranges are unchanged. 5 coefficients, no new feature.
  This is the opposite direction to T49's sqrt(D) G amplitude (-177: better chi2, but {k1} lost); it was B's R20 runner-up.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.55*D*(D/0.05)**0.25*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T56: the G term is ~k^4 at small k and saturates at -0.55*D^1.25/0.05^0.25; k^2 lead from the k1 term; bounded. G-term end step
   9.92 vs 8.67 is ~-0.0005 at D = 0.05 and ~-0.001 at D = 0.1, inside G0_U. Probe copy: scratch/B/r21/gD125.expr.)

prediction: logZ_box ~ 160700 (parent T56 160525.7; small gain to tie, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.73
  (SIMBA ~1.60). Floor if the pair misses sigma_fold: the {k1} level, ~150k (gain/need 1.12 at stride 30, T56 1.09).

evidence: Real-engine dry runs, stride 30 (x~30 full scale; scratch/B/dry12.py, logs scratch/B/r21/*.log); T56 ref scratch/B/r19/g055.log
  ({} 2653.0, {k1} 4998.0, {E} 4785.9, {k1,E} 5304.1, chi2 0.721).
  G ~ D^1.25 (gD125.log): chi2 0.733 (SIMBA 1.60, Astrid 0.39 better, TNG/Swift worse), {} 2647.3, {k1} 4986.2 (-12), {A} 4845.1 and {C} 3976.6
  stay below {k1} (no hijack), {k1,E} 5319.4 (+15.3, ~+0.45k scaled; Astrid +31, SIMBA -7, TNG -5), sigma 139.4, gain/need 1.12.
  Failed: k1-term ejection amplitude C*D**3/Obm**2 -> C*D**3/(Obm*f_b) (cfb.log): SIMBA chi2 2.41, {} 1535 (SIMBA -2588), {k1,E} 5271.3 (-33, ~-1k).
  Honest note: +15 at stride 30 is inside the ~0.3-0.5k noise whose sign has been wrong for several G-term levers; treat as a tie-to-small-gain.

runner-up: Give the fixed G deepening a cosmic-baryon-budget weight instead, -0.55*D -> -0.55*D*(Omega_b_over_Omega_m/0.16)**0.5 (unprobed; same
  term, different feature), or, if any G-term change is taken, the shallower ejection amplitude -D -> -D*(D/Omega_b_over_Omega_m/0.4)**(-0.25)
  (on T34 at stride 30: {k1,E} -38; never run at full scale).
decision: changed to k0 prior range [0.01,10] -> [0.02,2] on T56 (expression unchanged) because it overlapped A (both change the amplitude feature of the fixed G deepening)
