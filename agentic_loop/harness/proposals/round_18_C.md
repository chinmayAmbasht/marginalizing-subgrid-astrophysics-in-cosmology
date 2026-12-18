# Round 18 — lane C proposal

parent: T50

idea: Give the constant part of T50's ejection-term amplitude an inverse retained-fraction factor: (A + 1.15*x/(1+x)) -> (A*0.6*(Omega_b_over_Omega_m/f_b) + 1.15*x/(1+x)),
  x = k*(D/f_b)**0.5/k0 (0.6 ~ typical f_b/Obm, so A keeps its scale). It touches only the feature on the free amplitude A of the ejection term; the onset
  shape, the fixed 1.15 tilt, the whole k1 term and the fixed -0.83*D*(k/5)^4 term are unchanged. 5 coefficients (A, C, E lin; k0, k1 nl), no new feature.
  Physically: boxes that have lost more of their gas (low f_b/Obm) get a deeper large-scale ejection suppression than D alone gives. Main purpose: the
  {k1,E} promotion margin, which is thin on T50 (stride-60 gain/need 0.95; this form 1.25), with the fold mean of A pushed toward a common value.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A*0.6*(Omega_b_over_Omega_m/f_b) + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.83*D*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T50: Obm/f_b is a per-box constant, so the ejection term keeps its k^4 lead and bound; the k1 term gives the k^2 lead. Probe copy: scratch/C/r18/ainv.expr.)

prediction: logZ_box ~ 159500 (parent T50 160150.1; small loss, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.84 (SIMBA ~2.06).
  Floor if the pair misses sigma_fold: the {k1} level, ~146k.

evidence: Real-engine dry runs, stride 60 (x~62 for full scale), sets {}, k1, E, A and the best pair (scratch/C/dry18.py; outputs scratch/C/r18/*.txt).
  T50 ref (ref.txt): chi2 0.715, {} 921, {k1} 2451.8, {A} 2398, {k1,E} 2617.3 (gain/need 0.95 at this stride; full scale promoted at 1.54).
  Obm/f_b on A (this, ainv.txt): chi2 0.844 (SIMBA 2.06), {} 950 (+29), {k1} 2256 (-196), {k1,E} 2604.9 (-12, ~-0.75k scaled, within stride noise), gain/need 1.25.
  Failed: the opposite direction, A*(f_b/Obm)/0.6 (aret.txt): SIMBA collapses (chi2 8.0, {k1,E} 1964, -653). G-term shape x^4/(1+x^4) -> x^4/(1+x^2)^2
  with fixed 0.83 (gsoft.txt): chi2 0.753, {} 1140 (+219, best fold mean), {k1} 2345 (-107), {k1,E} 2588.9 (-28), gain/need 1.12.
  Honest note: no probe beats T50 at stride 60; T50 looks locally optimal in the G-term shape and the A feature. The ainv form is the nearest and safest promotion.

runner-up: Soften the fixed high-k deepening shape, -0.83*D*(k/5)**4/(1+(k/5)**4) -> -0.83*D*(k/5)**4/(1+(k/5)**2)**2 (gsoft.txt: {k1,E} -28 at stride 60, gain/need 1.12, best fold mean).
decision: kept
