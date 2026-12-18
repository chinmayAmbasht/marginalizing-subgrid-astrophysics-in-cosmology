# Round 19 — lane B proposal

parent: T52

idea: Continue the fixed-G retune that made T52 (0.83 -> 0.7, +97) one step further: -0.7*D*(k/5)^4/(1+(k/5)^4) -> -0.55*D*(k/5)^4/(1+(k/5)^4).
  It touches only the fixed constant of T52's high-k deepening term; the k/5 knee, the x^4/(1+x^4) shape, the D feature, the whole ejection term
  (-D, x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + 1.15*x/(1+x)), the whole k1 term and both nl ranges are unchanged. 5 coefficients.
  Rationale (R18 lesson): the fixed-G optimum is at or below 0.7; a weaker fixed deepening hands more of the k>=6 suppression to per-box E/k1 (the E step grew +2k at 0.7).
  Distinct from A (combination = T52 + k1 range [0.1,10], no expression change).

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.55*D*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T52: G term k^4 at small k, saturates at -0.55*D; k^2 lead from the k1 term; end step of G term ~ -0.002, inside G0_U. Probe copy: scratch/B/r19/g055.expr.)

prediction: logZ_box ~ 160150 (parent T52 160247.1; tie to small loss, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.72 (SIMBA ~1.57).
  Floor if the pair misses sigma_fold: the {k1} level, ~150k.

evidence: Real-engine dry runs, stride 30 (x~30.4 full scale), sets {}, k1, E, k1+E (scratch/B/dry12.py; logs scratch/B/r19/*.log); T52 ref = scratch/B/r18/g07.log.
  G = 0.55 (g055.log): chi2 0.721 (T52 0.725; TNG 0.37, SIMBA 1.57, Astrid 0.51, Swift 0.43), {k1} 4998 (+6), {E} 4786 (+20), {k1,E} 5304.1 (-9, ~-0.27k scaled;
  TNG +8, SIMBA +3, Astrid -27, Swift +7), sigma 137 at the pair (gain/need ~2.2, safe promotion). Astrid fold mu k1 jumps 0.48 -> 0.78 and Astrid pays; others gain.
  Inside the stride-30 noise (R18: the same probe read -7 for 0.83 -> 0.7 and the full run gave +97), so this is a genuine coin flip on the sign.
  Failed: G amplitude with an inverse retained-fraction factor -0.7*D*(0.6*Obm/f_b) (ginv.log): SIMBA collapses (chi2 3.2; {k1,E} 3652, -1661).
  Failed: sixth coefficient as mid-k bump + H*D*(k/1.5)^2/(1+(k/1.5)^2)^2 (bump.log): chi2 0.811 (worse in every suite but Astrid, SIMBA 1.78); evidence timed out, dropped.

runner-up: Soften the shape of the fixed deepening on T52, -0.7*D*(k/5)**4/(1+(k/5)**4) -> -0.7*D*(k/5)**4/(1+(k/5)**2)**2 (R18 lane C gsoft at 0.83: best fold mean, {k1,E} -28 at stride 60; unprobed at 0.7).
decision: kept
