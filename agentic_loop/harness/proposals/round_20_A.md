# Round 20 — lane A proposal

parent: T56

idea: No combine rule this round (T56 was the only round-19 trial that beat its parent; T55 and T57 lost), so A proposes freely: take one more,
  smaller step down for the fixed constant of T56's high-k deepening term, -0.55*D*(k/5)^4/(1+(k/5)^4) -> -0.47*D*(k/5)^4/(1+(k/5)^4).
  It touches only that fixed constant. The k/5 knee, the x^4/(1+x^4) shape, the D amplitude, the ejection term (including C's 1.15 tilt), the k1 term
  and both nl ranges stay as they are. 5 coefficients.
  Rationale: 0.83 -> 0.7 gave +97 and 0.7 -> 0.55 gave +279, while no G term at all (T38) gives 159782. The optimum therefore lies between 0 and 0.55,
  and the probes below show it is not much below 0.5: 0.4 flips SIMBA into a worse mode.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.47*D*((k/5)**4/(1 + (k/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as for T56: the G term goes as k^4 at small k and saturates at -0.47*D; the k^2 lead comes from the k1 term; its end step is smaller than T56's.
   Probe copy: agentic_loop/scratch/A/r20/G0.47.json. Set the hypothesis and prediction before submitting.)

prediction: logZ_box ~ 160500 (parent T56 160525.7; a tie, low confidence, |delta| < 0.3k), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.72 (SIMBA ~1.56).
  Floor if the pair misses sigma_fold: the {k1} level, ~150k.

evidence: Real-engine dry runs at stride 30 (about x30 to full scale), sets {k1} and {k1,E} (scratch/A/r20/dry20.py; logs in scratch/A/r20/*.log). T56 reference G055.log reproduces the harness chi2 of 0.721.
  G=0.47 (G047.log): chi2 0.718 (SIMBA 1.564, TNG 0.361; Astrid 0.516 slightly worse), {k1} 147814 (+55), {k1,E} 156563 (-260 scaled; SIMBA ~0, Astrid -208). This is inside the stride-30 noise:
    the same probe read -0.27k for T56's 0.7 -> 0.55 step, and the full run gave +279. SIMBA keeps T56's mode (k0 mu -0.15).
  Failed: G=0.4 (G04.log): SIMBA jumps into a worse mode (chi2 1.57 -> 1.95; SIMBA k0 mu -0.15 -> -0.125), {k1} -2.2k and {k1,E} -415. The lower limit is about 0.45.
  Failed: a softer G shape (k/5)^4/(1+(k/5)^2)^2 at 0.55 (Gsoft.log): the same SIMBA mode switch (chi2 1.96), {k1} -1.9k and {k1,E} -689. The x^4/(1+x^4) shape stays.

runner-up: Give the fixed G deepening an Omega_b/Omega_m-weighted amplitude, -0.55*D -> -0.55*D*(Omega_b_over_Omega_m/0.16)**0.5, so the inner-halo deepening scales with the cosmic baryon budget (unprobed).
decision: kept
