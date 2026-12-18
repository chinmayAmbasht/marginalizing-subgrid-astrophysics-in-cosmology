# Round 12 — lane A proposal

parent: T28

idea: No combine rule this round (T31, T32 and T33 all lost to T28), so lane A proposes freely. The change steepens the displaced-mass amplitude of the retained-gas (k1) term:
  C*D**2/Omega_b_over_Omega_m -> C*D**3/Omega_b_over_Omega_m**2 (= C*D*(D/Obm)**2). This continues the D -> D**2/Obm step that T26/T28 took.
  It touches only the feature power on C in the k1-term amplitude. Unchanged from T28: E*Obm, the y^2/(1+y^6)^(1/3) knee with y = k*(D/0.05)**0.75/k1,
  the whole ejection term (x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + x/(1+x) unit tilt, -D prefactor) and both ranges. 5 coefficients, no new feature.
  (Lane C changes x of the ejection term with Omega_m, so the two do not overlap.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + (k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T28: the leading k^2 term comes from the k1 term, the ejection term starts at k^4, and both envelopes saturate. D**3/Obm**2 is a finite per-box constant. G0_U was not checked in the dry run; T26 and T28 passed it.)
  Ready-to-submit JSON (probe copy): agentic_loop/scratch/A/r12/cd3.json

prediction: logZ_box ~ 159600 (parent T28 159523.2; near-neutral to slightly up, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~1.04 (SIMBA ~2.96).
  Floor if the pair misses sigma_fold: the {k1} level, ~147k.

evidence: Real-engine dry runs, every 30th complete box, scaled (scratch/A/r12/dry12.py, which also scores the A, C, E and k0 singles to catch a T33-style ladder hijack; logs in scratch/A/r12/*.log).
  The T28 reference is the r10 combo log: chi2 1.080, {} 39274, {k1} 142212, {k1,E} 155152, {k1,k0} 148860. At full scale the actual was 159523.
  This form (C*D**3/Obm**2): chi2 1.038 (SIMBA 2.96), {} 46425 (+7.2k), {k1} 144580 (+2.4k, still the best single: A 138767, k0 129292, E 126452, C 98022, so there is no hijack),
    {k1,E} 155308 (+156, SIMBA 32670), {k1,k0} 154383. The pair gain over {k1} is 10.7k against a {k1} fold std of 9.5k (gain/need 1.13; T28 1.2 at this stride, and 1.68 at full scale).
  Failed on T28: ejection onset steeper, x^5/(1+x^2)^2.5: {k1,E} 153930 (-1.2k), {} 16955. Onset softer, x^3.5/(1+x^2)^1.75: {k1,E} 154790 (-0.4k), chi2 1.22.
    Retained-gas knee sharper, y^2/(1+y^8)^(1/4): {k1,E} 154758 (-0.4k), chi2 1.14. So the x^4/(1+x^2)^2 onset and the y^6 knee are both at their optimum.
  Caveat: stride-30 gains have overstated or flipped sign before (T27, T32). +156 is within noise. The robust gains are the fold mean and the {k1} step.

runner-up: Make the retained-gas plateau amplitude track the retained fraction rather than the cosmic baryon fraction: E*Omega_b_over_Omega_m -> E*f_b, with the C*D**2/Obm term and everything else as T28 (not probed on T28).
decision: kept
