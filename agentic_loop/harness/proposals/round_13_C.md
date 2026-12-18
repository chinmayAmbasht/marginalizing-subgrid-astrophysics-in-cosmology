# Round 13 — lane C proposal

parent: T34

idea: Make the retained-gas plateau scale with the square of the cosmic baryon fraction: E*Omega_b_over_Omega_m -> E*Omega_b_over_Omega_m**2/0.16
  (normalized at Obm = 0.4). Touches only the feature of the E amplitude in the k1 term. Unchanged from T34: -C*D**3/Obm**2, the y^2/(1+y^6)^(1/3) knee
  with y = k*(D/0.05)**0.75/k1, the whole ejection term (x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + x/(1+x) tilt, -D prefactor) and both ranges.
  5 coefficients, no new feature. (Distinct from steepening the C feature power, which is the k1-term change T34's notebook lesson points to.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + (k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m**2/0.16 - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T34: the leading k^2 term comes from the k1 term, the ejection term starts at k^4, and both envelopes saturate. Obm**2 is a per-box constant. G0_U not checked in the dry run.)

prediction: logZ_box ~ 159000 (parent T34 159707.0; slightly down, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.81 (SIMBA ~1.9, the best chi2 so far).

evidence: Real-engine dry runs at stride 60, all single sets scored (scratch/C/dry13.py, dry13b.py; outputs scratch/C/r13/*.txt).
  T34 ref (r13/ref34.txt): chi2 1.038 (SIMBA 2.96), {} 537.8, {k1} 2329.2, {A} 2193.9, {C} 1554, {k1,E} 2562.3 (gain/need 1.07), {k1,k0} 2542.8.
  E*Obm**2/0.16 (this, r13/EO2.txt): chi2 0.806 (SIMBA 1.92, TNG 0.50), {} 608.6 (+71), {k1} 2268.5 (k1 still first; E 1923.9, C 1669, A 1329), {k1,E} 2544.0 (-18; Astrid +24, SIMBA -36), gain/need 1.15. Fold mu: C becomes large and positive (0.6-1.6), E small.
  Failed: knee y^2/(1+y^8)^(1/4) (r13/y8.txt): chi2 1.17, {k1} 2115, {k1,E} 2531.9 (-30); with T26 (y^4) < T28 (y^6), the y^6 knee looks optimal.
    Extra lin G*D in the plateau, E*Obm + G*D - C*D**3/Obm**2 (r13/GD.txt, 6 coeffs): chi2 1.29, {k1} 2230.8, {G} 2166, {k1,E} 2553.6 (-9).
  Honest note: none of the three probes beats T34 at stride 60; all are within ~30 nats there (~1-2k at full scale), and stride-60 signs have been wrong before (T36). EO2 is chosen for the large chi2/SIMBA gain at the same complexity.

runner-up: Add a sixth, linear coefficient G*D to the retained-gas plateau (E*Obm + G*D - C*D**3/Obm**2); stride 60 {k1,E} -9 vs T34, chi2 1.29, no hijack ({k1} first).
decision: kept
