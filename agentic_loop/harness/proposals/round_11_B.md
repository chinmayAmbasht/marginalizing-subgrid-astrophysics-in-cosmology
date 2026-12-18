# Round 11 — lane B proposal

parent: T28

idea: Make the retained-gas knee wavenumber scale linearly with the halo baryon deficit: in the k1 term's y = k*(D/0.05)**0.75/k1, the D exponent 0.75 -> 1.0
  (y = k*(D/0.05)/k1). Boxes that have lost more gas get their retained-gas suppression at larger scales (the SIMBA low-k residual, -1.8 sigma at k = 0.36).
  Touches only the D exponent of the k1-term wavenumber y. Unchanged: the y^2/(1+y^6)^(1/3) knee, the E*Obm - C*D**2/Obm amplitude, the whole ejection term
  (x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + x/(1+x) fixed unit tilt, -D prefactor) and both ranges. Still 5 coefficients.
  (Exponents 0.6/0.9 were probed on T18 and lost; the parent has since changed its knee and amplitude, and on T28 the optimum moved up.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + (k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**2/Omega_b_over_Omega_m)*((k*(D/0.05)**1.0/k1)**2/(1 + (k*(D/0.05)**1.0/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T28: leading k^2 from the k1 term, ejection term starts at k^4, both envelopes saturate. G0_U not checked in the dry run; fold-mean k1 moves up ~0.1 dex, Astrid fold 1.01.)

prediction: logZ_box ~ 159750 (parent T28 159523.2; +0.2k, low confidence: stride-30 says +0.4k and has overstated gains 1-3x), marginalized {k1, E}; worst suite SIMBA;
  chi2 mean ~1.07 (SIMBA ~3.13). Floor if the pair misses sigma_fold: the {k1} level, ~145k (pair gain/need at stride 30 is 1.24, parent 1.20).

evidence: Real-engine dry runs, every 30th complete box, not scaled (x30.4 for full scale; scratch/B/dry11.py, logs scratch/B/r11/*.log).
  T28 ref: chi2 1.080, {} 1333.9, {k1} 4810.8 (sig 365), {k1,E} 5247.8 (= 159523 full), {k1,k0} 5035.3.
  y D-exponent 1.0 (this): chi2 1.074, {} 2066 (+732), {k1} 4770.4, {k1,E} 5261.5 (+13.7, ~+0.4k; Astrid +13, SIMBA -3), {k1,k0} 5222.6.
  y D-exponent 0.9: chi2 1.068, {k1,E} 5256.5 (+8.7). Monotone in the exponent between 0.75 and 1.0.
  Failed: k0 prior narrowed to [0.1, 5] (expression as T28): chi2 1.069, {k1} 4673, {k1,E} 5234.3 (-13.5, ~-0.4k). k0 range retunes are not a lever on T28.

runner-up: Change the onset wavenumber's ejected-to-retained exponent in the ejection term only, x = k*(D/f_b)**0.5/k0 -> k*(D/f_b)**0.6/k0 (onset and tilt), k1 term as T28; not probed.
  (My first runner-up, a k1 range trim, is lane A's idea this round. Note for pass 2: lane C proposes the same kind of change as this lane, y's D exponent 0.75 -> 1.25;
  my stride-30 probes give 0.9: +8.7, 1.0: +13.7 over T28, monotone, so C's 1.25 may be on the same rising branch or past the optimum.)
decision: kept
