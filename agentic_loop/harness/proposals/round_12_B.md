# Round 12 — lane B proposal

parent: T28

idea: Make the ejection wavenumber depend less on the ejected-to-retained ratio: in x, change the D/f_b exponent from 0.5 to 0.4,
  so x = k*(D/f_b)**0.5/k0 becomes k*(D/f_b)**0.4/k0. This applies to both the onset and the tilt.
  It touches only the D/f_b exponent inside x of the ejection term.
  Unchanged from T28: the -D prefactor, the x^4/(1+x^2)^2 onset, A + x/(1+x) with unit tilt, the whole k1 term (E*Obm - C*D**2/Obm, the y^2/(1+y^6)^(1/3) knee,
  y = k*(D/0.05)**0.75/k1) and both ranges. 5 coefficients, no new feature.
  (Lane A changes the C feature power in the k1 term. Lane C multiplies x by an Omega_m factor; it adds a cosmology factor and leaves the deficit exponent alone.)
  Honest note: none of the 6 changes I probed is distinct from A and C and also beats T28 at stride 30. This one costs the least among the safe-promotion options.

expression:
  expr: -D*((k*(D/f_b)**0.4/k0)**4/(1 + (k*(D/f_b)**0.4/k0)**2)**2)*(A + (k*(D/f_b)**0.4/k0)/(1 + (k*(D/f_b)**0.4/k0))) + (E*Omega_b_over_Omega_m - C*D**2/Omega_b_over_Omega_m)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T28: the leading k^2 term comes from the k1 term, the ejection term starts at k^4, and both envelopes saturate. G0_U was not checked in the dry run.)

prediction: logZ_box ~ 158800 (parent T28 159523.2; slightly down, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~1.16 (SIMBA ~3.5).
  The pair promotion is safe (gain/need 1.36 at stride 30, vs T28's 1.20). Floor if the pair misses sigma_fold: the {k1} level, ~138k.

evidence: Real-engine dry runs, every 30th complete box, not scaled (x30.4 for full scale; scratch/B/dry11.py, logs scratch/B/r12/*.log). This time every single set was scored, A and C included.
  T28 reference (scratch/B/r11/p0.log): chi2 1.080, {} 1333.9, {k1} 4810.8, {E} 3918.8, {k0} 4187.3, {k1,E} 5247.8, {k1,k0} 5035.3.
  x exponent 0.4 (this): chi2 1.162, {} 569, {k1} 4531.4 (tied with {C} 4531.5, a hijack risk), {k1,E} 5215.2 (-32.6), {k1,k0} 5156.2 (+121 vs T28's {k1,k0}).
  C*D**3/Obm**2 (now lane A's idea, so not proposed here; data for A): chi2 1.038 (SIMBA 2.96), {} 1575 (+241), {k1} 4890.7 (+80), {A} 4694, {C} 3318,
    {k1,E} 5253.0 (+5.2, about +0.16k at full scale), gain/need 1.12. It is the only one of my probes above T28; k1 stays the first step.
  Failed: E*Obm -> E*f_b: chi2 1.095, {k1} 4901 (+90), {k1,E} 5219.0 (-28.8), gain/need 1.00.
    x = k*(D/Obm)**0.5/k0: chi2 1.64 (SIMBA 5.44), {C} 4633.8 becomes the first step (hijack), {k1,E} 5203.9 (-44).
    y = k*(D/f_b/0.5)**0.75/k1: chi2 1.53, {k1,E} 4893 (-355, about -11k at full scale). Ejection prefactor -D*(0.16/Obm): chi2 2.37 (SIMBA 8.1), {k1,k0} 4428 (-820).
  Lesson: T28 is a local optimum for the x/y feature scalings and the E feature. Steepening the C feature power (lane A) is the only direction that rises, and only a little.

runner-up: Change the retained-gas plateau feature E*Omega_b_over_Omega_m to E*f_b (k1 term amplitude). Stride 30: {k1,E} -28.8, {k1} +90, gain/need 1.00, chi2 1.095.
decision: kept (refined the exponent 0.4 -> 0.45 to remove the {C}/{k1} first-step tie, using T33's hijack lesson; submitted as T35, logZ_box 159202.9)
