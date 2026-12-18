# Round 11 — lane C proposal

parent: T28

idea: Steepen how the retained-gas knee scale depends on the halo baryon deficit: y = k*(D/0.05)**0.75/k1 -> y = k*(D/0.05)**1.25/k1.
  Boxes that lose more baryons push the k1 knee to larger scales more strongly. This touches only the D-exponent inside y of the retained-gas (k1) term.
  Unchanged from T28: the y^2/(1+y^6)^(1/3) knee, the E*Obm - C*D**2/Obm amplitude, the whole ejection term (x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset,
  A + x/(1+x) with unit tilt) and both ranges. Still 5 coefficients, no new feature.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + (k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**2/Omega_b_over_Omega_m)*((k*(D/0.05)**1.25/k1)**2/(1 + (k*(D/0.05)**1.25/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T28: leading k^2 from the k1 term, the ejection term starts at k^4, both envelopes saturate. D > 0 is a per-box constant. G0_U not checked in the dry run.)

prediction: logZ_box ~ 160100 (parent 159523.2; low-moderate confidence; stride-60 +1.8k discounted ~3x as in T27/T28), marginalized {k1, E} or {k1, k0} (tied at stride 60);
  worst suite SIMBA; chi2 mean ~1.9 (SIMBA ~6.6, worse fold mean than T28). Floor if the pair misses sigma_fold: the {k1} level, ~110k (the {k1} step drops a lot).

evidence: Real-engine dry runs, every 60th complete box, not scaled (scratch/C/dry11.py, outputs scratch/C/r11/; x ~62.3 for full scale, T28 2558.8 -> 159523).
  T28 ref: chi2 1.080, {} 288, {k1} 2265.8 (sig 249.6), {k1,E} 2558.8 (gain/need 1.17), {k1,k0} 2360.8.
  y exponent 1.25 (this): chi2 1.923 (SIMBA 6.58), {} 107, {k1} 1765.8 (sig 526), {k1,E} 2586.4 (+27.6), {k1,k0} 2587.7 (+28.9; gain/need 1.56); Astrid +49, SIMBA -18.
  y exponent 1.0 (milder variant): chi2 1.074 (SIMBA 3.13, fold mean as T28), {} 928, {k1} 2245.5, {k1,E} 2575.5 (+16.7; gain/need 1.23), {k1,k0} 2551.6.
    Monotone trend in the exponent: the pair total rises, the {k1} step and fold mean fall at 1.25. If pass 2 wants the safer fold mean, use 1.0 (+~0.3k expected).
  Failed: ejection-scale exponent (D/f_b)**0.5 -> 0.65 in x: chi2 1.25, {k1} 729, best pair {k0,E} 1619.7 (-939, ~-58k) and missed sigma_fold. Do not steepen x.

runner-up: Retune the k1 prior range on T28 to [0.05, 10] (log), trimming the empty high-k1 tail of the population prior (not probed).
decision: changed to ejection-term prefactor feature -D -> -D*(D/Omega_b_over_Omega_m/0.4)**0.5 because it overlapped B (y D-exponent; runner-up k1 range overlapped A)
