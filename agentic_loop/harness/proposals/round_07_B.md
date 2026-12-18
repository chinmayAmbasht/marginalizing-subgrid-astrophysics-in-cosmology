# Round 07 — lane B proposal

parent: T18

idea: Linearly reparametrise the retained-gas (k1) term amplitude: E*f_b - C*D -> E*Omega_b_over_Omega_m - C*D. Since
  Omega_b/Omega_m = D + f_b, this is the same linear span (E' = E, C' = C - E), so the fold mean, chi2, L_zero and every
  per-box set without C or E ({}, {k1}, {k0}, {k1,k0}, {k1,B}, ...) are unchanged. Only sets with C or E move: E now scales with the
  cosmic baryon budget and C with the ejected part, which may give a pair after k1 that beats {k1,k0}. Touches only the k1 term's amplitude
  basis; onset x^4/(1+x^2)^2, tilt, x scaling, prefactor, y and its knee stay as T18. 6 coefficients, features D, f_b, Omega_b_over_Omega_m.
  Chosen because every structural change I probed on T18 (6 of them, below) lowered R={} and the {k1} step; T18 looks like a local optimum.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T18: k^2 leading term from the k1 term, k^4 from the ejection term; both saturate, so S is bounded.)

prediction: logZ_box ~ 156600 (parent 156571.0; floor = parent, since {k1} and {k1,k0} are unchanged and sigma_fold is the same),
  marginalized {k1, k0} (upside: {k1, C} or {k1, E} if one beats {k1,k0}); worst suite SIMBA; chi2 mean 0.765.
  Risk: a C/E single beating {k1} could re-route the ladder; on T03 lane A R6 found the C'/E singles and pairs below the B/A ones.

evidence: Real-engine cheap pass, full box set (scratch/B/dry4.py; T18 itself: {} 96282, chi2 0.765, {k1} 148552). All on T18, all worse:
  tilt B*x^2/(1+x^2): {} 63741, chi2 1.04, {k1} 80745 (SIMBA -42977).  x scaling (D/f_b)^0.65: {} 91368, chi2 0.92, {k1} 97207 (SIMBA -25190).
  x scaling (D/f_b)^0.4: {} 83551, chi2 0.86.  onset knee x^4/(1+x^4): {} 68626, chi2 0.99, {k1} 106964.
  onset x^6/(1+x^2)^3: {} 75553, chi2 0.98, {k1} 86547; x^5/(1+x^2)^2.5: {} 92626, chi2 0.85 (agrees with lane A).
  sigma_8^0.5 on x: {} 77232, chi2 0.90, {k1} 84957 (SIMBA -38259).  Omega_m^(-1/3) on x: {} 68425, chi2 0.95 (lane C's runner-up: avoid).
  The reparam itself was not dry-run on T18 (pairs exceed the 10-min probe limit); on T03 (lane A R6) it left {}/{B}/{B,A} unchanged.

runner-up: Replace the onset scaling variable D/f_b by D/Omega_b_over_Omega_m (ejected fraction of the cosmic baryon budget, bounded 0-1)
  inside x, keeping the 0.5 exponent; not probed.
decision: kept
