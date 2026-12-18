# Round 15 — lane C proposal

parent: T38

idea: Scale the depth of the ejection term with sigma_8: prefactor -D -> -D*(sigma_8/0.8). At fixed halo baryon deficit, a higher-sigma_8 box has more
  group-mass halos in which that gas was ejected, so the same D produces more small-scale suppression. It touches only the amplitude prefactor of the
  ejection term (a cosmology factor, not a wavenumber, tilt, onset or the k1 term). Unchanged from T38: x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset,
  A + 1.15*x/(1+x) tilt, the whole k1 term (E*Obm - C*D**3/Obm**2, y^2/(1+y^6)^(1/3), y = k*(D/0.05)**0.75/k1) and both ranges. 5 coefficients, one new feature (sigma_8).

expression:
  expr: -D*(sigma_8/0.8)*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m, sigma_8]
  (Gate 0 as T38: sigma_8 is a positive box constant, so the k^2 lead from the k1 term, the k^4 ejection onset and boundedness are unchanged. G0_U not checked in the dry run.)
  Probe copy: agentic_loop/scratch/C/r15/pres8.expr

prediction: logZ_box ~ 159750 (parent T38 159782.2; neutral, low confidence, range 159300-160000), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~1.0 (SIMBA ~2.7).
  Floor if the pair misses sigma_fold: the {k1} level, ~148k (stride-60 gain/need is only 1.07).

evidence: Real-engine dry runs at stride 60 (scratch/C/dry15.py; outputs scratch/C/r15/*.txt; multiply by ~30 for full scale). T38 ref (r14/ref38.txt): chi2 0.882, {} 898.8, {k1} 2354.6, {k1,E} 2564.3 (gain/need 1.02).
  -D*(sigma_8/0.8) (this, pres8.txt): chi2 1.004 (SIMBA 2.74), {} 742 (-156), {k1} 2344.4 (-10; k1 first, A 2253, k0 2092, E 2065, C 1865, no hijack), {k1,E} 2569.0 (+4.7, ~+0.1k scaled, noise), gain/need 1.07.
  Failed: -D*(sigma_8/0.8)**2 (pres8sq.txt): chi2 1.47 (SIMBA 4.59), {} -113, {k1} 764, best pair {k1,k0} 2068 (-496). Very sensitive to the power: 1 is at or above the optimum, 0.5 is unprobed.
  Failed: -D*(Omega_m/0.3)**0.5 (preOm.txt): chi2 2.47 (SIMBA 8.6), k0 takes the first step, {k0,E} not promoted (1494 at |R|=1, -860).
  Failed: sigma_8 on the ejection wavenumber, x = k*(D/f_b)**0.5*(sigma_8/0.8)**0.5/k0 (xs8.txt): chi2 1.17 (SIMBA 3.5), {} -95, {k1} 2134.9 (-220), {k1,E} 2546.8 (-18).
  Honest note: only the sigma_8**1 prefactor ties T38 (slightly positive at stride 60, worse chi2). Cosmology factors elsewhere in the ejection term clearly lose.

runner-up: Same prefactor with a softer power, -D*(sigma_8/0.8)**0.5 (unprobed; it sits between T38 and the probed +4.7 tie, and power 2 collapses).
decision: kept
