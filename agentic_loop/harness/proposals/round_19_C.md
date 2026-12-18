# Round 19 — lane C proposal

parent: T52

idea: Give the knee of T52's fixed high-k deepening term a weak dependence on the halo baryon deficit: -0.7*D*(k/5)^4/(1+(k/5)^4) ->
  -0.7*D*(q)^4/(1+q^4) with q = k*(D/0.05)**0.2/5, so boxes with stronger feedback (larger D) reach the high-k deepening earlier in k (as the
  ejection and k1 terms already scale their k with D). It touches only the wavenumber of the G term; its fixed constant 0.7 (lane B's lever), the
  x^4/(1+x^4) shape, the D amplitude, the whole ejection term, the whole k1 term and both nl ranges (lane A's lever) are unchanged. 5 coefficients, no new feature.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - 0.7*D*((k*(D/0.05)**0.2/5)**4/(1 + (k*(D/0.05)**0.2/5)**4))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T52: the G term is k^4 at small k and saturates at -0.7*D (per-box constant), k^2 lead from the k1 term. Probe copy: scratch/C/r19/gk02.expr.)

prediction: logZ_box ~ 160150 (parent T52 160247.1; tie to small loss, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.71 (SIMBA ~1.53).
  Floor if the pair misses sigma_fold: the {k1} level, ~144k.

evidence: Real-engine dry runs, stride 60 (x~62 full scale; scratch/C/dry19.py, outputs scratch/C/r19/*.txt).
  T52 ref (ref.txt): chi2 0.725, {} 1093, {k1} 2397.0, {k1,E} 2611.3 (gain/need 1.06; full scale promoted at 1.62).
  Knee (D/0.05)^0.2 (this, gk02.txt): chi2 0.705 (SIMBA 1.53, TNG 0.43, Swift 0.46; Astrid 0.40 slightly worse), {} 1015, {k1} 2320 (-77),
    {k1,E} 2610.0 (-1.3 ~ -0.08k scaled, a tie within stride noise; SIMBA +6, TNG/Swift +1, Astrid -9), gain/need 1.23 (safer promotion).
  Failed: the stronger knee (D/0.05)^0.5 (gknee.txt): chi2 0.668 (best) but SIMBA's zero-shot collapses ({} -839, SIMBA -2881); best pair {A,E} 2285 (-326, ~-20k) and misses sigma_fold.
  Failed: steeper k1-term ejection amplitude C*D^4/Obm^3 (cd4.txt): chi2 0.915 (SIMBA 2.38), {k1,E} 2599.6 (-11.7, ~-0.7k). D^3/Obm^2 stays.
  Honest note: no probe clearly beats T52; the D^0.2 knee is a near tie that helps SIMBA and chi2 and costs Astrid. R18 showed |delta| < 0.3k ties at stride 30 can flip sign.

runner-up: Change the feature of the k1-term ejection amplitude from C*D**3/Omega_b_over_Omega_m**2 to C*D**3/(Omega_b_over_Omega_m*f_b) (retained-fraction weighting of the second-scale deficit; unprobed).
decision: kept
