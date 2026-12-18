# Round 17 — lane C proposal

parent: T47

idea: Move the onset of T47's fixed-wavenumber high-k deepening term from k = 5 to k = 4 h/Mpc: -G*D*(k/5)**4/(1+(k/5)**4) -> -G*D*(k/4)**4/(1+(k/4)**4).
  It touches only the fixed knee wavenumber of the G term. Unchanged from T47: the G*D amplitude and the x^4/(1+x^4) shape of that term, the whole ejection term
  (-D, x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + 1.15*x/(1+x)), the whole k1 term (E*Obm - C*D**3/Obm**2, y^2/(1+y^6)^(1/3), y = k*(D/0.05)**0.75/k1) and both ranges.
  6 coefficients (4 lin, 2 nl), no new feature. Main purpose: a safer {k1,E} promotion margin (T47's stride-60 gain/need was 0.9995; this one 1.21).

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - G*D*((k/4)**4/(1 + (k/4)**4))
  lin: [A, C, E, G]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E, G amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T47: the new term is k^4 at small k and saturates at -G*D. End step S(9.92)-S(8.67) of the G term is ~ -0.012*G*D ~ -0.0007 at fold-mean G, inside G0_U. Probe copy: scratch/C/r17/g4.expr.)

prediction: logZ_box ~ 159700 (parent T47 159902.5; a tie to a small loss, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~0.80 (SIMBA ~1.73).
  Floor if the pair misses sigma_fold: the {k1} level, ~143k.

evidence: Real-engine dry runs, stride 60 (x~62 for full scale), sets {}, k1, E, A then the best pair (scratch/C/dry17.py; outputs scratch/C/r17/*.txt).
  T47 ref (= R16 hk4p, stride 60): chi2 0.823, {} 870, {k1} 2419.8, {k1,E} 2608.5 (gain/need 0.9995; full scale promoted at 1.56).
  (k/4)^4 (this, g4.txt): chi2 0.804 (SIMBA 1.726), {} 914 (+44), {k1} 2304 (-115), {k1,E} 2594.5 (-14, ~-0.9k scaled but within stride noise), gain/need 1.21. Fold mu G 0.68-0.80.
  Failed: knee scaled with the deficit, (k*(D/0.05)**0.5/5)^4 (gD.txt): chi2 0.77 but SIMBA's fold mean collapses ({} -2497, {k1} 1483, -940). The G knee must stay fixed in k.
  Amplitude feature D -> Omega_b_over_Omega_m (gObm.txt): {k1} 2464.9 (+45, best {k1}) but {k1,E} 2591.2 (-17) with gain/need 0.82 -> the pair would likely not promote (floor ~153k).
  Amplitude feature D -> D**2/Omega_b_over_Omega_m (gD2.txt): {} 1190 (+320, best fold mean), {k1} 2199 (-221), {k1,E} 2566.9 (-42), gain/need 1.28; C's fold mu goes ~0.
  Honest note: no probe beats T47 at stride 60; the G term at (k/5)^4 with amplitude D looks near-optimal. k/4 is the closest and the safest promotion.

runner-up: Change the amplitude feature of the G term from D to D**2/Omega_b_over_Omega_m (stronger deficit dependence of the inner-halo deepening; gD2.txt: {k1,E} -42 at stride 60, gain/need 1.28, best fold mean of any T47 variant).
decision: kept (pass-2 probe of k/6 at stride 60: {k1,E} -29 vs T47, gain/need 0.98; k/4 kept as the safer side)
