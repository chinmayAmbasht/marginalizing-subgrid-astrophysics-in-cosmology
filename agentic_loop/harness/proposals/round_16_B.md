# Round 16 — lane B proposal

parent: T38

idea: Split the k1 (retained-gas) term so its two amplitude pieces get their own knees. The E*Obm plateau keeps y = k*(D/0.05)**0.75/k1, and the
  deficit piece -C*D**3/Obm**2 moves to 1.4*y, a knee at 1/1.4 of the k. The strongly-ejecting (high-D) part then reaches its plateau at larger scales than the cosmic-fraction part.
  Both pieces keep the y^2/(1+y^6)^(1/3) shape and share k1; the fixed ratio 1.4 is the only change. It touches the wavenumber of the C piece in the k1 term only.
  Unchanged from T38: the whole ejection term (-D, x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + 1.15*x/(1+x)), the amplitude features, the D**0.75 in y and both ranges. 5 coefficients, no new feature.
  (Lane A changes the feature on the E amplitude, (Obm + f_b)/2. That is an amplitude feature, not a knee wavenumber, so there is no overlap.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + 1.15*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + E*Omega_b_over_Omega_m*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3)) - C*D**3/Omega_b_over_Omega_m**2*((1.4*k*(D/0.05)**0.75/k1)**2/(1 + (1.4*k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T38: both k1 pieces lead with k^2, the ejection term starts at k^4, and every envelope saturates. G0_U was not checked in the dry run.)
  Probe copy: agentic_loop/scratch/B/r16/cy14.expr

prediction: logZ_box ~ 159100 (parent T38 159782.2; a small loss expected, low confidence), marginalized {k1, k0} (not {k1, E}); worst suite SIMBA; chi2 mean ~0.99 (SIMBA ~2.9).
  Floor if the pair misses sigma_fold: the {k1} level, ~134k.

evidence: Real-engine dry runs, every 30th complete box, not scaled (multiply by ~30.4 for full scale; scratch/B/dry11.py, logs scratch/B/r16/*.log). T38 ref (r13/t1.15.log): {k1} 4928.4, {k1,E} 5251.5 (TNG 1421, SIMBA 1101, Astrid 1318, Swift 1412).
  Scan of the C-knee ratio r (C piece at r*y):
    r=2 (cy2): chi2 0.864, best pair {k1,k0} 5136.4 (-115); non-SIMBA suites gain (TNG 1443, Astrid 1324-1341, Swift 1423) but SIMBA falls to 946.
    r=1.4 (this, cy14): chi2 0.989 (SIMBA 2.91), {} 1259, {k1} 4418 (k1 first: E 3511, A 3383, C 3343; no hijack), {k1,E} 5192.0, {k1,k0} 5230.3 (-21, ~-0.65k scaled; gain/need 1.43). TNG 1438, Astrid 1330, Swift 1422 all above T38; SIMBA 1040 (-61).
    r=0.7 (cy07): chi2 0.879 (SIMBA 2.13), {k1} 5036.4 (+108 over T38, the best {k1} of any probe), but {k1,E} 5177.1 (-74), {k1,k0} 5147.0.
    r=0.5 (cyh): chi2 0.769 (SIMBA 1.67, best chi2), but {k1,E} 5043.4 (-208); E's single (4790) beats k1 (4728), so the ladder starts with E.
  Finding: separating the two knees helps TNG/Astrid/Swift by +10 to +20 each at stride 30, and it always costs SIMBA more. Ratio 1 (T38) remains the best total; r=1.4 is the closest. Better chi2 again does not mean a better pair (r=0.5, 0.7).
  Honest note: no probe beats T38. This settles whether the E and C pieces want different knees; expect about -0.6k.

runner-up: Make the ejection amplitude a little shallower in the deficit, -D -> -D*(D/Omega_b_over_Omega_m/0.4)**(-0.25) (probed on T34 in R13: {k1,E} -38 at stride 30, chi2 1.146; never run at full scale).
decision: kept (refined the knee ratio from 1.4 to 1.2 after pass-2 stride-30 probes; no overlap with A or C)
