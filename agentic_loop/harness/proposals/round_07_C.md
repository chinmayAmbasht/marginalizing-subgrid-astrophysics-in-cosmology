# Round 07 — lane C proposal

parent: T18

idea: Move the ejection term's tilt knee out to twice the onset scale: A + B*x/(1+x) -> A + B*x/(2+x) (x = k*(D/f_b)**0.5/k0).
  The extra deepening B switches on at x ~ 2 rather than 1, so it acts more at k ~ 5-10 and less at k ~ 1-3. That is the sign of T18's
  mean residual in TNG and Swift-EAGLE (data above the model at k 1-3, below it at k > 6). Only the tilt's knee position changes. The k^4 onset
  x^4/(1+x^2)^2, the x scaling, the -D prefactor and the whole k1 term stay as T18. 6 coefficients, features D and f_b.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + B*(k*(D/f_b)**0.5/k0)/(2 + (k*(D/f_b)**0.5/k0))) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0 as T18: leading k^2 from the k1 term, k^4 from the ejection term; the tilt and both envelopes saturate, so S is bounded.)

prediction: logZ_box ~ 154000 (parent 156571.0; low confidence), marginalized {k1} or {k1, k0}; worst suite SIMBA; chi2 mean ~0.86.
  If {k1,k0} promotes as it does for T18, the score is ~157-158k. If not, the score is the {k1} level, ~149-150k.

evidence: Real-engine dry runs, every 60th complete box (scratch/C/dry7.py, outputs in scratch/C/r7/). Parent T18 at this stride: chi2 0.765 (matches T18);
  {} 1200.3, {k1} 2209.8 (sig 275.5), {B} 2102, {k0} 1875, {k1,k0} 2451.3 (gain 241.5, just under sigma at this stride; the real ladder promoted it).
  This form: chi2 0.856 (SIMBA 2.21); {} 1189.7, {k1} 2230.1 (+20, i.e. ~+1.2k at full scale; sig 268.5), {k1,k0} 2402.6 (gain 172 < 268; pair -49 vs parent).
  Failed (all below the parent): tilt x^2/(1+x^2): chi2 1.04, best single k0 1758.8. Tilt x/sqrt(1+x^2): chi2 0.82, best single B 1590.8, {B,k0} 2256.5.
  x scaling (D/f_b)^0.35: chi2 0.95, {k1} 2136, pair gain 145. x scaling (D/f_b)^0.65: chi2 0.92, {k1} only 1107 (SIMBA -963), {k1,k0} 2220.
  -> the x exponent 0.5 and the x/(1+x) tilt shape are local optima. Only the knee position is close to neutral. Its single step is slightly better
  and its pair step weaker, so the promotion of the second step is the main risk.

runner-up: Put Omega_m**(-1/3) on the ejection onset wavenumber x only (halo-radius scaling; on T03 it gave the best chi2 and R={} but a weaker per-box step). Not probed on T18.
decision: kept (no overlap: A changes the k1-term wavenumber y, B the k1-term amplitude basis, C the ejection tilt knee). Submitted as T20: PRESENTABLE, logZ_box 149150.7 at {k1}; {k1,k0} missed sigma_fold by 240.
