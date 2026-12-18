# Round 02 — lane B proposal

parent: T03

idea: Weight the tilt amplitude B of the first (ejection) term by the retained baryon fraction, B -> B*f_b/Omega_b_over_Omega_m
(= B*(1 - D/(Omega_b/Omega_m))). The extra high-k deepening then scales with the gas still bound in haloes, so gas-poor
(SIMBA-like) boxes no longer get the same high-k tilt as gas-rich ones at the fold mean. Touches only the amplitude of the
B (tilt) part; its k-shape x/(1+x), x = k*(D/f_b)**0.5/k0, the x^3 onset, A and the k1 term are unchanged; 6 coefficients.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5/k0)**2)**1.5)*(A + B*(f_b/Omega_b_over_Omega_m)*(k*(D/f_b)**0.5/k0)/(1 + k*(D/f_b)**0.5/k0)) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 unchanged from T03: k^2 leading term from the k1 term, k^3 from the first; both saturate, so bounded.)

prediction: logZ_box ~ 155000 (parent 152753.1), marginalized {A, B} (A now first: the feature carries part of the per-box
  B scatter); worst suite SIMBA.

evidence: Analytic linear-Gaussian per-box evidence proxy (scratch/B/r2.py: diag sigma ~ sqrt(C_fv/h + V_bcemu) sizes, all boxes,
  LOSO pooled lstsq on a k0/k1 grid, population prior on per-box (A,B) from the training suites, C,E fixed; it reproduces the
  parent's harness ladder order B then A): parent Z{} 10807 / best1 87485 (B) / best2 119388 -> this 76818 / 111951 (A) / 122027;
  fold-mean chi2/bin 4.46 -> 2.22 (SIMBA 12.4 -> 4.5); per-fold {A,B} gains in TNG, SIMBA, Swift, small loss in Astrid.
  Exponent variants worse: (f_b/fb0)^0.5 116139, ^2 118316, f_b alone 121175; inverse fb0/f_b 117254; putting the factor on
  A as well 113394. Other directions: x*Om^-1/3 120610 (small gain), y*Om^1/3 119751, E*f_b^2/fb0 119192, k1 variable
  y = k*(D/f_b)**0.75/k1 118502 (worse; also with this change, 118694). Note: lane C's proxy (B-free chi2, no prior) saw this
  factor as worse; with B free per box the flexibility is identical, so the gain here is in the fold mean and the prior.

runner-up: Scale the ejection wavenumber by the matter density, x = k*(D/f_b)**0.5*(Omega_m/0.3)**(-1/3)/k0 (proxy best2
  120610 vs 119388, fold-mean chi2 4.46 -> 4.22).
decision: kept
