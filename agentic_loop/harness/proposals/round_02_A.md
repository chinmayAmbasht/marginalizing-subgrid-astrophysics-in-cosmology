# Round 02 — lane A proposal

parent: T03

idea: Scale the second (retained-gas, k1) term's wavenumber by the matter density: y = k*(D/0.05)**0.75/k1 becomes
y = k*(D/0.05)**0.75*(Omega_m/0.3)**(1/3)/k1, i.e. the k1 scale shifts like 1/R_halo ~ Omega_m^(1/3) at fixed halo mass.
Touches only the k1-term wavenumber; the first (ejection) term (x = k*(D/f_b)**0.5/k0, x^3 onset, A + B x/(1+x)) and the
amplitudes (E*f_b - C*D) are unchanged; 6 coefficients. No combination: no improving siblings this round (T01, T02 screened).

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*f_b - C*D)*((k*(D/0.05)**0.75*(Omega_m/0.3)**(1/3)/k1)**2/(1 + (k*(D/0.05)**0.75*(Omega_m/0.3)**(1/3)/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_m]
  (Gate 0 as T03: k^2 leading term from the k1 term, k^3 from the first; both saturate, so bounded.)

prediction: logZ_box ~ 155500 (parent 152753.1), marginalized {B, A} as in the parent; worst suite SIMBA.

evidence: Real-engine dry run of the cheap pass (scratch/A/dry.py: v4_engine fit_form + chi2 + L_zero + logZ_pred R={},
  caches redirected to scratch/A/dry; it reproduces T03 exactly: logZ({}) 91575.9, chi2 0.891, L_zero 49.22).
  This form: logZ({}) 95900.0 (+4324; SIMBA -31730 -> -26647, TNG/Astrid/Swift -24/-514/-221), chi2 mean 0.834
  (SIMBA 2.46 -> 2.29), L_zero 46.86 (SIMBA 179 -> 168). Fold mu stable in sign (A 1.0-2.7, B -2.4..-0.7, k1 0.71-0.83).
  Failed: x*(Omega_m/0.3)**(-1/3) (lane B's runner-up): logZ({}) 86290 (-5286, SIMBA worse), L_zero 52.1.
  y = k*(D/f_b)**0.75/k1: logZ({}) 91611 (+36 only), chi2 0.869, but fold mu swing (A 0.95-2.54, B +0.06..-2.67, T02-like);
  lanes B and C proxies also found it worse per box. R={c} per-box scores not probed (too slow with 2 processes).

runner-up: Give the retained-gas amplitude a matter-density factor, (E*f_b - C*D*(Omega_m/0.3)), so the displaced-mass
  weight of the k1 term follows Omega_m (round-1 proxy: TNG/Astrid/Swift improve, SIMBA worse).
decision: kept
