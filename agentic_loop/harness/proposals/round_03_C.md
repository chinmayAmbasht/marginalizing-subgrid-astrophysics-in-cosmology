# Round 03 — lane C proposal

parent: T03

idea: In the first (ejection) term, scale the wavenumber by the ejected fraction of the cosmic baryons instead of the
ejected-to-retained ratio: x = k*(D/f_b)**0.5/k0 becomes x = k*(D/Omega_b_over_Omega_m)**0.5/k0
(D/(Omega_b/Omega_m) = 1 - f_b/(Omega_b/Omega_m), bounded in [0, 1]; D/f_b runs up to 6 in SIMBA and 9.6 in Astrid's tail).
Touches only the scaling variable inside x (used in the x^3 onset and the x/(1+x) tilt); exponent 0.5, A, B, k0 and the
k1 term (E*f_b - C*D, y = k*(D/0.05)**0.75/k1) are unchanged; 6 coefficients.

expression:
  expr: -D*((k*(D/Omega_b_over_Omega_m)**0.5/k0)**3/(1 + (k*(D/Omega_b_over_Omega_m)**0.5/k0)**2)**1.5)*(A + B*(k*(D/Omega_b_over_Omega_m)**0.5/k0)/(1 + k*(D/Omega_b_over_Omega_m)**0.5/k0)) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T03: k^2 leading term from the k1 term, k^3 from the first; both saturate, so bounded. D > 0 in all boxes, min 0.0008.)

prediction: logZ_box ~ 154000 (parent 152753.1), marginalized {B, A} as in the parent; worst suite SIMBA. Real risk of a
  screen: the fold-mean (R = {}) fit is worse in the proxy, the gain is in the per-box B step.

evidence: Crude LOSO proxy (scratch/C/r3probe.py, same as round 2: diag sigma, 200 boxes/suite, pooled fit on 3 suites,
  held-out per-box chi2 at fold mean / B free / B,A free; parent 142.4 / 67.1 / 13.5):
  this form 167.2 / 58.2 / 15.5 (best B-free column of everything tried; SIMBA RB 48.3 -> 37.2); exponent 0.75 on D/Obm
  159.1 / 62.7 / 12.1; exponent 1/3 172.4 / 53.8 / 21.4; half-way (D/f_b)^0.5 (f_b/Obm)^0.25 152.4 / 65.4 / 12.4.
  Neutral/worse: (D/f_b)^(1/3) 152.8/66.2/12.7, (D/f_b)^0.75 139.3/77.4/22.7, x*(sigma_8/0.8)^-1 148.5/65.4/13.8,
  prefactor -D*(Obm/f_b) 152.2/76.8/19.5, C*D*(Om/0.3) 142.0/68.8/13.3, amp*(sigma_8/0.8) 143.0/69.3/14.6, C*D*D/f_b 143.6/70.4/16.8.
  Caveat: this proxy rated T05 well (RB 59.5) and T05 screened; a real-engine dry run of the cheap pass did not finish in
  10 min with 2 processes, so no engine numbers.

runner-up: Give the retained-gas amplitude a matter-density factor, (E*f_b - C*D*(Omega_m/0.3)), leaving both wavenumbers
  unchanged (proxy 142.0 / 68.8 / 13.3, neutral).
decision: changed to Omega_m factor on the retained-gas displaced-mass amplitude (E*f_b - C*D*(Omega_m/0.3)) because it overlapped A (both put a factor on the ejection-term wavenumber x)
