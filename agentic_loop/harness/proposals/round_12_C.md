# Round 12 — lane C proposal

parent: T28

idea: Give the ejection-term wavenumber a halo-radius cosmology scaling: x = k*(D/f_b)**0.5/k0 -> x = k*(D/f_b)**0.5*(0.3/Omega_m)**(1/3)/k0
  (at fixed halo mass the comoving radius scales as Omega_m**(-1/3), so the onset/tilt scale tracks Omega_m). Touches only x (onset and tilt) of the ejection term;
  the -D prefactor, x^4/(1+x^2)^2 onset, A + x/(1+x) unit tilt, the whole k1 term and both ranges stay as T28. 5 coefficients, adds feature Omega_m.

expression:
  expr: -D*((k*(D/f_b)**0.5*(0.3/Omega_m)**(1/3)/k0)**4/(1 + (k*(D/f_b)**0.5*(0.3/Omega_m)**(1/3)/k0)**2)**2)*(A + (k*(D/f_b)**0.5*(0.3/Omega_m)**(1/3)/k0)/(1 + (k*(D/f_b)**0.5*(0.3/Omega_m)**(1/3)/k0))) + (E*Omega_b_over_Omega_m - C*D**2/Omega_b_over_Omega_m)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m, Omega_m]
  (Gate 0 as T28: Omega_m is a per-box positive constant.)

prediction: logZ_box ~ 159600 (parent 159523.2; low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~1.08.

evidence: Stride-60 real-engine dry runs of both signs (scratch/C/dry12.py, scratch/C/r12/xOmInv.*, xOm.*; dry12 also scores the A and C singles to catch a ladder hijack as in T33)
  were still running when this pass ended; results not available at writing time. Pass 2 should read scratch/C/r12/*.txt; if (Omega_m/0.3)**(1/3) (xOm) beats (0.3/Omega_m)**(1/3), use that sign;
  if both lose against T28's stride-60 ref ({k1,E} 2558.8, scratch/C/r11/ref28.txt) or a single A/C beats {k1}, switch to the runner-up.
  Known from earlier rounds: Omega_m on y (T04) and on the C amplitude (T08) lost on older parents; sigma_8 on x (T14) lost on T03.

runner-up: Make the ejection tilt saturate at a level set by the ejected fraction of the cosmic budget via its knee instead of amplitude: A + x/(1+x) -> A + x/(1 + x*(Obm/D)*0.4) (not probed).
decision: changed to Omega_m**(-1/3) halo-radius factor on the retained-gas wavenumber y because it overlapped B (both change the ejection wavenumber x; and C's x probes and runner-up lost in pass-2 dry runs)
