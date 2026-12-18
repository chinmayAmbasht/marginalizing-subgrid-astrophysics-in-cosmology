# Round 08 — lane A proposal

parent: T19

idea: No improving sibling in round 7 (T20, T21 below T18; T19 is the parent itself), so no combination; lane A proposes freely.
  Scale the retained-gas (k1) term's wavenumber by the ejected fraction of the cosmic baryon budget instead of the raw deficit:
  y = k*(D/0.05)**0.75/k1 -> k*(D/Omega_b_over_Omega_m/0.3)**0.75/k1 (bounded 0-1, removes the Omega_b/Omega_m cosmology dependence
  from the knee position). Touches only the scaling variable inside y; the 0.75 exponent, the y^2/(1+y^2) knee, the E*Omega_b_over_Omega_m - C*D
  amplitude and the whole ejection term (x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset, A + B x/(1+x) tilt, -D prefactor) stay as T19.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D)*((k*(D/Omega_b_over_Omega_m/0.3)**0.75/k1)**2/(1 + (k*(D/Omega_b_over_Omega_m/0.3)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T19: leading k^2 from the k1 term, k^4 from the ejection term; both saturate, so S is bounded. Only a positive per-box factor on y.)
  Probe JSON (with T18's E*f_b basis, identical span): agentic_loop/scratch/A/r8/yObm.json

prediction: logZ_box ~ 155500 (parent 156574.7; low-moderate confidence, near-neutral to slightly below), marginalized {k1, k0}; worst suite SIMBA;
  chi2 mean ~0.75 (best of the run). Risk: {k1} fold totals are less even (SIMBA {k1} 11.3k vs T18's 18.8k at stride 30), but the {k1,k0} gain
  is also larger (16.6k vs 8.7k at stride 30), so the second step should still promote. If it does not, score ~141k at {k1}.

evidence: Real-engine dry runs, every 30th complete box, scaled (scratch/A/r8/dry8.py; T18 reference at this stride from R7: chi2 0.765, {} 91004, {k1} 141121, {k1,k0} 149852).
  y with D/Omega_b_over_Omega_m: chi2 0.745 (TNG 0.20, SIMBA 2.05, Astrid 0.34, Swift 0.40), {} 54538 (SIMBA -57736, Astrid 29059), {k1} 132659 (SIMBA 11265),
    {k1,k0} 149266 (-586 vs T18, within stride noise; SIMBA 27213, Astrid 37898). Fold mu: B swings sign (TNG/SIMBA/Astrid ~-2.4, Swift +0.7), k1 log10 0.44-0.74.
  Failed: x (ejection onset) with D/Omega_b_over_Omega_m instead of D/f_b (lane B R7 runner-up): chi2 1.18 (SIMBA 3.65), {} 46184 (SIMBA -76587),
    {k1} 122672, {k1,k0} 129613 (-20k). Keep D/f_b inside x; lanes B/C should avoid that change.
  Prior probes (R7 lanes) already rule out y exponent 0.6/0.9, onset x^5/x^6, tilt shape/knee, x exponent 0.35/0.65 on T18.

runner-up: In the ejection onset ratio x = k*(D/f_b)**0.5/k0, replace f_b by f_b_M_5 (gas fraction of the highest halo-mass bin), so the onset follows how much gas group-scale halos keep; not probed.
decision: kept
