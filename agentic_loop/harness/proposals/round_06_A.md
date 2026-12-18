# Round 06 — lane A proposal

parent: T03

idea: Make the retained-gas (k1) term's wavenumber depend less steeply on the deficit: y = k*(D/0.05)**0.75/k1 -> k*(D/0.05)**0.6/k1
  (between T03's 0.75 and T09's 0.5, which handed the first step to C). Only the D exponent inside y changes; the y^2/(1+y^2) knee,
  the E*f_b - C*D amplitude and the whole first term stay as T03. No improving sibling in round 5 (T13/T14/T15 all below T03),
  so there is no combination and lane A proposed freely. 6 coefficients, no new feature.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**3/(1 + (k*(D/f_b)**0.5/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*f_b - C*D)*((k*(D/0.05)**0.6/k1)**2/(1 + (k*(D/0.05)**0.6/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0 as T03: k^2 leading term from the k1 term, k^3 from the first; both saturate, so bounded.)
  Probe JSON: agentic_loop/scratch/A/r6/y06_proposal.json

prediction: logZ_box ~ 154000 (parent 152753.1), marginalized {B, A}; worst suite SIMBA; chi2 mean ~0.89.
  Risk: {B,A} gain vs sigma_fold of {B} (gain at stride 30 is 18.2k vs parent 19.6k, but SIMBA {B} fold is higher so sigma_fold should drop).

evidence: Real-engine dry runs, every 30th complete box scaled (scratch/A/r6/dry4.py). Parent-equivalent (T03 values; Erp reparam is identical
  at {} and {B}): {} 76785, {B} 123990 (SIMBA 651), {C} 90426, {k1} 117101, {B,A} 143578 (SIMBA 19355).
  This form (y exponent 0.6): chi2 0.894 (TNG 0.30, SIMBA 2.45, Astrid 0.49, Swift 0.35); {} 77926 (+1141), {B} 126072 (+2082, SIMBA 3174),
  {C} 93764, {k1} 118353 -> B stays first; {B,A} 144285 (+707, SIMBA 20275), {C,B} 142477.
  Failed: y exponent 0.85: {} 75886, {B} 76433 (SIMBA -47460), best single k1 106022 -> steeper direction is bad.
  Failed: k1-term knee sharper, y^4/(1+y^2)^2 and y^3/(1+y^2)^1.5: chi2 1.09 (SIMBA 3.17), {B} ~78k, best single k1 95-100k.
  Failed: tilt reparam (A + B*x)/(1+x) (same span): {B'} 85131, k1 would go first (116853); avoid.
  Neutral (for lane B's runner-up): E*Omega_b_over_Omega_m - C*D reparam: {}/{B}/{B,A} unchanged, {B,C'} 142121 < {B,A} 143578, {B,E} 136365 -> no better pair.
  Overlap note: lane B's y -> k*(D/f_b)**0.75/k1 changes the same scaling of the k1 wavenumber (lane A R5 probe of it: best single 83717 at stride 30).

runner-up: Add a sigma_8 factor to the retained-gas wavenumber y (y = k*(D/0.05)**0.75*(sigma_8/0.8)**0.5/k1), not probed.
decision: kept
