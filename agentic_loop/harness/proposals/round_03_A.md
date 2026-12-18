# Round 03 — lane A proposal

parent: T03

idea: Weaken the deficit scaling of the ejection-term wavenumber: x = k*(D/f_b)**0.5/k0 becomes x = k*(D/f_b)**0.35/k0
(in all four places x appears: the x^3 onset and the B tilt). The suppression scale then depends less steeply on the
ejected-to-retained ratio, so the extreme gas-poor (SIMBA) boxes are not pushed to too large scales at the fold mean
and a per-box B/A absorbs them. Touches only the exponent of (D/f_b) inside x; the k1 term, A, B, C, E unchanged; 6 coefficients.
No combination: no round-2 trial improved on T03 (T04 142820.8, T05/T06 screened), so lane A proposes freely.

expression:
  expr: -D*((k*(D/f_b)**0.35/k0)**3/(1 + (k*(D/f_b)**0.35/k0)**2)**1.5)*(A + B*(k*(D/f_b)**0.35/k0)/(1 + (k*(D/f_b)**0.35/k0))) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0 as T03: k^2 leading term from the k1 term, k^3 from the first; both saturate, so bounded.)

prediction: logZ_box ~ 156000 (parent 152753.1), marginalized {B, A}; worst suite SIMBA. logZ_box_single_best ~ 145000
  (passes the gate 127800.3); logZ_box({}) much lower than the parent (~ 40000-60000) because the fold means move.

evidence: Real-engine dry run (scratch/A/dry2.py: v4_engine fit_form + chi2 + the engine's per-box evidence for R = {}, {B},
  {A}, {C} on every 20th complete box, scaled; same boxes for every form, so paired differences are meaningful; SIMBA's
  heavy tail makes the absolute estimates low: parent est R={B} 128444 vs harness 135617).
  Parent est: R={} 68891, {B} 128444 (SIMBA 5094), {A} 70444, {C} 84633; chi2 0.891.
  x035 (this): R={} 16834 (TNG -8900, SIMBA -37000 vs parent), but {B} 140504 (+12060; SIMBA 20161, TNG/Swift -2000/-1600),
  {A} 140424, {C} 138498; chi2 0.876 (SIMBA 2.46 -> 2.27, Swift 0.34 -> 0.46). Risk: fold-mean k1 bimodal (log10 k1 0.11-0.12
  in TNG/SIMBA/Swift folds vs 0.78 in Astrid), like T02; the bad R={} is a fold-mean offset that one per-box coefficient removes.
  Failed: (D/f_b)**0.75 in x: {B} 123567 (-4900), chi2 1.011; D**0.5/f_b in x: {B} 85881 (-42600), chi2 1.048.

runner-up: Give the retained-gas term's displaced-mass amplitude a matter-density factor, (E*f_b - C*D*(Omega_m/0.3)) (not probed).
decision: kept
