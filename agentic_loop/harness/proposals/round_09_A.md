# Round 09 — lane A proposal

parent: T24

idea: The combine rule called for T24 plus T22's change (y scaling D/0.05 -> D/Omega_b_over_Omega_m/0.3) and T23's change (k1 range hi 30 -> 4).
  My probes show that neither change stacks on T24's sharp knee. Each one alone, and both together, loses 5-20k at stride 30, so I drop both (see evidence).
  Free idea instead: sharpen T24's retained-gas knee one more step, y^2/(1+y^4)**0.5 -> y^2/(1+y^6)**(1/3) (y = k*(D/0.05)**0.75/k1).
  This touches only the envelope of the k1 term. The scaling inside y, the k1/k0 ranges, the E*Omega_b_over_Omega_m - C*D amplitude and the whole ejection term stay as T24.
  (Lane C R9 changes the C amplitude of the k1 term, not its envelope, so the two do not overlap.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + B*(k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0: the leading small-k term is k^2 from the k1 term, and the ejection term starts at k^4. y^2/(1+y^6)^(1/3) -> 1 and the ejection envelope saturates, so S is bounded.)

prediction: logZ_box ~ 158500 (parent 158731.9; near-neutral, low confidence), marginalized {k1, E} or {k1, k0}; worst suite SIMBA; chi2 mean ~1.2.
  Basis: lane C R8 dry run of this envelope on T19 (stride 60): {k1} 2099, {k1,k0} 2498.6, with a safe pair promotion (gain/need 1.19).
  In the same stride-60 runs, T24's envelope gave {k1,E} 2524.8; {k1,E} was not tried for the (1/3) envelope. I did not dry-run this idea myself (time).

evidence: Real-engine dry runs, every 30th complete box, scaled (scratch/A/r9/dry9.py, logs scratch/A/r9/*.log).
  T24 (reference): chi2 1.323, {} 48829, {k1} 142356, {k1,E} 153203, {k1,k0} 152442 (SIMBA {k1,E} 30339).
  Full combination (yObm + k1 hi 4): chi2 0.822, {} 51549, {k1} 74483, {k0} 120926, {k1,k0} 130396 (-22.8k; SIMBA 5728). Fold mu log10 k1 ~0 to 0.1 and E -> ~-0.1:
    the k1 term moves to a low-knee mode where per-box k1 and E stop working.
  T24 + k1 hi 4 only: chi2 0.757, {k0} 139217, {k1,E} 135573, {k1,k0} 147875 (-5.3k vs T24's best pair). Same mode shift (fold log10 k1 -0.1 to 0.2).
  T24 + yObm only: chi2 0.804, {k0} 128658, {k1,E} 89853, {k1,k0} 133175 (-20k).
  Lesson: both R8 sibling gains came from the soft knee y^2/(1+y^2); with the sharp knee they lower the fold-mean chi2 but break the per-box k1+E pair. Do not resubmit them on T24.

runner-up: Drop the ejection-term tilt B (5 coefficients, A only); the per-box pair {k1,E} lives in the k1 term, and B swings sign between folds. Not probed.
decision: kept
