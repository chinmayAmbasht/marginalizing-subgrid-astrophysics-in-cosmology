# Round 11 — lane A proposal

parent: T28

idea: Combine rule applied, but the only improving sibling's change (T29: ejection tilt x/(1+x) -> x^2/(1+x^2), +4.5 over T25) does NOT stack on T28 in my probe, so it is dropped (see evidence).
  Replacement change: trim the k1 prior range of T28 from [0.05, 30] to [0.05, 12] (log). Touches only the nl range of the retained-gas knee scale k1; the expression,
  lin set, features and the k0 range stay exactly as T28. Fold means of log10 k1 are 0.40-0.92 (k1 ~ 2.5-8.3), so 12 does not clip them (T23's cap at 4 did and broke);
  it removes the empty k1 > 12 tail of the Stage-1 grid and of the per-box k1 integral. 5 coefficients.

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + (k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**2/Omega_b_over_Omega_m)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 12, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T28: leading k^2 from the k1 term, ejection term starts at k^4, both envelopes saturate; G0_U not checked in the dry run, T28 passed it.)
  Ready-to-submit JSON (probe copy): agentic_loop/scratch/A/r11/k1r.json

prediction: logZ_box ~ 159550 (parent T28 159523.2; neutral to slightly up, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~1.07 (SIMBA ~3.06).
  Floor if the pair misses sigma_fold: the {k1} level, ~146k.

evidence: Real-engine dry runs, every 30th complete box, scaled (scratch/A/r11/dry11.py, dry11b.py; logs scratch/A/r11/{combo,k0r,k1r}.log). T28 reference = r10 combo log: chi2 1.080, {} 39274, {k1} 142212, {k1,E} 155152, {k1,k0} 148860 (actual 159523, scale ~1.028).
  Combination T28 + T29 tilt x^2/(1+x^2): chi2 1.399 (SIMBA 4.47), {} 20558, {k1} 125076, {k0} 131133, {k1,E} 146296, {k1,k0} 154324 = -828 vs T28 best (~ -0.85k full scale). Does not stack: on T25 the x^2 tilt was a tie, on T28 it loses -> dropped.
  T28 + k1 range [0.05,12]: chi2 1.067 (SIMBA 3.06), {} 41397 (+2.1k), {k1} 142837 (+625), {k1,E} 155188 (+36). Neutral on the total, slightly better fold mean and {k1} step.
  Failed: T28 + k0 range [0.1, 3]: chi2 1.104, {k1} 140328 (-1.9k), {k1,E} 154950 (-202).
  Caveat: stride-30 estimates have overstated gains ~3x before; this is a low-risk, near-neutral change, not a big lever.

runner-up: Free structural change of the y scaling on T28: y = k*(D/0.05)**0.75/k1 -> k*(D/0.05)**0.5/k1 (weaker deficit dependence of the knee scale). Not probed this round.
decision: kept
