# Round 13 — lane A proposal

parent: T34

idea: No improving siblings were named for this round (T35 and T36 lost to T28), so the combine rule does not apply and lane A proposes freely.
  The change makes the retained-gas knee wavenumber depend a little more steeply on the deficit: in y, (D/0.05)**0.75 -> (D/0.05)**0.85, so
  y = k*(D/0.05)**0.85/k1, in both the k^2 rise and the y^6 knee. It touches only the D exponent inside y of the k1 term.
  Unchanged from T34: E*Obm - C*D**3/Obm**2, the y^2/(1+y^6)^(1/3) shape, the whole ejection term (x = k*(D/f_b)**0.5/k0, x^4/(1+x^2)^2 onset,
  A + x/(1+x) unit tilt, -D prefactor) and both ranges. 5 coefficients, no new feature.
  (Lane C changes the E-plateau feature, E*Obm -> E*Obm**2/0.16. That is the amplitude, not the wavenumber y, so there is no overlap.)

expression:
  expr: -D*((k*(D/f_b)**0.5/k0)**4/(1 + (k*(D/f_b)**0.5/k0)**2)**2)*(A + (k*(D/f_b)**0.5/k0)/(1 + (k*(D/f_b)**0.5/k0))) + (E*Omega_b_over_Omega_m - C*D**3/Omega_b_over_Omega_m**2)*((k*(D/0.05)**0.85/k1)**2/(1 + (k*(D/0.05)**0.85/k1)**6)**(1/3))
  lin: [A, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, C, E amplitude; k0, k1 scale
  features: [D, f_b, Omega_b_over_Omega_m]
  (Gate 0 as T34: the k1 term gives the leading k^2, the ejection term starts at k^4, and both envelopes saturate. G0_U was not checked in the dry run.)
  Ready-to-submit JSON (probe copy): agentic_loop/scratch/A/r13/y085.json

prediction: logZ_box ~ 159650 (parent T34 159707.0; near-neutral, low confidence), marginalized {k1, E}; worst suite SIMBA; chi2 mean ~1.09 (SIMBA ~3.2).
  Floor if the pair misses sigma_fold: the {k1} level, ~143k.

evidence: Real-engine dry runs, every 30th complete box, scaled, with all single sets scored (scratch/A/r13/dry13.py; logs scratch/A/r13/*.log).
  The T34 reference at the same stride (scratch/A/r12/cd3.log) is chi2 1.038, {} 46425, {k1} 144580, {k1,E} 155308, pair gain/need 1.13 (ddof 1). At full scale it scored 159707 with gain/need 1.66.
  y exponent 0.85 (this): chi2 1.094, {} 45576, {k1} 140868 (k1 is still the first step: A 130538, k0 117490, E 111302, C 85413), {k1,E} 155292 (-16, noise). Pair gain 14.4k, gain/need 1.25, the safest promotion of all probes.
  y exponent 0.65: chi2 0.824 (SIMBA 1.93), {} 52208 (+5.8k), {k1} 145738 (+1.2k), {k1,E} 155222 (-86). Pair gain/need is only 1.07, a promotion risk.
  Failed on the C/E amplitude: C*D**4/Obm**3 gave {k1,E} 154570 (-738) and {k1} 137356, chi2 1.158. C*D**5/Obm**4 gave {k1,E} 154489 (-819). So D**3/Obm**2 is the optimum in that direction.
    Dropping the Obm prefactor, (E - C*(D/Obm)**3), gave {k1,E} 153863 (-1.4k), chi2 1.149. C*D**3/f_b**2 gave {k1,E} 144439 (-10.9k), chi2 1.36.
  Honest note: no probe beats T34 at stride 30. y085 and y065 are within noise; stride-30 signs have flipped before (T32, T36). The T34 amplitude features are at a local optimum.

runner-up: Soften the y deficit exponent instead, (D/0.05)**0.75 -> (D/0.05)**0.65. Stride 30: {k1,E} -86, {k1} +1.2k, chi2 0.824 (SIMBA 1.93), but pair gain/need is only 1.07.
decision: kept
