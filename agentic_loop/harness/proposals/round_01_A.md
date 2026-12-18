# Round 01 — lane A proposal

parent: S3

idea: Change only the shape of the tilt factor that multiplies B in the first (ejection) term: x/(1+x) becomes
x**2/(1+x**2). The extra deepening B then switches on later and more sharply (quadratic onset), so the B term no
longer leaks into the k ~ 0.4–2 range where A alone sets the suppression. x itself (k*D**0.5/k0), the x^3 onset, and
the second (k1) term are unchanged; 6 coefficients as before. No combination: round 1 has no improving siblings.

expression:
  expr: -D*((k*D**0.5/k0)**3/(1 + (k*D**0.5/k0)**2)**1.5)*(A + B*(k*D**0.5/k0)**2/(1 + (k*D**0.5/k0)**2)) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))
  lin: [A, B, C, E]
  nl: k0 {lo 0.01, hi 10, spacing log}; k1 {lo 0.05, hi 30, spacing log}
  roles: A, B, C, E amplitude; k0, k1 scale
  features: [D, f_b]
  (Gate 0: leading small-k term k^2 from the k1 term, k^3 from the first; both saturate, so bounded.)

prediction: logZ_box ~ 152500 (parent 151161.8), marginalized {k0, A} as in the parent; worst suite SIMBA.

evidence: Crude proxy (scratch/A/probe.py: diag sigma ~ sqrt(C_fv/h + V_bcemu) sizes, LOSO pooled lstsq with a
  k0/k1 start grid, then a per-box Gauss-Newton refit of (A, log k0) with a weak prior; summed mean chi2 per box over
  4 folds): parent 113.4 fold-mean / 20.5 after refit; tilt x^2/(1+x^2) 112.6 / 19.2 (TNG 4.3->3.2, Swift 4.4->4.2,
  SIMBA, Astrid flat); x^3/(1+x^3) 19.4, x^2/(1+x)^2 19.6, x^4/(1+x^4) 18.9 (similar; chose the simplest).
  Failed directions: x exponent D**0.25/0.75/1.0 (refit 82-95, much worse, SIMBA breaks); k1 term D**0.5 or D**1.0
  (71, 58); tie tilt to the k1 variable y (66, SIMBA breaks); E*f_b**2 or C*D**2 (66, 27); E*f_b*(Omega_m/0.3) (28);
  sigma_8 factors neutral; k1-term saturation (1+y^2)**1.5 (24.5). f_b_M_* bins have many NaNs (unusable).
  SIMBA fold-mean (~60) is untouched by every variant tried: its residual is a tilt (-0.6 sigma at low k, +0.65 at 9.9).

runner-up: Scale the deficit amplitude of the second term by Omega_m, (E*f_b - C*D*(Omega_m/0.3)), so the k1 term's
  displaced-mass weight follows the matter density (proxy refit 20.9 vs 20.5: TNG/Astrid/Swift improve, SIMBA worse).
decision: kept
