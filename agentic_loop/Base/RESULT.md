# Seed forms for agentic_loop

Model: P_hydro = (1 + S(k)) P_DMO(k). The forms below model S(k). They were scored with this run's harness
(C_fit = C_fv/h + V_bcemu, no C_disc; score = per-box evidence logZ_box; see the brief). Submissions:
`Base/sub/<name>.json`; residual tables: `Base/residuals/<name>.md`.

| seed | logZ_box (total) | logZ_box/box | marginalized | best single R = {c} | chi2_nu mean | chi2_nu per suite (TNG, SIMBA, Astrid, Swift) | L_zero | G0_U |
|---|---|---|---|---|---|---|---|---|
| S1 | 144859.0 | 38.878 | ['k0'] | 144859.0 (k0) | 1.742 | 0.50, 5.78, 0.39, 0.30 | 69.12 | True |
| S2 | 140138.7 | 37.611 | ['k0'] | 140138.7 (k0) | 1.149 | 0.49, 3.05, 0.46, 0.59 | 59.35 | True |
| S3 | 151161.8 | 40.569 | ['k0', 'A'] | 130702.7 (k0) | 0.713 | 0.15, 2.22, 0.31, 0.17 | 59.86 | True |
| S4 | 144532.4 | 38.790 | ['k0'] | 144532.4 (k0) | 1.037 | 0.38, 2.84, 0.35, 0.58 | 60.34 | True |
| S5 | 145255.2 | 38.984 | ['k0'] | 145255.2 (k0) | 0.927 | 0.18, 2.84, 0.34, 0.35 | 68.45 | True |

- **S1**: `-A*D*(Omega_b_over_Omega_m*((k*D**0.5/0.68)**2/(1 + (k*D**0.5/0.68)**2)) + (1 - Omega_b_over_Omega_m)*((k*D**0.5/k0)**2/(1 + (k*D**0.5/k0)**2))) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**3/(1 + (k*(D/0.05)**0.75/k1)**2)**1.5)`  (lin ['A', 'C', 'E'], nl ['k0', 'k1'], features ['D', 'f_b', 'Omega_b_over_Omega_m'])
- **S2**: `-D*(Omega_b_over_Omega_m*((k*D**0.5/0.68)**2/(1 + (k*D**0.5/0.68)**2)) + (1 - Omega_b_over_Omega_m)*((k*D**0.5/k0)**2/(1 + (k*D**0.5/k0)**2)))*(A + B*(k*D**0.5/k0)/(1 + k*D**0.5/k0)) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))`  (lin ['A', 'B', 'C', 'E'], nl ['k0', 'k1'], features ['D', 'f_b', 'Omega_b_over_Omega_m'])
- **S3**: `-D*((k*D**0.5/k0)**3/(1 + (k*D**0.5/k0)**2)**1.5)*(A + B*(k*D**0.5/k0)/(1 + k*D**0.5/k0)) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))`  (lin ['A', 'B', 'C', 'E'], nl ['k0', 'k1'], features ['D', 'f_b'])
- **S4**: `-D*((k*D**0.5/k0)**2/(1 + (k*D**0.5/k0)**2))*(A + B*(k*D**0.5/k0)/(1 + k*D**0.5/k0)) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))`  (lin ['A', 'B', 'C', 'E'], nl ['k0', 'k1'], features ['D', 'f_b'])
- **S5**: `-A*D*(Omega_b_over_Omega_m*((k*D**0.5/0.68)**2/(1 + (k*D**0.5/0.68)**2)) + (1 - Omega_b_over_Omega_m)*((k*D**0.5/k0)**3/(1 + (k*D**0.5/k0)**2)**1.5)) + (E*f_b - C*D)*((k*(D/0.05)**0.75/k1)**2/(1 + (k*(D/0.05)**0.75/k1)**2))`  (lin ['A', 'C', 'E'], nl ['k0', 'k1'], features ['D', 'f_b', 'Omega_b_over_Omega_m'])
