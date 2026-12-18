"""
The rank-1 equation of the per-box agentic loop, Eq. (rank1) of the paper, term by term (no engine needed).

    S = -D W_4(u) [A + 1.15 V_1(u)] + (E omega_b - C D^3 / omega_b^2) x^2 / (1 + x^6)^(1/3)
        - 0.72 D q^(1/2) V_1[(k / k_*)^4],
    u = k (D / f_b)^(1/2) / k0,   x = k D-tilde^(3/4) / k1,   D-tilde = D / 0.05,   q = f_b / omega_b,   k_* = 5 h/Mpc.

Symbols (all per box, at z = 0; core/data/observables.py measures the features):
    S(k)     P_hydro(k) / P_DMO(k) - 1, the baryonic suppression of the matter power spectrum
    k        wavenumber in h/Mpc (the 16 nodes of core.common.config.K_GRID, 0.36 to 9.92 h/Mpc)
    f_b      mean baryon fraction inside R_200c of the halos with 5e12 < M_200c < 1e14 Msun/h
    omega_b  cosmic baryon fraction Omega_b / Omega_m (the engine's feature "Omega_b_over_Omega_m")
    D        baryon deficit of those halos, D = omega_b - f_b (> 0: the halos have lost baryons)
    q        retained share of the cosmic baryons, q = f_b / omega_b = 1 - D / omega_b
    A, C, E  linear amplitude coefficients (dimensionless), fitted per suite and marginalized per box
    k0, k1   nonlinear scale coefficients in h/Mpc (the loop fits them in log10)
The numbers 1.15, 0.72 and k_* = 5 h/Mpc are fixed parts of the equation that the agents wrote, not fitted coefficients.

The three terms ("u", "x" and "high_k" below) are the near rearrangement of the gas (u term), the far ejection with its
depletion part (x term) and the fixed high-k deepening (k^4 term). Their sum is S.

Where this module sits:
    imported by stage_box_features.py (to check the box matching), fit_toy_model.py, fig_toy_terms_by_suite.py,
    fig_loop_matched_terms.py and toy_v2_term_test.py, which all need the rank-1 terms without running the engine.
This module is a library: it has no main().
"""
import numpy as np

#####################################################################
# Fixed numbers of the rank-1 equation
#####################################################################
DEFICIT_PIVOT        = 0.05              # D-tilde = D / 0.05 (a typical deficit, so D-tilde is of order 1)
HIGH_K_PIVOT         = 5.0               # k_* in h/Mpc
FIXED_U_AMPLITUDE    = 1.15              # coefficient of V_1(u) in the u term
FIXED_HIGH_K_WEIGHT  = 0.72              # coefficient of the k^4 term


def window(argument, power):
    '''
    The rising window W_n(u) = u^n / (1 + u^2)^(n/2) of the loop's grammar.

    W_n grows as u^n for u << 1 (so a term built on it vanishes on large scales, S -> 0 at low k) and tends to 1 for
    u >> 1. W_2 = u^2 / (1 + u^2) is the plain window W of the toy model; W_4 = W_2^2 rises more steeply.

    Parameters
    ----------
    argument        ::   numpy.ndarray
                         u, a dimensionless scaled wavenumber (any shape)
    power           ::   float
                         n, the low-u slope of the window

    Returns
    -------
    values          :   numpy.ndarray
                         W_n(u), same shape as argument, between 0 and 1 for u >= 0
    '''
    return argument ** power / (1.0 + argument ** 2) ** (power / 2.0)


def saturating(argument, power):
    '''
    The saturating function V_n(v) = v / (1 + v)^n of the loop's grammar.

    For n = 1, V_1(v) = v / (1 + v) grows as v for v << 1 and saturates at 1 for v >> 1.

    Parameters
    ----------
    argument        ::   numpy.ndarray
                         v, a dimensionless argument (any shape), v >= 0
    power           ::   float
                         n

    Returns
    -------
    values          :   numpy.ndarray
                         V_n(v), same shape as argument
    '''
    return argument / (1.0 + argument) ** power


def rank_one_terms(k_values, deficit, halo_fraction, cosmic_fraction, coefficients):
    '''
    The three terms of Eq. (rank1) for a set of boxes.

    Every per-box feature becomes a column (N, 1) and k a row (1, 16), so numpy broadcasting gives arrays of shape
    (N, 16): one row per box, one column per k node.

    Parameters
    ----------
    k_values        ::   numpy.ndarray
                         (16,) k in h/Mpc
    deficit         ::   numpy.ndarray
                         (N,) D = omega_b - f_b of each box
    halo_fraction   ::   numpy.ndarray
                         (N,) f_b of each box
    cosmic_fraction ::   numpy.ndarray
                         (N,) omega_b = Omega_b / Omega_m of each box
    coefficients    ::   dict
                         A, C, E (dimensionless) and k0, k1 (h/Mpc), in native units (not log10); one set of
                         coefficients shared by every box passed in

    Returns
    -------
    terms           :   dict
                         "u", "x", "high_k" -> (N, 16) arrays; their sum is S
    '''
    # Broadcasting layout: k along the columns, boxes along the rows
    k_grid    = k_values[None, :]                       # (1, 16)
    deficit_c = deficit[:, None]                        # (N, 1)
    halo_c    = halo_fraction[:, None]                  # (N, 1)
    cosmic_c  = cosmic_fraction[:, None]                # (N, 1)
    retention = halo_c / cosmic_c                       # q = f_b / omega_b, the retained share of the baryons

    # Scaled wavenumbers and the amplitude of the x term.
    # u: the reach of the near rearrangement grows as (D / f_b)^(1/2) (retention law, Sec. V A)
    u_scaled  = k_grid / coefficients["k0"] * np.sqrt(deficit_c / halo_c)
    # x: the far-ejection scale grows as D-tilde^(3/4)
    x_scaled  = k_grid * (deficit_c / DEFICIT_PIVOT) ** 0.75 / coefficients["k1"]
    # E omega_b is the far ejection (E < 0 in every fold), -C D^3 / omega_b^2 its depletion part
    amplitude = coefficients["E"] * cosmic_c - coefficients["C"] * deficit_c ** 3 / cosmic_c ** 2

    # The three terms of Eq. (rank1)
    u_term      = -deficit_c * window(u_scaled, 4) * (coefficients["A"] + FIXED_U_AMPLITUDE * saturating(u_scaled, 1))
    # x^2 / (1 + x^6)^(1/3) rises as x^2 and tends to 1 at large x
    x_term      = amplitude * x_scaled ** 2 / (1.0 + x_scaled ** 6) ** (1.0 / 3.0)
    # V_1[(k / k_*)^4] saturates above k_* = 5 h/Mpc; the product is already (N, 16) by broadcasting, and the
    # factor np.ones_like(u_scaled) only states that shape explicitly
    high_k_term = (-FIXED_HIGH_K_WEIGHT * deficit_c * np.sqrt(retention)
                   * saturating((k_grid / HIGH_K_PIVOT) ** 4, 1) * np.ones_like(u_scaled))
    return {"u": u_term, "x": x_term, "high_k": high_k_term}
