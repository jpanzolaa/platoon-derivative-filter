"""
Fractional-order operator approximation (Oustaloup recursive filter)
and 2DOF FOPID/PID controller construction.
"""

from __future__ import annotations

import numpy as np
import control as ct


def oustaloup_tf(
    alpha: float,
    wb: float = 1e-4,
    wh: float = 1e4,
    N: int = 5,
) -> ct.TransferFunction:
    """
    Build the N-th order Oustaloup recursive filter approximating s^alpha
    over the frequency band [wb, wh] (rad/min).

    Matches FOMCON's 5th-order Oustaloup approximation (N=5, wb=0.0001, wh=10000).
    Requires |alpha| < 1. For alpha == 0, returns unity transfer function.
    """
    if abs(alpha) < 1e-12:
        return ct.tf([1.0], [1.0])
    if abs(alpha) >= 1.0:
        raise ValueError(f"Oustaloup filter expects |alpha| < 1, got {alpha}.")

    k = np.arange(-N, N + 1, dtype=float)
    ratio = wh / wb
    zeros = -wb * (ratio ** ((k + N + 0.5 * (1.0 - alpha)) / (2.0 * N + 1.0)))
    poles = -wb * (ratio ** ((k + N + 0.5 * (1.0 + alpha)) / (2.0 * N + 1.0)))
    gain = wh ** alpha

    num = gain * np.poly(zeros)
    den = np.poly(poles)
    return ct.tf(np.real(num), np.real(den))


def frac_power_tf(
    alpha: float,
    wb: float = 1e-4,
    wh: float = 1e4,
    N: int = 5,
) -> ct.TransferFunction:
    """
    Rational approximation of s^alpha for arbitrary real alpha, factorizing
    integer powers of s so |frac_part| < 1.
    """
    int_part = int(np.floor(alpha))
    frac_part = alpha - int_part
    if abs(frac_part) < 1e-12:
        frac_part = 0.0
    elif frac_part > 0.999999:
        int_part += 1
        frac_part = 0.0

    G_frac = oustaloup_tf(frac_part, wb=wb, wh=wh, N=N)
    if int_part == 0:
        return G_frac
    if int_part > 0:
        s_int = ct.tf(np.array([1.0] + [0.0] * int_part), [1.0])
        return ct.minreal(s_int * G_frac, verbose=False)
    # int_part < 0
    s_int = ct.tf([1.0], np.array([1.0] + [0.0] * (-int_part)))
    return ct.minreal(s_int * G_frac, verbose=False)


def build_2dof_fopid(
    Kc: float,
    Ti: float,
    Td: float,
    lam: float = 1.0,
    mu: float = 1.0,
    Nf: float = 10.0,  # ASSUMED: derivative filter constant N=10 (omitted in paper text)
    wb: float = 1e-4,
    wh: float = 1e4,
    N_oust: int = 5,
) -> tuple[ct.TransferFunction, ct.TransferFunction]:
    """
    Construct the 2DOF FOPID controller (Eqs. 1-5 of Kumarasamy et al., 2026):
        U(s) = C_PI(s) * Y_r(s) - C_PI(s) * C_PV(s) * Y(s)
    where:
        C_PI(s) = Kc * (1 + 1 / (Ti * s^lam))
        C_PV(s) = (1 + 1/(Ti*s^lam) + Td*s^mu / ((Td/Nf)*s^mu + 1)) / (1 + 1/(Ti*s^lam))

    Returns (C_PI, C_PV) as proper, realizable transfer functions.
    """
    # Integral part: 1 / (Ti * s^lam) = (1/Ti) * (1/s) * s^(1 - lam)
    # Keeping exact 1/s guarantees zero steady-state step error.
    if abs(lam - 1.0) < 1e-12:
        I_term = ct.tf([1.0], [Ti, 0.0])
    else:
        s_rem = oustaloup_tf(1.0 - lam, wb=wb, wh=wh, N=N_oust)
        I_term = ct.tf([1.0], [Ti, 0.0]) * s_rem

    C_PI = Kc * (1.0 + I_term)

    # Filtered derivative part: Td * s^mu / ((Td / Nf) * s^mu + 1)
    if Td <= 1e-12:
        D_term = ct.tf([0.0], [1.0])
    elif abs(mu - 1.0) < 1e-12:
        D_term = ct.tf([Td, 0.0], [Td / Nf, 1.0])
    else:
        # Express s^mu = s * s^(mu - 1) if mu >= 1, or s^mu directly if mu < 1
        if mu >= 1.0:
            G_mu = oustaloup_tf(mu - 1.0, wb=wb, wh=wh, N=N_oust)
            num_m = np.convolve([1.0, 0.0], G_mu.num[0][0])
            den_m = G_mu.den[0][0]
        else:
            G_mu = oustaloup_tf(mu, wb=wb, wh=wh, N=N_oust)
            num_m = G_mu.num[0][0]
            den_m = G_mu.den[0][0]
        # D_term = (Td * num_m) / ((Td / Nf) * num_m + den_m) -> biproper!
        d_num = Td * num_m
        # Align lengths of num_m and den_m
        max_len = max(len(num_m), len(den_m))
        num_pad = np.pad(num_m, (max_len - len(num_m), 0))
        den_pad = np.pad(den_m, (max_len - len(den_m), 0))
        d_den = (Td / Nf) * num_pad + den_pad
        D_term = ct.tf(d_num, d_den)

    # C_PV = 1 + D_term / (1 + I_term)
    # Note: 1 / (1 + I_term) has DC gain 0 and is strictly stable, avoiding s=0 pole cancellation!
    inv_one_plus_I = ct.feedback(ct.tf([1.0], [1.0]), I_term)
    C_PV = ct.minreal(1.0 + D_term * inv_one_plus_I, verbose=False)
    C_PI = ct.minreal(C_PI, verbose=False)
    return C_PI, C_PV


def eval_2dof_fopid_freq(
    omega: np.ndarray,
    Kc: float,
    Ti: float,
    Td: float,
    lam: float = 1.0,
    mu: float = 1.0,
    Nf: float = 10.0,  # ASSUMED
) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact frequency-domain evaluation of C_PI(j*omega) and C_PV(j*omega)
    without Oustaloup approximation, used during SIOM optimization and
    exact frequency-domain robustness metrics (Ms, MG, PM).
    """
    s = 1j * omega
    s_lam = s ** lam
    s_mu = s ** mu

    I_term = 1.0 / (Ti * s_lam)
    D_term = (Td * s_mu) / ((Td / Nf) * s_mu + 1.0)
    C_PI = Kc * (1.0 + I_term)
    C_PV = 1.0 + D_term / (1.0 + I_term)
    return C_PI, C_PV
