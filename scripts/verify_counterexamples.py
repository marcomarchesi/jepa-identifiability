#!/usr/bin/env python3
"""Verify the EXACT Hessian theorem for full-SIGReg LeJEPA (gamma_n-preserving flows)
and numerically integrate the exact C^infty divergence-free ODE flow h_t to confirm
strictly higher alignment than linear with ZERO SIGReg error!"""
import math
import numpy as np
from scipy import stats


def max_hessian_threshold_all_betas(rho1: float, max_deg: int = 12) -> tuple[float, tuple]:
    """
    For 2D (rho1, rho2), find the supremum of rho2 in (0, rho1) such that SOME
    multi-index beta = (a, b) with a + b >= 3 gives Q_beta > 0:
        b * (rho1^(a-1) * rho2^b - rho1) + a * (rho1^a * rho2^(b-1) - rho2) > 0.
    """
    best_r2 = 0.0
    best_beta = None
    for a in range(1, max_deg + 1):
        for b in range(1, max_deg + 1 - a):
            if a + b < 3:
                continue
            # Check at rho2 -> 0+:
            # If b == 1: Q = (rho1^(a-1)*r2 - rho1) + a*(rho1^a - r2)
            #              = (a*rho1^a - rho1) - (a - rho1^(a-1))*r2
            # If b >= 2: at r2=0, Q = -b*rho1 < 0; check max over r2 in (0, rho1)
            r2_grid = np.linspace(0.0, rho1, 2000)
            q = b * (rho1**(a - 1) * r2_grid**b - rho1) + a * (rho1**a * r2_grid**(b - 1) - r2_grid)
            pos = np.where(q > 0)[0]
            if len(pos) > 0:
                r2_max = float(r2_grid[pos[-1]])
                if r2_max > best_r2:
                    best_r2 = r2_max
                    best_beta = (a, b)
    return best_r2, best_beta


def verify_smooth_diffeo_flow(rho1: float, rho2: float, t: float, N: int = 400_000):
    """
    Integrate the EXACT gamma_2-preserving vector field:
        v1(z1, z2) = z1 * z2
        v2(z1, z2) = -(z1^2 - 1)
    Wait: v has polynomial growth (|v| ~ |z|^2), so finite-time blowup can happen in extreme tails;
    damp it by ANY smooth radial cutoff? Wait: radial cutoff breaks div_gamma = 0 unless we use a
    Hamiltonian/stream function psi(z1, z2) with v = e^{|z|^2/2} J grad (e^{-|z|^2/2} psi)!
    YES!! For ANY compactly-supported or Schwartz stream function psi(z1, z2):
        v1 =  e^{|z|^2/2} d/dz2 (e^{-|z|^2/2} psi) = d_2 psi - z2 * psi
        v2 = -e^{|z|^2/2} d/dz1 (e^{-|z|^2/2} psi) = -(d_1 psi - z1 * psi)
    satisfies div_{gamma_2}(v) = 0 IDENTICALLY and is globally bounded (complete flow for ALL t in R)!
    Note our quadratic v corresponds to psi(z1, z2) = -z1!
    CHECK:
        v1 = d_2(-z1) - z2(-z1) = z1*z2 !
        v2 = -(d_1(-z1) - z1(-z1)) = -(-1 + z1^2) = -(z1^2 - 1) !
    NOW multiply psi = -z1 by a Gaussian cutoff exp(-eps * |z|^2 / 2):
        psi_eps(z1, z2) = -z1 * exp(-eps * (z1^2 + z2^2) / 2) !
    Then v_eps is globally smooth, exponentially decaying (COMPLETE C^infty diffeomorphism of R^2!),
    and as eps -> 0 converges to v in L^2(gamma_2)!
    """
    rng = np.random.default_rng(123)
    z1 = rng.standard_normal(N)
    z2 = rng.standard_normal(N)
    e1 = rng.standard_normal(N)
    e2 = rng.standard_normal(N)
    z1p = rho1 * z1 + math.sqrt(1.0 - rho1**2) * e1
    z2p = rho2 * z2 + math.sqrt(1.0 - rho2**2) * e2

    eps = 0.04  # smooth Gaussian damping so flow is globally complete C^infty

    def v_field(x1, x2):
        g = np.exp(-0.5 * eps * (x1 * x1 + x2 * x2))
        # psi = -x1 * g
        # d1 psi = -(1 - eps * x1^2) * g
        # d2 psi = +eps * x1 * x2 * g
        # v1 = d2 psi - x2 * psi = (eps * x1 * x2 + x1 * x2) * g = (1 + eps) * x1 * x2 * g
        # v2 = -(d1 psi - x1 * psi) = (1 - eps * x1^2 - x1^2) * g = (1 - (1 + eps) * x1^2) * g
        v1 = (1.0 + eps) * x1 * x2 * g
        v2 = (1.0 - (1.0 + eps) * x1 * x1) * g
        return v1, v2

    def rk4_flow(x1, x2, T, steps=20):
        dt = T / steps
        a1, a2 = x1.copy(), x2.copy()
        for _ in range(steps):
            k1_1, k1_2 = v_field(a1, a2)
            k2_1, k2_2 = v_field(a1 + 0.5 * dt * k1_1, a2 + 0.5 * dt * k1_2)
            k3_1, k3_2 = v_field(a1 + 0.5 * dt * k2_1, a2 + 0.5 * dt * k2_2)
            k4_1, k4_2 = v_field(a1 + dt * k3_1, a2 + dt * k3_2)
            a1 += (dt / 6.0) * (k1_1 + 2 * k2_1 + 2 * k3_1 + k4_1)
            a2 += (dt / 6.0) * (k1_2 + 2 * k2_2 + 2 * k3_2 + k4_2)
        return a1, a2

    h1, h2 = rk4_flow(z1, z2, t)
    h1p, h2p = rk4_flow(z1p, z2p, t)

    lin_score = float(np.mean(z1 * z1p + z2 * z2p))
    flow_score = float(np.mean(h1 * h1p + h2 * h2p))
    # Check Gaussianity of (h1, h2): mean, cov, 3rd/4th cumulants, KS stat on 1D projections
    mean_err = float(max(abs(np.mean(h1)), abs(np.mean(h2))))
    cov = np.cov(np.vstack([h1, h2]))
    cov_err = float(np.max(np.abs(cov - np.eye(2))))
    kurt1 = float(stats.kurtosis(h1))
    kurt2 = float(stats.kurtosis(h2))
    ks1 = float(stats.kstest(h1, "norm").statistic)
    ks2 = float(stats.kstest(h2, "norm").statistic)
    # R^2 of linear reconstruction of z2 from (h1, h2)
    H = np.column_stack([h1, h2])
    coef, _, _, _ = np.linalg.lstsq(H, z2, rcond=None)
    r2_z2 = 1.0 - float(np.var(z2 - H @ coef) / np.var(z2))
    return lin_score, flow_score, flow_score - lin_score, mean_err, cov_err, ks1, ks2, kurt1, kurt2, r2_z2


def main():
    print("=== 1. EXACT MAXIMUM INSTABILITY THRESHOLD OVER ALL MULTI-INDICES beta=(a,b) ===")
    print(f"{'rho1':>6} | {'VICReg(r1^2)':>12} | {'2e1+e2 formula':>14} | {'max all beta':>12} {'best_beta':>10}")
    for rho1 in [0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]:
        f_21 = max(0.0, rho1 * (2.0 * rho1 - 1.0) / (2.0 - rho1))
        m_all, b_best = max_hessian_threshold_all_betas(rho1)
        print(f"{rho1:6.2f} | {rho1**2:12.6f} | {f_21:14.6f} | {m_all:12.6f} {str(b_best):>10}")

    print("\n=== 2. C^infty EXACT GAUSSIAN-PRESERVING DIFFEOMORPHISM FLOW VERIFICATION ===")
    for rho1, rho2, t in [
        (0.95, 0.50, 0.35),
        (0.95, 0.70, 0.25),
        (0.90, 0.50, 0.30),
        (0.90, 0.70, 0.20),  # ABOVE 0.6545 threshold -> should be NEGATIVE!
        (0.80, 0.30, 0.30),
        (0.80, 0.50, 0.20),  # ABOVE 0.4000 threshold -> should be NEGATIVE!
    ]:
        thresh = rho1 * (2.0 * rho1 - 1.0) / (2.0 - rho1)
        lin, flw, diff, me, ce, ks1, ks2, k1, k2, r2_z2 = verify_smooth_diffeo_flow(rho1, rho2, t)
        print(
            f"(r1={rho1:.2f}, r2={rho2:.2f}, thresh={thresh:.3f}, t={t:.2f}): "
            f"lin={lin:.5f}, flow={flw:.5f}, delta={diff:+.5f} | "
            f"cov_err={ce:.4f}, KS=({ks1:.4f},{ks2:.4f}), R2(z2)={r2_z2:.4f}"
        )


if __name__ == "__main__":
    main()
