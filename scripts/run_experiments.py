#!/usr/bin/env python3
"""Single-seed synthetic training runs with soft penalties and in-sample probes."""
import json
import math
import os
import time
import numpy as np
from scipy import stats, integrate

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO_ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Pearson diffusion samplers
# ---------------------------------------------------------------------------

def sample_gaussian_ou(N: int, rhos: list[float], rng: np.random.Generator):
    d = len(rhos)
    z = rng.standard_normal((N, d))
    eps = rng.standard_normal((N, d))
    r = np.array(rhos)[None, :]
    zp = r * z + np.sqrt(1.0 - r * r) * eps
    return z, zp


def sample_action_ou(N: int, rhos: list[float], sig_a: list[float], rng: np.random.Generator):
    d = len(rhos)
    z = rng.standard_normal((N, d))
    a = rng.standard_normal((N, d))
    r = np.array(rhos)[None, :]
    sa = np.array(sig_a)[None, :]
    se = np.sqrt(np.maximum(0.0, 1.0 - r * r - sa * sa))
    eps = rng.standard_normal((N, d))
    zp = r * z + sa * a + se * eps
    return z, a, zp


def sample_jacobi_uniform_1d(N: int, rho: float, rng: np.random.Generator):
    """Time-discretized Legendre/Uniform[-1, 1] diffusion via geodesic Brownian motion on S^2."""
    t = -0.5 * math.log(rho)
    v = rng.standard_normal((N, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    x0 = v[:, 2].copy()
    n_steps = max(30, int(math.ceil(t / 0.008)))
    dt = t / n_steps
    sig = math.sqrt(2.0 * dt)
    for _ in range(n_steps):
        g = rng.standard_normal((N, 3))
        g -= np.sum(g * v, axis=1, keepdims=True) * v
        w = sig * g
        ang = np.linalg.norm(w, axis=1, keepdims=True)
        v = np.cos(ang) * v + np.sin(ang) * (w / np.maximum(ang, 1e-12))
    return x0, v[:, 2].copy()


def sample_cir_exponential_1d(N: int, rho: float, rng: np.random.Generator):
    """Exact Gamma(1)=Exp(1) CIR/Laguerre diffusion via squared 2D OU process."""
    sr = math.sqrt(rho)
    s1 = math.sqrt(1.0 - rho)
    u = rng.standard_normal(N)
    v = rng.standard_normal(N)
    up = sr * u + s1 * rng.standard_normal(N)
    vp = sr * v + s1 * rng.standard_normal(N)
    return 0.5 * (u * u + v * v), 0.5 * (up * up + vp * vp)


# ---------------------------------------------------------------------------
# 2. Standard GELU MLP (PyTorch-style init with nonzero biases!) + Adam
# ---------------------------------------------------------------------------

def gelu(x):
    # Fast SiLU/GELU approximation: x * sigmoid(1.702 * x)
    s = 1.0 / (1.0 + np.exp(-np.clip(1.702 * x, -30.0, 30.0)))
    return x * s, s


def gelu_grad(x, s):
    return s * (1.0 + 1.702 * x * (1.0 - s))


class GeluMLP:
    def __init__(self, d_in: int, d_hid: int, d_out: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.standard_normal((d_in, d_hid)) * math.sqrt(2.0 / d_in)
        self.b1 = rng.uniform(-0.5, 0.5, size=d_hid)
        self.W2 = rng.standard_normal((d_hid, d_hid)) * math.sqrt(2.0 / d_hid)
        self.b2 = rng.uniform(-0.5, 0.5, size=d_hid)
        self.W3 = rng.standard_normal((d_hid, d_out)) * math.sqrt(1.0 / d_hid)
        self.b3 = np.zeros(d_out)
        self.params = ["W1", "b1", "W2", "b2", "W3", "b3"]
        self.m = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.v = {k: np.zeros_like(getattr(self, k)) for k in self.params}
        self.step = 0

    def forward(self, x: np.ndarray):
        z1 = x @ self.W1 + self.b1
        a1, s1 = gelu(z1)
        z2 = a1 @ self.W2 + self.b2
        a2, s2 = gelu(z2)
        out = a2 @ self.W3 + self.b3
        return out, (x, z1, a1, s1, z2, a2, s2)

    def backward(self, d_out: np.ndarray, cache):
        x, z1, a1, s1, z2, a2, s2 = cache
        grads = {}
        grads["W3"] = a2.T @ d_out
        grads["b3"] = np.sum(d_out, axis=0)
        da2 = d_out @ self.W3.T
        dz2 = da2 * gelu_grad(z2, s2)
        grads["W2"] = a1.T @ dz2
        grads["b2"] = np.sum(dz2, axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * gelu_grad(z1, s1)
        grads["W1"] = x.T @ dz1
        grads["b1"] = np.sum(dz1, axis=0)
        return grads

    def adam_step(self, grads: dict, lr: float = 5e-3):
        self.step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in self.params:
            g = np.clip(grads[k], -5.0, 5.0)
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            mh = self.m[k] / (1.0 - b1**self.step)
            vh = self.v[k] / (1.0 - b2**self.step)
            setattr(self, k, getattr(self, k) - lr * mh / (np.sqrt(vh) + eps))


def whiten_loss_grad(H: np.ndarray):
    N, m = H.shape
    mu = np.mean(H, axis=0, keepdims=True)
    Hc = H - mu
    C = (Hc.T @ Hc) / N
    E = C - np.eye(m)
    loss = float(np.sum(mu * mu) + np.sum(E * E))
    dH = (2.0 / N) * mu + (4.0 / N) * (Hc @ E)
    return loss, dH


def make_product_cf_targets(family: str, dirs: np.ndarray, t_grid: np.ndarray):
    S = dirs.shape[0]
    K = len(t_grid)
    tre = np.zeros((K, S))
    tim = np.zeros((K, S))
    for k, t in enumerate(t_grid):
        tu = t * dirs
        if family == "gaussian":
            tre[k] = np.exp(-0.5 * np.sum(tu * tu, axis=1))
        elif family == "uniform":
            a = math.sqrt(3.0) * tu
            safe = np.where(np.abs(a) < 1e-12, 1.0, a)
            sinc = np.where(np.abs(a) < 1e-12, 1.0, np.sin(safe) / safe)
            tre[k] = np.prod(sinc, axis=1)
        elif family == "exponential":
            z = np.exp(-1j * tu) / (1.0 - 1j * tu)
            prod = np.prod(z, axis=1)
            tre[k] = np.real(prod)
            tim[k] = np.imag(prod)
    return tre, tim


def pearson_sigreg_grad(H: np.ndarray, dirs: np.ndarray, t_grid: np.ndarray, w_grid: np.ndarray, tre: np.ndarray, tim: np.ndarray):
    N, _ = H.shape
    S = dirs.shape[0]
    P = H @ dirs.T
    dP = np.zeros_like(P)
    for k, (t, w) in enumerate(zip(t_grid, w_grid)):
        tp = t * P
        c = np.cos(tp)
        s = np.sin(tp)
        d_re = np.mean(c, axis=0) - tre[k]
        d_im = np.mean(s, axis=0) - tim[k]
        dP += (2.0 * w * t / (N * S)) * (-d_re[None, :] * s + d_im[None, :] * c)
    return dP @ dirs


def residual_linearity_grad(H: np.ndarray, Hp: np.ndarray):
    """
    Quadratic residual surrogate with stop-gradient through the ridge fit:
      R = Hp - H @ A_hat   (linear prediction residual, zero-mean, orthogonal to H)
      Penalizes || E[R_j * Phi_2(H)] ||_F^2 where Phi_2(H) are all quadratic features H_a * H_b - delta_ab!
      For ANY linear Gaussian world model h(z) = Q z, R _|_ H so E[R_j * (H_a H_b - delta_ab)] = 0 IDENTICALLY!
      Higher-order dependence can escape this test.
    """
    N, m = H.shape
    HtH = (H.T @ H) / N + 1e-3 * np.eye(m)
    A = np.linalg.solve(HtH, (H.T @ Hp) / N)
    R = Hp - H @ A  # (N, m)
    # Build quadratic features Q_ab = H_a * H_b - mean(H_a * H_b), shape (N, m*m)
    # Cross-moment tensor M_{j, a, b} = (1/N) sum_i R_{i,j} * H_{i,a} * H_{i,b}
    # Since mean(R) ~ 0, subtracting mean(H_a H_b) cancels up to O(mean(R)); center R explicitly!
    Rc = R - np.mean(R, axis=0, keepdims=True)
    # M[j, a, b] = mean_i Rc[i, j] * H[i, a] * H[i, b]
    M = np.einsum("ij,ia,ib->jab", Rc, H, H) / N
    # Loss = sum_{j,a,b} M_{j,a,b}^2
    # dL / dRc[i, j] = (2/N) sum_{a,b} M[j,a,b] H[i,a] H[i,b]
    dRc = (2.0 / N) * np.einsum("jab,ia,ib->ij", M, H, H)
    dRc -= np.mean(dRc, axis=0, keepdims=True)
    # dL / dH (from H_a H_b) = (4/N) sum_{j,b} M[j,a,b] Rc[i,j] H[i,b]
    dH_quad = (4.0 / N) * np.einsum("jab,ij,ib->ia", M, Rc, H)
    dHp = dRc
    dH = dH_quad - dRc @ A.T
    return float(np.sum(M * M)), dH, dHp


def eval_linear_probe(H: np.ndarray, target: np.ndarray) -> float:
    X = np.column_stack([H, np.ones(len(H))])
    coef, _, _, _ = np.linalg.lstsq(X, target, rcond=None)
    pred = X @ coef
    return float(1.0 - np.var(target - pred) / np.var(target))


def perm_disentanglement(H: np.ndarray, Z: np.ndarray):
    C = np.abs(np.corrcoef(H.T, Z.T)[:2, 2:])
    best_diag = max(0.5 * (C[0, 0] + C[1, 1]), 0.5 * (C[0, 1] + C[1, 0]))
    off_diag = min(0.5 * (C[0, 1] + C[1, 0]), 0.5 * (C[0, 0] + C[1, 1]))
    return float(best_diag), float(off_diag)


def train_jepa(
    z: np.ndarray,
    zp: np.ndarray,
    mode: str = "vicreg",
    a: np.ndarray | None = None,
    d_out: int | None = None,
    steps: int = 1200,
    batch_size: int = 2048,
    lr: float = 5e-3,
    reg_weight: float = 15.0,
    sr_weight: float = 30.0,
    pair_weight: float = 12.0,
    eta_action: float = 2.0,
    seed: int = 0,
    return_model: bool = False,
):
    rng = np.random.default_rng(seed)
    N, d_in = z.shape
    m = d_in if d_out is None else d_out
    mlp = GeluMLP(d_in, 48, m, seed=seed)

    t_grid = np.linspace(0.3, 2.6, 8)
    w_grid = np.exp(-0.25 * t_grid * t_grid)
    w_grid /= np.sum(w_grid)
    raw_dirs = rng.standard_normal((18, m))
    raw_dirs /= np.linalg.norm(raw_dirs, axis=1, keepdims=True)
    dirs = np.vstack([np.eye(m), raw_dirs])

    tre = tim = None
    if mode in ("sigreg_gaussian", "pair_sigreg"):
        tre, tim = make_product_cf_targets("gaussian", dirs, t_grid)
    elif mode == "sigreg_uniform":
        tre, tim = make_product_cf_targets("uniform", dirs, t_grid)
    elif mode == "sigreg_exponential":
        tre, tim = make_product_cf_targets("exponential", dirs, t_grid)

    for step in range(steps):
        idx = rng.integers(0, N, size=batch_size)
        zb = z[idx]
        zpb = zp[idx]
        H, cH = mlp.forward(zb)
        Hp, cHp = mlp.forward(zpb)

        if mode == "action_jepa":
            ab = a[idx]
            # Separate ridge fits approximate the population regressions; freeze both in backprop.
            HtH = (H.T @ H) / batch_size + 1e-4 * np.eye(m)
            A_pred = np.linalg.solve(HtH, (H.T @ Hp) / batch_size)
            AtA = (ab.T @ ab) / batch_size + 1e-4 * np.eye(ab.shape[1])
            B_pred = np.linalg.solve(AtA, (ab.T @ Hp) / batch_size)
            res1 = Hp - H @ A_pred - ab @ B_pred
            res2 = Hp - ab @ B_pred
            dHp_al = (2.0 / batch_size) * (res1 + eta_action * res2)
            dH_al = -(2.0 / batch_size) * (res1 @ A_pred.T)
        else:
            diff = Hp - H
            dHp_al = (2.0 / batch_size) * diff
            dH_al = -(2.0 / batch_size) * diff

        _, dH_w = whiten_loss_grad(H)
        _, dHp_w = whiten_loss_grad(Hp)
        dH_reg = 0.5 * reg_weight * dH_w
        dHp_reg = 0.5 * reg_weight * dHp_w

        if tre is not None:
            dH_reg += 0.5 * sr_weight * pearson_sigreg_grad(H, dirs, t_grid, w_grid, tre, tim)
            dHp_reg += 0.5 * sr_weight * pearson_sigreg_grad(Hp, dirs, t_grid, w_grid, tre, tim)

        if mode == "pair_sigreg":
            _, dH_p, dHp_p = residual_linearity_grad(H, Hp)
            dH_reg += pair_weight * dH_p
            dHp_reg += pair_weight * dHp_p

        g1 = mlp.backward(dH_al + dH_reg, cH)
        g2 = mlp.backward(dHp_al + dHp_reg, cHp)
        grads = {k: g1[k] + g2[k] for k in mlp.params}
        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        mlp.adam_step(grads, lr=cur_lr)

    if return_model:
        return mlp
    H_all, _ = mlp.forward(z)
    Hp_all, _ = mlp.forward(zp)
    # Standardize evaluation alignment by exact empirical covariance whitening? Report raw!
    align = float(np.mean(np.sum(H_all * Hp_all, axis=1)))
    cov = np.cov(H_all.T)
    cov_err = float(np.max(np.abs(cov - np.eye(m))))
    return H_all, Hp_all, align, cov_err


def main():
    t0 = time.time()
    rng = np.random.default_rng(2026)
    N_train = 16_384
    results = {}

    # 1. Exact analytical constants (Mismatched regularizer + Pearson eigenvalues)
    r2_unif_exact = 3.0 / math.pi
    val_exp, _ = integrate.quad(
        lambda u: -math.log(1.0 - u) * stats.norm.ppf(u), 1e-10, 1.0 - 1e-10, epsabs=1e-9, limit=200
    )
    r2_exp_exact = val_exp**2
    results["mismatch_exact"] = {
        "uniform_r2": r2_unif_exact,
        "uniform_distortion": 1.0 - r2_unif_exact,
        "exponential_r2": r2_exp_exact,
        "exponential_distortion": 1.0 - r2_exp_exact,
    }

    # 2. Neural GELU-MLP across the THREE exact phases of Gaussian OU + Fixes!
    print("=== EXP 1: GELU-MLP ACROSS THE 3 EXACT PHASES OF ANISOTROPIC GAUSSIAN OU ===")
    regimes = [
        ("phase1_both_succeed", 0.90, 0.85),   # r2=0.85 > r1^2=0.81
        ("phase2_sigreg_wins",  0.88, 0.70),   # r*=0.597 < r2=0.70 < r1^2=0.774 (VICReg fails, SIGReg wins!)
        ("phase3_both_fail",    0.97, 0.15),   # r2=0.15 << r*=0.885 < r1^2=0.941 (BOTH fail!)
    ]
    exp1 = {}
    for name, r1, r2 in regimes:
        z, zp = sample_gaussian_ou(N_train, [r1, r2], rng)
        H2_z1 = (z[:, 0]**2 - 1.0) / math.sqrt(2.0)
        r_star = r1 * (2 * r1 - 1) / (2 - r1)
        exp1[name] = {"rho1": r1, "rho2": r2, "vicreg_thresh": r1**2, "sigreg_thresh": r_star}
        for method in ["vicreg", "sigreg_gaussian", "pair_sigreg"]:
            # Use 1600 steps in Phase 2/3 as a fixed optimization budget.
            n_steps = 1600 if name != "phase1_both_succeed" else 1000
            H, Hp, align, cov_err = train_jepa(z, zp, mode=method, steps=n_steps, seed=42)
            r2_z1 = eval_linear_probe(H, z[:, 0])
            r2_z2 = eval_linear_probe(H, z[:, 1])
            r2_h2 = eval_linear_probe(H, H2_z1)
            print(
                f"  [{name:19s} r=({r1:.2f},{r2:.2f})] {method:15s} | "
                f"align={align:.4f} (lin={r1+r2:.4f}) | R2(z1)={r2_z1:.4f}, R2(z2)={r2_z2:.4f}, R2(H2)={r2_h2:.4f}, cov={cov_err:.3f}"
            )
            exp1[name][method] = {
                "align": align, "linear_align": r1 + r2,
                "r2_z1": r2_z1, "r2_z2": r2_z2, "r2_h2": r2_h2, "cov_err": cov_err,
            }

    # Fix A: Action-Conditioned Linear-Predictor JEPA at EXTREME anisotropy rho2 = 0.00!
    z_a, act, zp_a = sample_action_ou(N_train, [0.97, 0.00], [0.22, 0.90], rng)
    H_act, _, al_act, cov_act = train_jepa(z_a, zp_a, mode="action_jepa", a=act, steps=1000, eta_action=2.0, seed=42)
    r2_z1_act = eval_linear_probe(H_act, z_a[:, 0])
    r2_z2_act = eval_linear_probe(H_act, z_a[:, 1])
    print(
        f"  [phase3_extreme_r2=0 r=(0.97,0.00)] {'action_jepa':15s} | "
        f"R2(z1)={r2_z1_act:.4f}, R2(z2)={r2_z2_act:.4f}, cov={cov_act:.3f}"
    )
    exp1["action_fix_extreme"] = {
        "rho1": 0.97, "rho2": 0.00, "sig_a": [0.22, 0.90],
        "r2_z1": r2_z1_act, "r2_z2": r2_z2_act, "cov_err": cov_act,
    }
    results["exp1_gaussian_phases"] = exp1

    # 3. Cubic vs Quadratic Stability Gap (Gaussian OU vs Uniform/Legendre!)
    print("\n=== EXP 2: CUBIC vs QUADRATIC GAP (r1=0.90, r2=0.76: r1^3=0.729 < r2 < r1^2=0.810) ===")
    r1_g, r2_g = 0.90, 0.76
    x1_0, x1_1 = sample_jacobi_uniform_1d(N_train, r1_g, rng)
    x2_0, x2_1 = sample_jacobi_uniform_1d(N_train, r2_g, rng)
    zu_jac = np.column_stack([math.sqrt(3.0) * x1_0, math.sqrt(3.0) * x2_0])
    zup_jac = np.column_stack([math.sqrt(3.0) * x1_1, math.sqrt(3.0) * x2_1])
    zg_gap, zgp_gap = sample_gaussian_ou(N_train, [r1_g, r2_g], rng)
    H2_gap = (zg_gap[:, 0]**2 - 1.0) / math.sqrt(2.0)

    H_ou_v, _, al_ouv, _ = train_jepa(zg_gap, zgp_gap, mode="vicreg", steps=1800, seed=7)
    H_jac_v, _, al_jacv, _ = train_jepa(zu_jac, zup_jac, mode="vicreg", steps=1800, seed=7)
    r2_ou_1, r2_ou_2, r2_ou_h2 = eval_linear_probe(H_ou_v, zg_gap[:, 0]), eval_linear_probe(H_ou_v, zg_gap[:, 1]), eval_linear_probe(H_ou_v, H2_gap)
    r2_jac_1, r2_jac_2 = eval_linear_probe(H_jac_v, zu_jac[:, 0]), eval_linear_probe(H_jac_v, zu_jac[:, 1])
    print(f"  Gaussian OU + VICReg: R2(z1)={r2_ou_1:.4f}, R2(z2)={r2_ou_2:.4f}, R2(H2)={r2_ou_h2:.4f} (align={al_ouv:.4f})")
    print(f"  Uniform/Jac + VICReg: R2(z1)={r2_jac_1:.4f}, R2(z2)={r2_jac_2:.4f} (align={al_jacv:.4f})")
    results["exp2_cubic_vs_quad"] = {
        "rho1": r1_g, "rho2": r2_g, "r1_cubed": r1_g**3, "r1_sq": r1_g**2,
        "ou": {"r2_z1": r2_ou_1, "r2_z2": r2_ou_2, "r2_h2": r2_ou_h2, "align": al_ouv},
        "jacobi": {"r2_z1": r2_jac_1, "r2_z2": r2_jac_2, "align": al_jacv},
    }

    # 4. Matched Pearson-SIGReg vs Mismatched Gaussian-SIGReg on Uniform & Exp(1) CIR
    print("\n=== EXP 3: MATCHED PEARSON-SIGReg vs MISMATCHED GAUSSIAN-SIGReg ===")
    u1_0, u1_1 = sample_jacobi_uniform_1d(N_train, 0.85, rng)
    u2_0, u2_1 = sample_jacobi_uniform_1d(N_train, 0.85, rng)
    Z_unif = np.column_stack([math.sqrt(3.0) * u1_0, math.sqrt(3.0) * u2_0])
    Zp_unif = np.column_stack([math.sqrt(3.0) * u1_1, math.sqrt(3.0) * u2_1])
    H_ug, _, _, _ = train_jepa(Z_unif, Zp_unif, mode="sigreg_gaussian", steps=1000, sr_weight=35.0, seed=11)
    H_up, _, _, _ = train_jepa(Z_unif, Zp_unif, mode="sigreg_uniform", steps=1000, sr_weight=45.0, seed=11)
    r2_ug = 0.5 * (eval_linear_probe(H_ug, Z_unif[:, 0]) + eval_linear_probe(H_ug, Z_unif[:, 1]))
    r2_up = 0.5 * (eval_linear_probe(H_up, Z_unif[:, 0]) + eval_linear_probe(H_up, Z_unif[:, 1]))
    mcc_ug, off_ug = perm_disentanglement(H_ug, Z_unif)
    mcc_up, off_up = perm_disentanglement(H_up, Z_unif)
    print(f"  Uniform[-1,1]^2 | Gaussian-SIGReg: R2={r2_ug:.4f} (th 3/pi=0.9549), MCC={mcc_ug:.4f}, off={off_ug:.4f}")
    print(f"  Uniform[-1,1]^2 | Uniform-SIGReg:  R2={r2_up:.4f} (th 1.0000),      MCC={mcc_up:.4f}, off={off_up:.4f}")

    c1_0, c1_1 = sample_cir_exponential_1d(N_train, 0.85, rng)
    c2_0, c2_1 = sample_cir_exponential_1d(N_train, 0.85, rng)
    Z_cir = np.column_stack([c1_0 - 1.0, c2_0 - 1.0])
    Zp_cir = np.column_stack([c1_1 - 1.0, c2_1 - 1.0])
    H_cg, _, _, _ = train_jepa(Z_cir, Zp_cir, mode="sigreg_gaussian", steps=1200, sr_weight=35.0, seed=13)
    H_cp, _, _, _ = train_jepa(Z_cir, Zp_cir, mode="sigreg_exponential", steps=1200, sr_weight=35.0, seed=13)
    r2_cg = 0.5 * (eval_linear_probe(H_cg, Z_cir[:, 0]) + eval_linear_probe(H_cg, Z_cir[:, 1]))
    r2_cp = 0.5 * (eval_linear_probe(H_cp, Z_cir[:, 0]) + eval_linear_probe(H_cp, Z_cir[:, 1]))
    mcc_cg, off_cg = perm_disentanglement(H_cg, Z_cir)
    mcc_cp, off_cp = perm_disentanglement(H_cp, Z_cir)
    print(f"  Exp(1) CIR      | Gaussian-SIGReg: R2={r2_cg:.4f} (th {r2_exp_exact:.4f}), MCC={mcc_cg:.4f}, off={off_cg:.4f}")
    print(f"  Exp(1) CIR      | Exp-SIGReg:      R2={r2_cp:.4f} (th 1.0000),          MCC={mcc_cp:.4f}, off={off_cp:.4f}")
    results["exp3_pearson_sigreg"] = {
        "uniform": {
            "gaussian_sigreg": {"mean_r2": r2_ug, "mcc": mcc_ug, "off": off_ug},
            "uniform_sigreg": {"mean_r2": r2_up, "mcc": mcc_up, "off": off_up},
        },
        "cir": {
            "gaussian_sigreg": {"mean_r2": r2_cg, "mcc": mcc_cg, "off": off_cg},
            "exponential_sigreg": {"mean_r2": r2_cp, "mcc": mcc_cp, "off": off_cp},
        },
    }

    # 5. Dimension Mismatch m=3 > n=2 on Isotropic Gaussian OU
    print("\n=== EXP 4: DIMENSION MISMATCH m=3 > n=2 ON ISOTROPIC GAUSSIAN OU (rho=0.90) ===")
    z_iso, zp_iso = sample_gaussian_ou(N_train, [0.90, 0.90], rng)
    H_over, _, al_over, _ = train_jepa(z_iso, zp_iso, mode="vicreg", d_out=3, steps=1400, seed=19)
    H2_feats = np.column_stack([
        (z_iso[:, 0]**2 - 1.0) / math.sqrt(2.0),
        (z_iso[:, 1]**2 - 1.0) / math.sqrt(2.0),
        z_iso[:, 0] * z_iso[:, 1],
    ])
    X_lin = np.column_stack([z_iso, np.ones(N_train)])
    coef_l, _, _, _ = np.linalg.lstsq(X_lin, H_over, rcond=None)
    H_resid = H_over - X_lin @ coef_l
    _, _, Vt_res = np.linalg.svd(H_resid, full_matrices=False)
    h_extra = H_resid @ Vt_res[0]
    r2_extra_deg2 = eval_linear_probe(H2_feats, h_extra)
    print(f"  m=3, n=2, rho=0.90: align={al_over:.4f} (th 2.6100) | Forced 3rd-dim R2 on deg-2 Hermite = {r2_extra_deg2:.4f}!")
    results["exp4_dim_mismatch"] = {
        "m": 3, "n": 2, "rho": 0.90,
        "align": al_over, "theoretical_align": 2.61,
        "r2_extra_on_deg2_hermite": r2_extra_deg2,
    }

    # Additional operating points have independent data streams.
    rng = np.random.default_rng(2027)
    r1_g, r2_g = 0.88, 0.71
    x1_0, x1_1 = sample_jacobi_uniform_1d(N_train, r1_g, rng)
    x2_0, x2_1 = sample_jacobi_uniform_1d(N_train, r2_g, rng)
    zu_jac = np.column_stack([math.sqrt(3.0) * x1_0, math.sqrt(3.0) * x2_0])
    zup_jac = np.column_stack([math.sqrt(3.0) * x1_1, math.sqrt(3.0) * x2_1])
    zg_gap, zgp_gap = sample_gaussian_ou(N_train, [r1_g, r2_g], rng)
    H2_gap = (zg_gap[:, 0]**2 - 1.0) / math.sqrt(2.0)

    H_ou_v, _, al_ouv, _ = train_jepa(zg_gap, zgp_gap, mode="vicreg", steps=1800, seed=7)
    H_jac_v, _, al_jacv, _ = train_jepa(zu_jac, zup_jac, mode="vicreg", steps=1800, seed=7)
    r2_ou_1, r2_ou_2, r2_ou_h2 = eval_linear_probe(H_ou_v, zg_gap[:, 0]), eval_linear_probe(H_ou_v, zg_gap[:, 1]), eval_linear_probe(H_ou_v, H2_gap)
    r2_jac_1, r2_jac_2 = eval_linear_probe(H_jac_v, zu_jac[:, 0]), eval_linear_probe(H_jac_v, zu_jac[:, 1])
    print(f"  Gaussian OU + VICReg: R2(z1)={r2_ou_1:.4f}, R2(z2)={r2_ou_2:.4f}, R2(H2)={r2_ou_h2:.4f} (align={al_ouv:.4f})")
    print(f"  Uniform/Jac + VICReg: R2(z1)={r2_jac_1:.4f}, R2(z2)={r2_jac_2:.4f} (align={al_jacv:.4f})")
    results["exp2_cubic_vs_quad_sharp"] = {
        "rho1": r1_g, "rho2": r2_g, "r1_cubed": r1_g**3, "r1_sq": r1_g**2,
        "ou": {"r2_z1": r2_ou_1, "r2_z2": r2_ou_2, "r2_h2": r2_ou_h2, "align": al_ouv},
        "jacobi": {"r2_z1": r2_jac_1, "r2_z2": r2_jac_2, "align": al_jacv},
    }

    z, zp = sample_gaussian_ou(N_train, [0.93, 0.45], np.random.default_rng(2028))
    moderate = {"rho1": 0.93, "rho2": 0.45, "sigreg_thresh": 0.93 * 0.86 / 1.07}
    for method in ("sigreg_gaussian", "pair_sigreg"):
        H, _, align, cov_err = train_jepa(z, zp, mode=method, steps=1600, seed=42)
        moderate[method] = dict(align=align, linear_align=1.38, cov_err=cov_err,
                                r2_z1=eval_linear_probe(H, z[:, 0]),
                                r2_z2=eval_linear_probe(H, z[:, 1]),
                                r2_h2=eval_linear_probe(H, (z[:, 0]**2 - 1) / math.sqrt(2)))
    results["exp1_phase3_moderate"] = moderate

    out_path = os.path.join(OUT_DIR, "experiment_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {time.time() - t0:.1f}s -> saved {out_path}")


if __name__ == "__main__":
    main()
