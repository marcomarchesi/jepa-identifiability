#!/usr/bin/env python3
"""5-seed held-out benchmark in 4D coupled reversible Gaussian OU observed through a nonlinear diffeomorphism x = g(z).

Latent dynamics: coupled reversible Gaussian OU with eigen-persistences rhos = [0.93, 0.88, 0.45, 0.40]
(both fast modes deep inside Phase III below rho_*(0.93) = 0.7475) rotated by a fixed orthogonal matrix Q.
Observation map: smooth invertible nonlinear diffeomorphism x = g(z) (triangular tanh coupling + rotation + warp).
Compares VICReg, single-time Gaussian SIGReg (fresh random S^3 slicing), and CK-SIGReg across 5 paired seeds (0..4)
with disjoint training triples (16,384), probe-fit states (4,096), and held-out test states (4,096).
Writes results/ck_nonlinear_4d.json and paper/ck_nonlinear_4d.tex.
"""
import json
import math
from pathlib import Path
import numpy as np

from check_ck_sigreg import GeluMLP, whiten_loss_grad, gaussian_sigreg_grad, ck_loss_grad, ck_diagnostic

REPO_ROOT = Path(__file__).resolve().parents[1]


def make_fixed_orth(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((d, d))
    Q, _ = np.linalg.qr(A)
    return Q


Q_DYN = make_fixed_orth(4, 202601)
R_OBS = make_fixed_orth(4, 202602)


def nonlinear_obs(z: np.ndarray) -> np.ndarray:
    """Smooth globally invertible diffeomorphism g: R^4 -> R^4."""
    u = z.copy()
    u[:, 1] = u[:, 1] + 0.55 * np.tanh(u[:, 0])
    u[:, 2] = u[:, 2] + 0.55 * np.tanh(u[:, 0] + u[:, 1])
    u[:, 3] = u[:, 3] + 0.55 * np.tanh(u[:, 1] - u[:, 2])
    y = u @ R_OBS.T
    return y + 0.25 * np.tanh(y)


def sample_coupled_4d_triples(N: int, rhos: list[float], rng: np.random.Generator):
    """Sample coupled reversible Gaussian OU triples (z0, z1, z2) and nonlinear observations (x0, x1, x2).
    Returns latent eigen-coordinates e0 (for probing slow/fast modes cleanly), coupled z0, and observations x0, x1, x2.
    """
    d = len(rhos)
    r = np.array(rhos)[None, :]
    s = np.sqrt(1.0 - r * r)
    e0 = rng.standard_normal((N, d))
    e1 = r * e0 + s * rng.standard_normal((N, d))
    e2 = r * e1 + s * rng.standard_normal((N, d))
    # Rotate into coupled physical state basis z = e @ Q_DYN.T
    z0 = e0 @ Q_DYN.T
    z1 = e1 @ Q_DYN.T
    z2 = e2 @ Q_DYN.T
    return e0, z0, nonlinear_obs(z0), nonlinear_obs(z1), nonlinear_obs(z2)


def train_and_eval_4d(rhos, mode, seed=0, steps=1500, batch_size=1024, ck_weight=15.0):
    rng = np.random.default_rng(seed + 9000)
    _, _, x0, x1, x2 = sample_coupled_4d_triples(16384, rhos, rng)
    m = len(rhos)
    mlp = GeluMLP(m, 64, m, seed=seed)

    t_grid = np.linspace(0.3, 2.6, 8)
    w_grid = np.exp(-0.25 * t_grid * t_grid)
    w_grid /= np.sum(w_grid)
    tre = np.exp(-0.5 * t_grid[:, None] ** 2) * np.ones((1, 32))

    reg_weight = 15.0
    sr_weight = 40.0
    lr = 5e-3

    for step in range(steps):
        idx = rng.integers(0, len(x0), size=batch_size)
        H0, c0 = mlp.forward(x0[idx])
        H1, c1 = mlp.forward(x1[idx])

        raw_dirs = rng.standard_normal((28, m))
        raw_dirs /= np.linalg.norm(raw_dirs, axis=1, keepdims=True)
        dirs = np.vstack([np.eye(m), raw_dirs])

        diff = H1 - H0
        dH1 = (1.0 / batch_size) * diff
        dH0 = -(1.0 / batch_size) * diff

        _, dw0 = whiten_loss_grad(H0)
        _, dw1 = whiten_loss_grad(H1)
        dH0 += 0.5 * reg_weight * dw0
        dH1 += 0.5 * reg_weight * dw1

        if mode in ("sigreg_gaussian", "ck_sigreg"):
            dH0 += 0.5 * sr_weight * gaussian_sigreg_grad(H0, dirs, t_grid, w_grid, tre)
            dH1 += 0.5 * sr_weight * gaussian_sigreg_grad(H1, dirs, t_grid, w_grid, tre)

        if mode == "ck_sigreg":
            H2, c2 = mlp.forward(x2[idx])
            ramp = min(1.0, (step + 1) / 200.0)
            _, gck0, gck1, gck2 = ck_loss_grad(H0, H1, H2)
            dH0 += (ck_weight * ramp) * gck0
            dH1 += (ck_weight * ramp) * gck1
            dH2 = (ck_weight * ramp) * gck2
            g0 = mlp.backward(dH0, c0)
            g1 = mlp.backward(dH1, c1)
            g2 = mlp.backward(dH2, c2)
            grads = {k: g0[k] + g1[k] + g2[k] for k in mlp.params}
        else:
            g0 = mlp.backward(dH0, c0)
            g1 = mlp.backward(dH1, c1)
            grads = {k: g0[k] + g1[k] for k in mlp.params}

        cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        mlp.adam_step(grads, lr=cur_lr)

    # Disjoint held-out probe fit (4096) and held-out test (4096) on latent eigenmodes e0 AND coupled physical states z0
    te0, tz0, tx0, tx1, tx2 = sample_coupled_4d_triples(8192, rhos, rng)
    feat, _ = mlp.forward(tx0)
    X = np.column_stack([feat, np.ones(len(feat))])
    coef_e = np.linalg.lstsq(X[:4096], te0[:4096], rcond=None)[0]
    err_e = te0[4096:] - X[4096:] @ coef_e
    r2_eigen = 1.0 - np.sum(err_e ** 2, axis=0) / np.sum((te0[4096:] - te0[4096:].mean(axis=0)) ** 2, axis=0)

    coef_z = np.linalg.lstsq(X[:4096], tz0[:4096], rcond=None)[0]
    err_z = tz0[4096:] - X[4096:] @ coef_z
    r2_phys = 1.0 - np.sum(err_z ** 2, axis=0) / np.sum((tz0[4096:] - tz0[4096:].mean(axis=0)) ** 2, axis=0)

    tH0, _ = mlp.forward(tx0)
    tH1, _ = mlp.forward(tx1)
    tH2, _ = mlp.forward(tx2)
    ck_val = ck_diagnostic(tH0, tH1, tH2)
    return dict(
        seed=seed,
        rhos=rhos,
        method=mode,
        r2_eigen=r2_eigen.tolist(),
        r2_phys=r2_phys.tolist(),
        mean_slow=float(np.mean(r2_eigen[:2])),
        mean_fast=float(np.mean(r2_eigen[2:])),
        min_fast=float(np.min(r2_eigen[2:])),
        mean_phys=float(np.mean(r2_phys)),
        ck_defect=ck_val,
    )


def main():
    rhos = [0.93, 0.88, 0.45, 0.40]
    rows = []
    tex_lines = []
    labels = {
        "vicreg": "Whitening (\\VICReg)",
        "sigreg_gaussian": "Gaussian \\SIGReg",
        "ck_sigreg": "\\textbf{CK-\\SIGReg (ours)}",
    }
    print(f"=== 4D Coupled + Nonlinear Observation Benchmark (rhos={rhos}, 5 paired seeds) ===")
    for mode in ("vicreg", "sigreg_gaussian", "ck_sigreg"):
        samples = [train_and_eval_4d(rhos, mode, seed=s) for s in range(5)]
        rows.extend(samples)
        ms = float(np.median([r["mean_slow"] for r in samples]))
        mf = float(np.median([r["mean_fast"] for r in samples]))
        lo_f = float(min([r["mean_fast"] for r in samples]))
        hi_f = float(max([r["mean_fast"] for r in samples]))
        mp = float(np.median([r["mean_phys"] for r in samples]))
        ck = float(np.median([r["ck_defect"] for r in samples]))
        print(f"  {mode:16s} | slow={ms:.4f} | fast_med={mf:.4f} [{lo_f:.4f}, {hi_f:.4f}] | phys_all4={mp:.4f} | CK={ck:.4f}")
        if mode == "ck_sigreg":
            tex_lines.append(
                f"{labels[mode]} & {ms:.4f} & \\textbf{{{mf:.4f}}} & {lo_f:.4f} & {hi_f:.4f} & \\textbf{{{mp:.4f}}} & {ck:.4f} \\\\"
            )
        else:
            tex_lines.append(
                f"{labels[mode]} & {ms:.4f} & {mf:.4f} & {lo_f:.4f} & {hi_f:.4f} & {mp:.4f} & {ck:.4f} \\\\"
            )
    tex_lines.append("\\bottomrule")
    (REPO_ROOT / "results" / "ck_nonlinear_4d.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    (REPO_ROOT / "paper" / "ck_nonlinear_4d.tex").write_text("\n".join(tex_lines) + "\n")
    print("Saved results/ck_nonlinear_4d.json and paper/ck_nonlinear_4d.tex.")


if __name__ == "__main__":
    main()
