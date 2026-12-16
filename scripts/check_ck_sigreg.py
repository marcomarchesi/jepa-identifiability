#!/usr/bin/env python3
"""Reproducible 5-seed held-out benchmark comparing VICReg, SIGReg, and CK-SIGReg.

Uses disjoint training trajectories (16,384 Markov triples), disjoint probe-fitting
states (4,096), and disjoint held-out test states (4,096) across 5 paired seeds (0..4)
in Phase II (0.88, 0.70), Phase III moderate (0.93, 0.45), and Phase III extreme (0.97, 0.15).
Writes results/ck_heldout.json and paper/ck_heldout.tex.
"""
import json
import math
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


def sample_gaussian_ou_triples(N: int, rhos: list[float], rng: np.random.Generator):
    d = len(rhos)
    r = np.array(rhos)[None, :]
    s = np.sqrt(1.0 - r * r)
    z0 = rng.standard_normal((N, d))
    z1 = r * z0 + s * rng.standard_normal((N, d))
    z2 = r * z1 + s * rng.standard_normal((N, d))
    return z0, z1, z2


def gelu(x):
    s = 1.0 / (1.0 + np.exp(-np.clip(1.702 * x, -40.0, 40.0)))
    return x * s, s * (1.0 + 1.702 * x * (1.0 - s))


class GeluMLP:
    def __init__(self, d_in, d_hid, d_out, seed=0):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.standard_normal((d_in, d_hid)) * math.sqrt(2.0 / d_in),
            "b1": np.zeros(d_hid),
            "W2": rng.standard_normal((d_hid, d_hid)) * math.sqrt(2.0 / d_hid),
            "b2": np.zeros(d_hid),
            "W3": rng.standard_normal((d_hid, d_out)) * math.sqrt(1.0 / d_hid),
            "b3": np.zeros(d_out),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def forward(self, x):
        z1 = x @ self.params["W1"] + self.params["b1"]
        a1, g1 = gelu(z1)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2, g2 = gelu(z2)
        out = a2 @ self.params["W3"] + self.params["b3"]
        return out, (x, a1, g1, a2, g2)

    def backward(self, dout, cache):
        x, a1, g1, a2, g2 = cache
        grads = {
            "W3": a2.T @ dout,
            "b3": np.sum(dout, axis=0),
        }
        da2 = dout @ self.params["W3"].T
        dz2 = da2 * g2
        grads["W2"] = a1.T @ dz2
        grads["b2"] = np.sum(dz2, axis=0)
        da1 = dz2 @ self.params["W2"].T
        dz1 = da1 * g1
        grads["W1"] = x.T @ dz1
        grads["b1"] = np.sum(dz1, axis=0)
        return grads

    def adam_step(self, grads, lr=5e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        for k, p in self.params.items():
            g = grads[k]
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
            mh = self.m[k] / (1.0 - beta1 ** self.t)
            vh = self.v[k] / (1.0 - beta2 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + eps)


def whiten_loss_grad(H):
    N, m = H.shape
    mu = np.mean(H, axis=0, keepdims=True)
    Hc = H - mu
    cov = (Hc.T @ Hc) / N
    diff = cov - np.eye(m)
    loss = float(np.sum(mu * mu) + np.sum(diff * diff))
    dH = (2.0 / N) * mu + (4.0 / N) * (Hc @ diff)
    return loss, dH


def gaussian_sigreg_grad(H, dirs, t_grid, w_grid, tre):
    N, _ = H.shape
    S = dirs.shape[0]
    P = H @ dirs.T  # (N, S)
    tp = t_grid[:, None, None] * P[None, :, :]  # (K, N, S)
    c = np.cos(tp)
    s = np.sin(tp)
    d_re = np.mean(c, axis=1) - tre  # (K, S)
    d_im = np.mean(s, axis=1)        # (K, S)
    wt = (2.0 * w_grid * t_grid / (N * S))[:, None, None]
    dP = np.sum(wt * (-d_re[:, None, :] * s + d_im[:, None, :] * c), axis=0)
    return dP @ dirs


CK_RIDGE = 1e-4


def _ck_fit(H0, H1, H2):
    """Fit A to both directions and evaluate the empirical residual without ridge."""
    B, m = H0.shape
    H0c = H0 - np.mean(H0, axis=0, keepdims=True)
    H1c = H1 - np.mean(H1, axis=0, keepdims=True)
    H2c = H2 - np.mean(H2, axis=0, keepdims=True)
    Sig = (H0c.T @ H0c + H2c.T @ H2c) / (2.0 * B) + CK_RIDGE * np.eye(m)
    C10 = (H1c.T @ H0c + H1c.T @ H2c) / (2.0 * B)
    A = np.linalg.solve(Sig, C10.T).T
    loss = float(
        np.mean(np.sum(H0c * H2c, axis=1))
        - np.mean(np.sum(H1c * ((H0c + H2c) @ A.T), axis=1))
        + 0.5 * np.mean(np.sum((H0c @ A.T) ** 2 + (H2c @ A.T) ** 2, axis=1))
    )
    return loss, A, H0c, H1c, H2c


def ck_diagnostic(H0, H1, H2):
    """Held-out statistic at the ridge fit, excluding the training penalty."""
    return _ck_fit(H0, H1, H2)[0]


def ck_loss_grad(H0, H1, H2):
    """Minimized symmetrized empirical objective and its envelope gradient.

    The ridge term makes A stationary for this objective. Finite batches can
    yield negative values even when the population identity holds.
    """
    residual, A, H0c, H1c, H2c = _ck_fit(H0, H1, H2)
    loss = residual + CK_RIDGE * float(np.sum(A * A))
    B = len(H0)
    AtA = A.T @ A
    dH0c = (1.0 / B) * (H2c - H1c @ A + H0c @ AtA)
    dH2c = (1.0 / B) * (H0c - H1c @ A + H2c @ AtA)
    dH1c = -(1.0 / B) * ((H0c + H2c) @ A.T)
    dH0 = dH0c - np.mean(dH0c, axis=0, keepdims=True)
    dH1 = dH1c - np.mean(dH1c, axis=0, keepdims=True)
    dH2 = dH2c - np.mean(dH2c, axis=0, keepdims=True)
    return loss, dH0, dH1, dH2


def train_and_eval(rhos, mode, seed=0, steps=1200, batch_size=1024, ck_weight=15.0):
    rng = np.random.default_rng(seed + 5000)
    z0, z1, z2 = sample_gaussian_ou_triples(16384, rhos, rng)
    m = len(rhos)
    mlp = GeluMLP(m, 48, m, seed=seed)

    t_grid = np.linspace(0.3, 2.6, 8)
    w_grid = np.exp(-0.25 * t_grid * t_grid)
    w_grid /= np.sum(w_grid)
    raw_dirs = rng.standard_normal((18, m))
    raw_dirs /= np.linalg.norm(raw_dirs, axis=1, keepdims=True)
    dirs = np.vstack([np.eye(m), raw_dirs])
    tre = np.array([np.exp(-0.5 * np.sum((t * dirs) ** 2, axis=1)) for t in t_grid])

    reg_weight = 15.0
    sr_weight = 30.0
    lr = 5e-3

    for step in range(steps):
        idx = rng.integers(0, len(z0), size=batch_size)
        H0, c0 = mlp.forward(z0[idx])
        H1, c1 = mlp.forward(z1[idx])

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
            H2, c2 = mlp.forward(z2[idx])
            _, gck0, gck1, gck2 = ck_loss_grad(H0, H1, H2)
            dH0 += ck_weight * gck0
            dH1 += ck_weight * gck1
            dH2 = ck_weight * gck2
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

    # Disjoint held-out probe fit (4096) and test (4096)
    states = rng.standard_normal((8192, m))
    feat, _ = mlp.forward(states)
    X = np.column_stack([feat, np.ones(len(feat))])
    coef = np.linalg.lstsq(X[:4096], states[:4096], rcond=None)[0]
    target = states[4096:]
    err = target - X[4096:] @ coef
    r2 = 1.0 - np.sum(err ** 2, axis=0) / np.sum((target - target.mean(axis=0)) ** 2, axis=0)
    tz0, tz1, tz2 = sample_gaussian_ou_triples(8192, rhos, rng)
    tH0, _ = mlp.forward(tz0)
    tH1, _ = mlp.forward(tz1)
    tH2, _ = mlp.forward(tz2)
    ck_val = ck_diagnostic(tH0, tH1, tH2)
    return dict(seed=seed, rhos=rhos, method=mode, r2=r2.tolist(), ck_defect=ck_val)


def main():
    rows = []
    tex_lines = []
    labels = {
        "vicreg": "Whitening (\\VICReg)",
        "sigreg_gaussian": "Gaussian \\SIGReg",
        "ck_sigreg": "\\textbf{CK-\\SIGReg (ours)}",
    }
    regimes = [
        ([0.88, 0.70], "Phase~II $(0.88, 0.70)$"),
        ([0.93, 0.45], "Phase~III $(0.93, 0.45)$"),
        ([0.97, 0.15], "Phase~III $(0.97, 0.15)$"),
    ]
    for idx_r, (rhos, rlabel) in enumerate(regimes):
        print(f"\n=== Regime {rhos} ===")
        for mode in ("vicreg", "sigreg_gaussian", "ck_sigreg"):
            samples = [train_and_eval(rhos, mode, seed=s) for s in range(5)]
            rows.extend(samples)
            r2s = [row["r2"][1] for row in samples]
            cks = [row["ck_defect"] for row in samples]
            med, lo, hi = float(np.median(r2s)), float(min(r2s)), float(max(r2s))
            med_ck = float(np.median(cks))
            print(f"  {mode:16s} | median={med:.4f} (min={lo:.4f}, max={hi:.4f}) | med_CK={med_ck:.4f}")
            if mode == "ck_sigreg":
                tex_lines.append(
                    f"{rlabel} & {labels[mode]} & \\textbf{{{med:.4f}}} & {lo:.4f} & {hi:.4f} & {med_ck:.4f} \\\\"
                )
            else:
                tex_lines.append(
                    f"{rlabel} & {labels[mode]} & {med:.4f} & {lo:.4f} & {hi:.4f} & {med_ck:.4f} \\\\"
                )
        if idx_r < len(regimes) - 1:
            tex_lines.append("\\midrule")

    (REPO_ROOT / "results" / "ck_heldout.json").write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
    tex_lines.append("\\bottomrule")
    (REPO_ROOT / "paper" / "ck_heldout.tex").write_text("\n".join(tex_lines) + "\n")
    print("\nSaved results/ck_heldout.json and paper/ck_heldout.tex.")


if __name__ == "__main__":
    main()
