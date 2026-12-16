#!/usr/bin/env python3
"""Reproducible 5-seed 4D online-batch & stability benchmark diagnosing the fixed-16k gap.

Tests why the fixed-16,384 multi-epoch 4D run in check_nonlinear_4d.py stalled at median
fast R^2 = 0.5217 despite Corollary cor:ck_coupled_nonlinear predicting 100% population recovery:
because the empirical two-step estimator L_hat_CK is an indefinite quadratic form in (H0, H1, H2),
multi-epoch reuse of 16,384 triples allows a width-64 MLP to memorize sample triples and drive
training L_hat_CK strictly negative while test L_CK stays ~0.05.

When trained with fresh online batches (same width-64 MLP, same 32 S^3 slices, same 1,500 steps
and hyperparameters—eliminating triple memorization without changing model capacity or slicing):
  1. Random-init 5-seed benchmark (VICReg, SIGReg, CK-SIGReg)
  2. True-solution stability 5-seed test (initializing near g^{-1} and releasing unsupervised)

Writes results/ck_nonlinear_4d_online.json and paper/ck_nonlinear_4d_online.tex.
"""
import json
import math
from pathlib import Path
import numpy as np

from check_ck_sigreg import GeluMLP, whiten_loss_grad, gaussian_sigreg_grad, ck_loss_grad
from check_nonlinear_4d import sample_coupled_4d_triples

REPO_ROOT = Path(__file__).resolve().parents[1]


def eval_4d_mlp(mlp, rhos, rng):
    te0, tz0, tx0, tx1, tx2 = sample_coupled_4d_triples(8192, rhos, rng)
    feat, _ = mlp.forward(tx0)
    X = np.column_stack([feat, np.ones(len(feat))])
    coef_e = np.linalg.lstsq(X[:4096], te0[:4096], rcond=None)[0]
    err_e = te0[4096:] - X[4096:] @ coef_e
    r2_eigen = 1.0 - np.sum(err_e ** 2, axis=0) / np.sum(
        (te0[4096:] - te0[4096:].mean(axis=0)) ** 2, axis=0
    )
    coef_z = np.linalg.lstsq(X[:4096], tz0[:4096], rcond=None)[0]
    err_z = tz0[4096:] - X[4096:] @ coef_z
    r2_phys = 1.0 - np.sum(err_z ** 2, axis=0) / np.sum(
        (tz0[4096:] - tz0[4096:].mean(axis=0)) ** 2, axis=0
    )
    tH0, _ = mlp.forward(tx0)
    tH1, _ = mlp.forward(tx1)
    tH2, _ = mlp.forward(tx2)
    ck_val, _, _, _ = ck_loss_grad(tH0, tH1, tH2)
    kurt = float(np.mean(np.mean(feat ** 4, axis=0) - 3.0))
    return dict(
        r2_eigen=r2_eigen.tolist(),
        r2_phys=r2_phys.tolist(),
        mean_slow=float(np.mean(r2_eigen[:2])),
        mean_fast=float(np.mean(r2_eigen[2:])),
        mean_phys=float(np.mean(r2_phys)),
        ck_defect=float(ck_val),
        excess_kurtosis=kurt,
    )


def pretrain_true_inverse(rhos, seed=0, pre_steps=400, batch_size=1024):
    rng = np.random.default_rng(seed + 17000)
    _, z0, x0, _, _ = sample_coupled_4d_triples(16384, rhos, rng)
    m = len(rhos)
    mlp = GeluMLP(m, 64, m, seed=seed)
    for step in range(pre_steps):
        idx = rng.integers(0, len(x0), size=batch_size)
        pred, cache = mlp.forward(x0[idx])
        diff = (pred - z0[idx]) * (2.0 / batch_size)
        grads = mlp.backward(diff, cache)
        lr = 8e-3 * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * step / pre_steps)))
        mlp.adam_step(grads, lr=lr)
    mlp.m = {k: np.zeros_like(v) for k, v in mlp.params.items()}
    mlp.v = {k: np.zeros_like(v) for k, v in mlp.params.items()}
    mlp.t = 0
    return mlp


def train_online_4d(rhos, mode, from_true=False, seed=0, steps=1500, batch_size=1024, ck_weight=15.0):
    rng = np.random.default_rng(seed + (31000 if not from_true else 51000))
    if from_true:
        mlp = pretrain_true_inverse(rhos, seed=seed)
        init_m = eval_4d_mlp(mlp, rhos, np.random.default_rng(seed + 21000))
        lr = 3e-3
    else:
        mlp = GeluMLP(len(rhos), 64, len(rhos), seed=seed)
        init_m = None
        lr = 5e-3

    m = len(rhos)
    t_grid = np.linspace(0.3, 2.6, 8)
    w_grid = np.exp(-0.25 * t_grid * t_grid)
    w_grid /= np.sum(w_grid)
    tre = np.exp(-0.5 * t_grid[:, None] ** 2) * np.ones((1, 32))

    reg_weight = 15.0
    sr_weight = 40.0

    for step in range(steps):
        _, _, x0, x1, x2 = sample_coupled_4d_triples(batch_size, rhos, rng)
        H0, c0 = mlp.forward(x0)
        H1, c1 = mlp.forward(x1)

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
            H2, c2 = mlp.forward(x2)
            ramp = 1.0 if from_true else min(1.0, (step + 1) / 200.0)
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

    final_m = eval_4d_mlp(mlp, rhos, np.random.default_rng(seed + (45000 if not from_true else 65000)))
    res = dict(seed=seed, method=mode, from_true=from_true, **final_m)
    if init_m is not None:
        res["init_fast"] = init_m["mean_fast"]
        res["init_phys"] = init_m["mean_phys"]
    return res


def main():
    rhos = [0.93, 0.88, 0.45, 0.40]
    labels = {
        "vicreg": "Whitening (\\VICReg)",
        "sigreg_gaussian": "Gaussian \\SIGReg",
        "ck_sigreg": "\\textbf{CK-\\SIGReg (ours)}",
    }

    print(f"=== 4D Nonlinear Online (Fresh-Batch) Random-Init (rhos={rhos}, 5 seeds) ===", flush=True)
    rand_rows = []
    tex_lines = []
    for mode in ("vicreg", "sigreg_gaussian", "ck_sigreg"):
        samples = [train_online_4d(rhos, mode, from_true=False, seed=s, steps=1500) for s in range(5)]
        rand_rows.extend(samples)
        ms = float(np.median([r["mean_slow"] for r in samples]))
        mf = float(np.median([r["mean_fast"] for r in samples]))
        lo_f = float(min([r["mean_fast"] for r in samples]))
        hi_f = float(max([r["mean_fast"] for r in samples]))
        mp = float(np.median([r["mean_phys"] for r in samples]))
        ck = float(np.median([r["ck_defect"] for r in samples]))
        print(
            f"  [RAND] {mode:15s} | slow={ms:.4f} | fast_med={mf:.4f} [{lo_f:.4f}, {hi_f:.4f}] "
            f"| phys_all4={mp:.4f} | CK={ck:+.4f}",
            flush=True,
        )
        if mode == "ck_sigreg":
            tex_lines.append(
                f"Online random init & {labels[mode]} & {ms:.4f} & \\textbf{{{mf:.4f}}} & {lo_f:.4f} & {hi_f:.4f} & \\textbf{{{mp:.4f}}} & {ck:.4f} \\\\"
            )
        else:
            tex_lines.append(
                f"Online random init & {labels[mode]} & {ms:.4f} & {mf:.4f} & {lo_f:.4f} & {hi_f:.4f} & {mp:.4f} & {ck:.4f} \\\\"
            )

    tex_lines.append("\\midrule")
    print(f"=== 4D Nonlinear Online True-Inverse Stability (rhos={rhos}, 5 seeds) ===", flush=True)
    stab_rows = []
    for mode in ("vicreg", "sigreg_gaussian", "ck_sigreg"):
        samples = [train_online_4d(rhos, mode, from_true=True, seed=s, steps=1200) for s in range(5)]
        stab_rows.extend(samples)
        ms = float(np.median([r["mean_slow"] for r in samples]))
        mf = float(np.median([r["mean_fast"] for r in samples]))
        lo_f = float(min([r["mean_fast"] for r in samples]))
        hi_f = float(max([r["mean_fast"] for r in samples]))
        mp = float(np.median([r["mean_phys"] for r in samples]))
        ck = float(np.median([r["ck_defect"] for r in samples]))
        print(
            f"  [TRUE] {mode:15s} | slow={ms:.4f} | fast_med={mf:.4f} [{lo_f:.4f}, {hi_f:.4f}] "
            f"| phys_all4={mp:.4f} | CK={ck:+.4f}",
            flush=True,
        )
        if mode == "ck_sigreg":
            tex_lines.append(
                f"From true inverse & {labels[mode]} & {ms:.4f} & \\textbf{{{mf:.4f}}} & {lo_f:.4f} & {hi_f:.4f} & \\textbf{{{mp:.4f}}} & {ck:.4f} \\\\"
            )
        else:
            tex_lines.append(
                f"From true inverse & {labels[mode]} & {ms:.4f} & {mf:.4f} & {lo_f:.4f} & {hi_f:.4f} & {mp:.4f} & {ck:.4f} \\\\"
            )
    tex_lines.append("\\bottomrule")

    out = {"online_random_init": rand_rows, "online_from_true_inverse": stab_rows}
    (REPO_ROOT / "results" / "ck_nonlinear_4d_online.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    (REPO_ROOT / "paper" / "ck_nonlinear_4d_online.tex").write_text("\n".join(tex_lines) + "\n")
    print("Saved results/ck_nonlinear_4d_online.json and paper/ck_nonlinear_4d_online.tex.", flush=True)


if __name__ == "__main__":
    main()
