#!/usr/bin/env python3
"""Pre-registered out-of-sample validation of hinge CK-SIGReg+ on unseen regimes and unseen seeds (100..104).

Because hinge CK-SIGReg+ was introduced after inspecting the original 5-seed (0..4) 2D and 4D runs,
this script evaluates ALL FIVE methods (VICReg, SIGReg, PairSIGReg, raw CK-SIGReg, hinge CK-SIGReg+)
with ZERO hyperparameter changes on:
  1. Unseen 2D regime (0.95, 0.25) on fresh seeds 100..104 (fixed 16,384 triples)
  2. Unseen 4D coupled nonlinear regime [0.95, 0.85, 0.35, 0.25] with brand-new orthogonal mixing
     matrices Q_OOS, R_OOS and a distinct nonlinear observation warp on fresh seeds 100..104
     (fixed 16,384 triples, exact same width-64 MLP, 32 S^3 slices, lr, and penalty weights).

Writes results/ck_oos_validation.json and paper/ck_oos_validation.tex.
"""
import json
import math
from pathlib import Path
import numpy as np

from check_ck_sigreg import (
    GeluMLP,
    sample_gaussian_ou_triples,
    whiten_loss_grad,
    gaussian_sigreg_grad,
    ck_loss_grad,
    ck_diagnostic,
)
from check_nonlinear_4d import make_fixed_orth
from check_pairsigreg_and_hinge import pair_sigreg_loss_grad

REPO_ROOT = Path(__file__).resolve().parents[1]

Q_OOS = make_fixed_orth(4, 991001)
R_OOS = make_fixed_orth(4, 991002)


def nonlinear_obs_oos(z: np.ndarray) -> np.ndarray:
    """Distinct smooth globally invertible diffeomorphism g_oos: R^4 -> R^4."""
    u = z.copy()
    u[:, 1] = u[:, 1] - 0.50 * np.tanh(1.1 * u[:, 0])
    u[:, 2] = u[:, 2] + 0.50 * np.tanh(u[:, 0] - 0.8 * u[:, 1])
    u[:, 3] = u[:, 3] - 0.50 * np.tanh(0.8 * u[:, 1] + u[:, 2])
    y = u @ R_OOS.T
    return y + 0.20 * np.arcsinh(y)


def sample_oos_4d_triples(N: int, rhos: list[float], rng: np.random.Generator):
    d = len(rhos)
    r = np.array(rhos)[None, :]
    s = np.sqrt(1.0 - r * r)
    e0 = rng.standard_normal((N, d))
    e1 = r * e0 + s * rng.standard_normal((N, d))
    e2 = r * e1 + s * rng.standard_normal((N, d))
    z0 = e0 @ Q_OOS.T
    z1 = e1 @ Q_OOS.T
    z2 = e2 @ Q_OOS.T
    return e0, z0, nonlinear_obs_oos(z0), nonlinear_obs_oos(z1), nonlinear_obs_oos(z2)


def run_2d_oos(rhos, mode, seed):
    rng = np.random.default_rng(seed + 5000)
    z0, z1, z2 = sample_gaussian_ou_triples(16384, rhos, rng)
    m = 2
    mlp = GeluMLP(m, 48, m, seed=seed)
    tg = np.linspace(0.3, 2.6, 8)
    wg = np.exp(-0.25 * tg * tg)
    wg /= np.sum(wg)
    raw1 = rng.standard_normal((18, m))
    raw1 /= np.linalg.norm(raw1, axis=1, keepdims=True)
    dirs1 = np.vstack([np.eye(m), raw1])
    tre1 = np.exp(-0.5 * tg[:, None] ** 2) * np.ones((1, 20))
    raw2 = rng.standard_normal((36, 2 * m))
    raw2 /= np.linalg.norm(raw2, axis=1, keepdims=True)
    dirs2 = np.vstack([np.eye(2 * m), raw2])
    tre2 = np.exp(-0.5 * tg[:, None] ** 2) * np.ones((1, 40))

    for step in range(1200):
        idx = rng.integers(0, len(z0), size=1024)
        H0, c0 = mlp.forward(z0[idx])
        H1, c1 = mlp.forward(z1[idx])
        diff = H1 - H0
        dH1 = diff / 1024.0
        dH0 = -diff / 1024.0
        _, dw0 = whiten_loss_grad(H0)
        _, dw1 = whiten_loss_grad(H1)
        dH0 += 0.5 * 15.0 * dw0
        dH1 += 0.5 * 15.0 * dw1

        if mode in ("sigreg_gaussian", "pair_sigreg", "ck_sigreg", "ck_hinge"):
            dH0 += 0.5 * 30.0 * gaussian_sigreg_grad(H0, dirs1, tg, wg, tre1)
            dH1 += 0.5 * 30.0 * gaussian_sigreg_grad(H1, dirs1, tg, wg, tre1)

        if mode == "pair_sigreg":
            _, gp0, gp1 = pair_sigreg_loss_grad(H0, H1, dirs2, tg, wg, tre2)
            dH0 += 60.0 * gp0
            dH1 += 60.0 * gp1
            g0 = mlp.backward(dH0, c0)
            g1 = mlp.backward(dH1, c1)
            grads = {k: g0[k] + g1[k] for k in mlp.params}
        elif mode in ("ck_sigreg", "ck_hinge"):
            H2, c2 = mlp.forward(z2[idx])
            lck, gck0, gck1, gck2 = ck_loss_grad(H0, H1, H2)
            w = 15.0 * min(1.0, (step + 1) / 150.0)
            if mode == "ck_sigreg" or lck > 0.0:
                dH0 += w * gck0
                dH1 += w * gck1
                dH2 = w * gck2
                g0 = mlp.backward(dH0, c0)
                g1 = mlp.backward(dH1, c1)
                g2 = mlp.backward(dH2, c2)
                grads = {k: g0[k] + g1[k] + g2[k] for k in mlp.params}
            else:
                g0 = mlp.backward(dH0, c0)
                g1 = mlp.backward(dH1, c1)
                grads = {k: g0[k] + g1[k] for k in mlp.params}
        else:
            g0 = mlp.backward(dH0, c0)
            g1 = mlp.backward(dH1, c1)
            grads = {k: g0[k] + g1[k] for k in mlp.params}

        cur_lr = 5e-3 * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * step / 1200)))
        mlp.adam_step(grads, lr=cur_lr)

    tz0, tz1, tz2 = sample_gaussian_ou_triples(8192, rhos, rng)
    feat, _ = mlp.forward(tz0)
    X = np.column_stack([feat, np.ones(len(feat))])
    coef = np.linalg.lstsq(X[:4096], tz0[:4096], rcond=None)[0]
    err = tz0[4096:] - X[4096:] @ coef
    r2 = 1.0 - np.sum(err ** 2, axis=0) / np.sum(
        (tz0[4096:] - tz0[4096:].mean(axis=0)) ** 2, axis=0
    )
    tH0, _ = mlp.forward(tz0)
    tH1, _ = mlp.forward(tz1)
    tH2, _ = mlp.forward(tz2)
    return dict(
        seed=seed,
        rhos=rhos,
        method=mode,
        r2_z1=float(r2[0]),
        r2_z2=float(r2[1]),
        ck_defect=float(ck_diagnostic(tH0, tH1, tH2)),
    )


def run_4d_oos(rhos, mode, seed):
    rng = np.random.default_rng(seed + 9000)
    _, _, x0, x1, x2 = sample_oos_4d_triples(16384, rhos, rng)
    m = 4
    mlp = GeluMLP(m, 64, m, seed=seed)
    tg = np.linspace(0.3, 2.6, 8)
    wg = np.exp(-0.25 * tg * tg)
    wg /= np.sum(wg)
    tre1 = np.exp(-0.5 * tg[:, None] ** 2) * np.ones((1, 32))
    tre2 = np.exp(-0.5 * tg[:, None] ** 2) * np.ones((1, 64))

    for step in range(1500):
        idx = rng.integers(0, len(x0), size=1024)
        H0, c0 = mlp.forward(x0[idx])
        H1, c1 = mlp.forward(x1[idx])
        raw1 = rng.standard_normal((28, m))
        raw1 /= np.linalg.norm(raw1, axis=1, keepdims=True)
        dirs1 = np.vstack([np.eye(m), raw1])

        diff = H1 - H0
        dH1 = diff / 1024.0
        dH0 = -diff / 1024.0
        _, dw0 = whiten_loss_grad(H0)
        _, dw1 = whiten_loss_grad(H1)
        dH0 += 0.5 * 15.0 * dw0
        dH1 += 0.5 * 15.0 * dw1

        if mode in ("sigreg_gaussian", "pair_sigreg", "ck_sigreg", "ck_hinge"):
            dH0 += 0.5 * 40.0 * gaussian_sigreg_grad(H0, dirs1, tg, wg, tre1)
            dH1 += 0.5 * 40.0 * gaussian_sigreg_grad(H1, dirs1, tg, wg, tre1)

        if mode == "pair_sigreg":
            raw2 = rng.standard_normal((56, 2 * m))
            raw2 /= np.linalg.norm(raw2, axis=1, keepdims=True)
            dirs2 = np.vstack([np.eye(2 * m), raw2])
            _, gp0, gp1 = pair_sigreg_loss_grad(H0, H1, dirs2, tg, wg, tre2)
            dH0 += 80.0 * gp0
            dH1 += 80.0 * gp1
            g0 = mlp.backward(dH0, c0)
            g1 = mlp.backward(dH1, c1)
            grads = {k: g0[k] + g1[k] for k in mlp.params}
        elif mode in ("ck_sigreg", "ck_hinge"):
            H2, c2 = mlp.forward(x2[idx])
            lck, gck0, gck1, gck2 = ck_loss_grad(H0, H1, H2)
            w = 15.0 * min(1.0, (step + 1) / 200.0)
            if mode == "ck_sigreg" or lck > 0.0:
                dH0 += w * gck0
                dH1 += w * gck1
                dH2 = w * gck2
                g0 = mlp.backward(dH0, c0)
                g1 = mlp.backward(dH1, c1)
                g2 = mlp.backward(dH2, c2)
                grads = {k: g0[k] + g1[k] + g2[k] for k in mlp.params}
            else:
                g0 = mlp.backward(dH0, c0)
                g1 = mlp.backward(dH1, c1)
                grads = {k: g0[k] + g1[k] for k in mlp.params}
        else:
            g0 = mlp.backward(dH0, c0)
            g1 = mlp.backward(dH1, c1)
            grads = {k: g0[k] + g1[k] for k in mlp.params}

        cur_lr = 5e-3 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / 1500)))
        mlp.adam_step(grads, lr=cur_lr)

    te0, tz0, tx0, tx1, tx2 = sample_oos_4d_triples(8192, rhos, rng)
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
    return dict(
        seed=seed,
        rhos=rhos,
        method=mode,
        r2_eigen=r2_eigen.tolist(),
        r2_phys=r2_phys.tolist(),
        mean_slow=float(np.mean(r2_eigen[:2])),
        mean_fast=float(np.mean(r2_eigen[2:])),
        mean_phys=float(np.mean(r2_phys)),
        ck_defect=float(ck_diagnostic(tH0, tH1, tH2)),
    )


def main():
    seeds = [100, 101, 102, 103, 104]
    rhos_2d = [0.95, 0.25]
    rhos_4d = [0.95, 0.85, 0.35, 0.25]
    methods = [
        ("vicreg", "Whitening (\\VICReg)"),
        ("sigreg_gaussian", "Gaussian \\SIGReg"),
        ("pair_sigreg", "PairSIGReg (joint $2n$D)"),
        ("ck_sigreg", "CK-\\SIGReg (raw $\\hat{\\mathcal{L}}_{\\mathrm{CK}}$)"),
        ("ck_hinge", "\\textbf{CK-\\SIGReg$^+$ (hinge $\\max(0,\\hat{\\mathcal{L}}_{\\mathrm{CK}})$)}"),
    ]

    print(f"=== OOS 2D {rhos_2d} (unseen seeds {seeds}, fixed 16k) ===", flush=True)
    rows_2d = []
    tex = []
    for mkey, mname in methods:
        samples = [run_2d_oos(rhos_2d, mkey, s) for s in seeds]
        rows_2d.extend(samples)
        vals = [r["r2_z2"] for r in samples]
        cks = [r["ck_defect"] for r in samples]
        med, lo, hi, ckm = float(np.median(vals)), min(vals), max(vals), float(np.median(cks))
        print(f"  [OOS-2D] {mkey:15s} | med={med:.4f} [{lo:.4f}, {hi:.4f}] | CK={ckm:+.4f}", flush=True)
        if mkey == "ck_hinge":
            tex.append(f"OOS 2D $(0.95, 0.25)$ & {mname} & \\textbf{{{med:.4f}}} & {lo:.4f} & {hi:.4f} & {ckm:.4f} \\\\")
        else:
            tex.append(f"OOS 2D $(0.95, 0.25)$ & {mname} & {med:.4f} & {lo:.4f} & {hi:.4f} & {ckm:.4f} \\\\")

    tex.append("\\midrule")
    print(f"=== OOS 4D Nonlinear {rhos_4d} (unseen seeds {seeds}, fixed 16k) ===", flush=True)
    rows_4d = []
    for mkey, mname in methods:
        samples = [run_4d_oos(rhos_4d, mkey, s) for s in seeds]
        rows_4d.extend(samples)
        vals = [r["mean_fast"] for r in samples]
        phys = [r["mean_phys"] for r in samples]
        cks = [r["ck_defect"] for r in samples]
        med, lo, hi, pm, ckm = float(np.median(vals)), min(vals), max(vals), float(np.median(phys)), float(np.median(cks))
        print(
            f"  [OOS-4D] {mkey:15s} | fast_med={med:.4f} [{lo:.4f}, {hi:.4f}] | phys={pm:.4f} | CK={ckm:+.4f}",
            flush=True,
        )
        if mkey == "ck_hinge":
            tex.append(
                f"OOS 4D $(0.95,0.85,0.35,0.25)$ & {mname} & \\textbf{{{med:.4f}}} & {lo:.4f} & {hi:.4f} & {ckm:.4f} \\\\"
            )
        else:
            tex.append(
                f"OOS 4D $(0.95,0.85,0.35,0.25)$ & {mname} & {med:.4f} & {lo:.4f} & {hi:.4f} & {ckm:.4f} \\\\"
            )
    tex.append("\\bottomrule")

    out = {"seeds": seeds, "oos_2d": rows_2d, "oos_4d": rows_4d}
    (REPO_ROOT / "results" / "ck_oos_validation.json").write_text(
        json.dumps(out, indent=2, allow_nan=False) + "\n"
    )
    (REPO_ROOT / "paper" / "ck_oos_validation.tex").write_text("\n".join(tex) + "\n")
    print("Saved results/ck_oos_validation.json and paper/ck_oos_validation.tex.", flush=True)


if __name__ == "__main__":
    main()
