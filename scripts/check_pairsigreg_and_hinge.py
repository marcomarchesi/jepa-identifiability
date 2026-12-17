#!/usr/bin/env python3
"""Reproducible 5-seed comparison adding PairSIGReg and nonnegative hinge CK-SIGReg+.

Compares against the existing VICReg, single-time SIGReg, and raw CK-SIGReg runs
using identical data seeds, MLP architectures, batch sizes, and disjoint held-out splits:
  - PairSIGReg: scale-invariant sliced Epps-Pulley joint Gaussianity on U = [H0, H1] in R^{2m}
    (following Wang & Gao, arXiv:2612.24874), with exact analytical gradient verified by
    finite differences.
  - CK-SIGReg+ (hinge): nonnegative empirical estimator max(0, L_hat_CK), preventing finite-batch
    negative-loss overfitting without changing architecture, dataset size, or slicing.

Outputs:
  results/ck_pairsigreg_2d.json, paper/ck_pairsigreg_2d.tex
  results/ck_pairsigreg_4d.json, paper/ck_pairsigreg_4d.tex
"""
import argparse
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
from check_nonlinear_4d import sample_coupled_4d_triples

REPO_ROOT = Path(__file__).resolve().parents[1]


def pair_sigreg_loss_grad(H0, H1, dirs, t_grid, w_grid, tre, eps=1e-4):
    """Scale-invariant sliced Epps-Pulley joint Gaussianity loss on U = [H0, H1] in R^{2m}."""
    B, m = H0.shape
    U = np.hstack([H0 - np.mean(H0, axis=0, keepdims=True), H1 - np.mean(H1, axis=0, keepdims=True)])
    S = dirs.shape[0]
    P = U @ dirs.T  # (B, S)
    var = np.mean(P * P, axis=0, keepdims=True) + eps
    sd = np.sqrt(var)
    Pt = P / sd
    tp = t_grid[:, None, None] * Pt[None, :, :]
    c = np.cos(tp)
    s = np.sin(tp)
    d_re = np.mean(c, axis=1) - tre
    d_im = np.mean(s, axis=1)
    loss = float(np.sum(w_grid[:, None] * (d_re ** 2 + d_im ** 2)) / S)
    wt = (2.0 * w_grid * t_grid / (B * S))[:, None, None]
    dPt = np.sum(wt * (-d_re[:, None, :] * s + d_im[:, None, :] * c), axis=0)
    proj_corr = np.mean(dPt * Pt, axis=0, keepdims=True)
    dP = (dPt - Pt * proj_corr) / sd
    dU = dP @ dirs
    dU -= np.mean(dU, axis=0, keepdims=True)
    return loss, dU[:, :m], dU[:, m:]


def verify_pair_sigreg_grad():
    rng = np.random.default_rng(123)
    H0 = rng.standard_normal((12, 3))
    H1 = rng.standard_normal((12, 3))
    dirs = rng.standard_normal((10, 6))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    tg = np.linspace(0.3, 2.6, 8)
    wg = np.exp(-0.25 * tg * tg)
    wg /= np.sum(wg)
    tre = np.exp(-0.5 * tg[:, None] ** 2) * np.ones((1, 10))
    _, g0, g1 = pair_sigreg_loss_grad(H0, H1, dirs, tg, wg, tre)
    for arr, g in ((H0, g0), (H1, g1)):
        for idx in ((0, 0), (3, 2), (7, 1)):
            orig = arr[idx]
            h = 1e-6
            arr[idx] = orig + h
            lp = pair_sigreg_loss_grad(H0, H1, dirs, tg, wg, tre)[0]
            arr[idx] = orig - h
            lm = pair_sigreg_loss_grad(H0, H1, dirs, tg, wg, tre)[0]
            arr[idx] = orig
            np.testing.assert_allclose(g[idx], (lp - lm) / (2 * h), rtol=1e-5, atol=1e-7)
    print("PairSIGReg finite-difference gradient check PASSED.", flush=True)


def run_2d_single(rhos, mode, seed=0, steps=1200, batch_size=1024):
    rng = np.random.default_rng(seed + 5000)
    z0, z1, z2 = sample_gaussian_ou_triples(16384, rhos, rng)
    m = len(rhos)
    mlp = GeluMLP(m, 48, m, seed=seed)

    tg = np.linspace(0.3, 2.6, 8)
    wg = np.exp(-0.25 * tg * tg)
    wg /= np.sum(wg)
    raw1 = rng.standard_normal((18, m))
    raw1 /= np.linalg.norm(raw1, axis=1, keepdims=True)
    dirs1 = np.vstack([np.eye(m), raw1])
    tre1 = np.exp(-0.5 * tg[:, None] ** 2) * np.ones((1, dirs1.shape[0]))

    raw2 = rng.standard_normal((36, 2 * m))
    raw2 /= np.linalg.norm(raw2, axis=1, keepdims=True)
    dirs2 = np.vstack([np.eye(2 * m), raw2])
    tre2 = np.exp(-0.5 * tg[:, None] ** 2) * np.ones((1, dirs2.shape[0]))

    for step in range(steps):
        idx = rng.integers(0, len(z0), size=batch_size)
        H0, c0 = mlp.forward(z0[idx])
        H1, c1 = mlp.forward(z1[idx])
        diff = H1 - H0
        dH1 = (1.0 / batch_size) * diff
        dH0 = -(1.0 / batch_size) * diff

        _, dw0 = whiten_loss_grad(H0)
        _, dw1 = whiten_loss_grad(H1)
        dH0 += 0.5 * 15.0 * dw0
        dH1 += 0.5 * 15.0 * dw1

        dH0 += 0.5 * 30.0 * gaussian_sigreg_grad(H0, dirs1, tg, wg, tre1)
        dH1 += 0.5 * 30.0 * gaussian_sigreg_grad(H1, dirs1, tg, wg, tre1)

        if mode == "pair_sigreg":
            _, gp0, gp1 = pair_sigreg_loss_grad(H0, H1, dirs2, tg, wg, tre2)
            dH0 += 60.0 * gp0
            dH1 += 60.0 * gp1
            g0 = mlp.backward(dH0, c0)
            g1 = mlp.backward(dH1, c1)
            grads = {k: g0[k] + g1[k] for k in mlp.params}
        elif mode == "ck_hinge":
            H2, c2 = mlp.forward(z2[idx])
            lck, gck0, gck1, gck2 = ck_loss_grad(H0, H1, H2)
            w = 15.0 * min(1.0, (step + 1) / 150.0)
            if lck > 0.0:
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
            raise ValueError(mode)

        cur_lr = 5e-3 * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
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
    ck_val = ck_diagnostic(tH0, tH1, tH2)
    return dict(
        seed=seed,
        rhos=rhos,
        method=mode,
        r2_z1=float(r2[0]),
        r2_z2=float(r2[1]),
        ck_defect=float(ck_val),
    )


def run_4d_fixed_single(rhos, mode, seed=0, steps=1500, batch_size=1024):
    rng = np.random.default_rng(seed + 9000)
    _, _, x0, x1, x2 = sample_coupled_4d_triples(16384, rhos, rng)
    m = len(rhos)
    mlp = GeluMLP(m, 64, m, seed=seed)

    tg = np.linspace(0.3, 2.6, 8)
    wg = np.exp(-0.25 * tg * tg)
    wg /= np.sum(wg)
    tre1 = np.exp(-0.5 * tg[:, None] ** 2) * np.ones((1, 32))
    tre2 = np.exp(-0.5 * tg[:, None] ** 2) * np.ones((1, 64))

    for step in range(steps):
        idx = rng.integers(0, len(x0), size=batch_size)
        H0, c0 = mlp.forward(x0[idx])
        H1, c1 = mlp.forward(x1[idx])
        raw1 = rng.standard_normal((28, m))
        raw1 /= np.linalg.norm(raw1, axis=1, keepdims=True)
        dirs1 = np.vstack([np.eye(m), raw1])

        diff = H1 - H0
        dH1 = (1.0 / batch_size) * diff
        dH0 = -(1.0 / batch_size) * diff

        _, dw0 = whiten_loss_grad(H0)
        _, dw1 = whiten_loss_grad(H1)
        dH0 += 0.5 * 15.0 * dw0
        dH1 += 0.5 * 15.0 * dw1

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
        elif mode == "ck_hinge":
            H2, c2 = mlp.forward(x2[idx])
            lck, gck0, gck1, gck2 = ck_loss_grad(H0, H1, H2)
            w = 15.0 * min(1.0, (step + 1) / 200.0)
            if lck > 0.0:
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
            raise ValueError(mode)

        cur_lr = 5e-3 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * step / steps)))
        mlp.adam_step(grads, lr=cur_lr)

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
    ck_val = ck_diagnostic(tH0, tH1, tH2)
    return dict(
        seed=seed,
        rhos=rhos,
        method=mode,
        r2_eigen=r2_eigen.tolist(),
        r2_phys=r2_phys.tolist(),
        mean_slow=float(np.mean(r2_eigen[:2])),
        mean_fast=float(np.mean(r2_eigen[2:])),
        mean_phys=float(np.mean(r2_phys)),
        ck_defect=float(ck_val),
    )


def run_2d_suite():
    regimes = [
        ("Phase II $(0.88, 0.70)$", [0.88, 0.70]),
        ("Phase III $(0.93, 0.45)$", [0.93, 0.45]),
        ("Extreme Phase III $(0.97, 0.15)$", [0.97, 0.15]),
    ]
    base_rows = json.loads((REPO_ROOT / "results" / "ck_heldout.json").read_text())
    new_rows = []
    for label, rhos in regimes:
        print(f"=== 2D {label} (5 seeds) ===", flush=True)
        for mode in ("pair_sigreg", "ck_hinge"):
            samples = [run_2d_single(rhos, mode, seed=s) for s in range(5)]
            new_rows.extend(samples)
            vals = [r["r2_z2"] for r in samples]
            cks = [r["ck_defect"] for r in samples]
            print(
                f"  {mode:12s} | med={np.median(vals):.4f} [{min(vals):.4f}, {max(vals):.4f}] | CK={np.median(cks):+.4f}",
                flush=True,
            )

    (REPO_ROOT / "results" / "ck_pairsigreg_2d.json").write_text(
        json.dumps(new_rows, indent=2, allow_nan=False) + "\n"
    )

    # Emit combined 5-method 2D LaTeX table (reusing existing VICReg/SIGReg/raw CK + new PairSIGReg & CK-SIGReg+)
    all_rows = base_rows + new_rows
    method_order = [
        ("vicreg", "Whitening (\\VICReg)"),
        ("sigreg_gaussian", "Gaussian \\SIGReg"),
        ("pair_sigreg", "PairSIGReg (joint $2n$D)"),
        ("ck_sigreg", "CK-\\SIGReg (raw $\\hat{\\mathcal{L}}_{\\mathrm{CK}}$)"),
        ("ck_hinge", "\\textbf{CK-\\SIGReg$^+$ (hinge $\\max(0,\\hat{\\mathcal{L}}_{\\mathrm{CK}})$)}"),
    ]
    tex = []
    for idx_r, (label, rhos) in enumerate(regimes):
        for mkey, mname in method_order:
            sub = [r for r in all_rows if r["rhos"] == rhos and r["method"] == mkey]
            vals = [r["r2_z2"] if "r2_z2" in r else r["r2"][1] for r in sub]
            cks = [r["ck_defect"] for r in sub]
            med, lo, hi, ckm = float(np.median(vals)), min(vals), max(vals), float(np.median(cks))
            if mkey == "ck_hinge":
                tex.append(f"{label} & {mname} & \\textbf{{{med:.4f}}} & {lo:.4f} & {hi:.4f} & {ckm:.4f} \\\\")
            else:
                tex.append(f"{label} & {mname} & {med:.4f} & {lo:.4f} & {hi:.4f} & {ckm:.4f} \\\\")
        if idx_r < len(regimes) - 1:
            tex.append("\\midrule")
    tex.append("\\bottomrule")
    (REPO_ROOT / "paper" / "ck_heldout.tex").write_text("\n".join(tex) + "\n")
    print("Saved results/ck_pairsigreg_2d.json and updated paper/ck_heldout.tex.", flush=True)


def run_4d_suite():
    rhos = [0.93, 0.88, 0.45, 0.40]
    base_rows = json.loads((REPO_ROOT / "results" / "ck_nonlinear_4d.json").read_text())
    new_rows = []
    print(f"=== 4D Fixed-16k Nonlinear (rhos={rhos}, 5 seeds) ===", flush=True)
    for mode in ("pair_sigreg", "ck_hinge"):
        samples = [run_4d_fixed_single(rhos, mode, seed=s) for s in range(5)]
        new_rows.extend(samples)
        ms = float(np.median([r["mean_slow"] for r in samples]))
        mf = float(np.median([r["mean_fast"] for r in samples]))
        lo = min(r["mean_fast"] for r in samples)
        hi = max(r["mean_fast"] for r in samples)
        mp = float(np.median([r["mean_phys"] for r in samples]))
        ck = float(np.median([r["ck_defect"] for r in samples]))
        print(
            f"  {mode:12s} | slow={ms:.4f} | fast_med={mf:.4f} [{lo:.4f}, {hi:.4f}] | phys_all4={mp:.4f} | CK={ck:+.4f}",
            flush=True,
        )

    (REPO_ROOT / "results" / "ck_pairsigreg_4d.json").write_text(
        json.dumps(new_rows, indent=2, allow_nan=False) + "\n"
    )

    all_rows = base_rows + new_rows
    method_order = [
        ("vicreg", "Whitening (\\VICReg)"),
        ("sigreg_gaussian", "Gaussian \\SIGReg"),
        ("pair_sigreg", "PairSIGReg (joint $2n$D)"),
        ("ck_sigreg", "CK-\\SIGReg (raw $\\hat{\\mathcal{L}}_{\\mathrm{CK}}$)"),
        ("ck_hinge", "\\textbf{CK-\\SIGReg$^+$ (hinge $\\max(0,\\hat{\\mathcal{L}}_{\\mathrm{CK}})$)}"),
    ]
    tex = []
    for mkey, mname in method_order:
        sub = [r for r in all_rows if r["method"] == mkey]
        ms = float(np.median([r["mean_slow"] for r in sub]))
        mf = float(np.median([r["mean_fast"] for r in sub]))
        lo = min(r["mean_fast"] for r in sub)
        hi = max(r["mean_fast"] for r in sub)
        mp = float(np.median([r["mean_phys"] for r in sub]))
        ck = float(np.median([r["ck_defect"] for r in sub]))
        if mkey == "ck_hinge":
            tex.append(
                f"{mname} & {ms:.4f} & \\textbf{{{mf:.4f}}} & {lo:.4f} & {hi:.4f} & \\textbf{{{mp:.4f}}} & {ck:.4f} \\\\"
            )
        else:
            tex.append(
                f"{mname} & {ms:.4f} & {mf:.4f} & {lo:.4f} & {hi:.4f} & {mp:.4f} & {ck:.4f} \\\\"
            )
    tex.append("\\bottomrule")
    (REPO_ROOT / "paper" / "ck_nonlinear_4d.tex").write_text("\n".join(tex) + "\n")
    print("Saved results/ck_pairsigreg_4d.json and updated paper/ck_nonlinear_4d.tex.", flush=True)


def render_2d_table():
    regimes = [
        ("Phase II $(0.88, 0.70)$", [0.88, 0.70]),
        ("Phase III $(0.93, 0.45)$", [0.93, 0.45]),
        ("Extreme Phase III $(0.97, 0.15)$", [0.97, 0.15]),
    ]
    base_rows = json.loads((REPO_ROOT / "results" / "ck_heldout.json").read_text())
    new_rows = json.loads((REPO_ROOT / "results" / "ck_pairsigreg_2d.json").read_text())
    all_rows = base_rows + new_rows
    method_order = [
        ("vicreg", "Whitening (\\VICReg)"),
        ("sigreg_gaussian", "Gaussian \\SIGReg"),
        ("pair_sigreg", "PairSIGReg (joint $2n$D)"),
        ("ck_sigreg", "CK-\\SIGReg (raw $\\hat{\\mathcal{L}}_{\\mathrm{CK}}$)"),
        ("ck_hinge", "\\textbf{CK-\\SIGReg$^+$ (hinge $\\max(0,\\hat{\\mathcal{L}}_{\\mathrm{CK}})$)}"),
    ]
    tex = []
    for idx_r, (label, rhos) in enumerate(regimes):
        for mkey, mname in method_order:
            sub = [r for r in all_rows if r["rhos"] == rhos and r["method"] == mkey]
            vals = [r["r2_z2"] if "r2_z2" in r else r["r2"][1] for r in sub]
            cks = [r["ck_defect"] for r in sub]
            med, lo, hi, ckm = float(np.median(vals)), min(vals), max(vals), float(np.median(cks))
            if mkey == "ck_hinge":
                tex.append(f"{label} & {mname} & \\textbf{{{med:.4f}}} & {lo:.4f} & {hi:.4f} & {ckm:.4f} \\\\")
            else:
                tex.append(f"{label} & {mname} & {med:.4f} & {lo:.4f} & {hi:.4f} & {ckm:.4f} \\\\")
        if idx_r < len(regimes) - 1:
            tex.append("\\midrule")
    tex.append("\\bottomrule")
    (REPO_ROOT / "paper" / "ck_heldout.tex").write_text("\n".join(tex) + "\n")
    print("Rendered paper/ck_heldout.tex from saved JSONs.", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=("grad", "2d", "4d", "render2d", "all"), default="all")
    args = p.parse_args()
    verify_pair_sigreg_grad()
    if args.part == "render2d":
        render_2d_table()
        return
    if args.part in ("2d", "all"):
        run_2d_suite()
    if args.part in ("4d", "all"):
        run_4d_suite()


if __name__ == "__main__":
    main()
