#!/usr/bin/env python3
"""Generate 4 crisp publication-grade figures (PDF + PNG) for the JEPA Identifiability paper."""
import json
import math
import os
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_PATH = os.path.join(REPO_ROOT, "results", "experiment_results.json")
FIG_DIR = os.path.join(REPO_ROOT, "paper", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.linewidth": 0.9,
    "figure.dpi": 200,
})

with open(RES_PATH) as f:
    RES = json.load(f)


def fig1_phase_diagram():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw={"wspace": 0.25})

    r1 = np.linspace(0.01, 0.999, 600)
    r_vic = r1**2
    r_sig = np.maximum(0.0, r1 * (2.0 * r1 - 1.0) / (2.0 - r1))
    r_leg = r1**3

    # --- Panel A: Gaussian OU Three-Phase Diagram (VICReg vs Full SIGReg) ---
    ax1.fill_between(r1, r_vic, r1, color="#d5f0e0", alpha=0.85, label=r"Phase I: Both succeed ($\rho_2 > \rho_1^2$)")
    ax1.fill_between(r1, r_sig, r_vic, color="#fff2cc", alpha=0.90, label=r"Phase II: Hessian nonpositive ($\rho_*(\rho_1) < \rho_2 < \rho_1^2$)")
    ax1.fill_between(r1, 0.0, r_sig, color="#f9d6d5", alpha=0.90, label=r"Phase III: Both fail ($\rho_2 < \rho_*(\rho_1)$)")
    ax1.fill_between(r1, r1, 1.0, color="#f2f2f2", alpha=0.9)

    ax1.plot(r1, r1, color="#666666", lw=1.0, ls="--")
    ax1.plot(r1, r_vic, color="#1f6f43", lw=2.2, label=r"Whitening boundary $\rho_2 = \rho_1^2$")
    ax1.plot(r1, r_sig, color="#b82525", lw=2.2, label=r"Hessian boundary $\rho_2 = \frac{\rho_1(2\rho_1-1)}{2-\rho_1}$")

    global_bound = np.maximum(0.0, 2*r_vic - r1)
    ax1.fill_between(r1, global_bound, r_vic, color="#bcdcf7")
    ax1.plot(r1, global_bound, color="#2167ac", lw=1.4, label="Global recovery on or above blue curve")

    # Overlay empirical MLP operating points from Exp 1!
    pts = [
        (0.90, 0.85, "P1", "#145a32", (-18, 6)),
        (0.88, 0.70, "P2", "#875716", (-12, -16)),
        (0.93, 0.45, "P3a", "#9b1c1c", (-12, -15)),
        (0.97, 0.15, "P3b", "#9b1c1c", (-28, 6)),
    ]
    for x, y, lbl, col, offset in pts:
        ax1.scatter([x], [y], s=48, color=col, edgecolor="white", linewidth=0.9, zorder=6)
        ax1.annotate(lbl, (x, y), xytext=offset, textcoords="offset points",
                     fontsize=8.5, fontweight="bold", color=col)

    ax1.text(0.16, 0.39, r"$\rho_2 > \rho_1$" + "\n(symmetric)", color="#777777", fontsize=8.8, ha="center")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel(r"Slow-mode persistence $\rho_1$")
    ax1.set_ylabel(r"Fast-mode persistence $\rho_2$")
    ax1.set_title(r"(a) Gaussian OU: global and local tests")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)
    ax1.grid(alpha=0.22, lw=0.6)

    # --- Panel B: Pearson Family Stability Regions (Gaussian vs Legendre vs Chebyshev) ---
    r_cheb = r1**4
    ax2.fill_between(r1, r_vic, r1, color="#e3f2fd", alpha=0.85)
    ax2.fill_between(r1, r_leg, r_vic, color="#c8e6c9", alpha=0.85,
                     label=r"Cubic–Quadratic gain ($\rho_1^3 < \rho_2 < \rho_1^2$)")
    ax2.fill_between(r1, r_cheb, r_leg, color="#e1bee7", alpha=0.55,
                     label=r"Quartic–Cubic gain ($\rho_1^4 < \rho_2 < \rho_1^3$)")
    ax2.fill_between(r1, r1, 1.0, color="#f2f2f2", alpha=0.9)

    ax2.plot(r1, r1, color="#666666", lw=1.0, ls="--")
    ax2.plot(r1, r_vic, color="#1565c0", lw=2.1, label=r"Gaussian OU / Gamma CIR ($\gamma = 2$: $\rho_1^2$)")
    ax2.plot(r1, r_leg, color="#2e7d32", lw=2.1, label=r"Uniform / Legendre ($\gamma = 3$: $\rho_1^3$)")
    ax2.plot(r1, r_cheb, color="#6a1b9a", lw=2.1, label=r"Arcsine / Chebyshev-I ($\gamma = 4$: $\rho_1^4$)")

    # Empirical cubic-vs-quadratic point (0.88, 0.71)
    ax2.scatter([0.88], [0.71], s=54, color="#1b5e20", edgecolor="white", linewidth=0.9, zorder=6)
    ax2.annotate("Exp 2\n(0.88, 0.71)", (0.88, 0.71), xytext=(-68, -26), textcoords="offset points",
                 fontsize=8.0, fontweight="bold", color="#1b5e20",
                 arrowprops=dict(arrowstyle="->", color="#1b5e20", lw=0.9))

    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel(r"Slow-mode persistence $\rho_1$")
    ax2.set_ylabel(r"Fast-mode persistence $\rho_2$")
    ax2.set_title(r"(b) Pearson Diffusion Spectral-Gap Hierarchy ($\rho_2 > \rho_1^\gamma$)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.6)
    ax2.grid(alpha=0.22, lw=0.6)


    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig1_phase_diagram.{ext}"), bbox_inches="tight")
    plt.close(fig)


def fig2_mlp_regimes():
    e1 = RES["exp1_gaussian_phases"]
    e2 = RES["exp2_cubic_vs_quad_sharp"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.24})

    # Panel A: Fast-mode linear probe R^2(z2) across the 3 phases + Action Fix
    labels = [
        "Phase I\n(0.90, 0.85)",
        "Phase II\n(0.88, 0.70)",
        "Phase III\n(0.97, 0.15)",
        "Extreme\n(0.97, 0.00)",
    ]
    x = np.arange(len(labels))
    w = 0.22

    vic_vals = [
        e1["phase1_both_succeed"]["vicreg"]["r2_z2"],
        e1["phase2_sigreg_wins"]["vicreg"]["r2_z2"],
        e1["phase3_both_fail"]["vicreg"]["r2_z2"],
        0.000,
    ]
    sig_vals = [
        e1["phase1_both_succeed"]["sigreg_gaussian"]["r2_z2"],
        e1["phase2_sigreg_wins"]["sigreg_gaussian"]["r2_z2"],
        e1["phase3_both_fail"]["sigreg_gaussian"]["r2_z2"],
        0.000,
    ]
    pair_vals = [
        e1["phase1_both_succeed"]["pair_sigreg"]["r2_z2"],
        e1["phase2_sigreg_wins"]["pair_sigreg"]["r2_z2"],
        e1["phase3_both_fail"]["pair_sigreg"]["r2_z2"],
        np.nan,
    ]
    act_vals = [np.nan, np.nan, np.nan, e1["action_fix_extreme"]["r2_z2"]]

    b1 = ax1.bar(x[:3] - w, vic_vals[:3], w, color="#c0392b", label="Whitening")
    b2 = ax1.bar(x[:3], sig_vals[:3], w, color="#e67e22", label="Gaussian penalty")
    b3 = ax1.bar(x[:3] + w, pair_vals[:3], w, color="#2980b9", label="Quad residual")
    b4 = ax1.bar([x[3]], [act_vals[3]], 0.36, color="#1e8449", label="Action-JEPA (Fix A)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0.0, 1.34)
    ax1.set_ylabel(r"Fast-Mode Linear Probe $R^2(z_2)$")
    ax1.set_title(r"(a) Neural GELU-MLP Recovery Across Gaussian OU Phases")
    ax1.legend(loc="upper center", frameon=True, fontsize=7.8, ncol=2)
    ax1.grid(axis="y", alpha=0.25, lw=0.6)

    # Panel B: Cubic vs Quadratic Gap (0.88, 0.71) + Dimension Mismatch (m=3 > n=2)
    cats = ["Gaussian OU\n(0.88, 0.71)", "Uniform/Jacobi\n(0.88, 0.71)"]
    xx = np.arange(2)
    r2_z1 = [e2["ou"]["r2_z1"], e2["jacobi"]["r2_z1"]]
    r2_z2 = [e2["ou"]["r2_z2"], e2["jacobi"]["r2_z2"]]
    r2_h2 = [e2["ou"]["r2_h2"], 0.0]

    wb = 0.25
    c1 = ax2.bar(xx - wb, r2_z1, wb, color="#34495e", label=r"$R^2(z_1)$ (slow)")
    c2 = ax2.bar(xx, r2_z2, wb, color="#1e8449", label=r"$R^2(z_2)$ (fast)")
    c3 = ax2.bar([0 + wb], [r2_h2[0]], wb, color="#8e44ad", label=r"$R^2(H_2(z_1))$ (harmonic)")

    for bars in (c1, c2, c3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax2.set_xticks(xx)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0.0, 1.34)
    ax2.set_ylabel(r"Linear Probe $R^2$")
    ax2.set_title(r"(b) Cubic–Quadratic Gap ($\rho_1^3 < \rho_2 < \rho_1^2$)")
    ax2.legend(loc="upper center", frameon=True, fontsize=7.8, ncol=2)
    ax2.grid(axis="y", alpha=0.25, lw=0.6)


    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig2_mlp_regimes.{ext}"), bbox_inches="tight")
    plt.close(fig)


def fig3_pearson_jepa():
    e3 = RES["exp3_pearson_sigreg"]
    mm = RES["mismatch_exact"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), gridspec_kw={"wspace": 0.26})

    # Panel A: Spectral Eigenvalue Decay Across Pearson Diffusion Families (rho = 0.85)
    rho = 0.85
    ds = np.arange(1, 6)
    lam_ou = rho**ds
    lam_leg = rho**(ds * (ds + 1) / 2.0)
    lam_semi = rho**(ds * (ds + 2) / 3.0)
    lam_cheb = rho**(ds**2)

    ax1.plot(ds, lam_ou, "o-", color="#1565c0", lw=2.0, ms=6, label=r"Gaussian OU / Gamma CIR ($\lambda_d = \rho^d$)")
    ax1.plot(ds, lam_semi, "s--", color="#00838f", lw=1.8, ms=5.5, label=r"Semicircle Jacobi ($\gamma = 8/3$)")
    ax1.plot(ds, lam_leg, "^-", color="#2e7d32", lw=2.1, ms=6.5, label=r"Uniform / Legendre ($\lambda_d = \rho^{d(d+1)/2}, \gamma = 3$)")
    ax1.plot(ds, lam_cheb, "D:", color="#6a1b9a", lw=2.0, ms=5.5, label=r"Arcsine / Chebyshev-I ($\lambda_d = \rho^{d^2}, \gamma = 4$)")
    ax1.set_xticks(ds)
    ax1.set_xlabel(r"Polynomial degree $d$")
    ax1.set_ylabel(r"Transition eigenvalue $\lambda_d$ ($\rho_1 = 0.85$)")
    ax1.set_title(r"(a) Sturm–Liouville Harmonic Decay Across Pearson Families")
    ax1.legend(loc="upper right", frameon=True, fontsize=7.6)
    ax1.grid(alpha=0.25, lw=0.6)
    ax1.set_ylim(-0.02, 0.95)

    # Panel B: Mismatched Gaussian-SIGReg vs Matched Pearson-SIGReg (R^2 and Permutation MCC)
    groups = ["Uniform $[-1,1]^2$\nLinear $R^2$", "Uniform $[-1,1]^2$\nPerm. MCC", "Exp(1) CIR\nLinear $R^2$", "Exp(1) CIR\nPerm. MCC"]
    xx = np.arange(len(groups))
    w = 0.34
    g_vals = [
        e3["uniform"]["gaussian_sigreg"]["mean_r2"],
        e3["uniform"]["gaussian_sigreg"]["mcc"],
        e3["cir"]["gaussian_sigreg"]["mean_r2"],
        e3["cir"]["gaussian_sigreg"]["mcc"],
    ]
    p_vals = [
        e3["uniform"]["uniform_sigreg"]["mean_r2"],
        e3["uniform"]["uniform_sigreg"]["mcc"],
        e3["cir"]["exponential_sigreg"]["mean_r2"],
        e3["cir"]["exponential_sigreg"]["mcc"],
    ]

    b1 = ax2.bar(xx - w / 2, g_vals, w, color="#c0392b", alpha=0.9, label="Mismatched Gaussian-SIGReg")
    b2 = ax2.bar(xx + w / 2, p_vals, w, color="#1e8449", alpha=0.92, label="Matched Pearson-SIGReg")

    # Plot exact analytical 1D transport upper bounds for Gaussian mismatch
    ax2.hlines(mm["uniform_r2"], -0.42, 0.02, colors="#7b241c", linestyles="--", lw=1.4, label=r"Exact 1D mismatch ceiling ($3/\pi$, $0.816$)")
    ax2.hlines(mm["exponential_r2"], 1.58, 2.02, colors="#7b241c", linestyles="--", lw=1.4)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2.0, h + 0.02, f"{h:.3f}",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax2.set_xticks(xx)
    ax2.set_xticklabels(groups, fontsize=8.5)
    ax2.set_ylim(0.0, 1.34)
    ax2.set_ylabel("Score (1.000 = exact recovery)")
    ax2.set_title("(b) Linear recovery and coordinate alignment")
    ax2.legend(loc="upper center", frameon=True, framealpha=0.96, fontsize=7.4, ncol=1)
    ax2.grid(axis="y", alpha=0.25, lw=0.6)


    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig3_pearson_jepa.{ext}"), bbox_inches="tight")
    plt.close(fig)


def fig4_counterexample_geometry():
    """Visualize the exact measure-preserving Gaussian counterexample h_fold (ZERO SIGReg loss!)
    and the C^infty diffeomorphism flow h_t beating linear alignment."""
    rng = np.random.default_rng(2026)
    N = 4500
    z1 = rng.standard_normal(N)
    z2 = rng.standard_normal(N)

    # Exact closed-form fold map: (h1, h2) ~ N(0, I_2) EXACTLY!
    u = np.clip(2.0 * stats.norm.cdf(np.abs(z1)) - 1.0, 1e-6, 1.0 - 1e-6)
    h1 = stats.norm.ppf(u)
    h2 = np.sign(z1) * np.abs(z2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"wspace": 0.25})

    # Panel A: True world state (z1, z2) colored by sign(z2)
    pos = z2 >= 0
    ax1.scatter(z1[pos], z2[pos], s=5, alpha=0.45, color="#1f77b4", label=r"$z_2 \geq 0$ (upper half)")
    ax1.scatter(z1[~pos], z2[~pos], s=5, alpha=0.45, color="#d62728", label=r"$z_2 < 0$ (lower half)")
    ax1.scatter([0.8, 0.8], [1.8, -1.8], s=85, marker="*", color="black", zorder=7)
    ax1.annotate(r"$(z_1, +z_2)$", (0.8, 1.8), xytext=(8, 4), textcoords="offset points", fontsize=9, fontweight="bold")
    ax1.annotate(r"$(z_1, -z_2)$", (0.8, -1.8), xytext=(8, -10), textcoords="offset points", fontsize=9, fontweight="bold")
    ax1.set_xlim(-3.3, 3.3); ax1.set_ylim(-3.3, 3.3)
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"Slow world coordinate $z_1$")
    ax1.set_ylabel(r"Fast world coordinate $z_2$")
    ax1.set_title(r"(a) True World State $z \sim \mathcal{N}(0, I_2)$")
    ax1.legend(loc="upper left", frameon=True, fontsize=8.0, markerscale=2.2)
    ax1.grid(alpha=0.22, lw=0.6)

    # Panel B: Learned latent h_fold(z) ~ N(0, I_2) EXACTLY, colored by sign(z2)!
    ax2.scatter(h1[pos], h2[pos], s=5, alpha=0.42, color="#1f77b4", label=r"$z_2 \geq 0$")
    ax2.scatter(h1[~pos], h2[~pos], s=5, alpha=0.42, color="#d62728", label=r"$z_2 < 0$ (collapsed onto $z_2 \geq 0$!)")
    # Map the two starred points (0.8, +1.8) and (0.8, -1.8) -> IDENTICAL point!
    p_h1 = float(stats.norm.ppf(2.0 * stats.norm.cdf(0.8) - 1.0))
    p_h2 = 1.8
    ax2.scatter([p_h1], [p_h2], s=110, marker="*", color="black", zorder=7)
    ax2.annotate("Both states map\nto one point", (p_h1, p_h2),
                 xytext=(-94, 10), textcoords="offset points", fontsize=8.3, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", lw=0.7),
                 arrowprops=dict(arrowstyle="->", color="black", lw=1.0))

    ax2.set_xlim(-3.3, 3.3); ax2.set_ylim(-3.3, 3.3)
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"$h_1(z) = \Phi^{-1}(2\Phi(|z_1|)-1)$")
    ax2.set_ylabel(r"$h_2(z) = \mathrm{sgn}(z_1)\,|z_2|$")
    ax2.set_title(r"(b) Exact-SIGReg Fold $h_{\mathrm{fold}}(z) \sim \mathcal{N}(0, I_2)$ (SIGReg $= 0$)")
    ax2.legend(loc="lower left", frameon=True, fontsize=8.0, markerscale=2.2)
    ax2.grid(alpha=0.22, lw=0.6)


    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"fig4_counterexample_geometry.{ext}"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    fig1_phase_diagram()
    fig2_mlp_regimes()
    fig3_pearson_jepa()
    fig4_counterexample_geometry()
    print(f"Generated all 4 publication figures in {FIG_DIR}")
