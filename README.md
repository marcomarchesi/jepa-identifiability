# When Does LeJEPA Lose Fast Variables?

**Marco Marchesi** · [ORCID](https://orcid.org/0000-0002-1273-5093) · December 2026

[**Interactive Visual Guide (GitHub Pages)**](https://marcomarchesi.github.io/jepa-identifiability/) · [**Paper (PDF)**](paper/jepa_identifiability.pdf) · [**Lean 4.37 Proofs (31)**](lean/JepaIdentifiability.lean) · [**Related Work**](RELATED_WORK.md)

---

## The Problem in 30 Seconds

Self-supervised world models like **JEPA** and **LeJEPA** learn representations by pulling nearby moments in time together while preventing trivial collapse (via whitening / **VICReg**, or by matching a Gaussian latent distribution / **SIGReg**).

**Why this fails on real physical worlds:** Real systems move on **multiple timescales** — a robot's base drifts slowly ($\rho_1$), while a wrist angle or ball bounce changes quickly ($\rho_2$). Because temporal alignment rewards predictability, an encoder can score *higher* by **throwing away the fast variable** and replacing it with a nonlinear harmonic of the slow variable (like $z_1^2 - 1$). Even worse, **exact zero-loss single-time SIGReg** can keep a perfectly isotropic Gaussian latent space while folding or space-filling away all information about the fast variables ($I(h; Z_{2:n}) = 0$) — causing distinct physical goals to collapse to distance zero.

![Phase diagram, exact tricritical point, Hilbert total collapse, and CK-SIGReg recovery](paper/figures/fig5_breakthroughs.png)

> **Explore this interactively:** Open the [**live visual guide**](https://marcomarchesi.github.io/jepa-identifiability/) to play with the slow-vs-fast world simulator, hover over every boundary of the phase diagram, and animate how a perfect 2D Gaussian can erase a physical variable.

---

## Key Results at a Glance

| Result | Plain-English Takeaway | Proof & Verification |
|---|---|---|
| **Exact Failure Boundaries** | Whitening fails below $\rho_n < \rho_1^2$; exact single-time SIGReg becomes locally unstable in every dimension below $\rho_*(\rho_1) = \frac{\rho_1(2\rho_1-1)}{2-\rho_1}$. | [Paper §3–4](paper/jepa_identifiability.tex) · [Lean](lean/JepaIdentifiability.lean) |
| **Exact Tricritical Point** | $r_{\mathrm{tri}} = (11-\sqrt{57})/4 \approx 0.8625$ is the exact 4th-order threshold across *all* smooth Gaussian flows in $\mathbb{R}^n$: supercritical below, subcritical above (beating linear alignment past $\rho_*$). | [tricritical.tex](paper/tricritical.tex) · [check_tricritical.py](scripts/check_tricritical.py) |
| **Uniform Global Curve** | In 2D, exact single-time SIGReg globally recovers the linear state above $u(\rho_1) = \frac{4}{5}(2\rho_1^2-\rho_1)+\frac{1}{5}\rho_*(\rho_1)$ (20% uniform gain across all $\rho_1 \in (\frac{1}{2}, 1)$). At $\rho_1=0.90$, $0.654566 < \theta(0.90) \le 0.667$. | [uniform_curve.tex](paper/uniform_curve.tex) · [check_uniform_curve.py](scripts/check_uniform_curve.py) |
| **Total Collapse Under Zero SIGReg** | Using the $n$D Hilbert space-filling curve, $h_{\mathrm{Hilb}}(z) = \Phi^{-1}(H^{(n)}(\Phi(z_1)))$ has **zero SIGReg loss** and **zero mutual information** $I(h; Z_{2:n})=0$, yet beats linear alignment in 2D & 3D (and approaches the ceiling $n$ as $\rho_1 \to 1$). | [hilbert.tex](paper/hilbert.tex) · [check_hilbert.py](scripts/check_hilbert.py) |
| **Global Passive Fix: `CK-SIGReg`** | Adding the observable two-step Chapman–Kolmogorov defect $\mathcal{R}_{\mathrm{CK}}(h) = \mathbb{E}[\langle h_0, h_2\rangle] - \|\mathbb{E}[h_1 h_0^\top]\|_F^2 = \mathbb{E}\|Th - A_h h\|_2^2$ to single-time SIGReg guarantees **global linear recovery in every dimension $n \ge 2$ without actions or invertibility assumptions**, including coupled worlds under nonlinear observations $x = g(z)$. | [ck_global.tex](paper/ck_global.tex) · [check_ck_sigreg.py](scripts/check_ck_sigreg.py) |
| **Non-Gaussian Pearson Worlds** | Bounded Uniform/Legendre diffusions widen linear stability from $\rho_1^2$ to the cubic band $\rho_1^3$; matched marginals break rotational ambiguity to permutations. | [Paper §5](paper/jepa_identifiability.tex) · [Lean](lean/JepaIdentifiability.lean) |

---

## How a Perfect Gaussian Erases Information

<p align="center">
  <img src="paper/figures/fig4_counterexample_geometry.png" alt="Geometry of the exact-SIGReg fold counterexample" width="90%" />
</p>

Both the fold $h_{\mathrm{fold}}$ (above) and the $n$-dimensional Hilbert space-filling map $h_{\mathrm{Hilb}}$ satisfy $h_\#\gamma_n = \gamma_n$ identically (zero population SIGReg loss), yet collapse distinct world states to latent distance zero.

---

## Held-Out Multi-Seed Benchmark Snapshot

5 paired seeds with strictly disjoint training trajectories, linear-probe fitting states, and held-out test states:

| Benchmark | Whitening (`VICReg`) | Single-Time `SIGReg` | **`CK-SIGReg` (ours)** | Data |
|---|---:|---:|---:|---|
| 2D Phase III $(0.93, 0.45)$ — median $R^2(z_2)$ | `0.3679` | `0.8963` (min `0.22`) | **`0.9668`** (min `0.90`) | [ck_heldout.json](results/ck_heldout.json) |
| 2D Extreme Phase III $(0.97, 0.15)$ — median $R^2(z_2)$ | `-0.0016` | `0.1719` | **`0.9173`** (max `0.97`) | [ck_heldout.json](results/ck_heldout.json) |
| 4D Coupled + Nonlinear Obs $x = g(z)$ — median fast $R^2$ | `0.0004` | `0.1604` | **`0.5217`** (max `0.78`) | [ck_nonlinear_4d.json](results/ck_nonlinear_4d.json) |

---

## Reproduce & Verify

Tested with Python 3.12, Lean 4.37.0 (via Elan), and TeX Live (`latexmk` + `pgfplots`).

```sh
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
make check       # Runs all 31 Lean 4.37 proofs + exact rational certificates
make paper       # Rebuilds figures and paper/jepa_identifiability.pdf
make reproduce   # Retrains all MLP benchmarks, regenerates tables/figures/PDF
```

- **Lean 4.37 audit:** `python3 scripts/check_lean.py` verifies all **31 declarations** with zero warnings, zero `sorry`, and standard axioms only.
- **8-mode 2D certificate ($\theta(0.90) \le 0.667$):** `python3 scripts/check_matrix.py results/matrix8.json` (11,362 matrices, 35,174 boxes, exact rational arithmetic).

---

## Acknowledgments

These results, formal Lean 4.37 proofs, exact rational certificates, and numerical experiments were powered equally by **Gemini 4 Neon** and **GPT Astra-6.3** running within the undisclosed **NOD protocol** (M. Marchesi, *The NOD Protocol*, undisclosed, 2026), with **Marco Marchesi** as human author.

[MIT License](LICENSE)
