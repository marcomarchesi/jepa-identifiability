# When Does LeJEPA Lose Fast Variables?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25311262.svg)](https://doi.org/10.5281/zenodo.25311262)

**Marco Marchesi** · [ORCID](https://orcid.org/0000-0002-1273-5093) · December 2026

[**Interactive Visual Guide (GitHub Pages)**](https://marcomarchesi.github.io/jepa-identifiability/) · [**Zenodo Preprint (v2 DOI)**](https://doi.org/10.5281/zenodo.25328700) · [**Paper (PDF)**](paper/jepa_identifiability.pdf) · [**Lean 4.37 Algebraic Checks (31)**](lean/JepaIdentifiability.lean) · [**Related Work**](RELATED_WORK.md)

---

## The Problem in 30 Seconds

Self-supervised world models like **JEPA** and **LeJEPA** learn representations by pulling nearby moments in time together while preventing trivial collapse (via second-order whitening / **VICReg**, or by matching a Gaussian latent distribution / **SIGReg**).

**Why multi-timescale worlds break this:** When a system mixes slow variables ($\rho_1$, e.g., a slowly drifting base) and fast variables ($\rho_2$, e.g., a rapidly changing joint angle), temporal alignment under whitening reduces to classical **Slow Feature Analysis (SFA)** / **TICA** / **VAMP**, which selects slow nonlinear harmonics like $H_2(z_1) = (z_1^2-1)/\sqrt{2}$ whenever $\rho_n < \rho_1^2$. Even under **exact zero-loss single-time Gaussian matching (`SIGReg`)**, an encoder can preserve an exact isotropic Gaussian marginal while folding or space-filling away all information about the fast variables ($I(h; Z_{2:n}) = 0$)—causing distinct physical states to collide to latent distance zero.

![Phase diagram, exact tricritical point, Hilbert total collapse, and CK-SIGReg recovery](paper/figures/fig5_breakthroughs.png)

> **Explore this interactively:** Open the [**visual project page**](https://marcomarchesi.github.io/jepa-identifiability/) for a conceptual multi-timescale animation, interactive collapse morphs, and an explorable phase diagram.

---

## Key Results at a Glance

**Open question.** The exact single-time global threshold remains unknown. At $r=0.90$, $s=0.660$ remains unresolved and $s=0.680$ guarantees linear recovery. The two-step CK result concerns a different objective.

| Result | Summary | Where to Verify |
|---|---|---|
| **Whitening and Hessian boundaries** | Whitening fails below $\rho_n < \rho_1^2$; exact single-time SIGReg admits a smooth Gaussian-preserving flow with positive second variation in every dimension iff $\rho_n < \rho_*(\rho_1) = \frac{\rho_1(2\rho_1-1)}{2-\rho_1}$. | [Paper §3–4](paper/jepa_identifiability.tex) · [Lean](lean/JepaIdentifiability.lean) |
| **Exact Tricritical Point** | $r_{\mathrm{tri}} = (11-\sqrt{57})/4 \approx 0.8625$ marks the sign change of the optimal fourth-order coefficient on the Hessian boundary for simple extreme persistences and Gaussian-preserving paths with a third-order $L^2$ expansion along the normalized critical tangent. | [tricritical.tex](paper/tricritical.tex) · [check_tricritical.py](scripts/check_tricritical.py) |
| **Uniform Analytic Global Curve** | In 2D, exact single-time SIGReg globally recovers the linear state above $u(\rho_1) = \frac{4}{5}(2\rho_1^2-\rho_1)+\frac{1}{5}\rho_*(\rho_1)$ across all $\rho_1 \in (\frac{1}{2}, 1)$. At $\rho_1=0.90$, $0.654566 < \theta(0.90) \le 0.667$. | [uniform_curve.tex](paper/uniform_curve.tex) · [check_uniform_curve.py](scripts/check_uniform_curve.py) |
| **Total Collapse Under Zero SIGReg** | Using the $n$D Hilbert space-filling curve, $h_{\mathrm{Hilb}}(z) = \Phi^{-1}(H^{(n)}(\Phi(z_1)))$ has **zero SIGReg loss** and **zero mutual information** $I(h; Z_{2:n})=0$, yet beats linear alignment in 2D & 3D (approaching $n$ as $\rho_1 \to 1$). | [hilbert.tex](paper/hilbert.tex) · [check_hilbert.py](scripts/check_hilbert.py) |
| **Passive Fix: `CK-SIGReg`** | Combining single-time SIGReg with the observable two-step Chapman–Kolmogorov / Koopman subspace-closure defect $\mathcal{R}_{\mathrm{CK}}(h) = \mathbb{E}[\langle h_0, h_2\rangle] - \|\mathbb{E}[h_1 h_0^\top]\|_F^2 = \mathbb{E}\|Th - A_h h\|_2^2$ at zero defect or with sufficiently large penalty gives global recovery in reversible Gaussian OU models in every $n \ge 2$ without actions or encoder-invertibility assumptions (for either identity or learned linear predictors), extending to coupled reversible worlds observed through an invertible nonlinear map $x = g(z)$. | [ck_global.tex](paper/ck_global.tex) · [check_ck_sigreg.py](scripts/check_ck_sigreg.py) |
| **Non-Gaussian Pearson Worlds** | Bounded Uniform/Legendre diffusions widen linear stability from $\rho_1^2$ to the cubic band $\rho_1^3$; matched non-Gaussian marginals restrict rotational ambiguity to permutations. | [Paper §5](paper/jepa_identifiability.tex) · [Lean](lean/JepaIdentifiability.lean) |

**Relation to SFA / TICA / VAMP / Koopman literature:** Classical transfer-operator methods (SFA, TICA, VAMP/VAMPnets) and Koopman-invariant subspace penalties ($\mathcal{R}_{\mathrm{CK}} = 0$) *alone* still select nonlinear slow harmonics like $(z_1, H_2(z_1))$, which form an exact Koopman-invariant subspace. Conversely, single-time Gaussian matching (`SIGReg`) *alone* allows non-invariant folds and Hilbert space-filling collapse. `CK-SIGReg` shows that combining Koopman subspace closure with Gaussian marginal tails eliminates both failure modes simultaneously—and at zero defect does not depend on fixing the predictor to the identity.

---

## How a Perfect Gaussian Erases Information

<p align="center">
  <img src="paper/figures/fig4_counterexample_geometry.png" alt="Geometry of the exact-SIGReg fold counterexample" width="90%" />
</p>

Both the fold $h_{\mathrm{fold}}$ (above) and the $n$-dimensional Hilbert space-filling map $h_{\mathrm{Hilb}}$ satisfy $h_\#\gamma_n = \gamma_n$ identically (zero population SIGReg loss), yet collapse distinct world states to latent distance zero.

---

## Synthetic Held-Out Multi-Seed Benchmarks

5 paired seeds with strictly disjoint training trajectories, linear-probe fitting states, and held-out test states (small NumPy MLPs on synthetic 2D and 4D dynamical systems):

| Benchmark | Whitening (`VICReg`) | Single-Time `SIGReg` | `PairSIGReg` ($2n$D) | Raw `CK-SIGReg` | **Hinge `CK-SIGReg+` (ours)** | Data |
|---|---:|---:|---:|---:|---:|---|
| 2D Phase II $(0.88, 0.70)$ — median $R^2(z_2)$ | `0.9857` (min `0.00`) | **`0.9961`** (min `0.43`) | `0.9974` (min `0.23`) | `0.9422` (min `0.55`) | `0.9825` (min `0.59`) | [ck_pairsigreg_2d.json](results/ck_pairsigreg_2d.json) |
| 2D Phase III $(0.93, 0.45)$ — median $R^2(z_2)$ | `0.3679` (min `-0.00`) | `0.8963` (min `0.22`) | `0.9852` (min `0.24`) | `0.9668` (min `0.90`) | **`0.9857`** (min `0.94`) | [ck_pairsigreg_2d.json](results/ck_pairsigreg_2d.json) |
| 2D Extreme Phase III $(0.97, 0.15)$ — median $R^2(z_2)$ | `-0.0016` (min `-0.01`) | `0.1719` (min `0.05`) | `0.7396` (min `0.05`) | `0.9173` (min `0.77`) | **`0.9859`** (min `0.49`) | [ck_pairsigreg_2d.json](results/ck_pairsigreg_2d.json) |
| 4D Coupled + Nonlinear Obs $x = g(z)$ (fixed 16k) — median fast $R^2$ | `0.0004` (min `-0.00`) | `0.1604` (min `0.12`) | `0.3399` (min `0.27`) | `0.5217` (min `0.35`) | **`0.9142`** (min `0.81`) | [ck_pairsigreg_4d.json](results/ck_pairsigreg_4d.json) |
| 4D Coupled + Nonlinear Obs $x = g(z)$ (fresh online batches) — median fast $R^2$ | `0.0001` (min `-0.00`) | `0.2084` (min `0.14`) | — | **`0.9788`** (min `0.49`; 4/5: `0.97–0.98`) | — | [ck_nonlinear_4d_online.json](results/ck_nonlinear_4d_online.json) |
| 4D True-Inverse Stability (initialized at $g^{-1}$, online) — median fast $R^2$ | `0.9452` (min `0.89`) | `0.9804` (min `0.98`) | — | **`0.9939`** (min `0.993`) | — | [ck_nonlinear_4d_online.json](results/ck_nonlinear_4d_online.json) |
| **OOS Unseen 2D $(0.95, 0.25)$ (seeds `100–104`, fixed 16k)** — median $R^2(z_2)$ | `-0.0009` (min `-0.00`) | `0.1879` (min `0.12`) | `0.8208` (min `0.01`) | `0.8909` (min `0.27`) | **`0.9901`** (min `0.23`) | [ck_oos_validation.json](results/ck_oos_validation.json) |
| **OOS Unseen 4D Nonlinear $(0.95,0.85,0.35,0.25)$ (seeds `100–104`, fixed 16k)** — median fast $R^2$ | `0.0003` (min `-0.00`) | `0.1087` (min `0.05`) | `0.3056` (min `0.14`) | `0.2895` (min `0.25`) | **`0.8371`** (min `0.45`) | [ck_oos_validation.json](results/ck_oos_validation.json) |

---

## Scope, Limitations, and What Lean Verifies

- **Theoretical setting:** Population-level reversible Gaussian and Pearson diffusions with matched latent dimension. The single-time SIGReg phase diagram uses a fixed identity predictor; zero-defect `CK-SIGReg` holds equally for identity or learned linear predictors, while learned *nonlinear* predictors and non-reversible dynamics remain open.
- **Empirical scope.** These are synthetic 2D and 4D experiments. In the weakest online 4D run the two fast modes scored 0.9172 and 0.0620. The near-inverse stability experiment uses supervised initialization. Changing from a fixed dataset to fresh batches also increases data volume.
- **Estimator.** The centered two-direction training objective includes a ridge charge of $10^{-4}\|A\|_F^2$. The held-out CK diagnostic excludes this charge at a fresh ridge fit. Raw $\hat{\mathcal{L}}_{\mathrm{CK}}$ can be negative on finite batches; clamping to the nonnegative hinge $\max(0, \hat{\mathcal{L}}_{\mathrm{CK}})$ (`CK-SIGReg+`) improves medians across every benchmark and lifts fixed-16k 4D median fast $R^2$ from `0.5217` to `0.9142` (`min 0.81`), with a real worst-seed trade-off at 2D `(0.97, 0.15)` where one hinge seed drops to `0.49` versus raw `CK-SIGReg` `min 0.77`. See [gradient checks](scripts/check_ck_gradient.py) and [PairSIGReg/hinge benchmark](scripts/check_pairsigreg_and_hinge.py).
- **Exact scope of Lean 4.37 (`lean/JepaIdentifiability.lean`):** The standalone, **Mathlib-free** Lean file checks **31 ordered-field algebraic declarations** (eigenvalue inequalities, quartic/tricritical polynomial factorizations, uniform-curve budget ratios, and spectral-defect identities; zero `sorry`, standard axioms only). It does **not** formalize measure theory, Gaussian integrals, mutual information, or infinite-dimensional optimization—those analytic arguments are proved in the PDF and complemented by exact rational interval scripts in `scripts/`.

---

## Reproduce & Verify

Tested with Python 3.12, Lean 4.37.0 (via Elan), and TeX Live (`latexmk` + `pgfplots`).

```sh
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
node scripts/check_phase.cjs  # Optional website regression checks
make check       # Runs Lean 4.37 algebraic audit + exact rational certificates
make paper       # Rebuilds figures and paper/jepa_identifiability.pdf
make reproduce   # Retrains all MLP benchmarks, regenerates tables/figures/PDF
```

- **Lean 4.37 algebraic audit:** `python3 scripts/check_lean.py`
- **8-mode 2D certificate ($\theta(0.90) \le 0.667$):** `python3 scripts/check_matrix.py results/matrix8.json` (11,362 matrices, 35,174 boxes, exact rational arithmetic)

---

## Acknowledgments

These results, Lean 4.37 algebraic checks, exact rational certificates, and numerical experiments were powered equally by **Gemini 4 Neon** and **GPT Astra-6.3** running within the undisclosed **NOD protocol** (M. Marchesi, *The NOD Protocol*, undisclosed, 2026), with **Marco Marchesi** as human author.

[MIT License](LICENSE)
