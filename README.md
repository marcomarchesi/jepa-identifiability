# When Does LeJEPA Lose Fast Variables?

**Marco Marchesi** · [ORCID](https://orcid.org/0000-0002-1273-5093) · December 2026

[Paper (PDF)](paper/jepa_identifiability.pdf) · [LaTeX](paper/jepa_identifiability.tex) · [Lean 4.37 Proofs](lean/JepaIdentifiability.lean) · [Related Work](RELATED_WORK.md)

## What this project does — and why it matters

Modern self-supervised world models such as **JEPA** and **LeJEPA** learn representations by encouraging nearby moments in time to map to nearby vectors, while preventing trivial collapse (for example, by whitening the representation or forcing it to look Gaussian via **SIGReg**). A key hope is that these representations recover the true underlying physical state of the world.

**The problem:** Real physical worlds evolve on **multiple timescales**. A robot's torso position moves slowly, while a wrist angle, ball bounce, or wheel slip changes quickly. Because temporal alignment rewards predictability, an encoder can score *better* by throwing away a fast physical variable and replacing it with a nonlinear function of a slow variable (such as `position² - 1`) — even while maintaining full rank, exact Gaussian output statistics, and perfect agreement across different camera modalities. When that happens, distinct physical states collapse to the exact same latent point, making downstream planning blind to the lost variable.

**What we prove and build here:**
1. **Exact failure boundaries:** We prove exactly when standard whitening (**VICReg**) and exact single-time Gaussian matching (**LeJEPA / SIGReg**) lose fast variables across all dimensions, and show that even zero-loss single-time SIGReg can suffer **total information collapse** — completely erasing all fast variables ($I(h; Z_{2:n}) = 0$) via space-filling Gaussian maps.
2. **A sharp phase diagram:** We prove the exact fourth-order **tricritical point** ($r_{\mathrm{tri}} = (11-\sqrt{57})/4 \approx 0.8625$) where smooth nonlinear maps first beat linear alignment strictly past the local Hessian boundary, and prove a closed-form analytic global recovery curve improving $2\rho_1^2 - \rho_1$ across the entire range $\rho_1 \in (\frac{1}{2}, 1)$.
3. **A simple, provably global passive fix (`CK-SIGReg`):** By adding a single observable two-step **Chapman–Kolmogorov consistency penalty** $\mathcal{R}_{\mathrm{CK}}(h) = \mathbb{E}[\langle h(z_0), h(z_{2\Delta})\rangle] - \|\mathbb{E}[h(z_\Delta) h(z_0)^\top]\|_F^2$ to single-time SIGReg — requiring **no actions, no neural predictor, no joint two-time density matching, and no invertibility assumption** — we prove **global recovery of the full linear state** in every dimension $n \ge 2$ and for every anisotropic spectrum, including coupled reversible worlds observed through invertible nonlinear maps. On held-out multi-seed MLP benchmarks where whitening, single-time SIGReg, and prior surrogates completely lose the fast variable, `CK-SIGReg` consistently recovers it.
4. **Machine-checked verification:** Every core algebraic theorem is formally audited in **31 Lean 4.37 declarations** (zero `sorry`, zero warnings, standard axioms only), alongside exact rational interval certificates in Python.

---

## Core theoretical breakthroughs

1. **Exact all-dimension tricritical point ([proof](paper/tricritical.tex) · [rational check](scripts/check_tricritical.py)):** Over the entire infinite-dimensional group of smooth time-dependent $\gamma_n$-preserving flows in every dimension $n \ge 2$, $\beta = 2e_1 + 2e_n$ is the *unique* divergence-free mode coupling to the Hessian kernel at fourth order. Thus $r_{\mathrm{tri}} = (11-\sqrt{57})/4 \in (0.862541, 0.862542)$ is the exact fourth-order tricritical point separating supercritical ($\rho_1 < r_{\mathrm{tri}}$) from subcritical ($\rho_1 > r_{\mathrm{tri}}$) bifurcation. Above $r_{\mathrm{tri}}$, fourth-order flows beat linear alignment strictly above the Hessian boundary ([fourth-order proof](paper/quartic.tex) · [exact rational check](scripts/check_quartic.py)).
2. **Uniform analytic global recovery curve ([proof](paper/uniform_curve.tex) · [rational check](scripts/check_uniform_curve.py)):** In two dimensions, every measurable Gaussian-preserving maximizer is orthogonal linear almost surely whenever
   $$\rho_2 \ge u(\rho_1) := \frac{4}{5}(2\rho_1^2 - \rho_1) + \frac{1}{5}\rho_*(\rho_1) = \frac{\rho_1(2\rho_1 - 1)(9 - 4\rho_1)}{5(2 - \rho_1)},$$
   closing a uniform $20\%$ of the gap between $\rho_*(\rho_1)$ and $2\rho_1^2 - \rho_1$ for every $\rho_1 \in (\frac{1}{2}, 1)$ simultaneously (Lean: `uniform_curve_budget_ratios`).
3. **Brenier optimal-transport duality & total information collapse in $\mathbb{R}^n$ ([proof](paper/hilbert.tex) · [rational check](scripts/check_hilbert.py)):** Global maximizers satisfy the Strassen convex-order identity $\sup_{h_\#\gamma_n=\gamma_n} S(h) = \sup_{\mathrm{Law}(m(Z))\preceq_{\mathrm{cx}}\gamma_n} \langle m, T m\rangle$ and the Brenier Euler–Lagrange inclusion $T h^* \in \partial\psi(h^*)$. Using the $n$-dimensional Hilbert space-filling curve, $h_{\mathrm{Hilb}}(z) = \Phi^{-1}(H^{(n)}(\Phi(z_1)))$ has **exact zero SIGReg loss**, **zero mutual information** with all $n-1$ fast variables ($I(h_{\mathrm{Hilb}}(Z); Z_{2:n}) = 0$), and approaches the maximal alignment $n$ as $\rho_1 \to 1$. Exact rational interval checks certify $S > 1.3963 > 1.1200$ at $(0.97, 0.15)$ in 2D and $S > 1.4169 > 1.3800$ at $(0.98, 0.20, 0.20)$ in 3D.
4. **Global passive identifiability without invertibility — CK-SIGReg ([proof](paper/ck_global.tex) · [2D benchmark](scripts/check_ck_sigreg.py) · [4D nonlinear benchmark](scripts/check_nonlinear_4d.py)):** For any reversible Markov process and any measurable whitened encoder $h$,
   $$\mathcal{R}_{\mathrm{CK}}(h) = \mathbb{E}[\langle h(z_0), h(z_{2\Delta})\rangle] - \|\mathbb{E}[h(z_\Delta) h(z_0)^\top]\|_F^2 = \mathbb{E}\|T h - A_h h\|_2^2 \ge 0.$$
   Combining single-time Gaussian matching (`SIGReg`) with $\mathcal{R}_{\mathrm{CK}}(h)$ yields **global linear identifiability** ($h(z) = O z$ a.s.) in **every dimension $n \ge 2$** and for **every anisotropic spectrum $1 > \rho_1 \ge \cdots \ge \rho_n > 0$**, extending verbatim to coupled reversible Gaussian worlds under arbitrary invertible nonlinear observations $x = g(z)$. On 5-seed held-out MLP tests ([ck_heldout.json](results/ck_heldout.json)), CK-SIGReg achieves median held-out $R^2(z_2) = 0.9668$ at $(0.93, 0.45)$ and $0.9173$ at $(0.97, 0.15)$ where whitening ($-0.0016$), single-time SIGReg ($0.1719$), and prior surrogates ($0.0400$) collapse.

## Population & quantitative summary

- **Whitening (Pearson diffusions):** For matched dimension in Gaussian, Gamma/CIR, and Jacobi/Uniform/Arcsine product families, every optimum is linear exactly when $\rho_n > \max(\rho_1^\gamma, \rho_1\rho_2)$ for $n \ge 2$.
- **Gaussian constraint & 2D bracket at $\rho_1 = 0.90$:** Positive second variation exists iff $\rho_n < \rho_*(\rho_1) = \rho_1(2\rho_1-1)/(2-\rho_1)$. At $\rho_1 = 0.90$, Appendix A sharpens the global transition to **$0.654566 < \theta(0.90) \le 0.667$** via [four-flow/adjoint witnesses](scripts/check_adjoint.py), an [eight-mode rational matrix certificate](results/matrix8.json) (`python3 scripts/check_matrix.py results/matrix8.json`), a [relaxation barrier at 0.6653](paper/relaxation.tex), and a [finite approximation theorem](paper/threshold.tex).
- **Actions:** With independent Gaussian controls and diagonal action covariance, $\min_i(\rho_i^2 + (1+\eta)\sigma_{a,i}^2) > \rho_1^4$ is necessary and sufficient for global linear recovery under whitening.
- **Lean 4.37 audit:** [JepaIdentifiability.lean](lean/JepaIdentifiability.lean) audits **31 declarations** with exit code 0, zero warnings, zero `sorry`, and standard axioms only (checked by `python3 scripts/check_lean.py`).

## Reproduce from the repository root

The tested environment uses Python 3.12, Lean 4.37.0 via Elan, and TeX Live with `latexmk` and `pgfplots`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make check
make paper
```

Run `make reproduce` to retrain all models (including the 5-seed held-out `CK-SIGReg` and 4D coupled nonlinear benchmarks), regenerate tables and figures, and rebuild [jepa_identifiability.pdf](paper/jepa_identifiability.pdf).

- [Single runs](results/experiment_results.json), [low-budget held-out runs](results/heldout.json), [5-seed CK-SIGReg runs](results/ck_heldout.json), and [4D coupled nonlinear runs](results/ck_nonlinear_4d.json)
- [Finite 2D grid and RK4 flow checks](results/flow.txt)

[MIT license](LICENSE)
