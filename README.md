# When Does LeJEPA Fail on Multi-Timescale and Non-Gaussian Worlds?

**Sharp Phase Transitions, Pearson-JEPA Identifiability, and Formally Verified Fixes**

**Author:** Marco Marchesi (`marco@heynod.si`, ORCID [0000-0002-1273-5093](https://orcid.org/0000-0002-1273-5093))

## Overview

This repository accompanies the preprint [`paper/jepa_identifiability.pdf`](paper/jepa_identifiability.pdf), which extends Klindt, LeCun, and Balestriero (2026) (*"When Does LeJEPA Learn a World Model?"*) from isotropic Gaussian Ornstein–Uhlenbeck worlds to **anisotropic multi-timescale** ($\rho_1 > \dots > \rho_n$), **dimension-mismatched** ($m \neq n$), and **non-Gaussian Pearson diffusion** worlds (bounded Uniform/Beta Jacobi robotic-joint spaces and positive Gamma/Exponential CIR spaces).

### Main Results (6 Theorems, 20 Machine-Checked Lean 4.37 Proofs)

1. **Anisotropic Spectral Collapse (Theorem 1):** For second-order whitened JEPAs (VICReg / Barlow Twins / Spectral JEPA) on any product Pearson diffusion with spectral-gap exponent $\gamma = \mu_2/\mu_1$, linear identifiability holds **if and only if** $\rho_n > \rho_1^\gamma$ (and $m = n$). Overparameterization ($m > n$) forces at least $m - n$ units of variance onto nonlinear harmonics even in isotropic worlds.
2. **Exact Failure of Full-SIGReg LeJEPA (Theorem 2):** Even under **exact** joint Gaussianity $h_\#\gamma_n = \gamma_n$ (zero population SIGReg loss) at $m = n$, the linear encoder $h_0(z) = z$ has an exact local stability phase transition in **all** dimensions $n \ge 2$ at
   $$\rho_*(\rho_1) = \frac{\rho_1(2\rho_1 - 1)}{2 - \rho_1} < \rho_1^2.$$
   - For $\rho_*(\rho_1) < \rho_n < \rho_1^2$, full SIGReg strictly stabilizes the linear world model where VICReg collapses.
   - For $\rho_n < \rho_*(\rho_1)$ (non-empty for every $\rho_1 > 1/2$), an explicit globally complete $C^\infty$ $\gamma_n$-preserving diffeomorphism beats linear alignment.
   - Globally, the closed-form exact-Gaussian fold $h_{\mathrm{fold}}(z) = (\Phi^{-1}(2\Phi(|z_1|)-1), \mathrm{sgn}(z_1)|z_2|)$ has **zero SIGReg loss**, beats linear alignment by up to $+0.544$, and has $R^2(z_2) = 0$.
3. **Universal Pearson-JEPA & Permutation Disentanglement (Theorem 3):** Bounded Jacobi/Uniform diffusions satisfy $\gamma_{\mathrm{Jacobi}}(\alpha,\beta) > 2$ (cubic $\gamma = 3$ for Uniform $[-1,1]$, quartic $\gamma = 4$ for Arcsine), giving strictly wider anisotropic stability than Gaussian OU ($\gamma = 2$). Matching the product characteristic function (**Pearson-SIGReg**) breaks $O(n)$ rotational symmetry down to **signed/unsigned permutations**, achieving **99.63% permutation MCC** on Uniform $[-1,1]^2$ and **97.70%** on $\mathrm{Exp}(1)$ CIR.
4. **Provable Active & Passive Fixes (Theorems 4–5) and Planning Blindness (Theorem 6):**
   - **Fix A (Action-Conditioned Linear-Predictor JEPA):** By Stein's lemma, every nonlinear Hermite harmonic ($|\alpha| \ge 2$) is strictly orthogonal to linear actions; global linear identifiability holds whenever $\rho_n^2 + (1+\eta)\sigma_{a,n}^2 > \rho_1^4$ (empirical GELU-MLP $R^2(z_2) = 0.9989$ even at $\rho_2 = 0$).
   - **Fix B (Passive Pair-SIGReg):** Penalizing nonlinear predictability of the linear transition residual with explicit Bernoulli weight $\beta_{\mathrm{pen}} \ge \frac{1}{\rho_n^2(1-\rho_1)^2}$ locally stabilizes all anisotropic spectra in all dimensions $n \ge 2$.

## Repository Structure

```text
jepa-identifiability/
├── lean/
│   └── JepaIdentifiability.lean     # 20 Lean 4.37 theorems (zero Mathlib, zero sorry, zero native_decide)
├── paper/
│   ├── jepa_identifiability.tex     # Complete LaTeX manuscript
│   ├── jepa_identifiability.pdf     # Compiled 12-page PDF (0 warnings, 0 overfull hboxes)
│   └── figures/                     # Publication PDF & PNG figures (fig1–fig4)
├── scripts/
│   ├── verify_counterexamples.py    # Exact Hermite spectrum, K-fold maps, & C^infty ODE flow
│   ├── run_experiments.py           # GELU-MLP training across all 3 Gaussian phases & Pearson worlds
│   └── make_figures.py              # Reproduces all 4 publication figures
├── results/
│   └── experiment_results.json      # Exact JSON metrics from all experiments
└── LICENSE                          # MIT License
```

## Independent Verification & Reproduction

### 1. Machine-Check All 20 Theorems in Lean 4 (Zero External Dependencies)
Requires Lean 4.37+ (standard library only — no Mathlib download required):
```bash
lean lean/JepaIdentifiability.lean
```
Expected result: exit code `0`, zero warnings, zero `sorry`, and `#print axioms` listing only `[propext, Classical.choice, Quot.sound]`.

### 2. Verify Analytical Counterexamples & $C^\infty$ Flow
```bash
python3 scripts/verify_counterexamples.py
```

### 3. Reproduce Neural GELU-MLP Experiments & Figures
```bash
python3 scripts/run_experiments.py
python3 scripts/make_figures.py
```

## License

MIT License. See [`LICENSE`](LICENSE).
