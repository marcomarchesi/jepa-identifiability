# Literature comparison, 16 December 2026

This is a targeted review of identifiable overlap in temporal representation learning, including public work found for 2–16 December. It is not a systematic review or a priority determination.

| Work | Overlap and limits |
|---|---|
| [Klindt, LeCun and Balestriero](https://arxiv.org/abs/2605.26379) | Isotropic Gaussian recovery motivates the multi-timescale question. The non-Gaussian examples here also change the transition model and target law. |
| [Balestriero and LeCun](https://arxiv.org/pdf/2610.39302), §2.1 | Shared positive pairs and uniqueness can give agreement up to rotation. Their spectral result concerns second moments. Our strict-gap example shows that even perfect agreement can lose a state coordinate. |
| [Li](https://arxiv.org/abs/2611.16182) | Identical-state positives remove the needed eigengap. Our example uses nontrivial temporal transitions. |
| [Li and Song, 4 December](https://arxiv.org/abs/2612.07779) | Distractors, inverse dynamics and plan ranking. Our action criterion assumes a Gaussian forward model. State recovery alone cannot establish good planning. |
| [Oved and Wolf, 7 December](https://arxiv.org/abs/2612.11606) | Horizon-dependent planning failure concerns downstream execution. Our theorem establishes a collision in latent distance. |
| [Zaouidi et al., 12 December](https://arxiv.org/abs/2612.19921) | Temporal feature learning in sparse autoencoders. Different objective and interpretability task. |
| [Wang and Gao, 15 December](https://arxiv.org/pdf/2612.24874), Proposition 2 and Appendices B.5–B.6 | Closest prior work. Gaussian whitening, weighted second variation and joint PairSIGReg already appear here. Setting their weights to one yields our Hessian blocks. We reduce the equal-weight test over every degree and dimension to one explicit boundary and exact tricritical point $r_{\mathrm{tri}}=(11-\sqrt{57})/4$. Crucially, their global PairSIGReg argument assumes invertibility (information preservation) and requires joint two-time density matching. Our CK-SIGReg theorem proves **global** passive identifiability in every dimension $n\ge2$ and for every anisotropic spectrum **without assuming invertibility**, using only single-time Gaussian matching and the observable two-step Chapman–Kolmogorov defect $\mathcal{R}_{\mathrm{CK}}(h)=S_{2\Delta}(h)-\|A_h\|_F^2$. |
| [SADL](https://arxiv.org/abs/2611.21596) and [INTACT](https://arxiv.org/abs/2607.26056) | Earlier preprints discussed in December. Encoder variation under projection and inverse control address separate failure mechanisms. |

Before submission, seek an independent proof review of the all-degree reduction and compare against any updated versions of the closest work. The finite-sample experiments are illustrative.
