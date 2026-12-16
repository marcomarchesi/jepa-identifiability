"""Build the paper's numerical table and held-out summary from the two result files."""
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
data = json.loads((root / "results/experiment_results.json").read_text())
seeds = json.loads((root / "results/heldout.json").read_text())
out = []
methods = {"vicreg": "Whitening", "sigreg_gaussian": "Gaussian penalty",
           "pair_sigreg": "Quad residual"}


def row(*columns):
    out.append(" & ".join(f"{x:.4f}" if isinstance(x, float) else x for x in columns) + r" \\")


def coords(d):
    return f"({d['rho1']:.2f}, {d['rho2']:.2f})"


e = data["exp1_gaussian_phases"]
for name, record in [("I", e["phase1_both_succeed"]), ("II", e["phase2_sigreg_wins"]),
                     ("III", e["phase3_both_fail"]), ("III", data["exp1_phase3_moderate"])]:
    for key, label in methods.items():
        if key in record:
            d = record[key]
            row(name + " " + coords(record), label, d["align"], d["linear_align"],
                d["r2_z1"], d["r2_z2"], d["r2_h2"])
    out.append(r"\midrule")
d = e["action_fix_extreme"]
row("Controlled " + coords(d), "Action-JEPA", "---", "---", d["r2_z1"], d["r2_z2"], "---")
out.append(r"\midrule")
for key in ("exp2_cubic_vs_quad", "exp2_cubic_vs_quad_sharp"):
    g = data[key]
    for family, label in (("ou", "OU"), ("jacobi", "Uniform")):
        d = g[family]
        row(label + " " + coords(g), "Whitening", d["align"], g["rho1"] + g["rho2"],
            d["r2_z1"], d["r2_z2"], d.get("r2_h2", "---"))
out.append(r"\midrule")
for family, record in data["exp3_pearson_sigreg"].items():
    for key, d in record.items():
        row("Uniform" if family == "uniform" else "Exponential",
            "Gaussian penalty" if key == "gaussian_sigreg" else "Matched penalty",
            "---", "1.7000", r"\multicolumn{2}{c}{mean $R^2 = %.4f$}" % d["mean_r2"],
            f"{d['mcc']:.4f} (MCC)")
out.append(r"\midrule")
d = data["exp4_dim_mismatch"]
row(r"OU $m=3,n=2$", "Whitening", d["align"], f"opt. {d['theoretical_align']:.4f}",
    r"\multicolumn{3}{c}{extra mode, degree-two $R^2 = %.4f$}" % d["r2_extra_on_deg2_hermite"])
(root / "paper/metrics.tex").write_text("\n".join(out + [r"\bottomrule"]) + "\n")
out = []
for rhos in ([0.88, 0.70], [0.97, 0.15]):
    for method in ("vicreg", "sigreg_gaussian"):
        rows = [r for r in seeds if r["rhos"] == rhos and r["method"] == method]
        assert sorted(r["seed"] for r in rows) == list(range(5))
        v = [r["r2"][1] for r in rows]
        row("(%.2f, %.2f)" % tuple(rhos), methods[method], *[f"{x:.5f}" for x in (median(v), min(v), max(v))])
(root / "paper/heldout.tex").write_text("\n".join(out + [r"\bottomrule"]) + "\n")
