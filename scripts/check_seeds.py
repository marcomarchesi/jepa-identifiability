"""Low-budget sensitivity study. Training, probe fitting and testing use disjoint draws."""
import json
from pathlib import Path

import numpy as np

from run_experiments import sample_gaussian_ou, train_jepa


def run(seed, rhos, method):
    rng = np.random.default_rng(seed + 5000)
    z, zp = sample_gaussian_ou(8192, rhos, rng)
    model = train_jepa(z, zp, mode=method, steps=600, batch_size=256,
                       seed=seed, return_model=True)
    states = rng.standard_normal((8192, 2))
    features, _ = model.forward(states)
    x = np.column_stack([features, np.ones(len(features))])
    coef = np.linalg.lstsq(x[:4096], states[:4096], rcond=None)[0]
    target = states[4096:]
    error = target - x[4096:] @ coef
    r2 = 1 - np.sum(error**2, axis=0) / np.sum((target - target.mean(axis=0))**2, axis=0)
    return dict(seed=seed, rhos=rhos, method=method, r2=r2.tolist())


if __name__ == "__main__":
    rows = []
    for rhos in ([0.88, 0.70], [0.97, 0.15]):
        for method in ("vicreg", "sigreg_gaussian"):
            samples = [run(seed, rhos, method) for seed in range(5)]
            rows.extend(samples)
            values = [row["r2"][1] for row in samples]
            print(rhos, method, "median, min, max:", np.median(values), min(values), max(values))
    path = Path(__file__).resolve().parents[1] / "results" / "heldout.json"
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
