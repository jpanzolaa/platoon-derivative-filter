"""Recomputes the platoon errors of the 165 Webots runs from the stored poses and compares them with webots.csv."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.platoon_v2.simulate import true_errors

D = Path(__file__).resolve().parent / "outputs/v3"
w = pd.read_csv(D / "data/webots.csv"); worst = 0.0
for _, q in w.iterrows():
    f = D / "webots_poses" / f"{'n10_' if q.N == 10 else ''}b{q.budget:.0f}_{q.controller}_{q.policy}_{q.seed}.npz"
    P = np.load(f)["pose"].astype(float)
    e = 1e3 * np.sqrt((true_errors(P[:, :, 0], P[:, :, 1], np.arctan2(2, 1), q.policy, .05) ** 2).mean())
    worst = max(worst, abs(e / q.rmse - 1))
print(f"{len(w)} runs, largest relative difference {worst:.1e}")
