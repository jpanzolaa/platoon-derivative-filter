"""v3 experiments: noise, length, delay, curvature steps, 10 Hz sensor and optimiser-run spread."""
import json
import os
import time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
D = ROOT / "outputs" / "v3" / "data"
LEVELS = {"Low": (.01, .5), "Medium": (.03, 1.5), "High": (.05, 3.)}
PAIRS = (("FOPID", "PID"), ("FOPIDF", "PIDF"), ("PIDF", "PID"), ("FOPIDF", "FOPID"), ("PIDF", "FOPID"), ("PIDF", "Nonlinear"),
         ("FOPIDF", "PID2"), ("PID2", "PIDF"))


def kind(c):
    return "Nonlinear" if c == "Nonlinear" else "PID"


def job(a):
    from src.platoon_v2 import core
    from src.platoon_v2.simulate import simulate
    exp, cond, q, lev, seeds, kw = a
    kw = dict(kw)
    if kw.pop("square", False):
        kw["ref"] = core.rounded_square
    sd, st = LEVELS[lev]
    return [dict(exp=exp, cond=cond, controller=q["controller"], policy=q["policy"], budget=q["budget"], run=q["seed"],
                 seed=r["seed"], rmse=1e3 * r["rmse"], tv=r["tv"], sat=r["sat"], gap=r["gap_any"], collision=r["collision"],
                 **{f"r{i + 2}": 1e3 * v for i, v in enumerate(r["rmse_i"])})
            for r in simulate(kind(q["controller"]), q["params"], q["policy"], seeds=seeds, sigma_d=sd, sigma_th_deg=st, **kw)]


def compare(d, by, value="rmse"):
    rng, out = np.random.default_rng(0), []
    for k, g in d.groupby(by):
        v = g.pivot(index="seed", columns="controller", values=value)
        ix = rng.integers(len(v), size=(5000, len(v)))
        for a, b in PAIRS:
            if a not in v or b not in v:
                continue
            x, y = v[a].values, v[b].values
            bs = 100 * (x[ix].mean(1) / y[ix].mean(1) - 1)
            out.append(dict(zip(by, k)) | dict(a=a, b=b, mean_a=x.mean(), mean_b=y.mean(), pct=100 * (x.mean() / y.mean() - 1),
                       lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), wins=int((x < y).sum()), n=len(x), p=stats.wilcoxon(x - y).pvalue))
    r = pd.DataFrame(out)
    o = r.p.argsort().values
    r.loc[o, "p_holm"] = np.minimum(np.maximum.accumulate(r.p.values[o] * (len(r) - np.arange(len(r)))), 1)
    return r


if __name__ == "__main__":
    t = time.time()
    load = lambda *f: [q for x in f for q in json.loads((D / x).read_text())]
    tun = load("tuning.json", "tuning2.json")
    ch = lambda n, k=10: [list(range(s, min(s + k, n + 1))) for s in range(1, n + 1, k)]
    J = []
    for q in tun:
        for s in ch(30):
            J += [("noise", l, q, l, s, {}) for l in LEVELS]
        for s in ch(20):
            J += [("length", "N15", q, "Low", s, dict(n_robots=15)), ("curv", "steps", q, "Low", s, dict(square=True)),
                  ("sensor", "10 Hz", q, "Medium", s, dict(hold=10))]
            J += [("delay", str(10 * d), q, "Low", s, dict(delay=d)) for d in (0, 1, 3, 5, 10)]
    for q in load("tuning_A.json", "tuning2_A.json") + tun:
        J.append(("runs", "Medium", q, "Medium", list(range(1, 11)), {}))
    J.sort(key=lambda j: -j[5].get("n_robots", 8))
    with ProcessPoolExecutor(9) as ex:
        d = pd.DataFrame([r for x in ex.map(job, J) for r in x])
    d.to_csv(D / "experiments.csv", index=False)
    compare(d[d.exp != "runs"], ["exp", "cond", "policy", "budget"]).to_csv(D / "stats.csv", index=False)
    print(len(J), round(time.time() - t), "s")
