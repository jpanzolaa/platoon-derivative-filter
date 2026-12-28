"""Figures of the v3 study and Webots analysis (outputs/v3/data/webots.csv)."""
import json
import os
import sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
D, F, W = (ROOT / "outputs" / "v3" / s for s in ("data", "figures", "webots"))
# colour = structure (integer / fractional), line and marker fill = filter (fixed / tuned)
COL = {"Nonlinear": "#2a78d6", "PID": "#eb6834", "FOPID": "#1baf7a", "PIDF": "#eb6834", "PID2": "#4a3aa7", "FOPIDF": "#1baf7a"}
MK = {"Nonlinear": "o", "PID": "s", "FOPID": "^", "PIDF": "D", "PID2": "P", "FOPIDF": "v"}
LS = {"Nonlinear": "-.", "PID": ":", "FOPID": ":", "PIDF": "-", "PID2": "-", "FOPIDF": "-"}
LAB = {"Nonlinear": "Nonlinear", "PID": "PID, fixed filter", "FOPID": "FOPID, fixed filter",
       "PIDF": "PID, tuned filter", "PID2": "PID, 2nd-order filter", "FOPIDF": "FOPID, tuned filter"}
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    for e in ("png", "pdf"):
        fig.savefig(F / f"{name}.{e}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def web(a):
    from src.platoon_v2.simulate import SUB, min_gap, simulate, true_errors
    q, N = a
    fs = sorted(W.glob(f"{'n10_' if N == 10 else 'b'}{'b' if N == 10 else ''}{q['budget']:.0f}_{q['controller']}_{q['policy']}_*.npz"))
    if not fs:
        return []
    seeds = [int(f.stem.rsplit("_", 1)[1]) for f in fs]
    k = dict(sigma_d=.03, sigma_th_deg=1.5) if N == 10 else dict(sigma_d=.01, sigma_th_deg=.5)
    out, K = simulate("Nonlinear" if q["controller"] == "Nonlinear" else "PID", q["params"], q["policy"], n_robots=N, seeds=seeds, keep=True, **k)
    rows = []
    for j, f in enumerate(fs):
        z = np.load(f)
        X, Y = z["pose"][::SUB, :, 0], z["pose"][::SUB, :, 1]
        E = true_errors(X, Y, np.arctan2(2, 1), q["policy"], .05)
        tel, n = z["tel"][2:, 1:], min(len(X), len(K["X"]))
        cr = np.hypot(X[:n] - K["X"][:n, j], Y[:n] - K["Y"][:n, j])[:, 1:]
        rows.append(dict(N=N, controller=q["controller"], policy=q["policy"], budget=q["budget"], seed=seeds[j], rmse=1e3 * np.sqrt((E**2).mean()),
                         python=1e3 * out[j]["rmse"], cross=1e3 * np.sqrt((cr**2).mean()), gap=min_gap(X, Y)[1], sat=np.nanmean(tel[..., 2]),
                         tv=np.nanmean(np.abs(np.diff(tel[..., :2], axis=0))) / .01, py_tv=out[j]["tv"], us=np.nanmedian(tel[..., 3]),
                         **{f"r{i + 2}": 1e3 * v for i, v in enumerate(np.sqrt((E**2).mean(0)))}, **{f"p{i + 2}": 1e3 * v for i, v in enumerate(out[j]["rmse_i"])}))
    return rows


if __name__ == "__main__":
    tun = [q for f in ("tuning.json", "tuning2.json") for q in json.loads((D / f).read_text())]
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 9))) as ex:
        w = pd.DataFrame([r for x in ex.map(web, [(q, N) for q in tun for N in (6, 10)]) for r in x])
    w.to_csv(D / "webots.csv", index=False)
    from run_v3_experiments import compare
    st = compare(w, ["N", "policy", "budget"]); st.to_csv(D / "webots_stats.csv", index=False)
    g = w.groupby(["N", "policy", "budget", "controller"])
    print(g[["rmse", "python", "cross", "sat", "tv", "py_tv", "us"]].mean().round(3).to_string()); print(g.gap.min().round(3).to_string()); print(g.size().unique(), st.round(4).to_string())

    d = pd.read_csv(D / "experiments.csv")
    e = d[(d.exp == "length") & (d.policy == "const_dist")]
    fig, ax = plt.subplots(1, 2, figsize=(7, 3.3), layout="constrained", sharey=True)
    for a, b, t in zip(ax, (10, 40), ("Low activity budget", "High activity budget")):
        for c in COL:
            v = e[(e.budget == b) & (e.controller == c)][[f"r{i}" for i in range(2, 16)]]
            a.plot(range(2, 16), v.mean(), color=COL[c], marker=MK[c], ls=LS[c], ms=4, lw=1.4, label=LAB[c], mfc=COL[c] if LS[c] == "-" else "white")
        a.set_title(t, fontsize=9); a.set_xlabel("Robot index i"); a.set_ylim(0)
    ax[0].set_ylabel("RMSE to true path (mm)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3); save(fig, "fig_length")

    r = d[(d.exp == "runs") & (d.policy == "const_dist") & (d.run < 100)].groupby(["budget", "controller", "run"])[["rmse", "tv"]].mean()
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8), layout="constrained")
    for a, b, t in zip(ax, (10, 40), ("Low activity budget", "High activity budget")):
        for i, c in enumerate(COL):
            v = r.loc[(b, c)].rmse
            a.plot(np.full(len(v), i) + np.linspace(-.12, .12, len(v)), v, MK[c], color=COL[c], mfc=COL[c] if LS[c] == "-" else "white", ms=6)
        a.set_xticks(range(6), ["Nonlin.", "PID\nfixed", "FOPID\nfixed", "PID\ntuned", "PID\n2nd ord.", "FOPID\ntuned"]); a.set_title(t, fontsize=9)
    ax[0].set_ylabel("Platoon RMSE (mm)"); save(fig, "fig_runs")

    x = w[(w.N == 10) & (w.policy == "const_dist") & (w.budget == 40)]
    fig, a = plt.subplots(figsize=(4.6, 3.6), layout="constrained")
    for c in COL:
        v = x[x.controller == c]
        a.errorbar(range(2, 11), v[[f"r{i}" for i in range(2, 11)]].mean(), v[[f"r{i}" for i in range(2, 11)]].std(), color=COL[c], marker=MK[c], ls=LS[c], ms=4.5, lw=1.4, elinewidth=.7, label=LAB[c], mfc=COL[c] if LS[c] == "-" else "white")
    a.set_ylim(0); a.set_xlabel("Robot index i"); a.set_ylabel("RMSE to true path (mm)"); fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=2); save(fig, "fig_webots")
