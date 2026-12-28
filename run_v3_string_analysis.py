"""
Along-track error propagation, theory vs. simulator.

Constant distance: reference r_i = s_{i-1}(t) - L, but the locally estimated
feed-forward is the predecessor speed when it was at that point, s'_{i-1}(t - tau),
tau = L / v0. With s_i' = s'_{i-1}(t - tau) + C(s) e_i,
    Gamma(s) = S_i / S_{i-1} = (s exp(-s tau) + C) / (s + C),
    |Gamma(jw)| <= 1  <=>  Re C sin(w tau) <= Im C (1 - cos(w tau)).
With the actual estimator (quadratic fit A0, slope A1 over 2 s; current arc length
extrapolated from the newest centre, h = 1 s old):
    Gamma = (A1 exp(-s tau) + C exp(-s h)(A0 + h A1)) / (s + C)      constant distance
    Gamma = exp(-s Tf) (A1 + C A0) / (s + C)                         constant time
Checked by driving the full simulator on a straight line with a modulated speed.
"""
import json
import os
import sys
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
D = ROOT / "outputs" / "v3" / "data"
V0, A = 0.07, 0.005


def C_of(name, p, w, v0=V0):
    s = 1j * w
    if name == "Nonlinear":
        return np.full(len(w), 2 * p["zeta"] * np.sqrt(p["g"]) * v0, complex)
    if name == "PID2":
        return p["Kc"] * (1 + 1 / (p["Ti"] * s) + (p["Td"] * s + p["T2"] * s**2) / (1 + 2 * p["zf"] * s / p["wf"] + (s / p["wf"])**2))
    lam, mu = p.get("lam", 1.0), p.get("mu", 1.0)
    return p["Kc"] * (1 + 1 / (p["Ti"] * s**lam) + p["Td"] * s**mu / (p["Td"] / p.get("Nf", 10.0) * s**mu + 1))


def gamma(C, w, tau):
    s = 1j * w
    return (s * np.exp(-s * tau) + C) / (s + C)


def gamma_full(C, w, tau, policy):
    k = np.arange(-100, 101) * .01
    F = np.linalg.pinv(np.stack([np.ones(201), k, k**2], 1))
    E = np.exp(1j * np.outer(k, w))
    A0, A1 = F[0] @ E, F[1] @ E
    s = 1j * w
    if policy == "const_time":
        return (A1 + C * A0) / (s + C)
    return (A1 * np.exp(-s * tau) + C * np.exp(-s) * (A0 + A1)) / (s + C)


class Line:
    def __init__(self, w): self.w = w
    def __call__(self, t):
        return V0 * t + A / self.w * (1 - np.cos(self.w * t)), 0.0, 0.0, V0 + A * np.sin(self.w * t), 0.0


def measure(a):
    from src.platoon_v2.simulate import simulate
    name, budget, policy, p, w = a
    per = 2 * np.pi / w
    n = max(2, int(np.ceil(60 / per)))
    t_end = 60 + n * per
    _, K = simulate("Nonlinear" if name == "Nonlinear" else "PID", p, policy, n_robots=4, t_end=t_end, ref=Line(w), keep=True)
    X = K["X"][:, 0]; t = np.arange(len(X)) * .05
    m = t >= t_end - n * per
    B = np.stack([np.ones(m.sum()), t[m], np.cos(w * t[m]), np.sin(w * t[m])], 1)
    c = np.linalg.lstsq(B, X[m], rcond=None)[0]
    amp = np.hypot(c[2], c[3])
    return dict(controller=name, budget=budget, policy=policy, w=w, g21=amp[1] / amp[0], g32=amp[2] / amp[1], g43=amp[3] / amp[2])


if __name__ == "__main__":
    tun = [q for f in ("tuning.json", "tuning2.json") for q in json.loads((D / f).read_text())]
    sel = [q for q in tun if q["budget"] == 10 or q["policy"] == "const_dist"]
    W = (.1, .2, .4, .7, 1.0, 1.5)
    J = [(q["controller"], q["budget"], q["policy"], q["params"], w) for q in sel for w in (W if q["policy"] == "const_dist" else (.2, .7, 1.0, 1.5))]
    with ProcessPoolExecutor(int(os.environ.get("NPROC", 9))) as ex:
        r = pd.DataFrame(ex.map(measure, J))
    tau = .2 / V0
    par = {(q["controller"], q["budget"], q["policy"]): q["params"] for q in sel}
    one = lambda c, b, p, w: C_of(c, par[c, b, p], np.array([w]))
    r["ideal"] = [abs(gamma(one(c, b, p, w), np.array([w]), tau))[0] if p == "const_dist" else 1.0
                  for c, b, p, w in zip(r.controller, r.budget, r.policy, r.w)]
    r["full"] = [abs(gamma_full(one(c, b, p, w), np.array([w]), tau, p))[0]
                 for c, b, p, w in zip(r.controller, r.budget, r.policy, r.w)]
    r.to_csv(D / "string_gain.csv", index=False)
    print(r.round(4).to_string())
    print("max |full/sim - 1|:", (r.full / r.g21 - 1).abs().groupby(r.policy).max().to_dict())
    w = np.linspace(.005, 6, 12000)
    rows = []
    for (c, b, p), q in par.items():
        C = C_of(c, q, w)
        g, gi = abs(gamma_full(C, w, tau, p)), abs(gamma(C, w, tau))
        i, j = g.argmax(), gi.argmax()
        C5 = C_of(c, q, np.array([1.0]))[0]
        rows.append(dict(controller=c, budget=b, policy=p, peak_full=g[i], w_full=w[i], peak_ideal=gi[j] if p == "const_dist" else 1.0, w_ideal=w[j] if p == "const_dist" else np.nan,
                         argC_1rad=np.degrees(np.angle(C5)), absC_1rad=abs(C5)))
    t = pd.DataFrame(rows); t.to_csv(D / "string_peaks.csv", index=False); print(t.round(3).to_string())
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e3", "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42})
    from run_v3_figures import COL as col, MK as mk, LAB, LS
    fig, ax = plt.subplots(1, 2, figsize=(7, 3), layout="constrained", sharey=True)
    w = np.linspace(.02, 3, 800)
    for a, (p, b, ti) in zip(ax, (("const_dist", 40., "Constant distance, high activity budget"), ("const_time", 10., "Constant time headway"))):
        for c in (c for c in col if (c, b, p) in par):
            a.plot(w, abs(gamma_full(C_of(c, par[c, b, p], w), w, tau, p)), color=col[c], lw=1.6, ls=LS[c])
            m = r[(r.controller == c) & (r.budget == b) & (r.policy == p)]
            a.plot(m.w, m.g21, mk[c], color=col[c], ms=5); a.plot([], [], marker=mk[c], ls=LS[c], color=col[c], label=LAB[c])
        a.axhline(1, color="#555555", lw=.8, ls="--"); a.set_title(ti, fontsize=9); a.set_xlabel(r"$\omega$ (rad/s)")
    ax[0].set_ylabel(r"$|\Gamma(j\omega)|$")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    for e in ("png", "pdf"):
        fig.savefig(ROOT / "outputs" / "v3" / "figures" / f"fig7_string_gain.{e}", dpi=300, bbox_inches="tight")
