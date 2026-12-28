"""Loop margins of the along-track loop L = C(s)/s (kinematic model) for the v3 gains."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_v3_string_analysis import C_of

D = Path(__file__).resolve().parent / "outputs/v3/data"
w = np.logspace(-3, 2.3, 200001)
rows = []
for f in ("tuning.json", "tuning2.json"):
    for q in json.loads((D / f).read_text()):
        C = C_of(q["controller"], q["params"], w)
        L = C / (1j * w)
        S = 1 / (1 + L)
        x = np.flatnonzero((abs(L[:-1]) >= 1) & (abs(L[1:]) < 1) | (abs(L[:-1]) < 1) & (abs(L[1:]) >= 1))
        pm = np.degrees(np.angle(-L[x])) % 360
        ph = lambda o: np.degrees(np.angle(C[np.argmin(abs(w - o))]))
        rows.append(dict(controller=q["controller"], policy=q["policy"], budget=q["budget"], Ms=abs(S).max(), pm=pm.min(),
                         delay_margin_ms=1e3 * (np.radians(pm) / w[x]).min(), wc=w[x].max(), Cmax=abs(C[w > .5]).max(), w_Cmax=w[w > .5][abs(C[w > .5]).argmax()],
                         Cinf=abs(C[-1]), arg05=ph(.5), arg1=ph(1), arg2=ph(2)))
t = pd.DataFrame(rows); t.to_csv(D / "margins.csv", index=False); print(t.round(2).to_string())

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_v3_figures import COL, LAB, LS, save
tun = {(q["controller"], q["policy"], q["budget"]): q["params"] for f in ("tuning.json", "tuning2.json") for q in json.loads((D / f).read_text())}
v = np.logspace(-1, 2, 1500)
fig, ax = plt.subplots(2, 2, figsize=(7, 4.4), layout="constrained", sharex=True, sharey="row")
for j, (b, t) in enumerate(((10., "Low activity budget"), (40., "High activity budget"))):
    for c in COL:
        C = C_of(c, tun[c, "const_dist", b], v)
        ax[0, j].loglog(v, abs(C), color=COL[c], ls=LS[c], lw=1.4, label=LAB[c])
        ax[1, j].semilogx(v, np.degrees(np.unwrap(np.angle(C))), color=COL[c], ls=LS[c], lw=1.4)
    ax[0, j].set_title(t, fontsize=9); ax[1, j].set_xlabel(r"$\omega$ (rad/s)")
ax[0, 0].set_ylabel(r"$|C(j\omega)|$ (1/s)"); ax[1, 0].set_ylabel(r"$\arg C(j\omega)$ (deg)")
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3); save(fig, "fig_bode")
