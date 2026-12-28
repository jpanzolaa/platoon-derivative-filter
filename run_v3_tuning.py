"""
v3 tuning: 2 x 2 design {integer, fractional orders} x {derivative filter Nf = 10, Nf tuned},
plus the nonlinear law. Same optimiser, evaluations, objective and activity budget.
Stage A: 4 independent differential-evolution runs per arm (random starts, 32 x 31).
Stage B: one more run (32 x 16) per arm from its own stage-A optima; the arms that contain
another one also receive the optima of the arms they contain. This favours the richer
controllers, i.e. it is conservative for the claim that fractional orders do not help.
Resumes from outputs/v3/data/tuning_A.json.
"""
import json
import os
import time
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "outputs" / "v3" / "data"
NP, SEEDS = 32, (9001, 9002)
G = dict(Kc=(.03, 20, 1), Ti=(.03, 3000, 1), Td=(1e-4, 5, 1), ky=(2, 5000, 1))
FR, FI = dict(lam=(.3, 1.6, 0), mu=(.1, 1.6, 0)), dict(Nf=(.1, 100, 1))
SPACE = {"Nonlinear": dict(zeta=(.03, 20, 1), g=(.5, 5000, 1)), "PID": G, "PIDF": G | FI,
         "FOPID": G | FR, "FOPIDF": G | FR | FI}
SUBSETS = {"PIDF": ["PID"], "FOPID": ["PID"], "FOPIDF": ["PID", "PIDF", "FOPID"]}
CASES = (("const_dist", 10.), ("const_dist", 40.), ("const_time", 10.))
DEF = dict(lam=1., mu=1., Nf=10.)


def bounds(name):
    return (np.array([v[i] for v in SPACE[name].values()], float) for i in range(3))


def enc(name, p):
    lo, hi, lg = bounds(name)
    x = np.array([p.get(k, DEF.get(k)) for k in SPACE[name]], float)
    return np.where(lg > 0, np.log(x / lo) / np.log(hi / lo), (x - lo) / (hi - lo))


def dec(name, U):
    lo, hi, lg = bounds(name)
    return np.where(lg > 0, lo * (hi / lo) ** U, lo + (hi - lo) * U)


def cost(name, policy, budget, U):
    from src.platoon_v2.simulate import simulate
    P = dec(name, U)
    J = np.zeros(len(U))
    for q in simulate("Nonlinear" if name == "Nonlinear" else "PID", {k: P[:, i] for i, k in enumerate(SPACE[name])},
                      policy, seeds=SEEDS, sigma_d=.03, sigma_th_deg=1.5):
        c = 1e3 * q["rmse"] * (1 + 5 * max(0., q["tv"] / budget - 1)) + 1e3 * q["collision"]
        J[q["param"]] += (c if np.isfinite(c) else 1e6) / len(SEEDS)
    return J


def tune(a):
    name, policy, budget, seed, gens, warm = a
    rng = np.random.default_rng(seed)
    d = len(SPACE[name])
    U = (np.argsort(rng.random((NP, d)), 0) + rng.random((NP, d))) / NP
    for i, p in enumerate(warm):
        U[i] = np.clip(enc(name, p), 0, 1)
    J = cost(name, policy, budget, U)
    hist = [J.min()]
    for _ in range(gens):
        x, y = rng.integers(NP, size=(2, NP))
        F = rng.uniform(.4, .9, (NP, 1))
        V = U + F * (U[J.argmin()] - U) + F * (U[x] - U[y])
        V = np.where((V < 0) | (V > 1), rng.random((NP, d)), V)
        cr = rng.random((NP, d)) < .8
        cr[np.arange(NP), rng.integers(d, size=NP)] = True
        V = np.where(cr, V, U)
        Jv = cost(name, policy, budget, V)
        m = Jv <= J
        U[m], J[m] = V[m], Jv[m]
        hist.append(J.min())
    p = dict(zip(SPACE[name], map(float, dec(name, U[J.argmin()][None])[0])))
    return dict(controller=name, policy=policy, budget=budget, seed=seed, params=p, J=float(J.min()), hist=[float(h) for h in hist])


def stage(jobs, file):
    t, f = time.time(), OUT / file
    res = json.loads(f.read_text()) if f.exists() else []
    done = {(q["controller"], q["policy"], q["budget"], q["seed"]) for q in res}
    with ProcessPoolExecutor(9) as ex:
        for h in as_completed([ex.submit(tune, j) for j in jobs if j[:4] not in done]):
            q = h.result(); res.append(q); f.write_text(json.dumps(res))
            print(file, len(res), q["controller"], q["policy"], q["budget"], q["seed"], round(q["J"], 3), round(time.time() - t), flush=True)
    return res


if __name__ == "__main__":
    order = ("FOPIDF", "PIDF", "FOPID", "PID", "Nonlinear")
    A = stage([(c, p, b, s, 30, []) for s in range(4) for p, b in CASES for c in order], "tuning_A.json")
    best = lambda c, p, b: [q["params"] for q in A if (q["controller"], q["policy"], q["budget"]) == (c, p, b)]
    B = stage([(c, p, b, 100, 15, sum((best(k, p, b) for k in [c] + SUBSETS.get(c, [])), [])) for p, b in CASES for c in order], "tuning_B.json")
    (OUT / "tuning.json").write_text(json.dumps([{k: v for k, v in q.items() if k != "hist"} for q in B], indent=1))
