"""Batched kinematic platoon simulation with metrics against the TRUE path."""
from __future__ import annotations

import numpy as np

from .core import (AXLE, BODY_DIAMETER, DT, L_DIST, SEP0, T_HEAD, WHEEL_RADIUS, NonlinearCtrl,
                   PathEstimator, figure8, make_controller, saturate, wrap)

SUB = 5     # metric subsampling (every 0.05 s)


def true_errors(X, Y, th0, policy, dts):
    """
    Position error of each follower w.r.t. the ideal point on the true path of
    its predecessor (L behind along the arc, or T_HEAD earlier). X, Y: (T, N).
    """
    T, N = X.shape
    npre = int(np.ceil(6 * T_HEAD / dts))
    pre = np.arange(-npre, 0) * dts * SEP0 / T_HEAD
    tt = np.arange(-npre, T) * dts
    E = np.empty((T, N - 1))
    for i in range(1, N):
        px = np.r_[X[0, i - 1] + pre * np.cos(th0), X[:, i - 1]]
        py = np.r_[Y[0, i - 1] + pre * np.sin(th0), Y[:, i - 1]]
        if policy == "const_time":
            q, ax = tt[npre:] - T_HEAD, tt
        else:
            ax = np.r_[0.0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]
            q = ax[npre:] - L_DIST
        E[:, i - 1] = np.hypot(X[:, i] - np.interp(q, ax, px), Y[:, i] - np.interp(q, ax, py))
    return E


def min_gap(X, Y):
    """Smallest centre distance between consecutive robots, and between any two."""
    N = X.shape[1]
    adj = np.hypot(np.diff(X, axis=1), np.diff(Y, axis=1)).min()
    best = adj
    for d in range(2, N):
        best = min(best, np.hypot(X[:, d:] - X[:, :-d], Y[:, d:] - Y[:, :-d]).min())
    return adj, best


def simulate(name, params, policy, n_robots=8, seeds=(0,), sigma_d=0.0, sigma_th_deg=0.0,
             delay=0, t_end=150.0, ref=figure8, keep=False, hold=1):
    """
    params values may be arrays of length P; the batch is P x len(seeds)
    (parameter index varies slowest). Seeds give common random numbers.
    """
    seeds = list(seeds)
    P = max(np.size(v) for v in params.values())
    S, B, R = len(seeds), P * len(seeds), n_robots - 1
    par = {k: np.repeat(np.broadcast_to(np.asarray(v, float), (P,)), S) for k, v in params.items()}
    n = int(round(t_end / DT)) + 1
    noise = np.stack([np.random.default_rng(s).standard_normal((n, R, 2)) for s in seeds], 1)
    if hold > 1:
        noise = np.repeat(noise[::hold], hold, 0)[:n]
    noise = noise * [sigma_d, np.deg2rad(sigma_th_deg)]

    x0, y0, th0 = ref(0.0)[:3]
    i = np.arange(n_robots)
    x = np.tile(x0 - i * SEP0 * np.cos(th0), (B, 1))
    y = np.tile(y0 - i * SEP0 * np.sin(th0), (B, 1))
    th = np.full((B, n_robots), th0)
    est = PathEstimator(x[:, 1:], y[:, 1:], th[:, 1:], policy)
    lead = NonlinearCtrl(0.9, 50.0)
    ctrl = make_controller(name, (B, R), par)
    q = []
    v, w = np.empty((B, n_robots)), np.empty((B, n_robots))
    XS, YS = [], []
    tv, satc, wpk = np.zeros((B, R)), np.zeros((B, R)), None
    VW = []
    for k in range(n):
        if k % SUB == 0:
            XS.append(x.copy()); YS.append(y.copy())
        xr, yr, tr, vf, wf = ref(k * DT)
        c, s = np.cos(th[:, 0]), np.sin(th[:, 0])
        dx, dy = xr - x[:, 0], yr - y[:, 0]
        v[:, 0], w[:, 0] = lead(c * dx + s * dy, -s * dx + c * dy, wrap(tr - th[:, 0]), vf, wf)

        fx, fy, ft = x[:, 1:], y[:, 1:], th[:, 1:]
        dx, dy = x[:, :-1] - fx, y[:, :-1] - fy
        nk = np.tile(noise[k], (P, 1, 1))
        q.append((np.maximum(np.hypot(dx, dy) + nk[..., 0], 0.01),
                  np.arctan2(dy, dx) - ft + nk[..., 1]))
        if len(q) > delay + 1:
            q.pop(0)
        D, ta = q[0]
        est.push(fx + D * np.cos(ft + ta), fy + D * np.sin(ft + ta))
        xr, yr, tr, vf, wf = est.reference()
        c, s = np.cos(ft), np.sin(ft)
        dx, dy = xr - fx, yr - fy
        v[:, 1:], w[:, 1:] = ctrl(c * dx + s * dy, -s * dx + c * dy, wrap(tr - ft), vf, wf)
        vs, ws, wl, wr, sat = saturate(v, w)
        ctrl.freeze(sat[:, 1:])
        satc += sat[:, 1:]
        if wpk is not None:
            tv += 0.5 * (np.abs(wl[:, 1:] - wpk[0]) + np.abs(wr[:, 1:] - wpk[1]))
        wpk = (wl[:, 1:], wr[:, 1:])
        if keep and k % SUB == 0:
            VW.append((vs.copy(), ws.copy()))
        x = x + DT * vs * np.cos(th)
        y = y + DT * vs * np.sin(th)
        th = wrap(th + DT * ws)

    X, Y = np.array(XS), np.array(YS)
    out = []
    for b in range(B):
        E = true_errors(X[:, b], Y[:, b], th0, policy, SUB * DT)
        adj, anyg = min_gap(X[:, b], Y[:, b])
        rm = np.sqrt((E**2).mean(0))
        out.append(dict(param=b // S, seed=seeds[b % S], rmse=np.sqrt((E**2).mean()), rmse_i=rm,
                        max_i=E.max(0), tv=tv[b].mean() / t_end, tv_i=tv[b] / t_end,
                        sat=satc[b].mean() / n, gap_adj=adj, gap_any=anyg,
                        collision=anyg < BODY_DIAMETER))
    if keep:
        return out, dict(X=X, Y=Y, v=np.array([a for a, _ in VW]), w=np.array([a for _, a in VW]))
    return out
