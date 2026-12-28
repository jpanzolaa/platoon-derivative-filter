"""
Building blocks shared by the Python (kinematic) and Webots (physics) studies.

Everything is vectorised over arrays of shape (B, R): B independent platoons
(seeds / parameter sets) and R followers. Webots uses B = R = 1, so both
simulators execute exactly the same estimator, controllers and actuator limits.
"""
from __future__ import annotations

import numpy as np

from src.fractional import oustaloup_tf

# --- E-puck (limits from the Webots PROTO) ----------------------------------
WHEEL_RADIUS = 0.0200   # calibrated in Webots (path length vs. encoders)
AXLE = 0.0567          # effective axle, calibrated in Webots (heading vs. encoders)
MAX_WHEEL = 6.279
V_MAX = WHEEL_RADIUS * MAX_WHEEL
BODY_DIAMETER = 0.074

DT = 0.01
L_DIST = 0.2      # constant-distance spacing (m, along the path)
T_HEAD = 4.0      # constant time headway (s)
SEP0 = 0.2        # initial formation spacing (m)
OUST_BAND = (1e-3, 3e2)   # upper edge just below Nyquist (314 rad/s)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def sinc(x):
    return np.sinc(np.asarray(x) / np.pi)


# --- Reference trajectories --------------------------------------------------
def figure8(t, A=1.0, T=150.0):
    w1, w2 = 2 * np.pi / T, 4 * np.pi / T
    x, y = A * np.sin(w1 * t), A * np.sin(w2 * t)
    dx, dy = A * w1 * np.cos(w1 * t), A * w2 * np.cos(w2 * t)
    ddx, ddy = -A * w1**2 * np.sin(w1 * t), -A * w2**2 * np.sin(w2 * t)
    v2 = dx * dx + dy * dy
    return x, y, np.arctan2(dy, dx), np.sqrt(v2), (dx * ddy - dy * ddx) / v2


def rounded_square(t, side=1.0, r=0.25, v=0.07):
    """Straight segments joined by circular arcs: genuine curvature steps."""
    arc = 0.5 * np.pi * r
    s = v * t + 0.5 * side
    n = int(s // (side + arc))
    s -= n * (side + arc)
    x, y, th = -0.5 * side, 0.0, 0.0        # start of the bottom side
    for _ in range(n % 4):
        x += side * np.cos(th); y += side * np.sin(th)
        cx, cy = x - r * np.sin(th), y + r * np.cos(th)
        th += 0.5 * np.pi
        x, y = cx + r * np.sin(th), cy - r * np.cos(th)
    if s <= side:
        return x + s * np.cos(th), y + s * np.sin(th), wrap(th), v, 0.0
    x += side * np.cos(th); y += side * np.sin(th)
    cx, cy = x - r * np.sin(th), y + r * np.cos(th)
    th += (s - side) / r
    return cx + r * np.sin(th), cy - r * np.cos(th), wrap(th), v, v / r


# --- Actuator ----------------------------------------------------------------
def saturate(v, w):
    """Wheel-speed limit, scaling both wheels so that curvature is preserved."""
    wr = (v + 0.5 * AXLE * w) / WHEEL_RADIUS
    wl = (v - 0.5 * AXLE * w) / WHEEL_RADIUS
    s = np.maximum(1.0, np.maximum(np.abs(wr), np.abs(wl)) / MAX_WHEEL)
    return v / s, w / s, wl / s, wr / s, s > 1.0 + 1e-9


# --- Local path estimator ----------------------------------------------------
class PathEstimator:
    """
    Klancar's quadratic least-squares estimator with two corrections:
      * the window is defined in seconds (2 s) instead of 6 samples (0.05 s), so
        that its derivatives are usable under centimetre-level range noise;
      * arc length is accumulated over 0.5 s chords of the *fitted* path, not
        over raw noisy samples (which inflates it and shrinks the spacing).
    Before t = 0 the predecessor path is the straight segment of the known
    initial formation, so no controller starts from an artificial error.
    """

    HALF = 100      # half window (samples)
    CHORD = 50      # chord length (samples)
    J = 40          # stored chords (20 s of path)
    K = 4096        # ring size of fitted centres

    def __init__(self, x0, y0, th0, policy, dt=DT):
        self.dt, self.policy = dt, policy
        x0, y0, th0 = (np.asarray(a, float) for a in (x0, y0, th0))
        shp = x0.shape
        M, W = self.HALF, 2 * self.HALF + 1
        self.W = W
        tau = np.arange(-M, M + 1) * dt
        self.C = np.linalg.pinv(np.stack([np.ones(W), tau, tau**2], 1)).T   # (W, 3)
        u = np.stack([np.cos(th0), np.sin(th0)], -1)
        p = np.stack([x0, y0], -1) + SEP0 * u        # predecessor at t = 0
        vs = SEP0 / T_HEAD
        self.buf = np.empty(shp + (2, 2 * W))
        self.cen = np.zeros((self.K,) + shp + (2, 3))
        # sample k = -1, -2, ... are virtual (straight line at speed vs)
        for k in range(-W, 0):
            val = p + u * vs * k * dt
            self.buf[..., k % W] = val
            self.buf[..., k % W + W] = val
        for c in range(-self.K + M + 1, -M):
            self.cen[c % self.K, ..., 0] = p + u * vs * c * dt
            self.cen[c % self.K, ..., 1] = u * vs
        for c in range(-M, 0):      # windows still made of virtual samples only
            self.cen[c % self.K, ..., 0] = p + u * vs * c * dt
            self.cen[c % self.K, ..., 1] = u * vs
        self.k = -1
        self._ix = np.indices(shp)

    def push(self, xh, yh):
        self.k += 1
        i = self.k % self.W
        z = np.stack([xh, yh], -1)
        self.buf[..., i] = z
        self.buf[..., i + self.W] = z
        self.c = self.k - self.HALF             # newest fitted centre
        self.cen[self.c % self.K] = self.buf[..., i + 1:i + 1 + self.W] @ self.C

    def reference(self):
        h = self.HALF
        if self.policy == "const_time":
            q = np.full(self._ix.shape[1:], self.k - T_HEAD / self.dt)
        else:
            nodes = self.cen[(self.c - np.arange(self.J) * self.CHORD) % self.K]
            head = np.hypot(nodes[0, ..., 0, 1], nodes[0, ..., 1, 1]) * h * self.dt
            d = np.diff(nodes[..., 0], axis=0)
            S = head + np.concatenate([np.zeros((1,) + head.shape),
                                       np.cumsum(np.hypot(d[..., 0], d[..., 1]), 0)])
            j = np.clip(np.argmax(S >= L_DIST, axis=0), 1, None)
            S0 = np.take_along_axis(S, (j - 1)[None], 0)[0]
            S1 = np.take_along_axis(S, j[None], 0)[0]
            f = np.clip((L_DIST - S0) / np.maximum(S1 - S0, 1e-9), 0.0, 1.0)
            q = self.c - (j - 1 + f) * self.CHORD
        ci = np.minimum(np.rint(q).astype(int), self.c)
        o = (q - ci) * self.dt
        a = self.cen[(ci % self.K,) + tuple(self._ix)]
        xr = a[..., 0, 0] + o * (a[..., 0, 1] + o * a[..., 0, 2])
        yr = a[..., 1, 0] + o * (a[..., 1, 1] + o * a[..., 1, 2])
        dx = a[..., 0, 1] + 2 * o * a[..., 0, 2]
        dy = a[..., 1, 1] + 2 * o * a[..., 1, 2]
        v2 = dx * dx + dy * dy
        w = 2 * (dx * a[..., 1, 2] - dy * a[..., 0, 2]) / np.maximum(v2, 1e-6)
        wm = 2 * V_MAX / AXLE
        return xr, yr, np.arctan2(dy, dx), np.minimum(np.sqrt(v2), V_MAX), np.clip(w, -wm, wm)


# --- Controllers -------------------------------------------------------------
class NonlinearCtrl:
    """Klancar et al. (2011), Eqs. 7 and 18."""

    def __init__(self, zeta, g):
        self.zeta, self.g = zeta, g

    def __call__(self, ex, ey, eth, vff, wff):
        k = 2 * self.zeta * np.sqrt(wff**2 + self.g * vff**2)
        return vff * np.cos(eth) + k * ex, wff + self.g * vff * sinc(eth) * ey + k * eth

    def freeze(self, sat):
        pass


def _modal(num, den, dt):
    """Partial fractions of a proper tf, each mode discretised with Tustin."""
    num, den = np.atleast_1d(num) / den[0], np.asarray(den) / den[0]
    p = np.roots(den)
    num = np.pad(num, (len(den) - len(num), 0))
    d = num[0]
    r = np.polyval((num - d * den)[1:], p) / np.array(
        [np.prod(pi - np.delete(p, i)) for i, pi in enumerate(p)])
    q = 1 - p * dt / 2
    return (1 + p * dt / 2) / q, (dt / 2) / q * r, d


def _derivative_tf(Td, mu, Nf=10.0, T2=0.0, wf=0.0, zf=1.0):
    if wf > 0:      # integer derivative with a second-order filter (as many parameters as the FOPID)
        return np.array([T2, Td, 0.0]), np.array([1 / wf**2, 2 * zf / wf, 1.0])
    if abs(mu - 1) < 1e-9:
        n, m = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    else:
        G = oustaloup_tf(mu - 1 if mu > 1 else mu, *OUST_BAND, N=5)
        n, m = G.num[0][0], G.den[0][0]
        if mu > 1:
            n = np.append(n, 0.0)
        L = max(len(n), len(m))
        n, m = np.pad(n, (L - len(n), 0)), np.pad(m, (L - len(m), 0))
    return Td * n, Td / Nf * n + m


class FracPID:
    """
    Kc (1 + 1/(Ti s^lam) + Td s^mu/((Td/Nf) s^mu + 1)) on e_x and e_theta.
    wf > 0 replaces the derivative term by (Td s + T2 s^2)/(1 + 2 zf s/wf + s^2/wf^2).
    lam = mu = 1 gives the integer PID: both controllers are the same code.
    The integrator is frozen while the wheels saturate (anti-windup).
    Parameters are scalars or arrays of length B.
    """
    NM = 12

    def __init__(self, shape, Kc, Ti, Td, ky, lam=1.0, mu=1.0, Nf=10.0,
                 T2=0.0, wf=0.0, zf=1.0, dt=DT):
        B = shape[0]
        P = np.stack([np.broadcast_to(np.asarray(z, float), (B,))
                      for z in (Kc, Ti, Td, ky, lam, mu, Nf, T2, wf, zf)], 1)
        self.dt = dt
        ex = (slice(None),) + (None,) * (len(shape) - 1)
        self.Kc, self.Ti, self.ky = P[:, 0][ex], P[:, 1][ex], P[:, 3][ex]
        cache = {}
        aD, bD, dD, aI, bI, dI = ([] for _ in range(6))
        for row in P:
            key = (row[2], *row[4:])
            if key not in cache:
                D = _modal(*_derivative_tf(row[2], *row[5:]), dt)
                if abs(row[4] - 1) < 1e-9:
                    I = (np.zeros(0), np.zeros(0), 1.0)
                else:
                    a = 1 - row[4]
                    G = oustaloup_tf(a, *OUST_BAND, N=5)
                    I = _modal(G.num[0][0], G.den[0][0], dt)
                pad = lambda z: np.pad(np.asarray(z, complex), (0, self.NM - len(z)))
                cache[key] = (pad(D[0]), pad(D[1]), D[2], pad(I[0]), pad(I[1]), I[2])
            for lst, val in zip((aD, bD, dD, aI, bI, dI), cache[key]):
                lst.append(val)
        real = lambda l: np.real(np.array(l)) if np.abs(np.imag(np.array(l))).max() < 1e-12 else np.array(l)
        ex2 = ex + (None,)
        self.aD, self.bD, self.aI, self.bI = (real(l)[(slice(None),) + (None,) * len(shape) + (slice(None),)]
                                              for l in (aD, bD, aI, bI))
        self.dD, self.dI = np.array(dD)[ex2], np.array(dI)[ex2]
        self.frac_I = np.any(P[:, 4] != 1.0)
        S = shape + (2,)
        self.xD = np.zeros(S + (self.NM,), self.aD.dtype)
        self.xI = np.zeros(S + (self.NM,), self.aI.dtype)
        self.up = np.zeros(S)
        self.fp = np.zeros(S)
        self.I = np.zeros(S)
        self.sat = np.zeros(shape, bool)

    def __call__(self, ex, ey, eth, vff, wff):
        e = np.stack([ex, eth], -1)
        du = (e + self.up)[..., None]
        self.xD = self.aD * self.xD + self.bD * du
        D = self.xD.sum(-1).real + self.dD * e
        if self.frac_I:
            self.xI = self.aI * self.xI + self.bI * du
            f = self.xI.sum(-1).real + self.dI * e
        else:
            f = e
        self.I = self.I + np.where(self.sat[..., None], 0.0, 0.5 * self.dt * (f + self.fp))
        self.up, self.fp = e, f
        u = self.Kc[..., None] * (e + self.I / self.Ti[..., None] + D)
        return (vff * np.cos(eth) + u[..., 0],
                wff + self.ky * vff * sinc(eth) * ey + u[..., 1])

    def freeze(self, sat):
        self.sat = sat


def make_controller(name, shape, p):
    """p: dict of scalars or length-B arrays."""
    if name == "Nonlinear":
        ex = (slice(None),) + (None,) * (len(shape) - 1)
        b = lambda z: np.broadcast_to(np.asarray(z, float), (shape[0],))[ex]
        return NonlinearCtrl(b(p["zeta"]), b(p["g"]))
    return FracPID(shape, **p)
