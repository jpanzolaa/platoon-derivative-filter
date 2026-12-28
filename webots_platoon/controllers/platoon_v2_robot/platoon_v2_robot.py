"""Leader / follower controller (v2): same estimator and control code as Python."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
from controller import Robot
from src.platoon_v2.core import (AXLE, SEP0, WHEEL_RADIUS, NonlinearCtrl, PathEstimator, figure8,
                                 make_controller, saturate, wrap)

ap = argparse.ArgumentParser()
ap.add_argument("--id", type=int)
rid = ap.parse_known_args()[0].id
cfg = json.loads(os.environ["PLATOON_V2"])

robot = Robot()
ms = int(robot.getBasicTimeStep())
dt = ms / 1000
mot = [robot.getDevice(f"{s} wheel motor") for s in ("left", "right")]
enc = [robot.getDevice(f"{s} wheel sensor") for s in ("left", "right")]
for m, e in zip(mot, enc):
    m.setPosition(float("inf")); m.setVelocity(0.0); e.enable(ms)
x0, y0, th = figure8(0.0)[:3]
x, y = x0 - (rid - 1) * SEP0 * np.cos(th), y0 - (rid - 1) * SEP0 * np.sin(th)
one = lambda z: np.array([[float(z)]])
if rid > 1:
    rx = robot.getDevice("rel_receiver"); rx.enable(ms)
    tx = robot.getDevice("telemetry_emitter")
    est = PathEstimator(one(x), one(y), one(th), cfg["policy"], dt)
    ctrl = make_controller(cfg["controller"], (1, 1), cfg["params"])
else:
    ctrl = NonlinearCtrl(0.9, 50.0)
prev, D, ta, k = None, SEP0, 0.0, 0

while robot.step(ms) != -1:
    cur = np.array([e.getValue() for e in enc])
    if prev is not None and np.isfinite(cur).all() and np.isfinite(prev).all():
        dl, dr = (cur - prev) * WHEEL_RADIUS
        ds, da = 0.5 * (dl + dr), (dr - dl) / AXLE
        x += ds * np.cos(th + da / 2); y += ds * np.sin(th + da / 2); th = wrap(th + da)
    prev = cur
    t0 = time.perf_counter_ns()
    if rid == 1:
        ref = figure8(k * dt)
    else:
        while rx.getQueueLength() > 0:
            D, ta = json.loads(rx.getString()); rx.nextPacket()
        est.push(one(x + D * np.cos(th + ta)), one(y + D * np.sin(th + ta)))
        ref = est.reference()
    xr, yr, tr, vf, wf = ref
    c, s = np.cos(th), np.sin(th)
    v, w = ctrl(c * (xr - x) + s * (yr - y), -s * (xr - x) + c * (yr - y), wrap(tr - th), vf, wf)
    _, _, wl, wr, sat = saturate(v, w)
    ctrl.freeze(sat)
    us = (time.perf_counter_ns() - t0) / 1000
    wl, wr = float(np.squeeze(wl)), float(np.squeeze(wr))
    mot[0].setVelocity(wl); mot[1].setVelocity(wr)
    if rid > 1:
        tx.send(json.dumps([rid, wl, wr, int(np.squeeze(sat)), us, float(x), float(y)]).encode())
    k += 1
