"""Emulates the noisy relative sensor and logs ground truth (v2)."""
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
from controller import Supervisor

cfg = json.loads(os.environ["PLATOON_V2"])
N = cfg.get("n", 6)
sup = Supervisor()
ms = int(sup.getBasicTimeStep())
tx, rx = sup.getDevice("sup_emitter"), sup.getDevice("sup_receiver")
rx.enable(ms)
nodes = [sup.getFromDef(f"ROBOT_{i}") for i in range(1, N + 1)]
rng = np.random.default_rng(cfg["seed"])
n = int(round(cfg["t_end"] * 1000 / ms)) + 1
pose = np.empty((n, N, 3))
tel = np.full((n, N, 6), np.nan)


def read():
    out = np.empty((N, 3))
    for i, nd in enumerate(nodes):
        p, r = nd.getPosition(), nd.getOrientation()
        out[i] = p[0], p[1], np.arctan2(r[3], r[0])
    return out


def sense(P):
    for i in range(1, N):
        d = P[i - 1, :2] - P[i, :2]
        D = max(0.01, np.hypot(*d) + rng.normal(0, cfg["sigma_d"]))
        a = np.arctan2(d[1], d[0]) - P[i, 2] + rng.normal(0, np.deg2rad(cfg["sigma_th"]))
        tx.setChannel(i + 1)
        tx.send(json.dumps([float(D), float(a)]).encode())


for k in range(n):
    if sup.step(ms) == -1:
        break
    while rx.getQueueLength() > 0:
        m = json.loads(rx.getString())
        tel[k, m[0] - 1] = m[1:]
        rx.nextPacket()
    pose[k] = read()
    sense(pose[k])
np.savez_compressed(cfg["out"], pose=pose, tel=tel, version=sup.getWorldPath())
sup.simulationQuit(0)
sup.step(ms)
