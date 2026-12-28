"""Camera and coloured markers for the video. Reads poses only: it does not act on the robots."""
import json
import os

import numpy as np
from controller import Supervisor

cfg = json.loads(os.environ["PLATOON_V2"])
N, OUT, FDT = cfg["n"], cfg["frames"], 0.2
sup = Supervisor()
ms = int(sup.getBasicTimeStep())
cam = sup.getDevice("view"); cam.enable(ms)
os.makedirs(OUT, exist_ok=True)
rob = [sup.getFromDef(f"ROBOT_{i}") for i in range(1, N + 1)]
mk = [sup.getFromDef(f"MARK_{i}").getField("translation") for i in range(1, N + 1)]
me = sup.getSelf(); tr, ro = me.getField("translation"), me.getField("rotation")
YAW, PITCH, DIST = np.pi / 2, 0.80, 2.45
cz, sz, cy, sy = np.cos(YAW), np.sin(YAW), np.cos(PITCH), np.sin(PITCH)
R = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
ang = np.arccos((np.trace(R) - 1) / 2)
ax = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
ro.setSFRotation([*map(float, ax), float(ang)])
c, k = None, 0
while sup.step(ms) != -1:
    P = np.array([r.getPosition() for r in rob])
    m = 0.5 * (P[:, :2].min(0) + P[:, :2].max(0))
    c = m if c is None else c + (m - c) * ms / 1000 / 1.5
    tr.setSFVec3f([float(z) for z in np.array([c[0], c[1], 0.0]) - DIST * R[:, 0]])
    for f, p in zip(mk, P):
        f.setSFVec3f([float(p[0]), float(p[1]), 0.085])
    if sup.getTime() + 1e-9 >= FDT * k + 0.05:      # after the first poses have been drawn
        cam.saveImage(os.path.join(OUT, f"view_{k:05d}.jpg"), 92); k += 1
