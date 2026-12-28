"""Records the Webots runs shown in the video and checks that they repeat the stored runs.
  python video/record.py <frames folder> [t_end]
Seed 2 is used: its platoon errors are the closest to the means of the ten seeds."""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXE = os.environ.get("WEBOTS_EXE", r"C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe")
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]      # Webots runs the controllers with this Python
FR, T, SEED, N = Path(sys.argv[1]).resolve(), float(sys.argv[2]) if len(sys.argv) > 2 else 150.0, 2, 10
RUNS = [("PID", "const_dist", 40), ("FOPID", "const_dist", 40), ("PIDF", "const_dist", 40), ("FOPIDF", "const_dist", 40),
        ("PID2", "const_dist", 40), ("PIDF", "const_time", 10), ("FOPIDF", "const_time", 10)]
COL = ["#222222", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]
WORLD = ROOT / "webots_platoon" / "worlds" / "platoon_v2_n10_video.wbt"


def make_world():
    w = (WORLD.parent / "platoon_v2_n10.wbt").read_text(encoding="utf-8")
    # plain floor (same contact material) and the leader's reference path painted on it
    w = w.replace("  floorTileSize 0.5 0.5\n", "  floorTileSize 0.5 0.5\n  floorAppearance PBRAppearance { baseColor 0.72 0.75 0.79 roughness 1 metalness 0 }\n")
    t = np.linspace(0, 150, 301); x, y = np.sin(2 * np.pi * t / 150), np.sin(4 * np.pi * t / 150)
    nx, ny = -np.gradient(y), np.gradient(x); q = 0.006 / np.hypot(nx, ny); nx, ny = nx * q, ny * q
    pts = ", ".join(f"{a:.4f} {b:.4f} 0.001" for a, b in zip(np.r_[x + nx, x - nx], np.r_[y + ny, y - ny])); m = len(t)
    idx = ", ".join(f"{i}, {i + m}, {i + m + 1}, {i + 1}, -1, {i + 1}, {i + m + 1}, {i + m}, {i}, -1" for i in range(m - 1))
    w += ("\nPose { children [ Shape { castShadows FALSE appearance PBRAppearance { baseColor 0.25 0.28 0.32 roughness 1 metalness 0 }"
          f" geometry IndexedFaceSet {{ coord Coordinate {{ point [ {pts} ] }} coordIndex [ {idx} ] }} }} ] }}\n")
    for i, c in enumerate(COL, 1):
        rgb = " ".join(f"{(int(c[j:j + 2], 16) / 255) ** 2.2:.3f}" for j in (1, 3, 5))
        w += (f"\nDEF MARK_{i} Pose {{\n  translation 0 0 -1\n  children [ Shape {{ appearance PBRAppearance {{ baseColor {rgb} emissiveColor {rgb} emissiveIntensity 0.15 roughness 1 metalness 0 }}"
              " geometry Cylinder { radius 0.034 height 0.035 } } ]\n}\n")
    w += ('\nRobot {\n  name "view_robot"\n  supervisor TRUE\n  controller "platoon_v2_view"\n  children [\n    Camera { name "view" width 940 height 500 fieldOfView 0.95 antiAliasing TRUE near 0.05 }\n  ]\n}\n')
    WORLD.write_text(w, encoding="utf-8")


def run(a):
    i, (name, pol, b) = a
    q = next(q for f in ("tuning.json", "tuning2.json") for q in json.loads((ROOT / "outputs/v3/data" / f).read_text())
             if (q["controller"], q["policy"], q["budget"]) == (name, pol, b))
    tag = f"n10_b{b}_{name}_{pol}_{SEED}"; out = FR / f"{tag}.npz"
    cfg = dict(controller="PID", policy=pol, seed=SEED, params=q["params"], t_end=T, sigma_d=0.03, sigma_th=1.5, n=N, out=str(out), frames=str(FR / tag))
    r = subprocess.run([EXE, "--batch", "--mode=fast", "--no-rendering", "--minimize", "--stdout", "--stderr", f"--port={1700 + 10 * i}", str(WORLD)],
                       env=dict(os.environ, PLATOON_V2=json.dumps(cfg)), capture_output=True, text=True, timeout=3000)
    if not out.exists():
        return f"{tag} FAILED {(r.stdout + r.stderr)[-1500:]}"
    A, B = np.load(out)["pose"][::5], np.load(ROOT / "outputs/v3/webots_poses" / out.name)["pose"]; n = len(A)
    return f"{tag} frames={len(list((FR / tag).glob('*.jpg')))} max pose difference={np.abs(A[:, :, :2] - B[:n, :, :2]).max():.2e} m {(r.stdout + r.stderr)[-300:]}"


if __name__ == "__main__":
    FR.mkdir(parents=True, exist_ok=True); make_world()
    sel = RUNS[:1] if T < 150 else RUNS
    with ThreadPoolExecutor(int(os.environ.get("NPAR", 3))) as ex:
        for m in ex.map(run, enumerate(sel)):
            print(m, flush=True)
