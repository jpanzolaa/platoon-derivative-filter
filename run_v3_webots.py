"""
Webots runs of the v3 study. Resumes: finished runs are skipped.
  python run_v3_webots.py        N = 6, low noise, 5 seeds
  python run_v3_webots.py --n10  N = 10, medium noise, 10 seeds
All six controllers with constant distance and high budget; PIDF, FOPIDF and PID2 elsewhere.
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXE = os.environ.get("WEBOTS_EXE", r"C:\Program Files\Webots\msys64\ucrt64\bin\webots.exe")
os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]      # Webots runs the controllers with this Python
OUT = ROOT / "outputs" / "v3" / "webots"
OUT.mkdir(parents=True, exist_ok=True)
N10 = "--n10" in sys.argv
WORLD = ROOT / "webots_platoon" / "worlds" / ("platoon_v2_n10.wbt" if N10 else "platoon_v2.wbt")


def run(a):
    port, name, policy, seed, params, t_end, tag = a
    out = OUT / f"{tag}{name}_{policy}_{seed}.npz"
    if out.exists():
        return f"skip {out.name}"
    cfg = dict(controller="Nonlinear" if name == "Nonlinear" else "PID", policy=policy, seed=seed, params=params, t_end=t_end,
               sigma_d=0.03 if N10 else 0.01, sigma_th=1.5 if N10 else 0.5,
               n=10 if N10 else 6, out=str(out))
    env = dict(os.environ, PLATOON_V2=json.dumps(cfg))
    r = subprocess.run([EXE, "--batch", "--mode=fast", "--no-rendering", "--minimize", "--stdout",
                        "--stderr", f"--port={port}", str(WORLD)], env=env, capture_output=True,
                       text=True, timeout=1500)
    return f"{out.name} ok={out.exists()} rc={r.returncode} {(r.stdout + r.stderr)[-600:]}"


if __name__ == "__main__":
    tun = [q for f in ("tuning.json", "tuning2.json") for q in json.loads((ROOT / "outputs/v3/data" / f).read_text())]
    jobs = [(q["controller"], q["policy"], s, q["params"], 150.0, f"{'n10_' if N10 else ''}b{q['budget']:.0f}_")
            for s in range(10 if N10 else 5) for q in tun if q["budget"] == 40.0 or q["controller"] in ("PIDF", "FOPIDF", "PID2")]
    jobs = [(1300 + 10 * i,) + j for i, j in enumerate(jobs)]
    with ThreadPoolExecutor(int(os.environ.get("NPAR", 3))) as ex:      # 7 processes per instance
        for m in ex.map(run, jobs):
            print(m, flush=True)
