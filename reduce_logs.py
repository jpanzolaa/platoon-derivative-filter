"""Stores the true poses of the Webots runs every 0.05 s (the sampling used by the error metric), in single precision."""
import sys
from pathlib import Path
import numpy as np
src, dst = map(Path, sys.argv[1:3]); dst.mkdir(parents=True, exist_ok=True)
for f in sorted(src.glob("*.npz")):
    np.savez_compressed(dst / f.name, pose=np.load(f)["pose"][::5].astype(np.float32))
