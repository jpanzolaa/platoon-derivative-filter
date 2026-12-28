"""
Control arm added after seeing the first tuning runs (post hoc): integer PID whose derivative term is
(Td s + T2 s^2)/(1 + 2 zf s/wf + s^2/wf^2). It has seven parameters, like the FOPID with tuned filter,
so it separates the effect of fractional orders from that of a richer filter.
Same optimiser, evaluations, objective and seeds as run_v3_tuning.py.
"""
import json

import run_v3_tuning as T

T.SPACE["PID2"] = T.G | dict(T2=(1e-5, 3, 1), wf=(.3, 200, 1), zf=(.1, 3, 1))


def as_pid2(p, c=.01):
    q = dict(p)
    a = q["Td"] / q.pop("Nf", 10.)
    a = max(a, 1e-4)
    return q | dict(T2=q["Td"] * c, wf=(a * c) ** -.5, zf=(a + c) / 2 * (a * c) ** -.5)


if __name__ == "__main__":
    CASES = T.CASES[:2]
    A = T.stage([("PID2", p, b, s, 30, []) for s in range(4) for p, b in CASES], "tuning2_A.json")
    old = json.loads((T.OUT / "tuning_A.json").read_text())
    warm = lambda p, b: [q["params"] if q["controller"] == "PID2" else as_pid2(q["params"]) for q in A + old
                         if (q["policy"], q["budget"]) == (p, b) and q["controller"] in ("PID2", "PIDF", "PID")]
    B = T.stage([("PID2", p, b, 100, 15, warm(p, b)) for p, b in CASES], "tuning2_B.json")
    (T.OUT / "tuning2.json").write_text(json.dumps([{k: v for k, v in q.items() if k != "hist"} for q in B], indent=1))
