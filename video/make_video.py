"""Builds the supplementary video from the recorded Webots runs (video/record.py) and the result files.
  python video/make_video.py <part> <frames folder> <output folder> [--only k] [--doi DOI]
Parts: cards c1 c2 c3 c4 join. Every number is read from outputs/v3/data or computed from the recorded poses."""
import argparse
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "video")]
from src.platoon_v2.simulate import SUB, true_errors  # noqa: E402

COL = ["#222222", "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]   # = markers in Webots
BG, INK, SEC = "#f2f2f2", "#191919", "#555555"
W, H, DPI, FPS, FDT, N, SEED = 1920, 1080, 100, 25, 0.2, 10, 2
REPO = "github.com/jpanzolaa/platoon-derivative-filter"
MONO, B = dict(family="DejaVu Sans Mono"), dict(weight="bold")
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
WB = pd.read_csv(ROOT / "outputs/v3/data/webots.csv"); ST = pd.read_csv(ROOT / "outputs/v3/data/webots_stats.csv"); EX = pd.read_csv(ROOT / "outputs/v3/data/experiments.csv")
ENC = ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]


def card(name, lines, secs, extra=None):
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
    for x, y, s, kw in lines:
        fig.text(x, y, s, **{**dict(ha="center", va="center", fontsize=23, linespacing=1.45, color=INK), **kw})
    if extra:
        extra(fig)
    png = a.out / f"{name}.png"; fig.savefig(png, dpi=DPI, facecolor=BG); plt.close(fig)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", str(png), "-t", str(secs), "-r", str(FPS), "-vf",
                    f"fade=in:0:10,fade=out:st={secs - 0.4}:d=0.4", *ENC, str(a.out / f"{name}.mp4")], check=True)


def title(name, t, s): card(name, [(0.5, 0.6, t, dict(fontsize=33, **B)), (0.5, 0.44, s, {})], 6)


class Run:
    def __init__(s, c, pol, b):
        tag = f"n10_b{b}_{c}_{pol}_{SEED}"; s.dir = a.frames / tag; P = np.load(a.frames / f"{tag}.npz")["pose"][::SUB]
        s.X, s.Y = P[:, :, 0], P[:, :, 1]; s.E = 1e3 * true_errors(s.X, s.Y, np.arctan2(2, 1), pol, 0.05); s.t = np.arange(len(P)) * 0.05
        s.ri = np.sqrt(np.cumsum(s.E ** 2, 0) / np.arange(1, len(P) + 1)[:, None]); s.rm = np.sqrt(np.cumsum((s.E ** 2).mean(1)) / np.arange(1, len(P) + 1)); s.n = len(list(s.dir.glob("view_*.jpg")))
        ref = WB[(WB.N == N) & (WB.controller == c) & (WB.policy == pol) & (WB.budget == b) & (WB.seed == SEED)].rmse.iloc[0]
        assert abs(s.rm[-1] - ref) < 1e-6 * ref, (tag, s.rm[-1], ref)      # the clip is the run reported in the paper
        s.mean = WB[(WB.N == N) & (WB.controller == c) & (WB.policy == pol) & (WB.budget == b)].rmse.mean()

    def img(s, k): return np.asarray(Image.open(s.dir / f"view_{min(k, s.n - 1):05d}.jpg").convert("RGB"))


def duo(name, head, sub, A, Bq, pol, b, unit_note):
    """Two runs with the same noise, side by side: 3-D view, top view and errors. Speed x5."""
    R = [Run(c, pol, b) for c, _ in (A, Bq)]; fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG); U = []
    fig.text(0.012, 0.965, head, fontsize=24, va="center", **B); fig.text(0.012, 0.927, sub, fontsize=15, va="center", color="#333")
    clock = fig.text(0.988, 0.965, "", fontsize=20, ha="right", va="center", **MONO)
    top = 1.15 * max(r.ri[100:].max() for r in R)
    for q, (r, (_, nm)) in enumerate(zip(R, (A, Bq))):
        x = 0.008 + q * 0.5
        fig.text(x + 0.242, 0.885, nm, fontsize=19, ha="center", va="center", **B)
        ax = fig.add_axes([x, 0.4, 0.484, 0.4577]); ax.axis("off"); iv = ax.imshow(r.img(0), aspect="auto")
        ax.text(0.01, 0.975, "Webots 3-D view (follows the platoon)", transform=ax.transAxes, va="top", color="w", fontsize=11, bbox=dict(fc="#444", alpha=0.75, lw=0, pad=3))
        tx = fig.text(x + 0.242, 0.375, "", ha="center", va="center", fontsize=16, **MONO)
        ax = fig.add_axes([x, 0.055, 0.165, 0.275]); ax.set_aspect("equal"); ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_xticks([]); ax.set_yticks([]); ax.set_title("Top view", fontsize=12, pad=3)
        for z in ax.spines.values():
            z.set_visible(True); z.set_color("#aaa")
        w = np.linspace(0, 2 * np.pi, 300); ax.plot(np.sin(w), np.sin(2 * w), color="#ccc", lw=1)
        tr = ax.plot([], [], color=COL[-1], lw=1.2)[0]; dots = ax.scatter([0] * N, [0] * N, c=COL, s=34, zorder=5)
        ax = fig.add_axes([x + 0.202, 0.075, 0.28, 0.255]); ax.set_ylim(0, top); ax.grid(axis="y", color="#ddd", lw=0.6); ax.set_axisbelow(True)
        ax.set_ylabel("RMSE so far (mm)", fontsize=12); ax.set_xlabel("robot", fontsize=12, labelpad=1); ax.set_title("Error along the platoon", fontsize=12, pad=3); ax.set_xticks(range(2, N + 1)); ax.tick_params(labelsize=11)
        ls = ax.bar(range(2, N + 1), [0] * (N - 1), color=COL[1:], width=0.7)
        U.append((r, iv, tx, tr, dots, ls))
    foot = fig.text(0.5, 0.018, "", ha="center", va="center", fontsize=16, **B)
    s = ST[(ST.N == N) & (ST.policy == pol) & (ST.budget == b) & (ST.a == Bq[0]) & (ST.b == A[0])].iloc[0]
    n = min(r.n for r in R) - 1; end = (f"Mean of 10 noise seeds: {R[0].mean:.2f} mm (left) and {R[1].mean:.2f} mm (right), {s.pct:+.1f}% [{s.lo:.1f}, {s.hi:.1f}]"
                                       + (f", Holm-corrected p = {s.p_holm:.3f}" if s.p_holm < 0.05 else ", not significant after Holm's correction") + unit_note).replace("-", "\u2212").replace("Holm\u2212c", "Holm-c")

    def draw(k):
        fin = k > n; k = min(k, n); j = min(int(round((FDT * k + 0.05) / 0.05)), len(R[0].t) - 1); j = len(R[0].t) - 1 if fin else j; clock.set_text(f"t = {R[0].t[j]:5.1f} s   (×5)")
        for r, iv, tx, tr, dots, ls in U:
            iv.set_data(r.img(k)); tr.set_data(r.X[:j + 1, -1], r.Y[:j + 1, -1]); dots.set_offsets(np.c_[r.X[j], r.Y[j]])
            for i, l in enumerate(ls):
                l.set_height(r.ri[j, i])
            tx.set_text(f"platoon RMSE so far {r.rm[j]:5.2f} mm")
        foot.set_text(end if fin else "")
    if a.only is not None:
        draw(a.only); fig.savefig(a.out / f"{name}_{a.only}.png", dpi=DPI, facecolor=BG); return
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-threads", "2", *ENC, str(a.out / f"{name}.mp4")], stdin=subprocess.PIPE)
    for k in range(n + 2):
        draw(k); fig.canvas.draw(); buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes()
        for _ in range(125 if k == n + 1 else 1):
            p.stdin.write(buf)
    p.stdin.close(); assert p.wait() == 0; print("ok", name, n + 1, flush=True)


CLIPS = {"c1": ("04", "1 · The usual comparison: same fixed filter", "Constant distance (0.2 m), ten robots, medium sensor noise. Derivative filter fixed at N = 10 in both", ("PID", "PID, fixed filter"), ("FOPID", "Fractional-order PID, fixed filter"), "const_dist", 40, ""),
         "c2": ("06", "2 · A fair comparison: the filter of both controllers is tuned", "Same platoon, same noise, same optimiser and evaluations", ("PIDF", "PID, tuned filter"), ("FOPIDF", "Fractional-order PID, tuned filter"), "const_dist", 40, ""),
         "c3": ("08", "3 · Same number of parameters, without fractional orders", "Both controllers have seven tuned parameters", ("PID2", "PID with second-order filter"), ("FOPIDF", "Fractional-order PID, tuned filter"), "const_dist", 40, ""),
         "c4": ("10", "4 · Constant time headway", "Each robot follows its predecessor 4 s behind. Note the different error scale", ("PIDF", "PID, tuned filter"), ("FOPIDF", "Fractional-order PID, tuned filter"), "const_time", 10, "; difference below 0.05 mm")}


def bars(fig):
    C = ["PID", "FOPID", "PIDF", "PID2", "FOPIDF"]; L = ["PID\nfixed filter", "FOPID\nfixed filter", "PID\ntuned filter", "PID\n2nd-order filter", "FOPID\ntuned filter"]
    k = EX[(EX.exp == "noise") & (EX.policy == "const_dist") & (EX.budget == 40)]; k = k[k.cond.astype(str) == NOISE_MED]
    for x, d, t in ((0.06, k, "Kinematic simulator, 8 robots, 30 seeds"), (0.55, WB[(WB.N == 10) & (WB.policy == "const_dist") & (WB.budget == 40)], "Webots, 10 robots, 10 seeds")):
        ax = fig.add_axes([x, 0.27, 0.42, 0.5]); g = d.groupby("controller").rmse; f = 1e3 if g.mean().max() < 1 else 1
        m, sd = [f * g.mean()[c] for c in C], [f * g.std()[c] for c in C]; ax.bar(range(5), m, yerr=sd, color=["#b9bec6", "#b9bec6", "#2a78d6", "#4a3aa7", "#1baf7a"], width=0.65, error_kw=dict(lw=1.2, ecolor="#444"))
        for i, v in enumerate(m):
            ax.text(i, 0.6, f"{v:.1f}", ha="center", fontsize=17, color="white" if i > 1 else INK, **B)
        ax.set_xticks(range(5), L, fontsize=13); ax.set_ylabel("platoon RMSE (mm)"); ax.set_title(t, fontsize=17); ax.set_ylim(0, 21)


def robust(fig):
    ax = fig.add_axes([0.06, 0.2, 0.88, 0.62]); ax.axis("off"); C = ["PID", "FOPID", "PIDF", "PID2", "FOPIDF"]; e = EX[(EX.policy == "const_dist") & (EX.budget == 40)]
    rows, cells = [["Condition (kinematic simulator)", "PID\nfixed filter", "FOPID\nfixed filter", "PID\ntuned filter", "PID\n2nd-order filter", "FOPID\ntuned filter"]], []
    for lab, ex, cond in CONDS:
        d = e[(e.exp == ex) & (e.cond.astype(str) == cond)].groupby("controller").rmse.mean(); f = 1e3 if d.max() < 1 else 1; v = [f * d[c] for c in C]; rows.append([lab] + [f"{x:.1f}" for x in v]); cells.append(int(np.argmin(v)) + 1)
    tb = ax.table(cellText=rows[1:], colLabels=rows[0], loc="center", cellLoc="center", colWidths=[0.3] + [0.14] * 5); tb.auto_set_font_size(False); tb.set_fontsize(18); tb.scale(1, 3.0)
    for (r, c), z in tb.get_celld().items():
        z.set_edgecolor("#bbb"); z.set_facecolor("#dde3ea" if r == 0 else "#cfe8d8" if cells[r - 1] == c else "white")
        if r == 0 or cells[r - 1] == c:
            z.set_text_props(weight="bold")
        if r == 0:
            z.set_height(z.get_height() * 1.15)


def bode(fig):
    ax = fig.add_axes([0.17, 0.27, 0.66, 0.56]); ax.axis("off"); ax.imshow(plt.imread(ROOT / "outputs/v3/figures/fig_bode.png"))


def cards():
    card("00", [(0.5, 0.67, "Fractional orders or derivative filter?", dict(fontsize=42, **B)), (0.5, 0.54, "What improves PID control of constant-distance robot platoons\nwith local sensing", dict(fontsize=27)),
                (0.5, 0.35, "John Petearson Anzola Anzola", {}), (0.5, 0.3, "Fundación Universitaria Los Libertadores, Bogotá, Colombia", dict(fontsize=18, color=SEC)),
                (0.5, 0.15, "Supplementary video. All the robots shown are simulated in Webots R2027a (E-puck model).", dict(fontsize=18, color=SEC))], 6)
    card("01", [(0.5, 0.88, "The task", dict(fontsize=34, **B)), (0.5, 0.5, "Ten E-puck robots drive in a platoon along a figure of eight (2 m × 2 m).\n\nEach follower only measures the distance and the bearing to the robot in front, with noise\n(3 cm and 1.5°). There is no communication and no global position.\n\n"
                 "It reconstructs the path of its predecessor and follows it at a constant distance of 0.2 m.\nWith this policy the error grows from robot to robot.\n\nThe error shown is the distance to the correct point on the true path of the predecessor.", {})], 14)
    card("02", [(0.5, 0.88, "The question", dict(fontsize=34, **B)), (0.5, 0.52, "Fractional-order PID (FOPID) controllers are often reported to outperform PID controllers.\n\nMany comparisons fix the derivative filter, which shapes the same part of the response\nas the fractional orders.\n\n"
                 "Here both effects are separated: integer or fractional orders, with fixed or tuned filter,\nall tuned with the same optimiser, objective and penalty on wheel activity.", {})], 12)
    title("03", "1 · The usual comparison", "PID and FOPID with the same fixed derivative filter")
    title("05", "2 · A fair comparison", "The derivative filter of both controllers is tuned")
    title("07", "3 · Same number of parameters", "An integer PID with a second-order filter against the FOPID")
    title("09", "4 · Constant time headway", "The error is copied from robot to robot instead of amplified")
    card("11", [(0.5, 0.91, "Constant distance: most of the gain comes from the filter", dict(fontsize=31, **B)), (0.5, 0.11, "Mean and standard deviation over noise seeds; medium noise, high activity budget.\nThe PID with second-order filter was added as a control after seeing the first tuning runs.", dict(fontsize=18, color="#333"))], 11, bars)
    card("12", [(0.5, 0.91, "Why: what matters is phase lead, not how it is obtained", dict(fontsize=31, **B)), (0.5, 0.13, r"Error does not grow between robots only if  $\arg C(j\omega)\geq\pi/2-\omega\tau/2$.  Fractional orders with a tuned filter"
                 "\nreproduce the shape of a second-order filter. With constant distance, no controller studied is string stable.", dict(fontsize=19, color="#333"))], 11, bode)
    card("13", [(0.5, 0.91, "No controller is best in every condition", dict(fontsize=31, **B)), (0.5, 0.1, "Platoon RMSE in mm, gains not retuned (constant distance, high activity budget). Green: lowest error of the row.\nThe most flexible controllers, fractional or not, can lose their advantage away from the tuning condition.", dict(fontsize=18, color="#333"))], 13, robust)
    card("14", [(0.5, 0.62, "Code, data and Webots worlds", dict(fontsize=30, **B)), (0.5, 0.48, REPO, dict(fontsize=24, **MONO))] + ([(0.5, 0.41, "doi:" + a.doi, dict(fontsize=24, **MONO))] if a.doi else [])
         + [(0.5, 0.2, "The evidence is numerical: no physical robots were used.", dict(fontsize=18, color=SEC))], 7)


NOISE_MED = "Medium"
CONDS = [("Low noise", "noise", "Low"), ("Medium noise (tuning condition)", "noise", "Medium"), ("High noise", "noise", "High"), ("15 robots, low noise", "length", "N15"), ("Delay of 100 ms", "delay", "100"), ("Curvature steps", "curv", "steps"), ("Sensor at 10 Hz", "sensor", "10 Hz")]
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("part"); ap.add_argument("frames", type=Path); ap.add_argument("out", type=Path); ap.add_argument("--only", type=int); ap.add_argument("--doi")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    if a.part == "cards":
        cards()
    elif a.part == "join":
        f = a.out / "list.txt"; f.write_text("".join(f"file '{i:02d}.mp4'\n" for i in range(15)))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(f), "-c", "copy", "-movflags", "+faststart", str(a.out / "supplementary_video.mp4")], check=True)
    else:
        duo(*CLIPS[a.part])
