# platoon-derivative-filter

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25703050.svg)](https://doi.org/10.5281/zenodo.25703050)

Code and data for the study *Fractional orders or derivative filter? What improves PID control of constant-distance robot platoons with local sensing* (John Petearson Anzola Anzola, Fundación Universitaria Los Libertadores).

Differential-drive robots follow each other using only the measured range and bearing to the robot in front. The study separates the effect of the fractional orders of a PID from the effect of its derivative filter.

![Error along the platoon in Webots](outputs/v3/figures/fig_webots.png)

**Main results** (platoon RMSE, constant distance, medium noise, high activity budget):

| Comparison | Kinematic simulator, 8 robots | Webots, 10 robots |
|---|---|---|
| FOPID vs PID, fixed filter | -13.9 % | -7.9 % |
| PID with tuned filter vs PID with fixed filter | -18.2 % | -9.6 % |
| FOPID vs PID, both with tuned filter | -4.6 % | -1.4 % (not significant) |
| FOPID vs PID with second-order filter, seven parameters each | +2.0 % | +2.4 % (not significant) |

No controller is best in every condition; see `outputs/v3/data/stats.csv`. The evidence is numerical: no physical robots were used.

A video of the Webots runs is in `video/supplementary_video.mp4`.

## Names

`Nonlinear`; `PID`, `FOPID` (derivative filter fixed at N = 10); `PIDF`, `FOPIDF` (tuned filter); `PID2` (integer PID with a second-order derivative filter). Policies: `const_dist`, `const_time`. Budgets on wheel activity: 10 (low) and 40 (high) rad/s².

## Contents

| Path | Contents |
|---|---|
| `src/platoon_v2/` | Simulator, path estimator, controllers and error metric |
| `src/fractional.py` | Oustaloup approximation |
| `run_v3_*.py` | Tuning, experiments, analysis, Webots runs and figures |
| `webots_platoon/` | Webots worlds and controllers (E-puck) |
| `outputs/v3/data/` | Tuned gains, all the results and the statistics |
| `outputs/v3/webots_poses/` | True poses of the 165 Webots runs, every 0.05 s |
| `video/` | Supplementary video and the scripts that make it |

## Use

Python 3.12 (`pip install -r requirements.txt`) and Webots R2027a for the physics runs. Set `WEBOTS_EXE` if Webots is not in its default Windows folder. `NPROC` and `NPAR` set the number of parallel processes and Webots instances.

```
python check_webots.py          # recomputes the Webots errors from the stored poses (about a minute)
python run_v3_tuning.py         # hours; the tuned gains are already in outputs/v3/data
python run_v3_tuning_pid2.py
python run_v3_experiments.py
python run_v3_string_analysis.py
python run_v3_webots.py         # 6 robots; add --n10 for 10 robots
python run_v3_figures.py        # needs the full Webots logs written by the previous step
python run_v3_margins.py
```

The full Webots logs (1.1 GB, with wheel telemetry) are not stored; `run_v3_webots.py` writes them again.

## Use of generative AI

The author wrote the initial simulator. The code of this repository was rewritten and extended from it, and run, with Claude Opus 5.6 (Anthropic) through Claude Code, under the direction of the author.

## Licence

MIT. The E-puck model and the background are loaded from Webots (Cyberbotics) and keep their own licence.
