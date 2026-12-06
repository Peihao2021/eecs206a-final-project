"""Planner test: a wall of blocks stands between start and goal, so the straight joint-space line is
blocked and RRT-Connect has to go over it.  Every sample of the final, time-parameterised trajectory
(after shortcutting and corner rounding) must still keep its distance to the wall.

    .venv/bin/python scripts/test_planner.py
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from domino import geometry as g, planner as P  # noqa: E402
from domino.config import Config  # noqa: E402
from domino.world import PlanningWorld  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1, help="different RRT samples per start/goal pair")
    args = ap.parse_args()
    if args.seeds < 1:
        ap.error("--seeds must be positive")
    cfg = Config.load(calib=None)
    w = PlanningWorld(cfg, 16)
    k = 0
    for x in np.arange(0.42, 0.60, 0.027):                 # a wall along x at y = 0, two blocks high (100 mm)
        for level in range(2):
            kind = cfg.block_kinds[k % len(cfg.block_kinds)]
            dims = cfg.dims_for(kind)
            T = g.block_pose_on(g.make_T(g.rot_z(0.0), [x, 0.0, level * dims[0]]), "upright", dims)
            w.set_block(k, T, kind)
            k += 1
    down = np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
    kw = dict(clearance=0.010, finger_clearance=0.010)
    ok = True
    for case, (ya, yb, z) in enumerate([(-0.10, 0.10, 0.03), (0.12, -0.09, 0.05), (-0.07, 0.08, 0.02)]):
        q0 = w.ik(g.make_T(down, [0.50, ya, z]), seed=w.seed)[0]
        q1 = w.ik(g.make_T(down, [0.52, yb, z]), seed=q0)[0]
        for seed in range(case, args.seeds * 3, 3):
            t0 = time.time()
            path = P.plan_joint(w, q0, q1, seed=seed, **kw)
            traj = P.retime(path, np.array(cfg["robot"]["vmax"]) * 0.5, np.array(cfg["robot"]["amax"]) * 0.5)
            # The controller interpolates between command samples. Probe both knots and midpoints.
            samples = list(traj.q) + [traj.sample((a + b) / 2)[0] for a, b in zip(traj.t, traj.t[1:])]
            bad = [w.violation(q, **kw) for q in samples]
            bad = [b for b in bad if b]
            top = max(w.fk(q)[2, 3] for q in traj.q)
            good = len(path) > 2 and not bad
            ok &= good
            print(f"{'ok  ' if good else 'FAIL'} case {case}, seed {seed}: {len(path)} waypoints (RRT used: {len(path) > 2}), {len(samples)} samples, "
                  f"{traj.duration:.1f} s, fingertips go up to {top * 1000:.0f} mm, collisions along the trajectory: {len(bad)}"
                  f"{' (' + bad[0] + ')' if bad else ''}, planned in {time.time() - t0:.2f} s")
    sys.exit(0 if ok else 1)
