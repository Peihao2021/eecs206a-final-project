"""Planner test: a wall of blocks stands between start and goal, so the straight joint-space line is
blocked and RRT-Connect has to go over it.  Every sample of the final, time-parameterised trajectory
(after shortcutting and corner rounding) must still keep its distance to the wall.

    .venv/bin/python scripts/test_planner.py
"""
import argparse
import sys
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from domino import geometry as g, planner as P  # noqa: E402
from domino.backends.base import RobotBackend  # noqa: E402
from domino.config import Config  # noqa: E402
from domino.executor import Executor  # noqa: E402
from domino.world import PlanningWorld  # noqa: E402


def test_wrist_sweep_between_cartesian_waypoints():
    class Wrist:
        def fk(self, q):
            return g.make_T(p=[q[-1] / 100, 0., 0.])

        def ik(self, T, seed):
            q = seed.copy()
            q[-1] = T[0, 3] * 100
            return [q]

        def violation(self, q, **kw):
            return "camera bracket near forearm" if .07 <= q[-1] <= .09 else None

        def free(self, q, **kw):
            return self.violation(q, **kw) is None

    w = Wrist()
    a, b = np.zeros(6), np.array([0., 0., 0., 0., 0., .2])
    assert w.free(a) and w.free(b)
    try:
        P.plan_cartesian(w, a, w.fk(b))
    except P.PlanError as e:
        assert "camera bracket near forearm" in str(e)
    else:
        raise AssertionError("Clear endpoints hid a bracket collision between two IK poses")

    # A later resampling of a clean joint path may still bring its curve into an obstacle.
    path = P.JointPath([a, b / 2, b])
    path.round_corners = False
    path.free = w.free
    try:
        P.retime(path, np.ones(6), np.ones(6), label="repair")
    except P.PlanError as e:
        assert "controller interpolation blocked during repair" in str(e)
    else:
        raise AssertionError("Retiming emitted a blocked trajectory")
    print("ok   a wrist collision between clear poses blocks the Cartesian plan and the controller trajectory")


def test_approach_and_exit_speed():
    cfg = Config.load(calib=None, overrides={"motion": {"speed": 0.30}})
    ex = Executor(cfg, RobotBackend())
    heights = np.linspace(0.004, 0.180, 45)
    xyz = np.column_stack([np.full_like(heights, .50), np.zeros_like(heights), heights + cfg.table_z])
    positions = []
    for p in xyz:
        seed = positions[-1] if positions else ex.world.seed
        positions.append(ex.world.ik(g.make_T(np.diag([1., -1., -1.]), p), seed=seed)[0])
    fine, carry = ex._tcp_v(fine=True), ex._tcp_v(carry=True)

    def caps(descending=False):
        path = positions[::-1] if descending else positions
        cap = ex._close_motion_speed(path, ex.open_w, descending=descending)
        return cap(xyz) if callable(cap) else np.full(len(xyz), cap)

    empty = caps()
    assert np.allclose(empty[heights < .021], fine) and np.allclose(empty[heights > .065], carry)
    ex.world.set_observed_obstacle(0, g.make_T(p=[.50, .054, cfg.table_z + .04]), [.035, .020, .080])
    nearby = caps()
    assert np.allclose(nearby[heights < .101], fine) and np.allclose(nearby[heights > .145], carry)
    np.testing.assert_allclose(caps(descending=True), nearby)
    # The old trajectory started above the obstacle. After guarded contact the
    # measured start is lower and its retreat needs a fresh speed profile.
    planned = ex._traj(positions[-8:], carry=True, label="retreat")
    with patch.object(ex.bk, "get_q", return_value=positions[9]):
        actual = ex._from_here(planned, lambda xyz: np.full(len(xyz), carry), {
            "opening": ex.open_w, "clearance": .003, "finger_clearance": .003})
    tcp = np.array([ex.world.fk(q)[:3, 3] for q in actual.q])
    speeds = np.linalg.norm(np.diff(tcp, axis=0), axis=1) / np.diff(actual.t)
    assert speeds[tcp[:-1, 2] < cfg.table_z + .10].max() <= 1.02 * fine
    ex.world.clear_blocks()
    ex.world.attach(1, g.make_T(p=[0, 0, .035]))
    held = caps()
    assert np.allclose(held[heights < .057], fine) and np.allclose(held[heights > .14], carry)
    print("ok   straight-motion speed remains low by the table, an unidentified obstacle or the held block")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=1, help="different RRT samples per start/goal pair")
    args = ap.parse_args()
    if args.seeds < 1:
        ap.error("--seeds must be positive")
    test_wrist_sweep_between_cartesian_waypoints()
    test_approach_and_exit_speed()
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
