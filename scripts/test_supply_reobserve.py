"""Exercise the real overview/close RGB-D classifier and the executor's bounded stock association."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domino import geometry as g, perception as pc
from domino.backends.base import RobotBackend
from domino.config import Config
from domino.executor import Executor
from test_mixed_perception import render


def scan(wide, close, expected_views):
    cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
    ex = Executor(cfg, RobotBackend(), log=lambda m: None)
    centre = np.array(cfg["workspace"]["supply"]["center"])
    views = []
    table = pc.Plane.level(cfg.table_z)

    def look(xy, height, axis, label):
        views.append(label)
        yaw = 0.0 if axis is None else axis
        R = np.column_stack([[np.cos(yaw), np.sin(yaw), 0], [np.sin(yaw), -np.cos(yaw), 0], [0, 0, -1]])
        T = g.make_T(R, [*xy, cfg.table_z + height])
        tops = [(centre + [x, 0], 0.0, 0.05, 0.025, width) for x, width in (wide if len(views) == 1 else close)]
        return render(cfg, T, table, tops), T

    ex.look = look
    dets = ex.scan(need=0, check_build=False)
    assert views == ["scan supply"] + ["identify supply block"] * expected_views, views
    # Unconfirmed volumes still constrain the collision checker, but are never grasp candidates.
    assert len(ex.world.block_T) == len(dets) + len(ex._unidentified)
    assert len(ex.supply) == len(dets) and {s.idx for s in ex.supply}.isdisjoint(ex._unidentified)
    return sorted((float(d.xy[0] - centre[0]), d.kind) for d in dets)


if __name__ == "__main__":
    actual = [(0, 0.010), (0.065, 0.020)]
    wide = [(0, 0.015), (0.065, 0.020)]
    for measured in (scan(actual, actual, 0), scan(wide, actual, 1)):
        assert [kind for _, kind in measured] == ["thin", "thick"], measured
        assert np.allclose([x for x, _ in measured], [0, 0.065], atol=0.002), measured
    unresolved = scan(wide, wide, 1)
    assert len(unresolved) == 1 and unresolved[0][1] == "thick"
    assert scan(wide, [(0.065, 0.020)], 1) == unresolved
    # A merged 50 x 25 mm standing contour has no credible single-block footprint.
    assert scan([(0, 0.050)], [(0, 0.010)], 0) == []
    scan([(0, 0.015), (0.030, 0.020)], actual, 0)  # insufficient separation from the known neighbour
    # Multiple ambiguous cells can cost at most three extra wrist camera moves.
    xs = (-0.09, -0.03, 0.03, 0.09)
    assert len(scan([(x, 0.015) for x in xs], [(x, 0.010) for x in xs], 3)) == 3
    print("OK: clean overview, resolved material, persistent ambiguity, neighbour association and three-view budget")
