"""Exercise the real overview/close RGB-D classifier and the executor's bounded stock association."""
from pathlib import Path
import sys
from collections import Counter
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domino import geometry as g, perception as pc
from domino.backends.base import RobotBackend
from domino.config import Config
from domino.executor import Executor
from domino.structure import Block, Structure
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


def lab_inventory(mode):
    """Four thin uprights, two thick beams and a flat thin supply part for the bridge cap."""
    cfg = Config.load(calib=None, overrides={"block_set": "mixed", "workspace": {"supply": {
        "size": [0.26, 0.30], "yaw_deg": 17}}})
    ex = Executor(cfg, RobotBackend(), log=lambda _: None)
    base = np.array(cfg["workspace"]["supply"]["center"])
    plane = pc.Plane.level(cfg.table_z)
    axes = g.rot_z(np.radians(17))[:2, :2]
    positions = [(-0.085, 0.095), (-0.018, 0.095), (0.075, 0.095), (-0.085, 0.02),
                 (0.01, 0.026), (0.075, -0.01), (-0.004, -0.072)]
    parts = [("thin", "upright")] * 4 + [("thick", "flat")] * 2 + [("thin", "flat")]
    last = base + axes @ positions[-1]
    views = []
    sector_view = None

    def look(xy, height, axis, label):
        nonlocal sector_view
        views.append(label)
        a = 0 if axis is None else axis
        T = g.make_T(g.rot_z(a) @ np.diag([1, -1, -1]), [*xy, cfg.table_z + height])
        if mode == "fixed-camera" and label == "confirm supply sector":
            T = sector_view[1]
        tops = []
        for i, ((kind, pose), local_xy) in enumerate(zip(parts, positions)):
            if i == 6:
                if mode == "absent":
                    continue
                if mode == "refresh-empty" and label != "scan supply":
                    continue
                if mode == "ghost" and label == "confirm supply sector":
                    continue
                if mode == "reclassified" and label == "scan supply":
                    kind = "thick"
                if mode == "different-material" and label != "scan supply":
                    kind = "thick"
            dims = cfg.dims_for(kind)
            tops.append((base + axes @ local_xy, 0.23 + 0.21 * i,
                         g.block_height(pose, dims), *g.block_footprint(pose, dims)))
        frame = render(cfg, T, plane, tops)
        P, px = pc.deproject(frame.depth, frame.K)
        P = P @ T[:3, :3].T + T[:3, 3]
        top = (np.linalg.norm(P[:, :2] - last, axis=1) < 0.032) & (P[:, 2] > cfg.table_z + 0.006)
        hidden = ((label == "scan supply" and mode not in ("reclassified", "clean") and not mode.startswith("refresh"))
                  or (mode == "refresh-dropout" and label == "re-scan supply")
                  or (mode == "refresh-unknown" and label != "scan supply"))
        if hidden:
            if mode == "partial":
                axis = np.array([np.cos(1.49), np.sin(1.49)])
                top &= ((P[:, :2] - last) @ axis) < -0.005
            bad = px[top]
            frame.depth[bad[:, 0], bad[:, 1]] = 0.0
        rng = np.random.default_rng(42 + len(views))
        good = frame.depth > 0
        frame.depth[good] += rng.normal(0, 0.0008, np.count_nonzero(good))
        frame.depth[rng.random(frame.depth.shape) < 0.06] = 0.0
        frame.stamp = float(len(views))
        if mode == "replayed-frame" and label == "confirm supply sector":
            frame.stamp = sector_view[0].stamp
        if label == "search supply sector":
            sector_view = frame, T
        return frame, T

    ex.look = look
    dets = ex.scan(check_build=False)
    first = Counter(d.kind for d in dets)
    design = Structure([Block(o, 0, 0, 0, 0, kind=k) for k, o in parts])
    required = ex.complete_supply_scan(design, set(), dets)
    if mode.startswith("refresh"):
        assert len(views) == 1 and len(dets) == 7
        remaining = [SimpleNamespace(block=i, kind=k) for i, (k, _) in enumerate(parts)]
        dets = ex.refresh_supply(remaining)
    accepted = Counter(d.kind for d in dets)
    assert required == {"thin": 5, "thick": 2}
    assert first["thin"] == (5 if mode == "clean" or mode.startswith("refresh") else 4), (mode, first)
    assert Counter(s.kind for s in ex.supply) == accepted, (mode, ex.supply)
    if mode in ("absent", "ghost", "different-material", "refresh-unknown", "refresh-empty", "fixed-camera", "replayed-frame"):
        assert accepted["thin"] == 4 and views.count("search supply sector") == 4
        assert accepted["thick"] == (3 if mode == "different-material" else 2)
        if mode in ("ghost", "refresh-unknown", "fixed-camera", "replayed-frame"):
            assert ex._unidentified
        if mode == "refresh-empty":
            assert not ex._unidentified
    else:
        assert accepted == required, (mode, accepted, views)
        dt = min(dets, key=lambda d: np.linalg.norm(d.xy - last))
        assert (dt.kind, dt.orient) == ("thin", "flat") and np.linalg.norm(dt.xy - last) < 0.002
        assert not ex._unidentified
    assert len(views) <= 9 and (len(views) == 1) == (mode == "clean")
    assert len(ex.world.block_T) == len(dets) + len(ex._unidentified)
    if mode == "refresh-unknown":
        slots = ex._unidentified.copy()
        ex.refresh_supply()
        assert ex._unidentified == slots
    return len(views)


def local_floor():
    cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
    plane = pc.Plane.level(cfg.table_z)
    base = np.array([0.5, 0.0])
    roi = base + np.array([[-.14, -.09], [.14, -.09], [.14, .09], [-.14, .09]])
    for dz in (-0.0043, 0.0043):
        for yaw in (0.21, -1.0):
            T = g.make_T(np.diag([1, -1, -1]), [*base, cfg.table_z + 0.42])
            # A 3D step in the support surface relative to the global plane, plus
            # 0.8 mm stereo noise and invalid depth. Both flat materials remain distinct.
            frame = render(cfg, T, plane, [(base + [x, 0], yaw, ht, 0.050, 0.025)
                                          for x, ht in [(-0.070, 0.010), (0.065, 0.020)]])
            p, px = pc.deproject(frame.depth, frame.K)
            world = p @ T[:3, :3].T + T[:3, 3]
            area = (np.abs(world[:, 1]) < 0.067) & (np.abs(world[:, 0] - base[0]) < .125)
            y, x = px[area].T
            frame.depth[y, x] -= dz
            rng = np.random.default_rng(16)
            frame.depth += rng.normal(0, 0.0008, frame.depth.shape).astype(np.float32)
            frame.depth[rng.random(frame.depth.shape) < 0.075] = 0
            dets, _, _, info = pc.detect_blocks(frame, T, cfg, roi, table=plane)
            assert {(d.kind, d.orient) for d in dets} == {("thin", "flat"), ("thick", "flat")}, info
            for d in dets:
                ht = g.block_height("flat", cfg.dims_for(d.kind))
                assert abs(d.height - ht) < 0.002
                assert abs(d.T[2, 3] - (cfg.table_z + dz + ht / 2)) < 0.002
    for height in (0.006, 0.0145, 0.016):
        frame = render(cfg, T, plane, [(base, 0.64, height, 0.050, 0.025)])
        dets, _, _, info = pc.detect_blocks(frame, T, cfg, roi, table=plane)
        assert not dets and info["rejected"], (height, dets, info)
    frame = render(cfg, T, plane, [(base, 0, 0.050, 0.025, 0.020)])
    points, px = pc.deproject(frame.depth, frame.K)
    world = points @ T[:3, :3].T + T[:3, 3]
    hidden = px[(world[:, 2] > 0.035 + cfg.table_z) & (world[:, 1] > base[1])]
    frame.depth[hidden[:, 0], hidden[:, 1]] = 0
    dets, _, _, info = pc.detect_blocks(frame, T, cfg, roi, table=plane)
    assert not dets and info["rejected"][0]["why"] == "unseen edge", (dets, info)


def pregrasp_tracking():
    cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
    base = np.array(cfg["workspace"]["supply"]["center"])
    plane = pc.Plane.level(cfg.table_z)
    for observations, yaws, expected in [([[0.002]], [0], True), ([[0.020], [0.019]], [0, 0], True),
                                         ([[0.020], [-0.018]], [0, 0], False), ([[-0.020, 0.020]] * 2, [0, 0], False),
                                         ([[0.0], [0.0]], [42, 44], True), ([[0.0], [0.0]], [42, 70], False)]:
        ex = Executor(cfg, RobotBackend(), log=lambda _: None)
        offsets = iter([[0.0], *observations])
        headings = iter(np.radians([0, *yaws]))

        def look(xy, height, axis, label):
            T = g.make_T(g.rot_z(0 if axis is None else axis) @ np.diag([1, -1, -1]),
                         [*xy, cfg.table_z + height])
            yaw = next(headings)
            tops = [(base + [0, dy], yaw, 0.05, 0.025, 0.010) for dy in next(offsets)]
            return render(cfg, T, plane, tops), T

        ex.look = look
        ex.scan(check_build=False)
        sb, = ex.supply
        original = sb.T.copy()
        assert ex.refine(sb) == expected, (observations, yaws, expected)
        if expected:
            assert abs(sb.T[1, 3] - base[1] - observations[-1][0]) < 0.0015
        else:
            np.testing.assert_array_equal(sb.T, original)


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
    local_floor()
    pregrasp_tracking()
    for case in ("clean", "dropout", "partial", "reclassified", "absent", "ghost", "different-material",
                 "refresh-dropout", "refresh-unknown", "refresh-empty", "fixed-camera", "replayed-frame"):
        print(f"bridge inventory {case}: {lab_inventory(case)} wrist view(s)")
