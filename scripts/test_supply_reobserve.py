"""Exercise the real overview/close RGB-D classifier and the executor's bounded stock association."""
from pathlib import Path
import sys
from collections import Counter
from types import SimpleNamespace
from time import perf_counter
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domino import geometry as g, perception as pc
from domino.backends.base import RobotBackend
from domino.config import Config
from domino.executor import Action, Executor, NoPickPlan
from domino.structure import Block, Structure
from test_mixed_perception import render


# These cases script every wrist view in order; the two closer supply views are covered separately.
SCRIPTED = {"block_set": "mixed", "perception": {"closer_supply_views": False}}

def scan(wide, close, expected_views, closer=False):
    """``wide`` is what the overview measures, ``close`` what every later (closer) view measures."""
    cfg = Config.load(calib=None, overrides={"block_set": "mixed", "perception": {"closer_supply_views": closer}})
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
    tiles = ["scan supply closer 1/2", "scan supply closer 2/2"] if closer else []
    assert views == ["scan supply"] + tiles + ["identify supply block"] * expected_views, views
    # Unconfirmed volumes still constrain the collision checker, but are never grasp candidates.
    assert len(ex.world.block_T) == len(dets) + len(ex._unidentified)
    assert len(ex.supply) == len(dets) and {s.idx for s in ex.supply}.isdisjoint(ex._unidentified)
    return sorted((float(d.xy[0] - centre[0]), d.kind) for d in dets)


def lab_inventory(mode):
    """Four thin uprights, two thick beams and a flat thin supply part for the bridge cap."""
    cfg = Config.load(calib=None, overrides={**SCRIPTED, "workspace": {"supply": {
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
    if mode in ("absent", "ghost", "different-material", "refresh-empty", "fixed-camera", "replayed-frame"):
        assert accepted["thin"] == 4 and views.count("search supply sector") == 4
        assert accepted["thick"] == (3 if mode == "different-material" else 2)
        if mode in ("ghost", "fixed-camera", "replayed-frame"):
            assert ex._unidentified
        if mode == "refresh-empty":
            assert not ex._unidentified
    else:
        assert accepted == required, (mode, accepted, views)
        dt = min(dets, key=lambda d: np.linalg.norm(d.xy - last))
        assert (dt.kind, dt.orient) == ("thin", "flat") and np.linalg.norm(dt.xy - last) < 0.002
        assert not ex._unidentified
        if mode in ("refresh-dropout", "refresh-unknown"):
            # Identified stock the re-scan cannot see again keeps its identity, pose and true
            # footprint (not an inflated untyped obstacle); a close-up confirms it before a pick.
            sb = min(ex.supply, key=lambda s: np.linalg.norm(s.T[:2, 3] - last))
            assert (sb.kind, sb.orient, sb.stale, sb.refined) == ("thin", "flat", True, False), sb
            assert np.allclose(ex.world.block_dims(sb.idx), cfg.dims_for("thin"))
            assert "search supply sector" not in views, views
    assert len(views) <= 9 and (len(views) == 1) == (mode == "clean")
    assert len(ex.world.block_T) == len(dets) + len(ex._unidentified)
    if mode == "refresh-unknown":
        slots = ex._unidentified.copy()
        ex.refresh_supply()
        assert ex._unidentified == slots and Counter(s.kind for s in ex.supply) == required
    return len(views)


def local_floor():
    cfg = Config.load(calib=None, overrides=SCRIPTED)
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
    cfg = Config.load(calib=None, overrides=SCRIPTED)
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

    # A colour-assisted edge may persist when the wrist only changes height.
    # Exercise the measured camera poses used by refine, independently of its requested pose.
    for moves_laterally in (False, True):
        ex = Executor(cfg, RobotBackend(), log=lambda _: None)
        captures = []

        def look(xy, height, axis, label):
            centre = xy if moves_laterally else base
            cam = g.make_T(np.diag([1, -1, -1]), [*centre, cfg.table_z + height])
            frame = render(cfg, cam, plane, [(base, 0, 0.050, 0.025, 0.010)])
            captures.append(label)
            frame.stamp = len(captures)
            return frame, cam

        ex.look = look
        ex.scan(check_build=False)
        stock, = ex.supply
        detect = pc.detect_blocks

        def colour_supported(*args, **kwargs):
            detections, *rest = detect(*args, **kwargs)
            for d in detections:
                d.outline_source = "depth+colour"
            return detections, *rest

        with patch.object(pc, "detect_blocks", colour_supported):
            assert ex.refine(stock) == moves_laterally
        assert captures.count("close-up") == 2


def damaged_prints(palette, mode="printed"):
    """Six thin prints, four complete depth faces, two eroded tops in one sector, two thick neighbours."""
    cfg = Config.load(calib=None, overrides=SCRIPTED)
    ex = Executor(cfg, RobotBackend(), log=lambda _: None)
    centre = np.array(cfg["workspace"]["supply"]["center"])
    plane = pc.Plane.level(cfg.table_z)
    sites = centre + np.array([[-.05, -.04], [-.12, -.05], [-.13, .055], [-.05, .115],
                               [.035, .025], [.102, .11], [.07, -.095], [-.11, -.12]])
    kinds = ["thin"] * 6 + ["thick"] * 2
    poses = ["upright", "flat", "upright", "side", "flat", "upright", "upright", "flat"]
    if mode == "half-thick":
        kinds[0] = "thick"
    calls = []
    old_sector = []
    for_colour = {"light": ([232, 227, 215], [204, 199, 187]), "dark": ([29, 24, 44], [69, 76, 80]),
                  "hue": ([48, 130, 139], [158, 94, 40]), "no-contrast": ([143]*3, [143]*3)}
    table_rgb, print_rgb = map(np.asarray, for_colour[palette])

    def look(xy, h, axis=None, label=""):
        calls.append(label)
        T = g.make_T(g.rot_z(0 if axis is None else axis) @ np.diag([1, -1, -1]), [*xy, h + cfg.table_z])
        tops = [(site, 0.15 + 0.19*i, g.block_height(pose, cfg.dims_for(kind)), *g.block_footprint(pose, cfg.dims_for(kind)))
                for i, (site, kind, pose) in enumerate(zip(sites, kinds, poses))]
        frame = render(cfg, T, plane, tops)
        points, pixels = pc.deproject(frame.depth, frame.K)
        world = points @ T[:3, :3].T + T[:3, 3]
        elevation = plane.height(world)
        y, x = pixels.T
        rgb = np.broadcast_to(table_rgb, (*frame.depth.shape, 3)).astype(float).copy()
        rgb[y[elevation > .006], x[elevation > .006]] = print_rgb
        for i in (0, 1):
            site, yaw, height, length, width = tops[i]
            along = (world[:, :2] - site) @ [np.cos(yaw), np.sin(yaw)]
            across = (world[:, :2] - site) @ [-np.sin(yaw), np.cos(yaw)]
            face = (abs(elevation - height) < 0.0005) & (abs(along) <= length/2) & (abs(across) <= width/2)
            damaged = face & (along > (-0.0025 if i == 0 else -0.003))
            if mode == "half-thick" and i == 0:
                damaged = face & (across > 0)
            if mode in ("no-depth", "sticker"):
                damaged = face
            frame.depth[y[damaged], x[damaged]] = 0
            if mode == "sticker":
                frame.depth[y[face], x[face]] = h
        if mode == "single-view" and label == "confirm supply sector":
            rgb[:] = table_rgb
        rng = np.random.default_rng(882 + len(calls))
        illumination = np.linspace(-9, 9, rgb.shape[1])[None, :, None]
        frame.color[:] = np.clip(rgb + illumination + rng.normal(0, 1, rgb.shape), 0, 255).astype(np.uint8)
        valid = frame.depth > 0
        frame.depth[valid] += rng.normal(0, 0.0007, np.count_nonzero(valid)).astype(np.float32)
        frame.depth[rng.random(frame.depth.shape) < 0.04] = 0
        frame.stamp = len(calls)
        if label == "search supply sector":
            old_sector.extend(pc.detect_blocks(frame, T, cfg, roi=cfg.supply_polygon())[0])
        return frame, T

    ex.look = look
    dets = ex.scan(check_build=False)
    before = sum(d.kind == "thin" for d in dets)
    ex.complete_supply_scan(Structure([Block("flat", 0, 0, 0, 0, kind="thin") for _ in range(5)]), set(), dets)
    count = Counter(d.kind for d in dets)
    added = [d for d in dets if d.outline_source == "rgb+depth"]
    print(f"{palette} / {mode}: overview {before}, final {dict(count)}, RGB-D {len(added)}")
    if mode in ("no-depth", "single-view", "sticker") or palette == "no-contrast":
        assert count["thin"] == 4 and not added, (count, added, calls)
    else:
        assert before == 4 and count == Counter(kinds), (before, count, calls)
        assert len(added) == 2, [d.to_json() for d in dets]
        for d in added:
            index = np.argmin(np.linalg.norm(sites - d.xy, axis=1))
            assert (d.kind, d.orient) == (kinds[index], poses[index])
            assert np.linalg.norm(d.xy - sites[index]) < 0.0025
            expected_yaw = 0.15 + 0.19 * index
            assert abs(g.wrap_pi(2 * (d.yaw - expected_yaw))) < np.radians(10)
            assert not any(np.linalg.norm(a.xy - sites[index]) < 0.012 and a.kind == d.kind for a in old_sector)
            sb = next(s for s in ex.supply if np.linalg.norm(s.T[:2, 3] - d.xy) < .005)
            assert ex.refine(sb), sb
    return count


def sparse_upright_overview():
    cfg = Config.load(calib=None, overrides=SCRIPTED)
    centre = np.array(cfg["workspace"]["supply"]["center"])
    plane = pc.Plane.level(cfg.table_z)
    camera = g.make_T(np.diag([1, -1, -1]), [*centre, cfg.table_z + .36])
    yaw = .44
    for one_sided in (False, True):
        frame = render(cfg, camera, plane, [(centre, yaw, .050, .025, .010)])
        points, pixels = pc.deproject(frame.depth, frame.K)
        world = points @ camera[:3, :3].T + camera[:3, 3]
        top = plane.height(world) > .035
        rows, cols = pixels[top].T
        frame.color[:] = [43, 80, 150]
        frame.color[rows, cols] = [239, 237, 221]
        along = (world[top, :2] - centre) @ [np.cos(yaw), np.sin(yaw)]
        # A white 25 mm face with just a 14 mm depth island. Some captured faces
        # had returns spread across the outline, others only at one end.
        missing = (abs(along) > .007) | (np.random.default_rng(601).random(len(along)) < .25)
        if one_sided:
            missing = along > 0
        frame.depth[rows[missing], cols[missing]] = 0
        dets, _, _, _ = pc.detect_blocks(frame, camera, cfg, roi=cfg.supply_polygon(), stock_overview=True)
        if one_sided:
            assert not dets, dets
        else:
            assert len(dets) == 1 and (dets[0].kind, dets[0].outline_source) == ("thin", "rgb+depth"), dets
            assert np.linalg.norm(dets[0].xy - centre) < .002
            assert abs(g.wrap_pi(2 * (dets[0].yaw - yaw))) < np.radians(10)


def skewed_stock_edges():
    """Stereo loses the edges towards one mismatched depth stripe on the measured PLA stock."""
    cfg = Config.load(calib=None, overrides=SCRIPTED)
    centre = np.array(cfg["workspace"]["supply"]["center"])
    plane = pc.Plane.level(cfg.table_z)
    sites = centre + [[-.045, -.038], [.038, -.035], [-.04, .045], [.043, .039]]
    spec = [("thin", "upright", .63), ("thick", "upright", -.48),
            ("thin", "flat", -.29), ("thick", "flat", .42)]
    tops = [(xy, yaw, g.block_height(pose, cfg.dims_for(kind)), *g.block_footprint(pose, cfg.dims_for(kind)))
            for xy, (kind, pose, yaw) in zip(sites, spec)]
    for tilt, gain in ((0.0, .75), (.07, 1.15)):
        camera = g.make_T(g.rot_y(tilt) @ np.diag([1, -1, -1]), [*centre, cfg.table_z + .36])
        frame = render(cfg, camera, plane, tops)
        points, pixels = pc.deproject(frame.depth, frame.K)
        world = points @ camera[:3, :3].T + camera[:3, 3]
        height = plane.height(world)
        frame.color[:] = [47, 100, 154]
        for (xy, yaw, h, _, _), (kind, orient, _) in zip(tops, spec):
            face = (abs(height - h) < .0005) & (np.linalg.norm(world[:, :2] - xy, axis=1) < .036)
            rows, cols = pixels[face].T
            frame.color[rows, cols] = np.asarray([134, 90, 58] if kind == "thin" else [109, 103, 88]) * gain
            along, across = ((world[face, :2] - xy) @ g.rot_z(yaw)[:2, :2]).T
            if orient == "upright":
                # A diagonal island survives at top height, and the rest reports the visible side.
                lost = abs(across - .33 * along) > (.003 if kind == "thin" else .006)
                frame.depth[rows[lost], cols[lost]] += .017
                frame.depth[rows[~lost], cols[~lost]] += .003
            else:
                # The broad top transitions toward its lower/background band across a long edge.
                lost = across > .002
                frame.depth[rows[lost], cols[lost]] += .006
                frame.depth[rows[~lost], cols[~lost]] += .0015
        raw, _, _, _ = pc.detect_blocks(frame, camera, cfg, roi=cfg.supply_polygon())
        dets, _, _, _ = pc.detect_blocks(frame, camera, cfg, roi=cfg.supply_polygon(), stock_overview=True)
        assert len(dets) == 4 and (len(raw) < 4 or any(
            abs(g.wrap_pi(2 * (d.yaw - spec[np.argmin(np.linalg.norm(sites - d.xy, axis=1))][2]))) > np.radians(16)
            for d in raw)), ([d.to_json() for d in raw], [d.to_json() for d in dets])
        for xy, (kind, orient, yaw) in zip(sites, spec):
            det = min(dets, key=lambda d: np.linalg.norm(d.xy - xy))
            assert (det.kind, det.orient) == (kind, orient) and np.linalg.norm(det.xy - xy) < .002, det
            assert abs(g.wrap_pi(2 * (det.yaw - yaw))) < np.radians(8), det


def uncertain_flat_stock():
    """The upper tail of a noisy 15 mm return cannot by itself prove a 20 mm material."""
    cfg = Config.load(calib=None, overrides=SCRIPTED)
    centre = np.array(cfg["workspace"]["supply"]["center"])
    table = pc.Plane.level(cfg.table_z)
    camera = g.make_T(np.diag([1, -1, -1]), [*centre, cfg.table_z + .36])
    gray, bronze = [108, 105, 100], [134, 90, 58]
    offsets = [[-.06, .055], [.055, .06], [.045, -.045]]
    for palette, expected in (([], False), ([gray, gray, gray], False),
                              ([gray, bronze, bronze], False), ([gray, gray, bronze], True)):
        tops = [(centre, .13, .015, .050, .025)]
        for i in range(len(palette)):
            kind = "thick" if i < 2 else "thin"
            tops.append((centre + offsets[i], .23*i, .050, *g.block_footprint("upright", cfg.dims_for(kind))))
        frame = render(cfg, camera, table, tops)
        points, pixels = pc.deproject(frame.depth, frame.K)
        world = points @ camera[:3, :3].T + camera[:3, 3]
        height = table.height(world)
        frame.color[:] = [32, 70, 142]
        for (xy, _, h, _, _), colour in zip(tops, [gray, *palette]):
            face = (abs(height - h) < .0005) & (np.linalg.norm(world[:, :2] - xy, axis=1) < .036)
            y, x = pixels[face].T
            frame.color[y, x] = colour
            if h == .015:
                rng = np.random.default_rng(47)
                frame.depth[y, x] += rng.uniform(-.003, .003, len(y)).astype(np.float32)
        dets, _, _, _ = pc.detect_blocks(frame, camera, cfg, roi=cfg.supply_polygon(), stock_overview=True)
        found = [d for d in dets if np.linalg.norm(d.xy - centre) < .010]
        assert [d.kind for d in found] == (["thick"] if expected else []), (palette, found)


def tilted_colour_outlines():
    cfg = Config.load(calib=None, overrides=SCRIPTED)
    centre = np.array([.50, 0])
    normal = np.array([.045, -.030, 1.0])
    normal /= np.linalg.norm(normal)
    table = pc.Plane(normal, -normal @ [*centre, cfg.table_z])
    yaw = .48
    R = g.rot_z(yaw)[:2, :2]
    roi = centre + np.array([[-.06, -.06], [.06, -.06], [.06, .06], [-.06, .06]]) @ R.T
    T = g.make_T(g.rot_z(.19) @ np.diag([1, -1, -1]), [*centre, cfg.table_z + .33])
    for scenario in ("inside", "outside", "printed-on-stock", "touching"):
        offset = .056 if scenario == "inside" else .064 if scenario == "outside" else 0.
        xy = centre + R @ [offset, 0.]
        length, width = {"printed-on-stock": (.075, .050), "touching": (.025, .020)}.get(scenario, (.025, .010))
        frame = render(cfg, T, table, [(xy, yaw, .05, length, width)])
        points, pixels = pc.deproject(frame.depth, frame.K)
        world = points @ T[:3, :3].T + T[:3, 3]
        top = abs(table.height(world) - .05) < 0.0002
        base = table.frame(xy, yaw)
        local = (world - base[:3, 3]) @ base[:3, :3]
        py, px = pixels.T
        frame.color[:] = [120, 120, 130]
        face = top & (abs(local[:, 0]) < .0125) & (abs(local[:, 1]) < .005)
        if scenario == "touching":
            frame.color[py[top], px[top]] = [190, 180, 140]
            face = top & (local[:, 1] > 0)
        frame.color[py[face], px[face]] = [90, 145, 100]
        if scenario in ("inside", "outside"):
            missing = face & (local[:, 0] > -.0025)
            frame.depth[py[missing], px[missing]] = 0
        found, _, measured, _ = pc.detect_blocks(frame, T, cfg, roi=roi, colour_edges=True)
        assert abs(table.tilt_deg - measured.tilt_deg) < .1
        if scenario == "inside":
            d, = found
            assert d.outline_source == "rgb+depth" and (d.kind, d.orient) == ("thin", "upright")
            assert np.linalg.norm(d.xy - xy) < .002
        else:
            assert not any(d.kind == "thin" for d in found), (scenario, found)


def blocked_pick_with_sufficient_stock():
    """A blocked upright grip needs a same-material alternative even when the count is sufficient."""
    from domino.backends.sim import SimRobot
    from domino.planner import PlanError

    cfg = Config.load(calib=None, overrides=SCRIPTED)
    base = np.array(cfg["workspace"]["supply"]["center"])
    hidden = base + [-.085, .075]
    kinds = ["thick", "thin", "thin", "thick"]
    rest = ["upright", "flat", "flat", "flat"]
    sites = [base + [.09, .06], base + [.06, -.07], base + [-.06, -.09], hidden]
    poses = [g.block_pose(o, .15, xy, cfg.table_z, cfg.dims_for(k)) for o, k, xy in zip(rest, kinds, sites)]
    design = Structure([Block("flat", 0, 65, 0, 10, kind="thick"), Block("flat", 0, -65, 0, 5, kind="thin"),
                        Block("flat", 0, 65, 0, 25, kind="thin")])
    further = base + [-.14, -.055]
    next_flat = g.block_pose("flat", .15, further, cfg.table_z, cfg.dims_for("thick"))
    for confirmation, handled, first_out_of_reach in ((True, False, False), (False, False, False),
                                                      (True, True, False), (True, False, True)):
        sim = SimRobot(cfg, poses + ([next_flat] if first_out_of_reach else []),
                       block_kinds=kinds + (["thick"] if first_out_of_reach else []))
        try:
            ex = Executor(cfg, sim, log=lambda _: None, verify=True)
            camera_look, do_step = ex.look, ex._do_step
            check_ik = ex._supply_pick_ik
            views, attempted = [], []

            def look(xy, height, axis=None, label=""):
                frame, camera = camera_look(xy, height, axis, label)
                views.append(label)
                if label in ("scan supply", "re-scan supply") or (not confirmation and label == "confirm supply sector"):
                    points, pixels = pc.deproject(frame.depth, frame.K)
                    world = points @ camera[:3, :3].T + camera[:3, 3]
                    for xy in ((hidden, further) if first_out_of_reach else (hidden,)):
                        bad = pixels[(np.linalg.norm(world[:, :2] - xy, axis=1) < .035) &
                                     (world[:, 2] > cfg.table_z + .003)]
                        frame.depth[bad[:, 0], bad[:, 1]] = 0
                return frame, camera

            def place(step):
                attempted.append(step.block)
                if step.block == 0 and not any(
                        s.kind == "thick" and s.orient == "flat" and not s.used for s in ex.supply):
                    if handled and len(attempted) == 1:
                        ex.run_actions([Action("grip", closed=False)])  # A prior handling cycle issued a jaw command.
                    raise NoPickPlan("upright thick pick out of reach")
                return do_step(step)

            def ik(sb, gr, q0, clearance):
                if first_out_of_reach and np.linalg.norm(sb.T[:2, 3] - hidden) < .010:
                    raise PlanError("first alternative is out of reach")
                return check_ik(sb, gr, q0, clearance)

            ex.look, ex._do_step, ex._supply_pick_ik = look, place, ik
            report = ex.run(design, final_verify=False)
            assert report.ok == confirmation, report.error
            assert views.count("re-scan supply") == 1 + handled and 1 <= views.count("search supply sector") <= 2, views
            assert views.count("confirm supply sector") == 1 + first_out_of_reach, views
            assert views.count("look between the areas") == int(handled), views
            assert attempted[:2] == [0, 0] and 1 in ex.slot_of, (attempted, report.steps)
            if confirmation:
                assert len(ex.slot_of) == 3 and report.inventory["by_kind"]["thick"]["available"] == 2 + first_out_of_reach, report.steps
            else:
                by_block = {entry["block"]: entry for entry in report.steps}
                assert by_block[0]["placed"] is False and by_block[2]["state"] == "skipped", report.steps
                assert "out of reach" in report.error and set(ex.slot_of) == {1}, report.error
                assert ex._unidentified and report.inventory["by_kind"]["thick"]["available"] == 1
            print(f"Blocked upright thick pick, flat alternative confirmed={confirmation}, first blocked={first_out_of_reach}: "
                  f"{len(ex.slot_of)} placed, {views.count('search supply sector')} sector view(s)")
        finally:
            sim.close()


def rendered_stereo_prints():
    from domino import assembly, generator, simsetup
    from domino.backends.sim import SimRobot

    cfg = Config.load(calib=None, overrides=SCRIPTED)
    sites = np.array(cfg["workspace"]["supply"]["center"]) + np.array(
        [[-.05, -.04], [-.12, -.05], [-.13, .055], [-.05, .115], [.035, .025], [.102, .11], [.07, -.095], [-.11, -.12]])
    kinds = ["thin"] * 6 + ["thick"] * 2
    design = Structure([Block("flat", 0, 0, 0, 0, kind="thin") for _ in range(5)])
    for poses in (["upright"] * 8, ["upright", "flat", "upright", "side", "flat", "upright", "upright", "flat"]):
        Ts = [g.block_pose(pose, .15 + .19*i, sites[i], cfg.table_z, cfg.dims_for(kinds[i])) for i, pose in enumerate(poses)]
        for edge_loss in (None, -.0025, -.00325, -.004):
            sim = SimRobot(cfg, Ts, block_kinds=kinds)
            try:
                ex = Executor(cfg, sim, log=lambda _: None, verify=True)
                original = ex.look
                calls = []

                def look(xy, height, axis=None, label=""):
                    frame, camera = original(xy, height, axis, label)
                    calls.append(label)
                    if edge_loss is None:
                        return frame, camera
                    points, pixels = pc.deproject(frame.depth, frame.K)
                    world = points @ camera[:3, :3].T + camera[:3, 3]
                    for i in (0, 1):
                        pose, angle, _ = g.classify_block_R(sim.block_poses()[i][:3, :3])
                        dims = cfg.dims_for(kinds[i])
                        level = cfg.table_z + g.block_height(pose, dims)
                        along = (world[:, :2] - sites[i]) @ [np.cos(angle), np.sin(angle)]
                        across = (world[:, :2] - sites[i]) @ [-np.sin(angle), np.cos(angle)]
                        length, width = g.block_footprint(pose, dims)
                        face = (abs(world[:, 2] - level) < .005) & (abs(along) < length/2 + .006) & (abs(across) < width/2 + .006)
                        bad = pixels[face & (along > edge_loss)]
                        frame.depth[bad[:, 0], bad[:, 1]] = 0
                    return frame, camera

                ex.look = look
                dets = ex.scan(check_build=False)
                before = Counter(d.kind for d in dets)
                start = perf_counter()
                ex.complete_supply_scan(design, set(), dets)
                elapsed = perf_counter() - start
                accepted = Counter(d.kind for d in dets)
                print(f"Rendered stereo ({poses[1]}, loss {edge_loss}): {before['thin']} -> {accepted['thin']} thin,"
                      f" {len(calls)} views, stock search {elapsed:.3f} s (simulated motion)")
                if edge_loss is None:
                    assert accepted == before == Counter(kinds) and calls == ["scan supply"]
                else:
                    assert before["thin"] == 4 and accepted["thin"] >= 5 and accepted["thick"] == 2, (before, accepted)
                    added = [d for d in dets if d.outline_source == "rgb+depth"]
                    assert added and len(calls) <= 9
                    for d in added:
                        i = np.argmin(np.linalg.norm(sites - d.xy, axis=1))
                        assert i < 2 and (d.kind, d.orient) == (kinds[i], poses[i])
                        assert np.linalg.norm(d.xy - sites[i]) < .0025
                        sb = next(s for s in ex.supply if np.linalg.norm(s.T[:2, 3] - d.xy) < .005)
                        assert ex.refine(sb)
                        _, angle, _ = g.classify_block_R(sb.T[:3, :3])
                        assert np.linalg.norm(sb.T[:2, 3] - sites[i]) < .0025
                        assert abs(g.wrap_pi(2 * (angle - (.15 + .19*i)))) < np.radians(12)
                if poses[1] == "flat" and edge_loss == -.0025:
                    bridge = generator.preset("pillars", cfg)
                    report = ex.run(bridge)
                    sim.wait(.5)
                    errors = simsetup.placement_errors(assembly.target_poses(bridge, cfg), sim.block_poses(),
                                                       [b.kind for b in bridge.blocks], kinds)
                    assert report.ok and len(report.steps) == 7 and all(e["ok"] for e in errors), (report.error, errors)
                    print(f"Two partial supply faces: seven-block bridge built,"
                          f" max position {max(e['pos_mm'] for e in errors):.2f} mm,"
                          f" max angle {max(e['ang_deg'] for e in errors):.2f} deg")
            finally:
                sim.close()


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
    # Two closer views replace a misleading overview. A block in their overlap is counted once.
    found = scan(wide, actual, 0, closer=True)
    assert [kind for _, kind in found] == ["thin", "thick"], found
    assert np.allclose([x for x, _ in found], [0, 0.065], atol=0.002), found
    overlap = [(0, 0.010), (0.065, 0.020), (-0.065, 0.010)]
    found = scan([(x, 0.015) for x, _ in overlap], overlap, 0, closer=True)
    assert [kind for _, kind in found] == ["thin", "thin", "thick"], found
    assert np.allclose([x for x, _ in found], [-0.065, 0, 0.065], atol=0.002), found
    print("OK: closer supply views identify stock the overview misreads, without duplicates")
    for palette in ("light", "dark", "hue", "no-contrast"):
        damaged_prints(palette)
    for mode in ("no-depth", "half-thick", "single-view", "sticker"):
        damaged_prints("hue", mode)
    local_floor()
    tilted_colour_outlines()
    sparse_upright_overview()
    skewed_stock_edges()
    uncertain_flat_stock()
    pregrasp_tracking()
    if "--sim" in sys.argv:
        rendered_stereo_prints()
        blocked_pick_with_sufficient_stock()
    for case in ("clean", "dropout", "partial", "reclassified", "absent", "ghost", "different-material",
                 "refresh-dropout", "refresh-unknown", "refresh-empty", "fixed-camera", "replayed-frame"):
        print(f"bridge inventory {case}: {lab_inventory(case)} wrist view(s)")
