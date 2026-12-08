"""Depth-only checks for mixed stock, tilted tables and closed-loop placement observations."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from domino import geometry as g
from domino import perception as pc
from domino.backends.base import Frame, RobotError
from domino.backends.ros import BridgeError, RosRobot, decode_depth, rectify
from domino.config import Config


def render(cfg, camera, plane, tops):
    """Ray-cast the calibrated table and rectangular top faces in metres."""
    K = cfg.K
    w, h = cfg["camera"]["width"], cfg["camera"]["height"]
    y, x = np.indices((h, w))
    rays = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones((h, w))], axis=-1)
    rays = rays @ camera[:3, :3].T
    origin = camera[:3, 3]
    den = rays @ plane.n
    depth = -float(origin @ plane.n + plane.d) / den
    for xy, yaw, height, long_edge, short_edge in tops:
        base = plane.frame(xy, yaw)
        z = (height - float(origin @ plane.n + plane.d)) / den
        local = (origin + rays * z[:, :, None] - base[:3, 3]) @ base[:3, :3]
        mask = (np.abs(local[:, :, 0]) <= long_edge / 2) & (np.abs(local[:, :, 1]) <= short_edge / 2)
        depth[mask] = np.minimum(depth[mask], z[mask])
    return Frame(np.zeros((h, w, 3), np.uint8), depth.astype(np.float32), K, np.zeros(6))


def classify(cfg, cam, plane):
    cases, tops = [], []
    for row, kind in enumerate(("thin", "thick")):
        for col, orient in enumerate(("upright", "side", "flat")):
            xy = np.array([0.5 + (col - 1) * 0.065, (row - 0.5) * 0.065])
            yaw = 0.32 if row == 0 else -0.7
            dims = cfg.dims_for(kind)
            w, h = g.block_footprint(orient, dims)
            # A one mm rim on each edge approximates stereo foreground bleed.
            tops.append((xy, yaw, g.block_height(orient, dims), w + 0.002, h + 0.002))
            cases.append((xy, yaw, kind, orient))
    frame = render(cfg, cam, plane, tops)
    roi = np.array([[0.39, -0.07], [0.61, -0.07], [0.61, 0.07], [0.39, 0.07]])
    obs, _, est, info = pc.detect_blocks(frame, cam, cfg, roi=roi)
    assert len(obs) == len(cases), (obs, info)
    assert abs(est.tilt_deg - plane.tilt_deg) < 0.15
    for xy, yaw, kind, orient in cases:
        det = min(obs, key=lambda d: np.linalg.norm(d.xy - xy))
        assert (det.kind, det.orient) == (kind, orient), (det.to_json(), kind, orient)
        assert np.linalg.norm(det.xy - xy) < 0.0015, (det.xy, xy)
        assert abs(g.wrap_pi(2 * (det.yaw - yaw))) < np.radians(8), (det.yaw, yaw)
    uncertain = render(cfg, cam, plane, [([0.5, 0], 0, 0.05, 0.025, 0.015)])
    obs, _, _, info = pc.detect_blocks(uncertain, cam, cfg, roi=roi)
    assert not obs and len(info["rejected"]) == 1, (obs, info)
    candidate = info["rejected"][0]
    assert candidate["reobserve"] and candidate["why"] == "ambiguous", candidate
    assert {(a["kind"], a["orient"]) for a in candidate["candidates"]} == {("thin", "upright"), ("thick", "upright")}
    np.testing.assert_allclose([candidate["x"], candidate["y"]], [0.5, 0], atol=0.0015)
    # A closer look has to independently resolve the dimensions. Identical
    # ambiguous geometry still gets rejected, a wide merged blob is ineligible.
    close = cam.copy()
    close[2, 3] -= 0.09
    for width, expected in [(0.010, "thin"), (0.015, None), (0.020, "thick")]:
        frame = render(cfg, close, plane, [([0.5, 0], 0, 0.05, 0.025, width)])
        dets, _, _, info = pc.detect_blocks(frame, close, cfg, roi=roi)
        assert [d.kind for d in dets] == ([] if expected is None else [expected]), (dets, info)
    merged = render(cfg, cam, plane, [([0.5, 0], 0, 0.05, 0.050, 0.020)])
    dets, _, _, info = pc.detect_blocks(merged, cam, cfg, roi=roi)
    assert not dets and info["rejected"] and not any(r["reobserve"] for r in info["rejected"]), info
    # The Baymax overview showed a roughly 12 x 9 mm patch at upright height.
    # With no colour boundary to recover the rest of the top, keep it as an obstacle.
    fragment = render(cfg, cam, plane, [([0.5, 0], 0, 0.05, 0.012, 0.010)])
    dets, _, _, info = pc.detect_blocks(fragment, cam, cfg, roi=roi, stock_overview=True)
    assert not dets and len(info["rejected"]) == 1, info
    patch = info["rejected"][0]
    assert patch["why"] == "depth patch too small" and not patch["reobserve"], patch
    np.testing.assert_allclose(patch["size_mm"], [12, 10], atol=2)


def painted(cfg, camera, plane, tops, colours, table_rgb=(40, 110, 200)):
    """``render`` plus an RGB image: the table in one colour, every top face in its own."""
    frame = render(cfg, camera, plane, tops)
    points, pixels = pc.deproject(frame.depth, frame.K)
    world = points @ camera[:3, :3].T + camera[:3, 3]
    rgb = np.empty(frame.depth.shape + (3,), np.uint8)
    rgb[:] = table_rgb
    for (xy, yaw, height, long_edge, short_edge), colour in zip(tops, colours):
        base = plane.frame(xy, yaw)
        local = (world - base[:3, 3]) @ base[:3, :3]
        on = (np.abs(local[:, 0]) <= long_edge / 2) & (np.abs(local[:, 1]) <= short_edge / 2) & (local[:, 2] > height - 0.002)
        rgb[pixels[on, 0], pixels[on, 1]] = colour
    frame.color = rgb
    return frame, world, pixels


def colour_evidence(cfg, cam, plane):
    """Colour settles what depth cannot, for any filament colour and never by a fixed colour."""
    roi = np.array([[0.39, -0.07], [0.61, -0.07], [0.61, 0.07], [0.39, 0.07]])
    brown, grey = (150, 90, 55), (105, 108, 112)
    xy, yaw = np.array([0.5, 0.0]), 0.3
    base = plane.frame(xy, yaw)
    # A standing thin block whose stereo shadow hides the table beside one long edge. The colour
    # image shows the table there, so the edge is real. Without colour, the old caution remains.
    for colour, expected in [(brown, ("thin", "upright")), ((0, 0, 0), None)]:
        frame, world, pixels = painted(cfg, cam, plane, [(xy, yaw, 0.05, 0.026, 0.011)], [colour],
                                       (0, 0, 0) if colour == (0, 0, 0) else (40, 110, 200))
        local = (world - base[:3, 3]) @ base[:3, :3]
        shadow = (local[:, 1] > 0.0055) & (local[:, 1] < 0.020) & (np.abs(local[:, 0]) < 0.016) & (local[:, 2] < 0.01)
        frame.depth[pixels[shadow, 0], pixels[shadow, 1]] = 0
        dets, _, _, info = pc.detect_blocks(frame, cam, cfg, roi=roi)
        if expected is None:
            assert not dets and info["rejected"][0]["why"] == "unseen edge", (dets, info)
        else:
            assert [(d.kind, d.orient, d.outline_source) for d in dets] == [(*expected, "depth+colour")], (dets, info)
    # The unmeasured half of a thick standing top can be shaded enough to look like a different
    # material. It still doesn't look like the independently observed table beyond that edge.
    for lit, shaded in [(brown, brown), (brown, (70, 42, 25)), (grey, (54, 55, 58)), ((190, 190, 190), (90, 90, 90))]:
        frame, world, pixels = painted(cfg, cam, plane, [(xy, yaw, 0.05, 0.025, 0.020)], [lit])
        local = (world - base[:3, 3]) @ base[:3, :3]
        hidden = (local[:, 1] > 0.0) & (local[:, 2] > 0.035)
        frame.depth[pixels[hidden, 0], pixels[hidden, 1]] = 0
        frame.color[pixels[hidden, 0], pixels[hidden, 1]] = shaded
        for overview in (False, True):
            dets, _, _, info = pc.detect_blocks(frame, cam, cfg, roi=roi, stock_overview=overview)
            assert not dets and info["rejected"][0]["why"] == "unseen edge", (dets, info)
    # Two tops connected by a lower stereo ridge cannot yield a single grasp. Reserve the full
    # footprint even if one continuous colour outline looks plausible as a thick face.
    for gap in (.008, .012, .016):
        dy = (.011 + gap) / 2
        tops = [(xy + [0, -dy], 0, .050, .025, .011), (xy + [0, dy], 0, .050, .025, .011),
                (xy, 0, .039, .010, gap + .005)]
        frame, _, _ = painted(cfg, cam, pc.Plane.level(0), tops, [brown] * 3)
        for overview in (False, True):
            dets, _, _, info = pc.detect_blocks(frame, cam, cfg, roi=roi, stock_overview=overview)
            assert not dets and len(info["rejected"]) == 1, (dets, info)
            blob = info["rejected"][0]
            assert blob["why"] == "merged" and max(blob["size_mm"]) >= gap * 1000 + 21, blob
    # A narrow top that reads 9 mm low is still found as a standing block.
    frame, _, _ = painted(cfg, cam, plane, [(xy, yaw, 0.041, 0.026, 0.011)], [brown])
    dets, _, _, info = pc.detect_blocks(frame, cam, cfg, roi=roi)
    assert [(d.kind, d.orient) for d in dets] == [("thin", "upright")], (dets, info)
    # A 15 mm top fits both thicknesses. Two measured tops of its colour, all of one type, settle it.
    # When the same colour is measured in both thicknesses, the block stays a re-observation.
    spots = [np.array([0.5 + dx, dy]) for dx, dy in [(-0.06, -0.035), (-0.06, 0.035), (0.06, -0.035), (0.06, 0.035)]]
    for colours, expected in [([brown, brown, grey, grey, brown], "thin"), ([grey, grey, brown, brown, brown], "thick"),
                              ([brown, brown, brown, brown, brown], None)]:
        tops = [(spots[0], 0.2, 0.05, 0.025, 0.010), (spots[1], -0.4, 0.05, 0.025, 0.010),
                (spots[2], 0.6, 0.05, 0.025, 0.020), (spots[3], 1.1, 0.05, 0.025, 0.020), (xy, 0.0, 0.05, 0.025, 0.015)]
        frame, _, _ = painted(cfg, cam, plane, tops, colours)
        dets, _, _, info = pc.detect_blocks(frame, cam, cfg, roi=roi)
        middle = [d for d in dets if np.linalg.norm(d.xy - xy) < 0.01]
        if expected is None:
            assert not middle and any(r["why"] == "ambiguous" for r in info["rejected"]), (dets, info)
        else:
            assert [(d.kind, d.outline_source) for d in middle] == [(expected, "depth+colour")], (colours, dets, info)
        assert len(dets) - len(middle) == 4, (colours, dets, info)
    # Two same-colour thin references alone cannot establish that the thick stock differs.
    frame, _, _ = painted(cfg, cam, plane, [tops[0], tops[1], tops[-1]], [brown] * 3)
    dets, _, _, info = pc.detect_blocks(frame, cam, cfg, roi=roi)
    assert len(dets) == 2 and any(r["why"] == "ambiguous" for r in info["rejected"]), (dets, info)
    print("colour evidence: shadowed edge, hidden thick half, low narrow top, ambiguous width by scene colour")


def verify(cfg, cam, plane):
    xy = np.array([0.5, 0.0])
    T = plane.frame(xy)
    upright = (np.array([-12.5, -5, 0]), np.array([12.5, 5, 50]))
    beside = tuple(point + [0, 17, 0] for point in upright)
    only_neighbour = render(cfg, cam, plane, [(xy + [0, 0.017], 0, 0.050, 0.025, 0.010)])
    observed = pc.measure_structure(only_neighbour, cam, cfg, T, [upright, beside], plane)["blocks"]
    assert observed[0]["status"] == "missing" and "offset_mm" not in observed[0], observed
    assert observed[1]["status"] == "ok", observed
    lower = (np.array([-25, -12.5, 0]), np.array([25, 12.5, 10]))
    upper = (np.array([-25, -12.5, 10]), np.array([25, 12.5, 30]))
    frame = render(cfg, cam, plane, [(xy, 0, 0.03, 0.05, 0.025)])
    measured = pc.measure_structure(frame, cam, cfg, T, [lower, upper])
    assert measured["ok"] and measured["blocks"][0]["status"] == "occluded", measured
    assert np.linalg.norm(measured["blocks"][1]["offset_mm"]) < 1.5
    # A narrower cap leaves two 3 mm ledges. On stereo sensors those ledges
    # often have no valid returns; the larger cap itself remains measurable.
    cap = (np.array([-22, -12.5, 10]), np.array([22, 12.5, 30]))
    frame = render(cfg, cam, plane, [(xy, 0, 0.01, 0.05, 0.025), (xy, 0, 0.03, 0.044, 0.025)])
    points, px = pc.deproject(frame.depth, frame.K)
    above = plane.height(points @ cam[:3, :3].T + cam[:3, 3])
    ledge = px[np.abs(above - 0.01) < 0.001]
    frame.depth[ledge[:, 0], ledge[:, 1]] = 0
    measured = pc.measure_structure(frame, cam, cfg, T, [lower, cap])
    assert measured["ok"] and measured["blocks"][0]["status"] == "occluded", measured
    assert 0 < measured["blocks"][0]["expected_visible_fraction"] < 0.2
    # The same lack of returns on an exposed footprint must stay unknown.
    frame = render(cfg, cam, plane, [(xy, 0, 0.01, 0.065, 0.045)])
    points, px = pc.deproject(frame.depth, frame.K)
    above = plane.height(points @ cam[:3, :3].T + cam[:3, 3])
    missing = px[np.abs(above - 0.01) < 0.001]
    frame.depth[missing[:, 0], missing[:, 1]] = 0
    measured = pc.measure_structure(frame, cam, cfg, T, [lower])
    assert not measured["ok"] and measured["blocks"][0]["status"] == "unknown", measured
    shifted_xy = (T[:3, 3] + T[:3, :3] @ [0.009, -0.003, 0])[:2]
    frame = render(cfg, cam, plane, [(shifted_xy, 0.08, 0.03, 0.05, 0.025)])
    measured = pc.measure_structure(frame, cam, cfg, T, [lower, upper])
    top = measured["blocks"][1]
    assert not measured["ok"] and top["status"] == "shifted", measured
    assert np.linalg.norm(np.asarray(top["offset_mm"]) - [9, -3]) < 1.5, top
    frame = render(cfg, cam, plane, [])
    measured = pc.measure_structure(frame, cam, cfg, T, [lower])
    assert not measured["ok"] and measured["blocks"][0]["status"] == "missing", measured
    frame.depth.fill(0)
    measured = pc.measure_structure(frame, cam, cfg, T, [lower, upper])
    assert not measured["ok"] and all(b["status"] == "unknown" for b in measured["blocks"])


def canopy_returns(cfg, cam):
    plane = pc.Plane.level(0)
    xy = np.array([0.50, 0])
    T = plane.frame(xy)
    pillar = (np.array([-10, -12.5, 0]), np.array([10, 12.5, 50]))
    cap = (np.array([-5, -12.5, 50]), np.array([45, 12.5, 60]))
    # Only a five-mm strip of the support should be visible. Moving the cap's
    # observed near edge three mm into that strip puts foreground returns into
    # precisely the cells that would otherwise say the support is absent.
    frame = render(cfg, cam, plane, [(xy, np.pi / 2, 0.05, 0.025, 0.02),
                                     (xy + [0.017, 0], 0, 0.06, 0.05, 0.025)])
    result = pc.measure_structure(frame, cam, cfg, T, [pillar, cap])
    assert result["ok"] and result["blocks"][0]["status"] in ("ok", "occluded"), result
    # Without the support, the exposed strip sees the table far BELOW target
    # height. Such returns must never be dismissed as foreground leakage.
    frame = render(cfg, cam, plane, [(xy + [0.020, 0], 0, 0.06, 0.05, 0.025)])
    result = pc.measure_structure(frame, cam, cfg, T, [pillar, cap])
    assert not result["ok"] and result["blocks"][0]["status"] == "missing", result


def depth_medians():
    from domino.backends.ros import median_depth
    rng = np.random.default_rng(21)
    for n in (1, 2, 3, 4, 5, 8, 13):
        samples = rng.random((n, 8, 19), dtype=np.float32)
        samples[samples < .40] = 0
        samples[:, 0, 0] = np.nan
        expected = np.zeros(samples.shape[1:], np.float32)
        for y, x in np.ndindex(expected.shape):
            column = samples[:, y, x]
            valid = column[column > 0]
            if len(valid) >= (n + 1) // 2:
                expected[y, x] = np.median(valid)
        np.testing.assert_array_equal(median_depth(list(samples)), expected)


def moving_camera(cfg):
    from unittest.mock import patch
    robot = RosRobot(cfg)
    joints = iter(np.linspace(0, 0.03, 10))

    def fake_frame(*args):
        q = np.full(6, next(joints))
        return Frame(np.zeros((2, 2, 3), np.uint8), np.ones((2, 2), np.float32), cfg.K, q)

    robot._frame = fake_frame
    try:
        robot.capture()
    except RobotError as exc:
        assert "settle" in str(exc)
    else:
        raise AssertionError("frames from moving wrist poses were combined")
    # Feed three timing modes without sleeping or contacting a bridge.
    for mode in ("rest", "moving", "old_bridge"):
        elapsed = 0.0

        def wait(duration):
            nonlocal elapsed
            elapsed += duration

        def joints(*args, **kwargs):
            return {"q": [0.0] * 6, "qd": [0.01 if mode == "moving" else 0.0] * 6, "age": 0.01,
                    "received_at": None if mode == "old_bridge" else 100 + elapsed}, []
        robot.wait, robot.req = wait, joints
        with patch("domino.backends.ros.time.monotonic", side_effect=lambda: elapsed):
            robot.settle_for_camera(0.35)
        if mode == "rest":
            assert 0.08 <= elapsed <= 0.12
        else:
            assert elapsed == 0.35
    for mode in ("delayed", "socket_delay", "stale", "stopped_short", "before_success"):
        elapsed = 0.0
        def end_joints(*args, **kwargs):
            nonlocal elapsed
            if mode == "socket_delay" and elapsed < .45:
                elapsed += kwargs["timeout"]
                raise BridgeError("waiting for delayed joint reply", timed_out=True)
            if mode == "before_success":
                return {"q": [0.] * 6, "age": .001, "received_at": 99.99}, []
            if mode == "stale" or elapsed < .06:
                return {"q": [0.] * 6, "age": .6}, []
            position = .04 if mode == "stopped_short" or elapsed < .12 else 0.
            return {"q": [position] * 6, "age": .008}, []
        robot.wait, robot.req = wait, end_joints
        with patch("domino.backends.ros.time.monotonic", side_effect=lambda: elapsed), \
             patch("domino.backends.ros.time.time", side_effect=lambda: 100 + elapsed):
            try:
                robot._confirm_endpoint(np.zeros(6))
            except RobotError:
                assert mode in ("stale", "stopped_short", "before_success") and elapsed == 1.25
            else:
                assert (mode == "delayed" and .12 <= elapsed < .16) or (mode == "socket_delay" and .45 < elapsed < .75)


def camera_model(cfg):
    import cv2
    K = cfg.K
    distortion = np.array([0.18, -0.09, 0.001, -0.002, 0])
    point = np.array([[0.15, 0.10, 0.40]])
    distorted, _ = cv2.projectPoints(point, np.zeros(3), np.zeros(3), K, distortion)
    rect, _ = cv2.projectPoints(point, np.zeros(3), np.zeros(3), K, None)
    raw = np.zeros((cfg["camera"]["height"], cfg["camera"]["width"]), np.float32)
    cv2.circle(raw, tuple(np.round(distorted.ravel()).astype(int)), 4, 0.4, -1)
    meta = {"K": K.ravel(), "D": list(distortion), "distortion_model": "plumb_bob"}
    depth = rectify(raw, meta, True)
    y, x = np.nonzero(depth)
    assert np.linalg.norm([x.mean() - rect[0, 0, 0], y.mean() - rect[0, 0, 1]]) < 1
    assert np.all(depth[y, x] == np.float32(0.4))
    info = {"width": 2, "height": 1, "step": 12, "encoding": "32FC1", "bigendian": True}
    decoded = decode_depth(info, np.array([0.4, np.nan, 0], dtype=">f4").tobytes())
    assert np.allclose(decoded, [[0.4, 0]])


def occluded_calibration(cfg):
    from domino import calibration as cal
    size = 0.15
    X = g.make_T(g.rot_z(0.3), [0.01, 0.14, 0.04])
    B = g.make_T(g.rot_z(0.2), [0.50, 0, 0])
    samples = []
    rng = np.random.default_rng(17)
    for k in range(18):
        camera = g.make_T(np.diag([1, -1, -1]) @ g.rotvec_to_R(rng.uniform(-0.25, 0.25, 3)),
                          B[:3, 3] + rng.uniform([-0.03, -0.03, 0.35], [0.03, 0.03, 0.48]))
        tag = g.inv_T(camera) @ B
        local = cal._obj(size) @ tag[:3, :3].T + tag[:3, 3]
        uv = local @ cfg.K.T
        corners = uv[:, :2] / uv[:, 2, None] + rng.normal(0, 0.1, (4, 2))
        distorted = local * 0.96
        if k < 6:                     # a reflection or a finger shadow moves one corner in a third of the views
            corners[3] += [18, -12]
            distorted[3] += [0.01, 0.012, -0.030]
        samples.append({"T_bf": camera @ g.inv_T(X), "corners": corners, "T_cam_tag": tag,
                        "depth_corners": distorted})
    X0 = X.copy()
    X0[:3, 3] += [0.002, -0.002, 0.001]
    estimate, _, _, _, errors = cal.robust_handeye(X0, B, samples, size, cfg.K, free_scale=False)
    keep = errors <= 3.0
    assert np.sqrt(np.mean(errors[keep] ** 2) / 2) < 0.3 and np.linalg.norm(estimate[:3, 3] - X[:3, 3]) < 0.001
    assert not keep[:6, 3].any() and keep[6:].all() and keep[:, :3].all()
    for sample, valid in zip(samples, keep):
        centre, raw = cal._tag_centres(sample, valid, size)
        np.testing.assert_allclose(centre, sample["T_cam_tag"][:3, 3], atol=1e-8)
        np.testing.assert_allclose(raw, centre * 0.96, atol=1e-8)


def simulated_scans(cfg):
    from domino import simsetup
    from domino.backends.sim import SimRobot
    from domino.executor import Executor

    kinds = ["thin", "thick"] * 3
    orients = ["flat", "flat", "side", "side", "upright", "upright"]
    cfg = cfg.copy({"workspace": {"supply": {"size": [0.27, 0.23]}}})
    errors = []
    for seed in (1, 4, 9, 42, 53, 60):
        plane = simsetup.tilted_table(cfg, 0.5 + 0.35 * (seed % 6), 0.93)
        poses = simsetup.random_supply(cfg, 6, seed, orients, min_gap=0.060, plane=plane, kinds=kinds)
        sim = SimRobot(cfg, poses, block_kinds=kinds, table_plane=plane)
        try:
            ex = Executor(cfg, sim, log=lambda _: None)
            q, _ = ex.look_q(cfg["workspace"]["supply"]["center"], 0.42)
            sim.sc.set_arm(sim.d, q)
            sim.d.ctrl[sim.sc.act_pos] = q
            sim.wait(0.4)
            frame = sim.capture()
            obs, _, _, info = pc.detect_blocks(frame, ex.T_base_cam(frame.q), cfg, roi=cfg.supply_polygon())
            assert len(obs) == len(poses), (seed, info)
            for T, kind, orient in zip(sim.block_poses(), kinds, orients):
                det = min(obs, key=lambda d: np.linalg.norm(d.T[:3, 3] - T[:3, 3]))
                assert (det.kind, det.orient) == (kind, orient), (seed, det.to_json(), kind, orient)
                errors.append(np.linalg.norm(det.T[:2, 3] - T[:2, 3]) * 1000)
        finally:
            sim.close()
    print(f"{len(errors)} simulated mixed-stock poses, XY mean {np.mean(errors):.2f}, max {max(errors):.2f} mm")
    assert max(errors) < 2.5


def flat_supply_scans(cfg):
    from domino import simsetup
    from domino.backends.sim import SimRobot
    from domino.executor import Executor
    from test_fake_lab import verify_scanned_poses

    errors = []
    for seed in (1, 2, 3, 4, 6, 9, 16, 19, 25, 30, 37, 45, 52, 61, 70, 91):
        plane = simsetup.tilted_table(cfg, 0.5 + (seed % 7) * 0.28, seed * 0.31)
        kinds = simsetup.supply_kinds(cfg, 11, seed)
        poses = simsetup.random_supply(cfg, 11, seed, ["flat"] * 11, plane=plane, kinds=kinds)
        sim = SimRobot(cfg, poses, block_kinds=kinds, table_plane=plane)
        try:
            ex = Executor(cfg, sim, log=lambda _: None)
            if seed == 3:
                # These two thin corners leave a 5 mm strip of table. Use this same
                # overview frame for the comparison so only depth in the gap changes.
                sup = cfg["workspace"]["supply"]
                axis = np.radians(sup["yaw_deg"]) + (np.pi / 2 if sup["size"][1] > sup["size"][0] else 0)
                frame, camera = ex.look(sup["center"], cfg.supply_observe_height, axis, "scan supply")
                ex.look = lambda *args, **kwargs: (frame, camera)
            found = ex.scan(check_build=False)
            errors.extend(verify_scanned_poses([d.to_json() for d in found],
                                               {"blocks": sim.block_poses(), "block_kinds": kinds}))
            if seed == 3:
                points, pixels = pc.deproject(frame.depth, frame.K)
                world = points @ camera[:3, :3].T + camera[:3, 3]
                seam = (poses[0][:2, 3] + poses[8][:2, 3]) / 2
                gap = pixels[(abs(plane.height(world)) < 0.0035) & (np.linalg.norm(world[:, :2] - seam, axis=1) < 0.014)]
                assert len(gap) > 0
                frame.depth[gap[:, 0], gap[:, 1]] = 0
                assert len(ex.scan(check_build=False)) == 9 and len(ex._unidentified) == 1
        finally:
            sim.close()
    xy, yaw = np.asarray(errors).max(axis=0)
    print(f"{len(errors)} flat thin/thick supply poses, max XY {xy:.2f} mm and yaw {yaw:.2f} deg; blind gap stayed occupied")


if __name__ == "__main__":
    cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
    camera = g.make_T(np.diag([1, -1, -1]), [0.5, 0, 0.42])
    n = np.array([0.052, -0.026, 1.0])
    n /= np.linalg.norm(n)
    plane = pc.Plane(n, -float(n @ [0.5, 0, 0]))
    classify(cfg, camera, plane)
    colour_evidence(cfg, camera, plane)
    verify(cfg, camera, plane)
    canopy_returns(cfg, camera)
    depth_medians()
    moving_camera(cfg)
    camera_model(cfg)
    occluded_calibration(cfg)
    print("PASS: six mixed-stock poses, ambiguous thickness, tilted/shifted/occluded tops, wrist motion, camera rectification and partial tag views")
    if "--sim" in sys.argv:
        simulated_scans(cfg)
        flat_supply_scans(cfg)
