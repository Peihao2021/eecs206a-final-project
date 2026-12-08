"""Independent RGB-D observations and MuJoCo checks for measured build markers."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from domino import calibration as C, corner_marker as M, geometry as g, perception as pc, simsetup
from domino.backends.base import Frame
from domino.backends.sim import SimRobot
from domino.config import Config
from domino.executor import Executor


def frame_for(cfg, tag, camera, marker_id=23, stamp=10.0, noise=0.00025, size_mm=50,
              dictionary="DICT_4X4_250"):
    """Project the printed square and intersect optical rays with its physical plane."""
    K = cfg.K
    corners = C._obj(size_mm / 1000) @ tag[:3, :3].T + tag[:3, 3]
    uv = pc.project(corners, camera, K).astype(np.float32)
    image = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), marker_id, 256)
    src = np.array([[0, 0], [255, 0], [255, 255], [0, 255]], np.float32)
    w, h = cfg["camera"]["width"], cfg["camera"]["height"]
    img = cv2.warpPerspective(image, cv2.getPerspectiveTransform(src, uv), (w, h), borderValue=255)
    rows, cols = np.indices((h, w))
    rays = np.stack([(cols - K[0, 2]) / K[0, 0], (rows - K[1, 2]) / K[1, 1], np.ones((h, w))], axis=-1) @ camera[:3, :3].T
    normal = tag[:3, 2]
    depth = (normal @ (tag[:3, 3] - camera[:3, 3])) / (rays @ normal)
    depth += np.random.default_rng(39).normal(0, noise, depth.shape)
    return Frame(cv2.cvtColor(img, cv2.COLOR_GRAY2RGB), depth.astype(np.float32), K, np.zeros(6), stamp)


def rejects(action):
    try:
        action()
    except C.CalibError:
        return
    raise AssertionError("unreliable corner marker was accepted")


def identify_handeye_marker(cfg):
    camera = g.make_T(np.diag([1, -1, -1]), [0., 0., .4])
    large = frame_for(cfg, g.make_T(p=[-.07, 0., 0.]), camera, marker_id=6, size_mm=150, dictionary="DICT_6X6_250")
    small = frame_for(cfg, g.make_T(p=[.10, 0., 0.]), camera, size_mm=47)
    # A prior corner registration can be absent after a hand-eye retry.
    large.color = np.minimum(large.color, small.color)
    for entered in (None, .15):
        identified = C.observe_tag(large, entered)
        assert identified is not None and (identified["dict"], identified["id"]) == ("DICT_6X6_250", 6)
        assert abs(identified["size"] - .15) < .002, identified["size"]
    small.depth.fill(0.)
    assert C.observe_tag(small, .15) is None, "a depthless 47 mm marker was assigned a 150 mm pose"
    large.depth.fill(0.)
    tracked = C.observe_tag(large, .15, {"dict": "DICT_6X6_250", "id": 6})
    assert tracked is not None and tracked["depth_corners"] is None


def measurements(cfg):
    plane = simsetup.tilted_table(cfg, 1.0, 0.5)
    for yaw_deg in (0, 43, 90, -140):
        tag = plane.frame([0.52, 0.02], np.radians(yaw_deg))
        camera = g.make_T(g.rot_z(0.3) @ np.diag([1, -1, -1]), tag[:3, 3] + [0.013, 0.008, 0.37])
        frame = frame_for(cfg, tag, camera)
        measured, _, _ = M._measure(frame, camera, 23, 10.05, 9.0)
        assert np.linalg.norm(tag[:3, 3] - measured[:3, 3]) < 0.001
        assert g.rot_angle(tag[:3, :3], measured[:3, :3]) < np.radians(0.6)
    for bad in (0, -1, None, True, "47", float("nan"), float("inf")):
        rejects(lambda: M.validate_size_mm(bad))
    small = frame_for(cfg, tag, camera, size_mm=47)
    M._measure(small, camera, 23, 10.05, 9.0, size_mm=47)
    rejects(lambda: M._measure(small, camera, 23, 10.05, 9.0))
    rejects(lambda: M._measure(frame, camera, 23, 10.05, 9.0, size_mm=47))
    for corner, signs in M.CORNERS.items():
        spec = M.tag_spec(np.eye(4), [0.24, 0.2], corner, size_mm=47)
        assert np.allclose(spec["xy"], np.array(signs) * [0.1485, 0.1285])
        assert spec["size"] == 0.047
    rejects(lambda: M._measure(frame, camera, 0, 10.1, 0))
    rejects(lambda: M._measure(frame, camera, 23, 15.1, 0))
    rejects(lambda: M._measure(frame, camera, 23, 10.1, frame.stamp))
    assert C.observe_tag(frame, 0.15) is None
    assert C.observe_tag(frame, None, exclude={"marker_id": 23, "dictionary": M.DICTIONARY}) is None
    rejects(lambda: M._measure(frame_for(cfg, tag, camera, noise=0.006), camera, 23, 10.1, 0))
    elevated = frame_for(cfg, tag, camera)
    boundary = C.find_tags(elevated.color, [M.DICTIONARY])[0]["corners"]
    patch_mask = np.zeros(elevated.depth.shape, np.uint8)
    cv2.fillConvexPoly(patch_mask, np.rint(boundary).astype(np.int32), 1)
    elevated.depth[patch_mask > 0] -= 0.012
    rejects(lambda: M._measure(elevated, camera, 23, 10.1, 0))
    frame.color[:] = 255
    rejects(lambda: M._measure(frame, camera, 23, 10.1, 0))
    tiny = frame_for(cfg, tag, camera)
    tiny.depth[:] *= 0.3
    rejects(lambda: M._measure(tiny, camera, 23, 10.1, 0))


def physical_plate(cfg):
    plane = simsetup.tilted_table(cfg, 0.8, 1.1)
    plate = simsetup.true_build_frame(cfg, plane)
    size = cfg["workspace"]["build"]["size"]
    primary = {"id": 0, "size": 0.15, "xy": [0.50, -0.18], "yaw": 0.2, "dictionary": M.DICTIONARY}
    for corner, side in [(c, 50) for c in M.CORNERS] + [("+x+y", 47)]:
        physical = M.tag_spec(plate, size, corner, size_mm=side)
        sim = SimRobot(cfg, [], tag=primary, corner_tag=physical, table_plane=plane)
        try:
            ex = Executor(cfg, sim, log=lambda _: None)
            ex.table = ex.table_build = plane
            ref = M.register(ex, corner, size_mm=side)
            ref = json.loads(json.dumps(ref, allow_nan=False))
            assert ref["size_mm"] == side and M.tag_from_reference(ref)["size"] == side / 1000
            twin = M.tag_from_reference(ref, build_frame=plate)
            assert np.allclose(twin["xy"], physical["xy"]) and twin["size"] == physical["size"]
            assert np.linalg.norm(np.array(ref["build"]["center"]) - plate[:2, 3]) < 0.0015, ref
            assert abs(ref["build"]["yaw_deg"] - cfg["workspace"]["build"]["yaw_deg"]) < 0.4
            geom = sim.m.geom("corner_tag").id
            original = sim.m.geom_pos[geom].copy()
            frame, Tbc = ex.look(physical["xy"], 0.38, 0.0)
            with patch.object(ex, "look", side_effect=AssertionError("aligned observation caused unnecessary motion")):
                status = M.check(ex, ref, view=(frame, Tbc))
            assert status["status"] == "aligned" and status["views"] == 1, status
            old = dict(ref, version=1)
            del old["mode"]
            assert M.check(ex, old)["status"] == "aligned", old
            if corner != "+x+y":
                continue
            sim.m.geom_pos[geom, 0] = original[0] + 0.0033
            adjusted = M.check(ex, ref)
            assert adjusted["status"] == "corrected" and adjusted["views"] == 2, adjusted
            target = np.asarray(adjusted["T_base_build"])
            assert abs(target[0, 3] - plate[0, 3] - 0.0033) < 0.001
            assert np.allclose(target[:3, 2], plane.n)
            frozen = M.check(ex, ref, frozen_frame=plate)
            assert frozen["status"] == "unsafe" and frozen["T_base_build"] is None, frozen
            assert M.check(ex, ref, frozen_frame=target)["status"] == "aligned"
            # One trustworthy discrepant frame followed by a missing tag must
            # not silently let a fixed-frame build continue.
            view = ex.look(physical["xy"], 0.38, 0.0)
            with patch.object(ex, "look", side_effect=C.CalibError("marker was covered")):
                suspect = M.check(ex, ref, frozen_frame=plate, view=view)
            assert suspect["status"] == "unsafe" and suspect["views"] == 1, suspect
            sim.m.geom_pos[geom, 0] = original[0] + 0.015
            unsafe = M.check(ex, ref)
            assert unsafe["status"] == "unsafe" and unsafe["T_base_build"] is None, unsafe
            sim.m.geom_pos[geom, 0] = original[0] + 0.5
            lost = M.check(ex, ref, frozen_frame=target)
            assert lost["status"] == "unavailable" and lost["T_base_build"] is None, lost
            sim.m.geom_pos[geom] = original
            sim.m.geom_quat[geom] = g.quat_from_R(g.R_from_quat(sim.m.geom_quat[geom]) @ g.rot_z(np.pi))
            rejects(lambda: M.register(ex, corner, size_mm=side))
            print(f"3.3 mm translation measured as {adjusted['dx_mm']:.2f} mm; 15 mm displacement held")
        finally:
            sim.close()


def free_marker(cfg):
    cfg = cfg.copy({"workspace": {"build": {"center": [0.51, 0.17], "size": [0.18, 0.15], "yaw_deg": 37}}})
    area = cfg["workspace"]["build"]
    plane = simsetup.tilted_table(cfg, 1.1, -0.5)
    plate = simsetup.true_build_frame(cfg, plane)
    for relative_xy, heading, corner in (([0.125, 0.037], -49, "+x+y"), ([-0.070, -0.113], 133, "-x-y")):
        loc = (plate @ [*relative_xy, 0, 1])[:2]
        physical = {"id": 23, "dictionary": M.DICTIONARY, "size": 0.047, "xy": loc, "yaw": np.radians(heading)}
        sim = SimRobot(cfg, [], corner_tag=physical, table_plane=plane)
        try:
            ex = Executor(cfg, sim, log=lambda _: None)
            ex.table = ex.table_build = plane
            ref = json.loads(json.dumps(M.register(ex, corner, size_mm=47, mode="saved_area"), allow_nan=False))
            assert ref["mode"] == "saved_area" and "gap_mm" not in ref
            assert ref["build"] == {k: area[k] for k in ("center", "yaw_deg")}
            np.testing.assert_allclose(ref["T_base_build"], plate)
            twin = M.tag_from_reference(ref)
            assert np.linalg.norm(twin["xy"] - loc) < 0.001 and twin["size"] == 0.047
            assert abs(g.wrap_pi(twin["yaw"] - physical["yaw"])) < np.radians(0.4)
            assert M.check(ex, ref)["status"] == "aligned"
            # Move the whole rigid plate/print east, north and in yaw. Keep it on the tilted table.
            moved = plane.frame(np.array(area["center"]) + [0.0024, -0.0007], np.radians(area["yaw_deg"] + 0.5))
            marker_now = M.tag_from_reference(ref, build_frame=moved)
            expected = (moved @ [*relative_xy, 0, 1])[:2]
            assert np.linalg.norm(marker_now["xy"] - expected) < 0.001
            geom = sim.m.geom("corner_tag").id
            sim.m.geom_pos[geom] = [*expected, plane.z_at(expected) + 0.000075]
            sim.m.geom_quat[geom] = g.quat_from_R(plane.frame(expected, physical["yaw"] + np.radians(0.5))[:3, :3])
            checked = M.check(ex, ref)
            assert checked["status"] == "corrected", checked
            inferred = np.array(checked["T_base_build"])
            xy_error = np.linalg.norm(inferred[:2, 3] - moved[:2, 3])
            yaw_error = np.degrees(g.rot_angle(inferred[:3, :3], moved[:3, :3]))
            assert xy_error < 0.0013 and yaw_error < 0.4, checked
            assert M.check(ex, ref, frozen_frame=plate)["status"] == "unsafe"
            assert M.check(ex, {**ref, "build_size_m": [0.2, 0.2]})["status"] == "unsafe"
            assert M.check(ex, {**ref, "T_base_tag": [[0]]})["status"] == "unsafe"
            print(f"{heading:+}° print, {area['yaw_deg']}° saved area, moved frame error {1000*xy_error:.2f} mm / {yaw_error:.2f}°")
        finally:
            sim.close()


def offset_marker_overview(cfg):
    cfg = cfg.copy({"workspace": {"build": {"yaw_deg": 60}}})
    plate = cfg.T_base_build
    spec = M.tag_spec(plate, cfg["workspace"]["build"]["size"], "+x+y", size_mm=47)
    spec["xy"] = (np.array(spec["xy"]) + [0.07, 0.04]).tolist()
    spec["yaw"] += 0.8
    sim = SimRobot(cfg, [], corner_tag=spec)
    try:
        ref = M.register(Executor(cfg, sim, log=lambda _: None), "+x+y", size_mm=47, mode="saved_area")
        ex = Executor(cfg.copy({"workspace": {"corner_marker": ref}}), sim, log=lambda _: None)
        with patch.object(ex, "look", wraps=ex.look) as look:
            ex.scan()
        # Supply stock is identified in two closer views after the overview; the plate needs one view.
        assert [call.args[-1] for call in look.call_args_list] == [
            "scan supply", "scan supply closer 1/2", "scan supply closer 2/2", "scan build area"]
        assert [c["status"] for c in ex.marker_checks] == ["aligned"]
        ex._camera_half_fov = np.array([0.18, 0.16])  # both board and print cannot fit in this narrow overview
        np.testing.assert_allclose(M.overview_centre(ex), ex.cfg["workspace"]["build"]["center"])
    finally:
        sim.close()


def check_heading_disagreement(cfg):
    """Run the preflight on rendered RGB-D views with known per-heading pose errors."""
    plate = cfg.T_base_build
    tag = plate @ g.make_T(p=[.15, .11, 0.])
    plane = pc.Plane.level(tag[2, 3])
    reference = {"version": 2, "dictionary": M.DICTIONARY, "marker_id": 23, "size_mm": 50.,
                 "build_size_m": cfg["workspace"]["build"]["size"], "T_base_build": plate.tolist(),
                 "T_base_tag": tag.tolist()}

    def run(overview_dx, second_dx, third_dx=None, *, drift=0., lift=0., frozen=False, contact_frame=None,
            stale=False, edge=False, preflight=False, missing=False, same_heading=False, still_peripheral=False):
        # Values describe displacement in robot X of the reported camera pose.
        # RGB and depth still come from the real camera pose and physical square.
        physical = tag.copy()
        physical[0, 3] += drift
        physical[2, 3] += lift
        clock = SimpleNamespace(time=10.)
        ex = SimpleNamespace(bk=SimpleNamespace(name="sim", d=clock), cfg=cfg, plane_at=lambda _: plane,
                             log=lambda _: None)
        closeups = []

        def view(yaw, bias, offset):
            camera = g.make_T(g.rot_z(yaw) @ np.diag([1, -1, -1]), physical[:3, 3] + offset)
            frame = frame_for(cfg, physical, camera, stamp=clock.time)
            reported = camera.copy()
            reported[0, 3] += bias
            return frame, reported

        def look(xy, height, yaw, label):
            closeups.append((xy, yaw))
            if len(closeups) == 2 and missing:
                raise C.CalibError("marker missing from second centered heading")
            bias = (second_dx, third_dx)[len(closeups) - 1]
            assert bias is not None, "unexpected extra wrist move"
            if not (stale and len(closeups) == 2):
                clock.time += .1
            if len(closeups) == 2 and same_heading:
                yaw = closeups[0][1]
            return view(yaw, bias, edge_offset(yaw, height) if still_peripheral else [0., 0., height])

        def edge_offset(yaw, height):
            ray = np.array([0., .95 * .05 - cfg.K[1, 2] * height / cfg.K[1, 1], height])
            return -g.rot_z(yaw) @ np.diag([1., -1., -1.]) @ ray

        ex.look = look
        offset = [.04, -.02, .44]
        if edge:
            # Project the tag just over half a side from the top border, modelling
            # the 13:57 and 14:08 scan overviews without retaining any lab imagery.
            offset = edge_offset(.15, .44)
        overview = view(.15, overview_dx, offset)
        result = M.check(ex, reference, view=overview, frozen_frame=plate if frozen else contact_frame,
                         preflight=preflight)
        if len(closeups) == 2:
            assert abs(np.sin(closeups[1][1] - closeups[0][1])) >= .45, closeups
            for xy, _ in closeups:
                np.testing.assert_allclose(xy, tag[:2, 3], atol=.006)
        return result, len(closeups)

    aligned, moves = run(.006, 0., 0.)
    assert aligned["status"] == "aligned" and aligned["views"] == 3 and moves == 2, aligned
    np.testing.assert_allclose(aligned["T_base_build"], plate, atol=1.e-6)
    shifted, moves = run(.006, 0., 0., drift=.0032)
    assert shifted["status"] == "corrected" and moves == 2, shifted
    assert abs(shifted["T_base_build"][0][3] - plate[0, 3] - .0032) < .001, shifted
    persistent, moves = run(.006, 0., .006)
    assert persistent["status"] == "unsafe" and persistent["T_base_build"] is None and moves == 2, persistent
    assert [p["views"] for p in persistent["pair_checks"]] == [[1, 2], [2, 3]], persistent
    assert all(p["max_corner_mm"] > 1.8 for p in persistent["pair_checks"]), persistent
    assert all(abs(p["heading_separation_deg"] - 60.) < .01 for p in persistent["pair_checks"]), persistent
    assert "mm" in persistent["message"] and "yaw" in persistent["message"], persistent["message"]
    blocked, moves = run(.006, 0., None, frozen=True)
    assert blocked["status"] == "unsafe" and blocked["T_base_build"] is None and moves == 1, blocked
    stale, moves = run(.006, 0., 0., stale=True)
    assert stale["status"] == "unsafe" and stale["T_base_build"] is None and moves == 2, stale
    marginal, moves = run(.0045, 0., edge=True)
    assert marginal["overview_edge_margin_sides"] < .5 and marginal["status"] == "aligned" and moves == 1, marginal
    np.testing.assert_allclose(marginal["T_base_build"], plate, atol=1.e-6)
    unchanged, moves = run(0., None, edge=True)
    assert unchanged["status"] == "aligned" and moves == 0, unchanged
    shifted, moves = run(.0045, 0., 0., edge=True, drift=.0032)
    assert shifted["status"] == "corrected" and moves == 2, shifted
    assert [p["views"] for p in shifted["pair_checks"]] == [[2, 3]], shifted
    persist, moves = run(.0045, .0045, 0., edge=True)
    assert persist["status"] == "unsafe" and persist["T_base_build"] is None and moves == 2, persist
    # Site registration used a nominal table. Step 7 fitted a local contact
    # plane 4 mm lower, with a different slope. Keep that exact placement frame.
    contact = plate.copy()
    contact[2, 3] -= .0042
    contact[:3, :3] = contact[:3, :3] @ g.rot_x(np.radians(.7))
    aligned, moves = run(0., None, contact_frame=contact)
    assert aligned["status"] == "aligned" and moves == 0, aligned
    np.testing.assert_allclose(aligned["T_base_build"], contact)
    resumed, moves = run(.0045, 0., 0., edge=True, preflight=True, contact_frame=contact)
    assert resumed["status"] == "aligned" and moves == 2, resumed
    assert [p["views"] for p in resumed["pair_checks"]] == [[2, 3]], resumed
    np.testing.assert_allclose(resumed["T_base_build"], contact)
    for options in ({"drift": .0032}, {"lift": -.0042}, {"stale": True}, {"missing": True}, {"same_heading": True}):
        result, moves = run(.006, 0., 0., edge=True, preflight=True, contact_frame=contact, **options)
        assert result["status"] == "unsafe" and result["T_base_build"] is None and moves == 2, (options, result)
    result, moves = run(.006, 0., 0., edge=True, preflight=True, contact_frame=contact, still_peripheral=True)
    assert result["status"] == "unsafe" and result["T_base_build"] is None and moves == 1, result
    disputed, moves = run(.0045, 0., .0045, edge=True, preflight=True, contact_frame=contact)
    assert disputed["status"] == "unsafe" and disputed["T_base_build"] is None and moves == 2, disputed
    print("PASS: an inconsistent overview gets one fresh centred retry on an empty plate; "
          "persistent disagreement, stale retries and occupied plates hold the frame")


def check_small_tag_surface_normal(cfg):
    tag = g.make_T(p=[.52, .02, cfg.table_z])
    cam = g.make_T(np.diag([1., -1., -1.]), tag[:3, 3] + [0., 0., .38])
    side = .047
    frame = frame_for(cfg, tag, cam, size_mm=side * 1000, noise=.00015)
    uv = C.find_tags(frame.color, [M.DICTIONARY])[0]["corners"]
    mask = np.zeros(frame.depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, uv.round().astype(np.int32), 1)
    rows, cols = np.nonzero(mask)
    x = (cols - frame.K[0, 2]) / frame.K[0, 0] * frame.depth[rows, cols]
    frame.depth[rows, cols] += np.tan(np.radians(.85)) * x
    _, normal = C.tag_plane_from_depth(uv, frame.depth, frame.K)
    # A square-only slope gives the wrong height at a plate centre 217 mm away.
    assert abs(.217 * normal[0] / normal[2]) > .002, normal
    measured, _, _ = M._measure(frame, cam, 23, frame.stamp, 0., side * 1000)
    plate_offset = g.make_T(p=[-.217, 0., 0.])
    assert abs((measured @ plate_offset)[2, 3] - (tag @ plate_offset)[2, 3]) < .002
    # A physically raised print must still fail the independent surrounding-depth gate.
    frame.depth[rows, cols] -= .006
    rejects(lambda: M._measure(frame, cam, 23, frame.stamp, 0., side * 1000))
    print("PASS: 47 mm measured print anchors its own height and validates its normal against adjacent depth")


if __name__ == "__main__":
    cfg = Config.load(calib=None)
    identify_handeye_marker(cfg)
    measurements(cfg)
    physical_plate(cfg)
    free_marker(cfg)
    offset_marker_overview(cfg)
    check_heading_disagreement(cfg)
    check_small_tag_surface_normal(cfg)
    print("PASS: four corners, rotated prints, dual markers on a tilted table, noise, wrong/hidden ID, "
          "stale frames, planar correction, frozen frames and significant drift")
