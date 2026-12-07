"""Register a build plate with a measured ArUco square. Corrections are planar and local to a run."""
from __future__ import annotations

import time

import cv2
import numpy as np

from . import calibration as C, geometry as g, perception as pc
from .planner import PlanError


DICTIONARY = "DICT_4X4_250"
DEFAULT_SIZE_MM = 50.0
CORNERS = {"+x+y": (1, 1), "+x-y": (1, -1), "-x+y": (-1, 1), "-x-y": (-1, -1)}
_QUIET_MM = 1.8
_LIMIT_MM = 5.0
_EDGE_MARGIN_SIDES = 0.5


def validate_size_mm(value):
    """Validate the printed black square before starting a registration or moving the wrist."""
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not 0 < value <= float(np.finfo(float).max)):
        raise C.CalibError("corner marker side must be a positive, finite number in mm")
    return float(value)


def _offset(size, corner, gap_mm, size_mm):
    if corner not in CORNERS or not np.isfinite(gap_mm) or not 0 <= gap_mm <= 30:
        raise C.CalibError("choose a plate corner and a gap between 0 and 30 mm")
    return np.array(CORNERS[corner]) * (np.asarray(size) / 2 + (size_mm / 2 + gap_mm) / 1000)


def tag_spec(T_base_build, build_size_m, corner, marker_id=23, gap_mm=5, size_mm=DEFAULT_SIZE_MM):
    """Simulated tag at a physical plate corner. Scene applies its own tabletop tilt."""
    T = np.asarray(T_base_build)
    size_mm = validate_size_mm(size_mm)
    p = T[:3, 3] + T[:3, :2] @ _offset(build_size_m, corner, gap_mm, size_mm)
    return {"id": int(marker_id), "dictionary": DICTIONARY, "size": size_mm / 1000,
            "xy": p[:2].tolist(), "yaw": float(np.arctan2(T[1, 0], T[0, 0]))}


def tag_from_reference(reference, *, build_frame=None):
    """Recreate the measured print on the registered plate or on a scanned twin plate."""
    base_build, base_tag = _reference_poses(reference)
    tag = base_tag if build_frame is None else np.asarray(build_frame) @ g.inv_T(base_build) @ base_tag
    return {"id": reference["marker_id"], "dictionary": DICTIONARY,
            "size": validate_size_mm(reference["size_mm"]) / 1000,
            "xy": tag[:2, 3].tolist(), "yaw": float(np.arctan2(tag[1, 0], tag[0, 0]))}


def frame_on_plane(frame, plane):
    """Keep the planar position and azimuth, using the supplied support height and normal."""
    xy, heading, normal = frame[:2, 3], frame[:2, 0], plane.n
    x = np.r_[heading, -(heading @ normal[:2]) / normal[2]]
    x /= np.linalg.norm(x)
    return g.make_T(np.column_stack([x, np.cross(normal, x), normal]), [*xy, plane.z_at(xy)])


def reference_on_plane(reference, plane):
    """Project a real registration onto the single physical support surface rendered by the twin."""
    build, tag = _reference_poses(reference)
    return {**reference, "T_base_build": frame_on_plane(build, plane).tolist(),
            "T_base_tag": frame_on_plane(tag, plane).tolist()}


def _reference_poses(reference):
    frames = []
    for key in ("T_base_build", "T_base_tag"):
        try:
            T = np.asarray(reference.get(key), dtype=float)
        except (ValueError, TypeError):
            raise C.CalibError(f"invalid registered {key}; register the marker again") from None
        if (T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1])
                or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
                or np.linalg.det(T[:3, :3]) < 0 or T[2, 2] <= 1e-6):
            raise C.CalibError(f"invalid registered {key}; register the marker again")
        frames.append(T)
    return frames


def overview_centre(ex):
    """Shift the initial overview towards an outlying print only when the board still fits."""
    area = ex.cfg["workspace"]["build"]
    centre = area["center"]
    ref = ex.cfg["workspace"].get("corner_marker")
    fov = ex._camera_half_fov
    if not ref or fov is None or not ex.mo.get("compact_build_views", True):
        return centre
    try:
        registered, tag = _reference_poses(ref)
        side = validate_size_mm(ref.get("size_mm")) / 1000
    except C.CalibError:
        return centre  # The preflight marker check reports the malformed registration.
    local = g.inv_T(registered) @ tag
    height = ex.cfg["workspace"]["observe_height"]
    tag_half = np.abs(local[:2, :2]).sum(axis=1) * (side / 2) + 0.012
    tag_room = (height - local[2, 3]) * fov - tag_half
    if np.all(np.abs(local[:2, 3]) <= tag_room):
        return centre
    # Preserve coverage of the plate, its surrounding table and blocks up to
    # the tallest unstacked orientation used by the initial stock detector.
    max_part_height = max(max(ex.cfg.dims_for(kind)) for kind in ex.cfg.block_kinds)
    plate_room = (height - max_part_height) * fov - np.asarray(area["size"]) / 2 - 0.012
    lower = np.maximum(-plate_room, local[:2, 3] - tag_room)
    upper = np.minimum(plate_room, local[:2, 3] + tag_room)
    if np.any(lower > upper):
        return centre
    offset = np.clip(local[:2, 3] / 2, lower, upper)
    return (ex.T_base_build @ np.r_[offset, 0, 1])[:2]


def _clock(ex):
    return float(ex.bk.d.time) if ex.bk.name == "sim" else time.time()


def _measure(frame, Tbc, marker_id, now, after, size_mm=DEFAULT_SIZE_MM, *, framing=None):
    if not np.isfinite(frame.stamp) or frame.stamp <= after or not 0 <= now - frame.stamp <= 3.0:
        raise C.CalibError("no fresh, distinct RGB-D frame")
    if not np.isfinite(Tbc).all() or not np.isfinite(frame.K).all() or np.min(frame.K.diagonal()[:2]) <= 0:
        raise C.CalibError("corner-marker camera pose or intrinsics are invalid")
    found = [t for t in C.find_tags(frame.color, [DICTIONARY]) if t["id"] == marker_id]
    if len(found) != 1:
        raise C.CalibError("expected exactly one unobstructed corner marker with the registered ID")
    uv = found[0]["corners"]
    h, w = frame.depth.shape
    if np.min(uv) < 5 or np.max(uv[:, 0]) > w - 6 or np.max(uv[:, 1]) > h - 6:
        raise C.CalibError("corner marker reaches the edge of the image")
    if np.min(np.linalg.norm(np.roll(uv, -1, axis=0) - uv, axis=1)) < 32:
        raise C.CalibError("corner marker is too small in the image")
    # Decode the ID over the full image. The plane, size and neighbouring table
    # checks only sample the square and a narrow ring of pixels around it.
    pixel_side = np.mean(np.linalg.norm(np.roll(uv, -1, axis=0) - uv, axis=1))
    if framing is not None:
        edge_margin = min(uv[:, 0].min(), w - 1 - uv[:, 0].max(), uv[:, 1].min(), h - 1 - uv[:, 1].max())
        framing["edge_margin_sides"] = float(edge_margin / pixel_side)
    radius = int(round(pixel_side * 0.24))
    x0, y0 = np.maximum(0, np.floor(uv.min(axis=0)).astype(int) - radius - 1)
    # Even offsets preserve round-to-even for corners that lie on half pixels.
    x0, y0 = x0 - x0 % 2, y0 - y0 % 2
    x1, y1 = np.minimum([w, h], np.ceil(uv.max(axis=0)).astype(int) + radius + 2)
    patch = frame.depth[y0:y1, x0:x1]
    uv = uv - [x0, y0]
    K = frame.K.copy()
    K[:2, 2] -= [x0, y0]
    mask = np.zeros(patch.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(uv).astype(np.int32), 1)
    pixels = mask.astype(bool)
    depth = np.where(np.isfinite(patch), patch, 0)
    if (depth[pixels] > 0).mean() < 0.7:
        raise C.CalibError("corner marker has insufficient valid depth")
    pts, normal = C.tag_plane_from_depth(uv, depth, K)
    if pts is None:
        raise C.CalibError("could not measure the corner marker plane")
    P, _ = pc.deproject(np.where(pixels, depth, 0), K)
    residual = np.abs((P - pts.mean(0)) @ normal)
    if np.percentile(residual, 85) > 0.002:
        raise C.CalibError("the corner marker is partly covered or its depth is noisy")
    # Verify the surrounding tabletop independently. A correctly sized tag
    # perched on a block cannot register a plate on the surface below it.
    ring = cv2.dilate(mask, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)) > 0
    ring &= cv2.dilate(mask, np.ones((7, 7), np.uint8)) == 0
    around, _ = pc.deproject(np.where(ring, depth, 0), K)
    coplanar = np.abs((around - pts.mean(0)) @ normal) < 0.0025
    if len(around) < 100 or coplanar.mean() < 0.55:
        raise C.CalibError("corner marker is not flush with the surrounding tabletop")
    if (Tbc[:3, :3] @ normal)[2] < np.cos(np.radians(8)):
        raise C.CalibError("corner marker is not flat on the work surface")
    sides = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1) * 1000
    if np.max(np.abs(sides - size_mm)) > 2.0 or abs(sides.mean() - size_mm) > 1.5:
        measured = ", ".join(f"{v:.2f}" for v in sides)
        raise C.CalibError(f"corner marker expected {size_mm:g} mm, observed sides [{measured}] mm "
                           f"(mean {sides.mean():.2f} mm). Check the black square side and re-register.")
    # Small errors in a normal fitted on a 47 mm square can move the predicted
    # plate centre by millimetres. Extend its normal fit to validated coplanar
    # neighbours, while keeping the plane height anchored to the print itself.
    support = np.concatenate([P[residual < .0025], around[coplanar]])
    centred = support - support.mean(axis=0)
    surface_normal = np.linalg.eigh(centred.T @ centred)[1][:, 0]
    if abs(surface_normal @ normal) < np.cos(np.radians(1.5)):
        raise C.CalibError("corner marker and adjacent tabletop disagree in slope")
    rays = pts / pts[:, 2, None]
    pts = rays * (np.median(P @ surface_normal) / (rays @ surface_normal))[:, None]
    # The decoded ArUco corners run top-left, top-right, bottom-right,
    # bottom-left. Printed +x is rightwards and +y towards the top edge.
    corners = pts @ Tbc[:3, :3].T + Tbc[:3, 3]
    x = (corners[1] - corners[0] + corners[2] - corners[3]) / 2
    y = (corners[0] - corners[3] + corners[1] - corners[2]) / 2
    x /= np.linalg.norm(x)
    y /= np.linalg.norm(y)
    if abs(x @ y) > 0.045:
        raise C.CalibError("the observed corner marker is not square")
    n = np.cross(x, y)
    n /= np.linalg.norm(n)
    if n[2] < np.cos(np.radians(8)):
        raise C.CalibError("corner marker is not flat on the work surface")
    tag = g.make_T(np.column_stack([x, np.cross(n, x), n]), corners.mean(0))
    return tag, float(frame.stamp), float(np.arctan2(Tbc[1, 0], Tbc[0, 0]))


def _on_table(ex, frame):
    xy = frame[:2, 3]
    return ex.plane_at(xy).frame(xy, np.arctan2(frame[1, 0], frame[0, 0]))


def _difference(observed, target, size):
    delta = (observed[:3, 3] - target[:3, 3]) * 1000
    yaw = float(np.degrees(g.wrap_pi(np.arctan2(observed[1, 0], observed[0, 0])
                                     - np.arctan2(target[1, 0], target[0, 0]))))
    plate_corners = np.asarray(list(CORNERS.values())) * size / 2
    displacement = delta[:2] + (plate_corners @ (observed[:2, :2] - target[:2, :2]).T) * 1000
    return {"translation_mm": float(np.linalg.norm(delta[:2])), "dx_mm": float(delta[0]), "dy_mm": float(delta[1]),
            "dz_mm": float(delta[2]), "yaw_deg": yaw, "max_corner_mm": float(np.linalg.norm(displacement, axis=1).max()),
            "tilt_deg": float(np.degrees(np.arccos(np.clip(observed[:3, 2] @ target[:3, 2], -1, 1))))}


def _quiet(delta):
    return (delta["max_corner_mm"] <= _QUIET_MM and abs(delta["yaw_deg"]) <= 0.4
            and abs(delta["dz_mm"]) <= 2.0 and delta["tilt_deg"] <= 1.5)


def _look(ex, xy, yaw, marker_id, after, size_mm, *, centered=False):
    height = min(ex.cfg["workspace"]["observe_height"], 0.38)
    frame, Tbc = ex.look(xy, height, yaw, "look at the build corner marker")
    framing = {} if centered else None
    measured = _measure(frame, Tbc, marker_id, _clock(ex), after, size_mm, framing=framing)
    if centered and framing["edge_margin_sides"] < _EDGE_MARGIN_SIDES:
        raise C.CalibError("the marker is still near the image edge in the centered view")
    return measured


def _pair(first, second, size, tag_to_build, checks=None, views=(1, 2)):
    tag1, _, yaw1 = first
    tag2, _, yaw2 = second
    delta = _difference(tag1 @ tag_to_build, tag2 @ tag_to_build, size)
    separation = float(abs(np.degrees(g.wrap_pi(yaw2 - yaw1))))
    if checks is not None:
        checks.append({"views": list(views), "heading_separation_deg": separation,
                       "tag_dz_mm": float(1000 * (tag1[2, 3] - tag2[2, 3])), **delta})
    if abs(np.sin(yaw2 - yaw1)) < 0.45:
        raise C.CalibError(f"two different wrist headings are required to confirm plate registration "
                           f"(separation {separation:.1f} deg, need 27–153 deg)")
    if not _quiet(delta):
        raise C.CalibError(f"corner-marker measurements from the two wrist headings disagree "
                           f"({separation:.1f} deg apart): maximum plate corner shift {delta['max_corner_mm']:.2f} mm "
                           f"(limit {_QUIET_MM:g}), yaw {delta['yaw_deg']:+.2f} deg (±0.4), "
                           f"plate centre height {delta['dz_mm']:+.2f} mm (±2), tilt {delta['tilt_deg']:.2f} deg (1.5)")
    return C._avg_T([tag1, tag2])


def register(ex, corner, marker_id=23, gap_mm=5, size_mm=DEFAULT_SIZE_MM, *, mode="printed_corner"):
    """Measure a fixed print relative to the saved area, or locate the plate from an aligned corner fixture."""
    if isinstance(marker_id, bool) or not isinstance(marker_id, (int, np.integer)) or not 0 <= marker_id < 250:
        raise C.CalibError("marker ID must be an integer from 0 to 249 in DICT_4X4_250")
    size = np.asarray(ex.cfg["workspace"]["build"]["size"], float)
    size_mm = validate_size_mm(size_mm)
    if mode not in ("saved_area", "printed_corner") or corner not in CORNERS:
        raise C.CalibError("select a registration method and a corner to observe")
    cfg_build = ex.cfg["workspace"]["build"]
    approx = ex.plane_at(cfg_build["center"]).frame(cfg_build["center"], np.radians(cfg_build["yaw_deg"]))
    # In saved-area mode the corner only centres the first camera view.
    offset = (np.asarray(CORNERS[corner]) * size / 2 if mode == "saved_area"
              else _offset(size, corner, gap_mm, size_mm))
    spot = (approx[:3, 3] + approx[:3, :2] @ offset)[:2]
    yaw = float(np.arctan2(approx[1, 0], approx[0, 0]))
    first = _look(ex, spot, yaw, marker_id, 0.0, size_mm)
    second = _look(ex, first[0][:2, 3], first[2] + np.pi / 3, marker_id, first[1], size_mm)
    tag_to_build = (g.inv_T(first[0]) @ approx if mode == "saved_area"
                    else g.make_T(p=np.r_[-offset, 0.0]))
    tag = _pair(first, second, size, tag_to_build)
    if mode == "printed_corner" and np.linalg.norm(tag[:2, 3] - spot) > 0.12:
        raise C.CalibError("marker lies far from the selected corner; roughly place the build area first")
    if ex.table_build is not None or ex.table is not None:
        if abs(ex.z_table(tag[:2, 3]) - tag[2, 3]) > 0.004:
            raise C.CalibError("marker lies above or below the previously measured tabletop")
    build = approx if mode == "saved_area" else tag @ tag_to_build
    if np.linalg.norm(build[:2, 3] - approx[:2, 3]) > 0.12:
        raise C.CalibError("marker axes place the plate outside the approximate build area; check printed +x/+y and the selected corner")
    ex._corner_marker_last_stamp = second[1]
    layout = {"gap_mm": float(gap_mm)} if mode == "printed_corner" else {}
    area = ({"center": list(cfg_build["center"]), "yaw_deg": cfg_build["yaw_deg"]} if mode == "saved_area"
            else {"center": build[:2, 3].tolist(), "yaw_deg": float(np.degrees(np.arctan2(build[1, 0], build[0, 0])))})
    return {"version": 2, "mode": mode, "dictionary": DICTIONARY, "marker_id": int(marker_id), "size_mm": size_mm,
            "corner": corner, **layout, "build_size_m": size.tolist(),
            "T_base_tag": tag.tolist(), "T_base_build": build.tolist(), "stamp": second[1],
            "build": area}


def check(ex, reference, *, frozen_frame=None, view=None, preflight=False):
    """Monitor a placement from its fresh camera view; a correction requires two independent headings.

    Only an empty, unplanned build can receive a corrected frame. A frozen frame
    is never moved. Disabling or losing sight of the marker cannot create a correction.
    """
    from .executor import TaskError

    result = {"status": "unavailable", "message": "", "T_base_build": None, "views": 0, "stamp": None,
              "pair_checks": []}
    if not reference:
        return {**result, "message": "no corner marker is registered"}
    size = np.asarray(ex.cfg["workspace"]["build"]["size"], float)
    try:
        size_mm = validate_size_mm(reference.get("size_mm"))
        baseline, base_tag = _reference_poses(reference)
    except C.CalibError as exc:
        return {**result, "status": "unsafe", "message": str(exc)}
    if (reference.get("version") not in (1, 2) or reference.get("dictionary") != DICTIONARY
            or not np.array_equal(reference.get("build_size_m"), size)):
        return {**result, "status": "unsafe", "message": "the layout or marker specification changed; register it again"}
    frozen = frozen_frame is not None
    if frozen:
        aligned_frame = np.asarray(frozen_frame)
        # Stock scans estimate a local contact plane independently of registration.
        # Compare marker drift on its original reference plane, at the frozen XY
        # and heading. Keep the measured contact frame for the actual placements.
        target = frame_on_plane(aligned_frame, pc.Plane.from_frame(baseline))
    else:
        target = baseline
        aligned_frame = _on_table(ex, target)
    tag_to_build = g.inv_T(base_tag) @ baseline
    spot = (target @ g.inv_T(tag_to_build))[:2, 3]
    yaw = float(np.arctan2(target[1, 0], target[0, 0]))
    marker_id = reference["marker_id"]
    after = getattr(ex, "_corner_marker_last_stamp", 0.0)
    first = None
    framing = {}
    if view is not None:
        try:
            first = _measure(view[0], view[1], marker_id, _clock(ex), after, size_mm, framing=framing)
        except C.CalibError:
            pass
    near_edge = first is not None and framing["edge_margin_sides"] < _EDGE_MARGIN_SIDES
    overview_delta = _difference(first[0] @ tag_to_build, target, size) if near_edge and (preflight or not frozen) else None
    peripheral = overview_delta is not None and not _quiet(overview_delta)
    if peripheral:
        # A quiet overview needs no movement. A marginal overview can flag drift
        # but cannot vote for a coordinate change: check a centered registration
        # heading, and require another centered heading before any correction.
        after = first[1]
        overview_heading = first[2]
        yaw = overview_heading + np.pi / 3
        result.update(views=1, stamp=after, overview_edge_margin_sides=framing["edge_margin_sides"],
                      overview_difference=overview_delta)
        ex._corner_marker_last_stamp = after
        ex.log("corner marker is near the edge of the build overview; centering it for a metric check")
        first = None
    first_from_overview = first is not None
    confirm_frozen = frozen and peripheral
    try:
        if first is None:
            first = _look(ex, spot, yaw, marker_id, after, size_mm, centered=peripheral)
        ex._corner_marker_last_stamp = first[1]
        delta = _difference(first[0] @ tag_to_build, target, size)
        result.update(delta, stamp=first[1], views=result["views"] + 1)
        if _quiet(delta) and not confirm_frozen:
            return {**result, "status": "aligned", "T_base_build": aligned_frame.tolist(), "message": "corner marker agrees with the build frame"}
        second = _look(ex, spot, overview_heading if peripheral else first[2] + np.pi / 3,
                       marker_id, first[1], size_mm, centered=peripheral)
        ex._corner_marker_last_stamp = second[1]
        result.update(stamp=second[1], views=result["views"] + 1)
        try:
            tag = _pair(first, second, size, tag_to_build, result["pair_checks"],
                        views=(result["views"] - 1, result["views"]))
            if confirm_frozen:
                second_delta = _difference(second[0] @ tag_to_build, target, size)
                if not (_quiet(delta) and _quiet(second_delta)):
                    return {**result, "status": "unsafe", "message": "centered views did not both agree with the frozen build frame"}
        except C.CalibError as exc:
            if frozen or not first_from_overview:
                return {**result, "status": "unsafe", "message": str(exc)}
            # The overview can see a small, off-axis print. Before assembly,
            # replace that observation with ONE centered capture at its heading.
            # Compare the two consecutive focused views, never choose whichever
            # pair gives the smallest error among all three.
            ex.log(f"{exc}. Rechecking the empty plate with a centered view at the first heading.")
            try:
                third = _look(ex, spot, first[2], marker_id, second[1], size_mm)
            except (C.CalibError, PlanError, TaskError) as retry:
                return {**result, "status": "unsafe", "message": f"{exc}. Centered recheck unavailable: {retry}"}
            ex._corner_marker_last_stamp = third[1]
            result.update(stamp=third[1], views=3)
            try:
                tag = _pair(second, third, size, tag_to_build, result["pair_checks"], views=(2, 3))
            except C.CalibError as retry:
                return {**result, "status": "unsafe", "message": f"centered recheck: {retry}"}
    except (C.CalibError, PlanError, TaskError) as exc:
        if result["views"] > 0:
            return {**result, "status": "unsafe", "message": f"drift seen but could not confirm it from a second wrist heading: {exc}"}
        return {**result, "message": str(exc)}
    observed = tag @ tag_to_build
    delta = _difference(observed, target, size)
    result.update(delta)
    if _quiet(delta):
        return {**result, "status": "aligned", "T_base_build": aligned_frame.tolist(), "message": "confirmed alignment from two wrist headings"}
    absolute = _difference(observed, baseline, size)
    if (frozen or absolute["max_corner_mm"] > _LIMIT_MM or abs(absolute["yaw_deg"]) > 1
            or abs(absolute["dz_mm"]) > 2 or absolute["tilt_deg"] > 1.5):
        return {**result, "status": "unsafe", "message": "confirmed drift exceeds the allowed correction for this build"}
    # Preserve the independently measured local tabletop normal and height.
    corrected = _on_table(ex, observed)
    return {**result, "status": "corrected", "T_base_build": corrected.tolist(),
            "message": "confirmed bounded planar registration before assembly"}
