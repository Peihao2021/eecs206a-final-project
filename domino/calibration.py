"""One-time robot calibration, all driven from the web UI:

  1. hand-eye   T_flange_camera from an ArUco/AprilTag lying on the table.  Fully automatic: the
                robot wiggles its wrist to get a rough estimate, then visits ~14 view points on a
                spherical cap around the tag and solves AX = XB (OpenCV) + a reprojection refinement.
  2. table      plane of the table from the depth image (in base_link).
  3. touch-off  true flange->fingertip length: jog the fingertips down until they touch the table.
  4. workspace  where the supply and build areas are (click on the camera image).

The same code runs against the simulator (scripts/test_calibration.py), which is how it was tested.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import geometry as g
from . import perception as pc
from . import planner as P
from .backends.base import Frame

DICTS = ["DICT_5X5_250", "DICT_4X4_250", "DICT_6X6_250", "DICT_APRILTAG_36h11", "DICT_ARUCO_ORIGINAL",
         "DICT_7X7_250", "DICT_5X5_1000", "DICT_4X4_1000", "DICT_6X6_1000", "DICT_APRILTAG_25h9"]
_detectors: dict[str, "cv2.aruco.ArucoDetector"] = {}


class CalibError(Exception):
    pass


def _detector(name: str):
    if name not in _detectors:
        prm = cv2.aruco.DetectorParameters()
        prm.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        _detectors[name] = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name)), prm)
    return _detectors[name]


def find_tags(color: np.ndarray, dicts: list[str] | None = None) -> list[dict]:
    """All fiducials in an RGB image: [{'dict', 'id', 'corners' (4,2), 'area'}], largest first."""
    gray = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY)
    out = []
    for name in (dicts or DICTS):
        corners, ids, _ = _detector(name).detectMarkers(gray)
        if ids is None:
            continue
        for c, i in zip(corners, ids.ravel()):
            c = c.reshape(4, 2).astype(np.float64)
            out.append({"dict": name, "id": int(i), "corners": c, "area": float(cv2.contourArea(c.astype(np.float32)))})
        if out and dicts is None:
            break                           # first dictionary that sees something wins
    out.sort(key=lambda t: -t["area"])
    return out


def tag_plane_from_depth(corners: np.ndarray, depth: np.ndarray, K: np.ndarray):
    """(3D corners in the camera frame, unit normal towards the camera) from the depth inside the quad."""
    mask = np.zeros(depth.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.round(corners).astype(np.int32), 1)
    v, u = np.nonzero((mask > 0) & (depth > 0))
    if len(v) < 80:
        return None, None
    z = depth[v, u].astype(np.float64)
    P3 = np.column_stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    c = np.median(P3, axis=0)
    for _ in range(3):
        A = P3 - c
        _, _, Vt = np.linalg.svd(A - A.mean(0), full_matrices=False)
        n = Vt[2]
        c = P3.mean(0)
        res = (P3 - c) @ n
        keep = np.abs(res) < max(2.5 * np.std(res), 0.0015)
        if keep.sum() < 50:
            break
        P3 = P3[keep]
    if n[2] > 0:
        n = -n
    rays = np.column_stack([(corners[:, 0] - K[0, 2]) / K[0, 0], (corners[:, 1] - K[1, 2]) / K[1, 1], np.ones(4)])
    t = (c @ n) / (rays @ n)
    return rays * t[:, None], n


def tag_size_from_depth(corners: np.ndarray, depth: np.ndarray, K: np.ndarray) -> float | None:
    C3, _ = tag_plane_from_depth(corners, depth, K)
    if C3 is None:
        return None
    sides = [np.linalg.norm(C3[i] - C3[(i + 1) % 4]) for i in range(4)]
    if max(sides) / max(min(sides), 1e-6) > 1.12:
        return None
    return float(np.mean(sides))


def _obj(size: float) -> np.ndarray:
    h = size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)


def tag_pose(corners: np.ndarray, size: float, K: np.ndarray, dist=None, normal_hint=None) -> tuple[np.ndarray, float]:
    """T_cam_tag by IPPE; the planar two-fold ambiguity is resolved with the depth normal if given."""
    ok, rvecs, tvecs, errs = cv2.solvePnPGeneric(_obj(size), corners.reshape(4, 1, 2), K, dist,
                                                 flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok or len(rvecs) == 0:
        raise CalibError("PnP failed on the tag")
    cands = []
    for rv, tv, e in zip(rvecs, tvecs, np.ravel(errs)):
        R = cv2.Rodrigues(rv)[0]
        cands.append((g.make_T(R, tv.ravel()), float(e)))
    if normal_hint is not None and len(cands) > 1 and cands[1][1] < 3.0 * max(cands[0][1], 0.15):
        cands.sort(key=lambda c: -float(c[0][:3, 2] @ normal_hint))
    return cands[0]


def observe_tag(frame: Frame, size: float | None, want: dict | None = None) -> dict | None:
    """Detect the calibration tag in a frame -> {'dict','id','corners','size','T_cam_tag','err'}."""
    tags = find_tags(frame.color, [want["dict"]] if want else None)
    if want:
        tags = [t for t in tags if t["id"] == want["id"]]
    if not tags:
        return None
    t = tags[0]
    C3, n = tag_plane_from_depth(t["corners"], frame.depth, frame.K)
    s = size or tag_size_from_depth(t["corners"], frame.depth, frame.K)
    if s is None:
        return None
    T, err = tag_pose(t["corners"], s, frame.K, frame.dist, n)
    t.update(size=float(s), T_cam_tag=T, err=err, depth_dist=None if C3 is None else float(np.linalg.norm(C3.mean(0))))
    return t


# ----------------------------------------------------------------------------- AX = XB
def _avg_T(Ts: list[np.ndarray]) -> np.ndarray:
    p = np.mean([T[:3, 3] for T in Ts], axis=0)
    R0 = Ts[0][:3, :3]
    w = np.mean([g.R_to_rotvec(R0.T @ T[:3, :3]) for T in Ts], axis=0)
    return g.make_T(R0 @ g.rotvec_to_R(w), p)


def solve_handeye(T_bf: list[np.ndarray], T_ct: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    """Best of OpenCV's closed-form solvers.  Returns (X = T_flange_cam, B = T_base_tag, spread[m])."""
    Rg = [T[:3, :3] for T in T_bf]
    tg = [T[:3, 3] for T in T_bf]
    Rt = [T[:3, :3] for T in T_ct]
    tt = [T[:3, 3] for T in T_ct]
    best = None
    for m in (cv2.CALIB_HAND_EYE_PARK, cv2.CALIB_HAND_EYE_TSAI, cv2.CALIB_HAND_EYE_HORAUD, cv2.CALIB_HAND_EYE_DANIILIDIS):
        try:
            R, t = cv2.calibrateHandEye(Rg, tg, Rt, tt, method=m)
        except cv2.error:
            continue
        X = g.make_T(R, t.ravel())
        if not np.all(np.isfinite(X)):
            continue
        Bs = [a @ X @ b for a, b in zip(T_bf, T_ct)]
        B = _avg_T(Bs)
        spread = float(np.sqrt(np.mean([np.sum((Bi[:3, 3] - B[:3, 3]) ** 2) for Bi in Bs])))
        if best is None or spread < best[2]:
            best = (X, B, spread)
    if best is None:
        raise CalibError("hand-eye solver failed (views too similar?)")
    return best


def _pack(X, B):
    return np.concatenate([g.R_to_rotvec(X[:3, :3]), X[:3, 3], g.R_to_rotvec(B[:3, :3]), B[:3, 3]])


def _unpack(p):
    return g.make_T(g.rotvec_to_R(p[:3]), p[3:6]), g.make_T(g.rotvec_to_R(p[6:9]), p[9:12])


def refine_handeye(X, B, T_bf, corners, size, K) -> tuple[np.ndarray, np.ndarray, float]:
    """Levenberg-Marquardt on the corner reprojection error over all views (X and the tag pose B)."""
    obj = np.column_stack([_obj(size), np.ones(4)])

    def residual(p):
        Xp, Bp = _unpack(p)
        out = []
        for Tf, c in zip(T_bf, corners):
            Pc = (g.inv_T(Tf @ Xp) @ Bp @ obj.T).T
            z = np.maximum(Pc[:, 2], 1e-6)
            uv = np.column_stack([K[0, 0] * Pc[:, 0] / z + K[0, 2], K[1, 1] * Pc[:, 1] / z + K[1, 2]])
            out.append((uv - c).ravel())
        return np.concatenate(out)

    p = _pack(X, B)
    r = residual(p)
    lam = 1e-3
    for _ in range(60):
        J = np.zeros((len(r), 12))
        for k in range(12):
            dp = np.zeros(12)
            dp[k] = 1e-6
            J[:, k] = (residual(p + dp) - residual(p - dp)) / 2e-6
        H = J.T @ J
        gr = J.T @ r
        improved = False
        for _ in range(8):
            try:
                step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -gr)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            r2 = residual(p + step)
            if r2 @ r2 < r @ r:
                p, r, lam, improved = p + step, r2, lam * 0.3, True
                break
            lam *= 10
        if not improved or np.linalg.norm(step) < 1e-9:
            break
    Xr, Br = _unpack(p)
    return Xr, Br, float(np.sqrt(np.mean(r ** 2)))


# ----------------------------------------------------------------------------- the procedure
def run_handeye(ex, log=print, tag_size: float | None = None, n_views: int = 14, progress=None) -> dict:
    """``ex`` is an Executor bound to the (real or simulated) robot standing at a pose where the
    camera sees the tag.  Returns the calibration result; the caller stores it."""
    bk, ur, cfg = ex.bk, ex.ur, ex.cfg
    progress = progress or (lambda **k: None)
    settle = max(cfg["motion"]["settle"], 0.5)
    q0 = ex.q()
    bk.wait(settle)
    first = observe_tag(bk.capture(), tag_size)
    if first is None:
        raise CalibError("no ArUco / AprilTag marker with valid depth is visible. Put a tag flat on the table "
                         "under the camera (20-45 cm away) and try again.")
    want = {"dict": first["dict"], "id": first["id"]}
    size = first["size"]
    log(f"tag {first['dict']} id {first['id']}, side {size * 1000:.1f} mm "
        f"({'given' if tag_size else 'measured from depth'}), {first['T_cam_tag'][2, 3] * 100:.0f} cm from the camera")
    samples: list[dict] = []

    def grab(tag: str) -> bool:
        bk.wait(settle)
        f = bk.capture()
        ob = observe_tag(f, size, want)
        if ob is None:
            log(f"  {tag}: tag not visible - skipped")
            return False
        ob["T_bf"] = ur.fk_flange(f.q)
        ob["q"] = f.q
        samples.append(ob)
        bk.show_debug(draw_tag(f.color, ob), 1.0)
        return True

    def goto(T_flange: np.ndarray, tag: str) -> bool:
        try:
            q = ex._ik_free(T_flange @ cfg.T_flange_tcp, ex.q(), clearance=0.02, finger_clearance=0.02)
            ex.move_joint(q, tag, clearance=0.02, finger_clearance=0.02)
            return True
        except P.PlanError as e:
            log(f"  {tag}: unreachable ({e}) - skipped")
            return False

    grab("start")
    # --- stage 1: small wrist rotations about the flange -> rough X without knowing the camera mount
    T_f0 = ur.fk_flange(q0)
    probes = [((0, 0, 1), 22), ((0, 0, 1), -22), ((1, 0, 0), 9), ((1, 0, 0), -9), ((0, 1, 0), 9), ((0, 1, 0), -9),
              ((1, 1, 0), 8), ((1, -1, 0), -8)]
    for k, (ax, deg) in enumerate(probes):
        bk.check_stop()
        progress(stage="probe", done=k, total=len(probes) + n_views)
        ax = np.array(ax, float) / np.linalg.norm(ax)
        if goto(T_f0 @ g.make_T(g.rotvec_to_R(ax * np.radians(deg))), f"probe {k + 1}"):
            grab(f"probe {k + 1}")
    if len(samples) < 5:
        raise CalibError("the tag left the image during the first wrist motions - centre it under the camera")
    X, B, spread = solve_handeye([s["T_bf"] for s in samples], [s["T_cam_tag"] for s in samples])
    log(f"rough hand-eye from {len(samples)} views (spread {spread * 1000:.1f} mm)")

    # --- stage 2: well-spread views on a spherical cap around the tag
    ex._retable(pc.Plane(np.array([0, 0, 1.0]), -float(B[2, 3])))
    cam0 = T_f0 @ X
    r = float(np.clip(np.linalg.norm(cam0[:3, 3] - B[:3, 3]), 0.30, 0.46))
    up = B[:3, 2] if B[2, 2] > 0 else -B[:3, 2]
    e1 = cam0[:3, 0] - up * (cam0[:3, 0] @ up)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    n_ok = 0
    for k in range(n_views):
        bk.check_stop()
        progress(stage="views", done=len(probes) + k, total=len(probes) + n_views)
        polar = np.radians([14.0, 27.0, 21.0][k % 3])
        az = 2 * np.pi * k / n_views + 0.3
        roll = np.radians([0.0, 25.0, -25.0, 45.0, -45.0][k % 5])
        dvec = np.sin(polar) * (np.cos(az) * e1 + np.sin(az) * e2) + np.cos(polar) * up
        z_c = -dvec
        x_c = e1 - z_c * (e1 @ z_c)
        x_c /= np.linalg.norm(x_c)
        Rc = np.column_stack([x_c, np.cross(z_c, x_c), z_c]) @ g.rot_z(roll)
        T_cam = g.make_T(Rc, B[:3, 3] + r * dvec)
        if goto(T_cam @ g.inv_T(X), f"view {k + 1}/{n_views}") and grab(f"view {k + 1}/{n_views}"):
            n_ok += 1
            if n_ok == 5:                                    # tighten the estimate half way
                X, B, spread = solve_handeye([s["T_bf"] for s in samples], [s["T_cam_tag"] for s in samples])
    if len(samples) < 10:
        raise CalibError(f"only {len(samples)} usable views - make sure the tag stays visible and the arm has room")

    # --- solve, reject outliers, refine
    X, B, spread = solve_handeye([s["T_bf"] for s in samples], [s["T_cam_tag"] for s in samples])
    dev = np.array([np.linalg.norm((s["T_bf"] @ X @ s["T_cam_tag"])[:3, 3] - B[:3, 3]) for s in samples])
    keep = dev < max(3.0 * np.median(dev), 0.004)
    good = [s for s, k in zip(samples, keep) if k]
    if len(good) >= 8 and len(good) < len(samples):
        X, B, spread = solve_handeye([s["T_bf"] for s in good], [s["T_cam_tag"] for s in good])
    K = bk.capture().K
    X, B, rms = refine_handeye(X, B, [s["T_bf"] for s in good], [s["corners"] for s in good], size, K)
    devs = np.array([np.linalg.norm((s["T_bf"] @ X @ s["T_cam_tag"])[:3, 3] - B[:3, 3]) for s in good])
    dd = [s["depth_dist"] / np.linalg.norm(s["T_cam_tag"][:3, 3]) for s in good if s.get("depth_dist")]
    res = {
        "X": X, "B": B, "rms_px": rms, "spread_mm": float(np.sqrt(np.mean(devs ** 2)) * 1000), "views": len(good),
        "tag": {"dict": want["dict"], "id": want["id"], "size": size},
        "table_z": float(B[2, 3]), "depth_ratio": float(np.median(dd)) if dd else None,
        "K": K, "tilt_deg": float(np.degrees(np.arccos(np.clip(abs(B[2, 2]), 0, 1)))),
    }
    log(f"hand-eye done: {len(good)} views, reprojection RMS {rms:.2f} px, tag position spread {res['spread_mm']:.2f} mm, "
        f"camera at {np.round(X[:3, 3] * 1000, 1)} mm in the flange frame")
    if res["depth_ratio"] and abs(res["depth_ratio"] - 1) > 0.03:
        log(f"WARNING: depth disagrees with the tag size by {(res['depth_ratio'] - 1) * 100:+.1f} % - "
            f"check the tag size you entered")
    try:
        ex.move_joint(q0, "back to start", clearance=0.02, finger_clearance=0.02)
    except P.PlanError:
        pass
    return res


def draw_tag(color: np.ndarray, ob: dict) -> np.ndarray:
    out = color.copy()
    c = np.round(ob["corners"]).astype(np.int32)
    cv2.polylines(out, [c], True, (60, 255, 120), 2, cv2.LINE_AA)
    cv2.circle(out, tuple(int(v) for v in c[0]), 5, (255, 80, 60), -1)
    p = c.mean(0).astype(int)
    txt = f"{ob['dict'].replace('DICT_', '')} #{ob['id']}" + (f"  {ob['size'] * 1000:.0f} mm" if ob.get("size") else "")
    cv2.putText(out, txt, (int(p[0]) - 60, int(c[:, 1].min()) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(out, txt, (int(p[0]) - 60, int(c[:, 1].min()) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (60, 255, 120), 1, cv2.LINE_AA)
    return out


# ----------------------------------------------------------------------------- table / workspace helpers
def measure_table(ex, frame: Frame | None = None) -> pc.Plane:
    """Table plane in base_link from the depth image at the current pose."""
    f = frame or ex.bk.capture()
    Pc, _ = pc.deproject(f.depth, f.K)
    T = ex.T_base_cam(f.q)
    Pb = Pc @ T[:3, :3].T + T[:3, 3]
    # the gripper is in the image: only keep what lies far enough below the camera
    Pb = Pb[Pc[:, 2] > 0.22]
    plane = pc.fit_table(Pb, z_guess=None)
    if plane is None:
        raise CalibError("could not find the table in the depth image")
    return plane


def pixel_to_table(uv, q, K: np.ndarray, T_base_cam: np.ndarray, plane: pc.Plane) -> np.ndarray:
    """Intersect the camera ray through pixel ``uv`` with the table plane -> xy in base_link."""
    ray = T_base_cam[:3, :3] @ np.array([(uv[0] - K[0, 2]) / K[0, 0], (uv[1] - K[1, 2]) / K[1, 1], 1.0])
    o = T_base_cam[:3, 3]
    den = plane.n @ ray
    if abs(den) < 1e-6:
        raise CalibError("that pixel does not hit the table")
    s = -(plane.n @ o + plane.d) / den
    if s <= 0:
        raise CalibError("that pixel does not hit the table")
    return (o + s * ray)[:2]


def default_areas(cfg, T_base_cam: np.ndarray, plane: pc.Plane) -> dict:
    """Supply on one side, build plate on the other side of the spot the camera is looking at."""
    o, zc = T_base_cam[:3, 3], T_base_cam[:3, 2]
    s = -(plane.n @ o + plane.d) / (plane.n @ zc)
    c = (o + s * zc)[:2]
    radial = c / max(np.linalg.norm(c), 1e-6)
    tang = np.array([-radial[1], radial[0]])
    yaw = float(np.degrees(np.arctan2(tang[1], tang[0])))
    ws = cfg["workspace"]
    return {
        "build": {"center": [float(v) for v in c + tang * 0.17], "yaw_deg": yaw, "size": ws["build"]["size"]},
        "supply": {"center": [float(v) for v in c - tang * 0.17], "yaw_deg": yaw, "size": ws["supply"]["size"]},
    }


def reach_report(ex, areas: dict) -> list[str]:
    """Warn if the corners of an area cannot be reached for top-down work."""
    msgs = []
    cfg = ex.cfg
    for name in ("build", "supply"):
        a = areas[name]
        R = g.rot_z(np.radians(a.get("yaw_deg", 0.0)))[:2, :2]
        bad = 0
        for sx in (-1, 1):
            for sy in (-1, 1):
                p = np.array(a["center"]) + R @ np.array([sx * a["size"][0] / 2, sy * a["size"][1] / 2])
                for z in (cfg.table_z + 0.01, cfg.table_z + 0.20):
                    T = g.make_T(np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]), [p[0], p[1], z])
                    if not ex.world.ik(T, seed=ex.world.seed):
                        bad += 1
        if bad:
            msgs.append(f"{name} area: {bad} of 8 test poses are out of reach - move it closer to the robot")
    return msgs
