"""One-time robot calibration, all driven from the web UI:

  1. hand-eye   T_flange_camera from an ArUco/AprilTag lying on the table.  Fully automatic, about 15 views:
                  a. small wrist turns give a rough estimate (AX = XB, OpenCV),
                  b. six views around the tag at several distances, tilts and rolls,
                  c. one robust fit of the camera mount, the tag pose and the tag side over every view:
                     the arm's own motion measures the tag, and corners that disagree a little (a print
                     that is not quite flat, an arm that sags) lose weight instead of failing the run,
                  d. the start view is seen again: nothing may have moved during the run,
                  e. the depth image is compared with the tag geometry -> depth scale correction.
  2. table      plane of the table from the depth image (in base_link).
  3. touch-off  true flange->fingertip length: lower the fingertips until they touch the table
                (automatic with the wrist force sensor, or by jogging).  A camera recalibration carries
                the last touch-off over (server._carry_touch).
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
    return _mean_side(C3)


def _mean_side(points):
    if points is None:
        return None
    sides = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    if sides.max() / max(sides.min(), 1e-6) > 1.12:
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


def observe_tag(frame: Frame, size: float | None, want: dict | None = None, exclude: dict | None = None) -> dict | None:
    """Detect the calibration tag in a frame -> {'dict','id','corners','size','T_cam_tag','err'}."""
    # During identification both the large print and the plate marker can be
    # visible. Consider the largest detected square across marker families.
    for t in find_tags(frame.color, [want["dict"]] if want else DICTS):
        if want and t["id"] != want["id"]:
            continue
        if (exclude and t["id"] == exclude["marker_id"]
                and t["dict"].rsplit("_", 1)[0] == exclude["dictionary"].rsplit("_", 1)[0]):
            continue
        C3, n = tag_plane_from_depth(t["corners"], frame.depth, frame.K)
        sd = _mean_side(C3)
        # Establish the identity using a measured size. Once locked onto the
        # print, RGB-only corners can still contribute when its depth drops out.
        if not want and (sd is None or (size and not 0.55 <= sd / size <= 1.65)):
            continue
        s = size or sd
        if s is None:
            continue
        T, err = tag_pose(t["corners"], s, frame.K, frame.dist, n)
        t.update(size=float(s), T_cam_tag=T, err=err, normal=n, K=frame.K, size_depth=sd, depth_corners=C3,
                 depth_dist=None if C3 is None else float(np.linalg.norm(C3.mean(0))))
        return t
    return None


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


def _probe_handeye(samples, size, limit: float = 3.0):
    """Choose a probe solution supported by the other views before using it to move.

    A nearly face-on planar tag can produce the other valid PnP orientation
    in one image. Including that view in AX=XB can lift the reconstructed
    table by many centimetres. Score each leave-one-out fit on identical data.
    """
    poses = [s["T_bf"] for s in samples]
    tags = [s["T_cam_tag"] for s in samples]
    corners = [s["corners"] for s in samples]
    K = samples[0]["K"]
    best = None
    for omit in [None, *range(len(samples))]:
        chosen = [i for i in range(len(samples)) if i != omit]
        if len(chosen) < 5:
            continue
        try:
            A = [poses[i] for i in chosen]
            X0, B0, _ = solve_handeye(A, [tags[i] for i in chosen])
            X, B, _, _, _ = refine_handeye(X0, B0, A, [corners[i] for i in chosen], size, K)
        except (CalibError, np.linalg.LinAlgError):
            continue
        residuals = np.sqrt(np.mean(_corner_errors(X, B, samples, size, K) ** 2, axis=1) / 2)
        score = float(np.mean(sorted(residuals)[:max(5, len(samples) - 1)]))
        if best is None or score < best[0]:
            best = score, X, B
    if best is None or not np.isfinite(best[0]):
        raise CalibError("the initial tag views disagree; centre the marker and keep the entire square visible")
    if best[0] > limit:
        raise CalibError(f"the initial {len(samples)} tag views disagree (corner reprojection "
                         f"{best[0]:.2f} px; limit {limit:g} px). Centre the marker and keep its corners visible "
                         "during the wrist motions.")
    return best[1], best[2], best[0]


def _pack(X, B):
    return np.concatenate([g.R_to_rotvec(X[:3, :3]), X[:3, 3], g.R_to_rotvec(B[:3, :3]), B[:3, 3]])


def _unpack(p):
    return g.make_T(g.rotvec_to_R(p[:3]), p[3:6]), g.make_T(g.rotvec_to_R(p[6:9]), p[9:12])


def _corner_errors(X, B, samples, size, K):
    square = np.column_stack([_obj(size), np.ones(4)])
    errors = []
    for s in samples:
        pts = (g.inv_T(s["T_bf"] @ X) @ B @ square.T).T[:, :3] @ K.T
        errors.append(np.linalg.norm(pts[:, :2] / np.maximum(pts[:, 2, None], 1e-8) - s["corners"], axis=1))
    return np.array(errors)


def _tag_centres(sample, valid, size, depth_fit=None):
    """Independent metric tag centre and raw depth at its centre from observed diagonals.

    Each ray intersects the plane measured inside the marker. A visible pair of
    opposite corners has known metric separation, so their midpoint yields range
    even when a neighbouring part hides the fourth corner. No hand-eye estimate
    enters this range or subsequent 3-D spread check.
    """
    points = sample.get("depth_corners")
    if points is None:
        return (sample["T_cam_tag"][:3, 3], None) if all(valid) else (None, None)
    metric = points if depth_fit is None else points * (depth_fit[0] + depth_fit[1] * points[:, 2:3])
    true, raw = [], []
    for i, j in ((0, 2), (1, 3)):
        if valid[i] and valid[j]:
            mid = (metric[i] + metric[j]) / 2
            span = np.linalg.norm(metric[i] - metric[j])
            if span > size * 0.8:
                true.append(mid * (size * np.sqrt(2) / span))
                raw.append((points[i] + points[j]) / 2)
    return (np.mean(true, axis=0), np.mean(raw, axis=0)) if true else (None, None)


def refine_handeye(X, B, T_bf, corners, size, K, fit_scale: bool = False, corner_mask=None):
    """Levenberg-Marquardt on the corner reprojection error over all views (X and the tag pose B).

    With ``fit_scale`` the tag size is a 13th unknown.  The arm moves the camera by known distances,
    so a tag that is really smaller/larger than assumed cannot be explained by any X: the fit then
    returns the size that agrees with the robot's own motion.
    Returns (X, B, rms_px, scale, sigma_scale)."""
    obj0 = np.column_stack([_obj(size), np.ones(4)])
    n_par = 13 if fit_scale else 12

    def residual(p):
        Xp, Bp = _unpack(p)
        obj = obj0.copy()
        if fit_scale:
            obj[:, :3] *= np.exp(p[12])
        out = []
        for Tf, c in zip(T_bf, corners):
            Pc = (g.inv_T(Tf @ Xp) @ Bp @ obj.T).T
            z = np.maximum(Pc[:, 2], 1e-6)
            uv = np.column_stack([K[0, 0] * Pc[:, 0] / z + K[0, 2], K[1, 1] * Pc[:, 1] / z + K[1, 2]])
            out.append((uv - c).ravel())
        residuals = np.concatenate(out)
        return residuals if corner_mask is None else residuals.reshape(-1, 4, 2)[corner_mask].ravel()

    def jac(p):
        J = np.zeros((len(r), n_par))
        for k in range(n_par):
            dp = np.zeros(n_par)
            dp[k] = 1e-6
            J[:, k] = (residual(p + dp) - residual(p - dp)) / 2e-6
        return J

    p = np.concatenate([_pack(X, B), [0.0]])[:n_par]
    r = residual(p)
    lam = 1e-3
    for _ in range(60):
        J = jac(p)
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
    rms = float(np.sqrt(np.mean(r ** 2)))
    scale, sigma = 1.0, 0.0
    if fit_scale:
        scale = float(np.exp(p[12]))
        try:
            J = jac(p)
            cov = np.linalg.inv(J.T @ J) * float(r @ r) / max(len(r) - n_par, 1)
            sigma = float(np.sqrt(max(cov[12, 12], 0.0))) * scale
        except np.linalg.LinAlgError:
            sigma = 1.0
    return Xr, Br, rms, scale, sigma


def robust_handeye(X, B, samples, size, K, free_scale: bool = True, huber: float = 2.0):
    """Corner reprojection fit of X (flange -> camera), B (base -> tag) and, with ``free_scale``, the tag side.

    Huber weights: corners that disagree with the rest (glare, a curled print, an arm that sags a little)
    lose influence instead of failing the run, and no view is thrown away. With a free side the arm's own
    motion measures the tag, so a mistyped size cannot make the views contradict each other.
    Returns (X, B, size, sigma of the size [m], corner errors (views, 4) [px])."""
    poses = [s["T_bf"] for s in samples]
    corners = np.array([s["corners"] for s in samples], float)
    obj0 = np.column_stack([_obj(size), np.ones(4)])
    n_par = 13 if free_scale else 12

    def model(p):
        Xp, Bp = _unpack(p[:12])
        obj = obj0.copy()
        if free_scale:
            obj[:, :3] *= np.exp(p[12])
        out = []
        for Tf in poses:
            Pc = (g.inv_T(Tf @ Xp) @ Bp @ obj.T).T
            z = np.maximum(Pc[:, 2], 1e-6)
            out.append(np.column_stack([K[0, 0] * Pc[:, 0] / z + K[0, 2], K[1, 1] * Pc[:, 1] / z + K[1, 2]]))
        return np.array(out)

    def residual(p, w):
        return ((model(p) - corners) * np.sqrt(w)[..., None]).ravel()

    p = np.concatenate([_pack(X, B), [0.0]])[:n_par]
    w = np.ones(corners.shape[:2])
    J, r = None, None
    for _ in range(8):                               # reweighting rounds
        r = residual(p, w)
        lam = 1e-3
        for _ in range(50):                          # Levenberg-Marquardt
            J = np.empty((len(r), n_par))
            for k in range(n_par):
                dp = np.zeros(n_par)
                dp[k] = 1e-6
                J[:, k] = (residual(p + dp, w) - residual(p - dp, w)) / 2e-6
            H, gr = J.T @ J, J.T @ r
            step, improved = np.zeros(n_par), False
            for _ in range(8):
                try:
                    step = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-12), -gr)
                except np.linalg.LinAlgError:
                    lam *= 10
                    continue
                r2 = residual(p + step, w)
                if r2 @ r2 < r @ r:
                    p, r, lam, improved = p + step, r2, lam * 0.3, True
                    break
                lam *= 10
            if not improved or np.linalg.norm(step) < 1e-10:
                break
        errors = np.linalg.norm(model(p) - corners, axis=2)
        new_w = np.minimum(1.0, huber / np.maximum(errors, 1e-9))
        if np.max(abs(new_w - w)) < 1e-3:
            break
        w = new_w
    Xr, Br = _unpack(p[:12])
    scale, sigma = (float(np.exp(p[12])), 1.0) if free_scale else (1.0, 0.0)
    if free_scale:
        try:
            cov = np.linalg.inv(J.T @ J) * float(r @ r) / max(len(r) - n_par, 1)
            sigma = float(np.sqrt(max(cov[12, 12], 0.0))) * scale
        except np.linalg.LinAlgError:
            pass
    return Xr, Br, size * scale, sigma * size, np.linalg.norm(model(p) - corners, axis=2)


def fit_depth(z_meas: np.ndarray, z_true: np.ndarray) -> tuple[tuple[float, float] | None, dict]:
    """Depth correction z_true = k1 z + k2 z^2 from measured and metric optical-axis depths.

    A stereo camera that lost its factory calibration is off by a scale and/or by a disparity
    offset (error growing with z^2); both are covered.  Returns (None, info) if the depth is fine."""
    z_meas, z_true = np.asarray(z_meas, float), np.asarray(z_true, float)
    valid = np.isfinite(z_meas) & np.isfinite(z_true) & (z_meas > 0) & (z_true > 0)
    z_meas, z_true = z_meas[valid], z_true[valid]
    info = {"n": int(len(z_meas))}
    if len(z_meas) < 6:
        return None, info
    ratio = z_meas / z_true
    info["ratio_median"] = float(np.median(ratio))
    info["ratio_spread"] = float(np.std(ratio))
    keep = np.abs(ratio - np.median(ratio)) < max(3 * np.std(ratio), 0.004)
    zm, zt = z_meas[keep], z_true[keep]
    if len(zm) < 6:
        return None, info
    k1 = float((zm @ zt) / (zm @ zm))                              # pure scale
    res1 = float(np.sqrt(np.mean((k1 * zm - zt) ** 2)))
    fit = (k1, 0.0)
    res = res1
    if np.ptp(zm) > 0.10:                                          # enough range to see a z^2 term
        A = np.column_stack([zm, zm ** 2])
        lam = 1e-4 * len(zm)
        coef = np.linalg.solve(A.T @ A + np.diag([0.0, lam]), A.T @ zt)
        res2 = float(np.sqrt(np.mean((A @ coef - zt) ** 2)))
        if res2 < 0.7 * res1 and abs(coef[1]) < 0.5:
            fit, res = (float(coef[0]), float(coef[1])), res2
    # A fit can be almost exact at 40 cm and several mm off at the actual
    # working distance. Use the observed range, with room within the 4 mm
    # independent table check for corner, joint and per-frame depth noise.
    working = np.quantile(zm, [.05, .5, .95])
    max_bias = float(np.max(abs(working - (fit[0] * working + fit[1] * working**2))))
    raw_rms = float(np.sqrt(np.mean((zm - zt)**2)))
    info.update(k1=fit[0], k2=fit[1], residual_mm=res * 1000, raw_rms_mm=raw_rms * 1000,
                max_working_bias_mm=max_bias * 1000, range_cm=(working[[0, 2]] * 100).tolist(),
                error_at_40cm_mm=float((0.4 - (fit[0] * 0.4 + fit[1] * 0.16)) * 1000))
    if max_bias < 0.002 or res >= 0.75 * raw_rms:
        return None, info
    return fit, info


def _table_view(frame, camera, B, size, dfit=None, want=None):
    """Measure the bare table around the physical marker, independently of its fitted height."""
    info = {"status": "insufficient_table", "sides": 0, "points": 0}
    if want is not None:
        tags = find_tags(frame.color, [want["dict"]])
        tag = next((t for t in tags if t["id"] == want["id"]), None)
        if tag is None:
            info["status"] = "marker_unavailable"
            return None, info
        square = np.column_stack([_obj(size), np.ones(4)])
        optical = (g.inv_T(camera) @ B @ square.T).T[:, :3]
        if np.any(optical[:, 2] <= 0):
            info["status"] = "marker_pose_mismatch"
            return None, info
        pixels = optical @ frame.K.T
        error = np.linalg.norm(pixels[:, :2] / pixels[:, 2, None] - tag["corners"], axis=1)
        info.update(matching_corners=int(np.count_nonzero(error <= 4.0)), corner_errors_px=error.tolist())
        if info["matching_corners"] < 3:
            info["status"] = "marker_pose_mismatch"
            return None, info

    depth = frame.depth
    if dfit is not None:
        depth = dfit[0] * depth + dfit[1] * depth**2
    optical, _ = pc.deproject(np.where(np.isfinite(depth), depth, 0), frame.K)
    surface = optical[optical[:, 2] > 0.15] @ camera[:3, :3].T + camera[:3, 3]
    local = (surface - B[:3, 3]) @ B[:3, :2]
    # Stay outside both the black square and its usual white print surround
    # (a 150 mm marker is commonly printed on a roughly 200 mm wide sheet).
    radius = np.max(abs(local), axis=1)
    ring = (radius >= size * .72) & (radius <= size * 1.25)
    surface, local = surface[ring], local[ring]
    info["points"] = int(len(surface))
    if len(surface) < 500:
        return None, info
    axis = np.argmax(abs(local), axis=1)
    sector = 2 * axis + (local[np.arange(len(local)), axis] > 0)
    sectors = [np.flatnonzero(sector == i) for i in range(4)]

    def supporting_sides(plane):
        if plane is None:
            return []
        errors = abs(plane.height(surface))
        support = []
        for i, pts in enumerate(sectors):
            inside = pts[errors[pts] <= .003]
            if len(inside) < max(100, .60 * len(pts)):
                continue
            width = np.ptp(np.quantile(local[inside], [.05, .95], axis=0), axis=0)
            if width[i // 2] >= .10 * size and width[1 - i // 2] >= .35 * size:
                support.append(inside)
        return support

    # A bench edge or an object covering one sector can dominate the full
    # picture. Require spatially distributed support on three sides. Seed a
    # second fit from a single side only if the full-ring fit lacked support.
    plane = pc.fit_table(surface, band=.003)
    supports = supporting_sides(plane)
    for pts in sectors:
        if len(supports) >= 3:
            break
        candidate = pc.fit_table(surface[pts], band=.003)
        candidate_support = supporting_sides(candidate)
        if len(candidate_support) > len(supports):
            plane, supports = candidate, candidate_support
    info["sides"] = len(supports)
    if len(supports) < 3:
        return None, info
    plane = pc.fit_table(surface[np.concatenate(supports)], band=.003)
    info["sides"] = len(supporting_sides(plane))
    if info["sides"] < 3:
        return None, info
    delta = plane.z_at(B[:2, 3]) - B[2, 3]
    info.update(delta_mm=float(delta * 1000), status="ok" if abs(delta) <= .004 else "height_mismatch")
    return plane, info


# ----------------------------------------------------------------------------- the procedure
# Views of a 14-view cap around the tag that the calibration visits: azimuths about 50 deg apart with mixed
# tilt, roll and distance. The reserves replace planned views that were unreachable or lost the marker.
CAP_VIEWS = (0, 2, 5, 7, 9, 12)
RESERVE_VIEWS = (3, 10, 6)
MEDIAN_LIMIT_PX = 5.0          # median corner disagreement that means the marker or the camera moved
FAR_CORNER_SHARE = 0.20        # share of corners far off the fit that means whole views disagree
MOVED_LIMIT_PX = 2.0           # the start view, seen again at the end, may differ by this much beyond the arm's motion
PROBES = [((0, 0, 1), 22), ((0, 0, 1), -22), ((1, 0, 0), 9), ((1, 0, 0), -9), ((0, 1, 0), 9), ((0, 1, 0), -9),
          ((1, 1, 0), 8), ((1, -1, 0), -8)]


def run_handeye(ex, log=print, tag_size: float | None = None, progress=None, exclude_marker: dict | None = None) -> dict:
    """``ex`` is an Executor bound to the (real or simulated) robot standing at a pose where the
    camera sees the tag.  Returns the calibration result; the caller stores it."""
    bk, ur, cfg = ex.bk, ex.ur, ex.cfg
    progress = progress or (lambda **k: None)
    settle = max(cfg["motion"]["settle"], 0.5)
    raw_before = bk.raw_depth
    bk.raw_depth = True                              # the depth correction is one of the things we measure
    try:
        return _run_handeye(ex, bk, ur, cfg, log, tag_size, progress, settle,
                            exclude_marker or cfg["workspace"].get("corner_marker"))
    finally:
        bk.raw_depth = raw_before


def project_tag(X, B, T_bf, size, K) -> np.ndarray:
    """Pixels of the four tag corners for the flange pose ``T_bf``, mount ``X`` and tag pose ``B``."""
    pts = (g.inv_T(T_bf @ X) @ B @ np.column_stack([_obj(size), np.ones(4)]).T).T[:, :3] @ K.T
    return pts[:, :2] / pts[:, 2:3]


def _run_handeye(ex, bk, ur, cfg, log, tag_size, progress, settle, exclude_marker) -> dict:
    """The start view, eight small wrist turns and six views around the tag, then one robust fit of the
    camera mount, the tag pose and the tag side over every view (robust_handeye).

    No sub-pixel gate: on the lab stations repeated calibrations differ by 2-5 mm anyway, and a print
    that is up to 2 mm off flat moves corners by 1-2 px between views, so strict gates only reject usable
    results after minutes of motion. This fails only when too few views see the marker, when the views
    clearly contradict each other (the marker or the camera moved), or when the result is physically
    implausible or rests on a guess: a typed side the depth camera contradicts (refused before the arm
    moves), a side the arm's motion could not measure, or too few depth readings of the marker. The depth
    correction is measured from the same views; the table plane comes from the depth image at the start
    pose, or from the marker if too little bare table is visible there."""
    bk.settle_for_camera(settle)
    bk.annotate("Camera calibration", "identify marker")
    frame0 = bk.capture()
    first = observe_tag(frame0, tag_size, exclude=exclude_marker)
    if first is None:
        log("could not identify a marker with usable depth; checking one more frame from the same pose")
        bk.check_stop()
        bk.wait(settle)
        frame0 = bk.capture()
        first = observe_tag(frame0, tag_size, exclude=exclude_marker)
    if first is None:
        raise CalibError("no ArUco / AprilTag marker with valid depth is visible. Put a tag flat on the table "
                         "under the camera (20-45 cm away) and try again.")
    want = {"dict": first["dict"], "id": first["id"]}
    size = first["size"]
    size_depth = first.get("size_depth")
    log(f"camera calibration: tag {first['dict']} id {first['id']}, side {size * 1000:.1f} mm "
        f"({'given' if tag_size else 'measured from depth'}), {first['T_cam_tag'][2, 3] * 100:.0f} cm from the camera")
    # The first motions are planned around the marker pose that the typed side implies. A side typed far too
    # large puts that pose (and the table the planner keeps clear of) below the real table.
    if tag_size and size_depth and not 0.8 <= size_depth / tag_size <= 1.25:
        raise CalibError(f"the typed black square side ({tag_size * 1000:.0f} mm) disagrees with the depth camera "
                         f"({size_depth * 1000:.0f} mm). Measure the black square without its white border, or leave "
                         "the field blank, and calibrate again (the arm has not moved).")
    q0 = ex.q()

    first.update(T_bf=ur.fk_flange(frame0.q), q=frame0.q, kind="probe")
    samples: list[dict] = [first]
    probes = PROBES
    total = 1 + len(probes) + len(CAP_VIEWS)

    def grab(tag: str, kind: str) -> bool:
        bk.settle_for_camera(settle)
        bk.annotate("Camera calibration", f"{kind}: {tag}")
        f = bk.capture()
        ob = observe_tag(f, size, want)
        if ob is None:
            log(f"  {tag}: tag not visible - skipped")
            return False
        ob.update(T_bf=ur.fk_flange(f.q), q=f.q, kind=kind)
        samples.append(ob)
        bk.show_debug(draw_tag(f.color, ob), 1.0)
        return True

    def goto(T_flange: np.ndarray, tag: str) -> bool:
        try:
            # the IK solution nearest to the START pose: the wrist cannot wind up the camera cable
            q = ex._ik_free(T_flange @ cfg.T_flange_tcp, q0, clearance=0.02, finger_clearance=0.02)
            if abs(q[5] - q0[5]) > np.radians(140):
                log(f"  {tag}: would turn the wrist {np.degrees(abs(q[5] - q0[5])):.0f} deg from the start pose - skipped")
                return False
            ex.move_joint(q, tag, clearance=0.02, finger_clearance=0.02)
            return True
        except P.PlanError as e:
            log(f"  {tag}: unreachable ({e}) - skipped")
            return False

    # --- small wrist turns about the flange: a rough mount without knowing it beforehand
    T_f0 = ur.fk_flange(q0)
    for k, (ax, deg) in enumerate(probes):
        bk.check_stop()
        progress(stage="probe", done=k + 1, total=total)
        ax = np.array(ax, float) / np.linalg.norm(ax)
        if goto(T_f0 @ g.make_T(g.rotvec_to_R(ax * np.radians(deg))), f"probe {k + 1}"):
            grab(f"probe {k + 1}", "probe")
    rough = None
    if len(samples) >= 5:
        try:
            rough = _probe_handeye(samples, size, limit=6.0)
            log(f"rough hand-eye from {len(samples)} views (corner reprojection {rough[2]:.2f} px)")
        except CalibError as e:
            log(f"  rough hand-eye from the wrist turns failed ({e})")
    if rough is not None:
        X, B, _ = rough
    else:
        # Aim the views around the marker with the saved (or default) mount instead; the robust fit
        # below measures the mount from every view and the start view is checked again at the end.
        X = cfg.T_flange_cam.copy()
        B = first["T_bf"] @ X @ first["T_cam_tag"]
        log(f"  {len(samples)} wrist views saw the marker; aiming the next views with the saved camera mount")

    # --- views around the tag: views k of a 14-view cap at several distances, tilts and rolls
    tagp = pc.Plane.from_frame(B)
    if tagp.n[2] < 0:
        tagp = pc.Plane(-tagp.n, -tagp.d)
    ex.table = ex.table_build = None
    ex.world.set_table(tagp.n, tagp.d)               # keep clear of the (roughly known) table while moving
    cam0 = T_f0 @ X
    r = float(np.clip(np.linalg.norm(cam0[:3, 3] - B[:3, 3]), 0.32, 0.44))
    up = B[:3, 2] if B[2, 2] > 0 else -B[:3, 2]
    e1 = cam0[:3, 0] - up * (cam0[:3, 0] @ up)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    wanted = 1 + len(probes) + len(CAP_VIEWS) - 2           # two lost views are fine, more call for a reserve
    for n, k in enumerate(CAP_VIEWS + RESERVE_VIEWS):
        if n >= len(CAP_VIEWS) and len(samples) >= wanted:
            break
        bk.check_stop()
        progress(stage="views", done=min(1 + len(probes) + n, total - 1), total=total)
        polar = np.radians([14.0, 27.0, 21.0][k % 3])
        az = 2 * np.pi * k / 14 + 0.3
        roll = np.radians([0.0, 25.0, -25.0, 45.0, -45.0][k % 5])
        rk = r * [1.0, 0.84, 1.14, 0.92][k % 4]
        dvec = np.sin(polar) * (np.cos(az) * e1 + np.sin(az) * e2) + np.cos(polar) * up
        z_c = -dvec
        x_c = e1 - z_c * (e1 @ z_c)
        x_c /= np.linalg.norm(x_c)
        Rc = np.column_stack([x_c, np.cross(z_c, x_c), z_c]) @ g.rot_z(roll)
        label = f"view {n + 1}/{len(CAP_VIEWS)}" if n < len(CAP_VIEWS) else f"extra view {n + 1 - len(CAP_VIEWS)}"
        if goto(g.make_T(Rc, B[:3, 3] + rk * dvec) @ g.inv_T(X), label):
            grab(label, "cap")
    if len(samples) < 9:
        raise CalibError(f"only {len(samples)} views saw the marker - keep the whole black square in view, "
                         "clear its corners and leave the arm room to move around it")

    # --- one robust fit of the mount, the tag pose and the tag side over every view
    K = samples[0]["K"]
    size_given = size
    X, B, size_motion, size_sigma, errors = robust_handeye(X, B, samples, size, K, free_scale=True)
    scale_used = size_sigma < 0.01 * size_motion and 0.7 < size_motion / size < 1.4
    if scale_used:
        size = size_motion
        for s in samples:
            s["size"] = size
            s["T_cam_tag"], s["err"] = tag_pose(s["corners"], size, K, None, s.get("normal"))
    else:
        X, B, _, _, errors = robust_handeye(X, B, samples, size, K, free_scale=False)
    log(f"tag side: {'entered' if tag_size else 'depth says'} {size_given * 1000:.1f} mm, the arm's motion says "
        f"{size_motion * 1000:.1f} +- {size_sigma * 1000:.1f} mm - using {size * 1000:.1f} mm")
    median = float(np.median(errors))
    p90 = float(np.quantile(errors, 0.9))
    rms = float(np.sqrt(np.mean(errors ** 2) / 2))          # per image axis, as the full procedure reports it
    # Where each view puts the marker centre on the marker plane: the corner rays of that view intersected
    # with the fitted plane (no per-view PnP, so no planar two-fold ambiguity).
    devs = []
    normal = B[:3, 2]
    for s in samples:
        camera = s["T_bf"] @ X
        rays = np.column_stack([(s["corners"][:, 0] - K[0, 2]) / K[0, 0], (s["corners"][:, 1] - K[1, 2]) / K[1, 1],
                                np.ones(4)]) @ camera[:3, :3].T
        t = ((B[:3, 3] - camera[:3, 3]) @ normal) / (rays @ normal)
        devs.append(np.linalg.norm((camera[:3, 3] + rays * t[:, None]).mean(axis=0) - B[:3, 3]))
    spread_mm = float(np.sqrt(np.mean(np.square(devs))) * 1000)
    log(f"hand-eye: {len(samples)} views, corner error median {median:.2f} px (90 % within {p90:.1f} px), "
        f"camera at {np.round(X[:3, 3] * 1000, 1)} mm in the flange frame")
    # The fit leaves out corners far off the rest. A few are glare; a fifth or more means whole views
    # disagree, i.e. the marker or the camera moved between them.
    far = float(np.mean(errors > max(8.0, 4.0 * median)))
    if not np.isfinite(median) or median > MEDIAN_LIMIT_PX or far > FAR_CORNER_SHARE:
        raise CalibError(f"the views disagree (median corner error {median:.1f} px, limit {MEDIAN_LIMIT_PX:g} px; "
                         f"{far * 100:.0f} % of the corners far off, limit {FAR_CORNER_SHARE * 100:.0f} %): the marker "
                         "or the camera moved during the calibration. Fix it and calibrate again.")
    if not scale_used:
        # Without views from several distances around the marker the side (and with it the camera's distance
        # along its axis, the depth scale and the table height) rests on the typed or depth-measured side.
        caps = sum(s_["kind"] == "cap" for s_ in samples)
        raise CalibError(f"could not measure the marker from the arm's motion ({caps} views around it were usable; "
                         f"side {size_motion * 1000:.1f} +- {size_sigma * 1000:.1f} mm vs. {size_given * 1000:.1f} mm). Put "
                         "the marker where the arm can circle it (closer to the robot) and calibrate again.")
    optical_axis = np.degrees(np.arccos(np.clip(X[:3, 2] @ [0.0, 0.0, 1.0], -1.0, 1.0)))
    if np.linalg.norm(X[:3, 3]) > 0.30 or optical_axis > 60:
        raise CalibError(f"implausible camera mount ({np.linalg.norm(X[:3, 3]) * 1000:.0f} mm from the flange, "
                         f"looking {optical_axis:.0f} deg away from the tool axis). Check that the marker did not move "
                         "and calibrate again.")

    # --- depth vs. tag geometry from the same views
    good = errors <= max(6.0, 2.5 * median)
    depth_pairs = []
    for s, valid in zip(samples, good):
        centre, raw = _tag_centres(s, valid, size)
        if centre is not None and raw is not None:
            depth_pairs.append((raw[2], centre[2]))
    pairs = np.asarray(depth_pairs).reshape(-1, 2)
    dfit, dinfo = fit_depth(pairs[:, 0], pairs[:, 1])
    dinfo["diagonal_curvature_views"] = 0
    if dinfo["n"] < 6:
        # Without the depth check a depth image that reads several percent short stays uncorrected (Baymax: -6 %).
        raise CalibError(f"the depth camera measured the marker in only {dinfo['n']} of {len(samples)} views, too few to "
                         "check the depth scale. Use a matte print (no lamination or glossy paper), keep blocks off it "
                         "and calibrate again.")
    if dinfo.get("ratio_median") is not None:
        log(f"depth check over {dinfo['n']} views ({pairs[:, 1].min() * 100:.0f}-{pairs[:, 1].max() * 100:.0f} cm): "
            f"the depth image reads {(dinfo['ratio_median'] - 1) * 100:+.1f} % vs. the tag geometry"
            + (f" -> correcting it (k1 {dfit[0]:.4f}, k2 {dfit[1]:+.4f})" if dfit else " - no correction needed"))

    progress(stage="table", done=total, total=total)
    try:
        ex.move_joint(q0, "back to start", clearance=0.02, finger_clearance=0.02)
        returned = True
    except P.PlanError as e:
        log(f"could not return to the start pose ({e})")
        returned = False
    if returned:
        # A print or a camera bracket that slid during the run shifts every later view; the fit then
        # moves the mount to explain it, with small residuals. The start view, seen again, shows it
        # directly: beyond what the arm's own small return error explains, nothing may have moved.
        bk.settle_for_camera(settle)
        bk.annotate("Camera calibration", "start view again")
        frame = bk.capture()
        again = observe_tag(frame, size, want)
        if again is not None:
            T_again = ur.fk_flange(frame.q)
            expected = project_tag(X, B, T_again, size, K) - project_tag(X, B, first["T_bf"], size, K)
            moved = float(np.max(np.linalg.norm(again["corners"] - first["corners"] - expected, axis=1)))
            if moved > MOVED_LIMIT_PX:
                raise CalibError(f"the marker or the camera moved during the calibration: the start view now shows the "
                                 f"marker {moved:.1f} px from where it was (limit {MOVED_LIMIT_PX:g} px). Keep the print "
                                 "and the camera fixed and calibrate again.")
            log(f"start view again: the marker is where it was ({moved:.1f} px)")
        else:
            log("start view again: the marker is not detected; skipping the check that nothing moved")
    # --- table plane: depth at the start view where enough bare table shows, else the marker itself
    camera0 = first["T_bf"] @ X
    plane, observed = _table_view(frame0, camera0, B, size, dfit)
    observed["view"] = "start view"
    if plane is None:
        up = B[:3, 2] if B[2, 2] > 0 else -B[:3, 2]
        plane = pc.Plane(up, -float(up @ B[:3, 3]))
        log("table plane: from the marker (too little bare table around the print in the start view)")
    else:
        log(f"table plane from the depth image: table minus marker {observed['delta_mm']:+.1f} mm"
            + (" - more than usual; check that the print lies flat on the table" if abs(observed["delta_mm"]) > 4 else ""))
    table_check = {"attempts": [observed], "accepted_view": 1 if observed.get("status") in ("ok", "height_mismatch") else None}
    progress(stage="table", done=total, total=total, table_check=table_check)
    return {
        "X": X, "B": B, "rms_px": rms, "spread_mm": spread_mm, "views": len(samples),
        "tag": {"dict": want["dict"], "id": want["id"], "size": size, "size_given": size_given,
                "size_motion": size_motion, "size_sigma": size_sigma, "size_depth": size_depth,
                "scale_used": bool(scale_used and abs(size_motion / size_given - 1) > 0.002), "size_validation": []},
        "table_z": float(B[2, 3]), "depth_ratio": dinfo.get("ratio_median"), "depth_fit": dfit, "depth_info": dinfo,
        "lateral": None, "K": K, "tilt_deg": float(np.degrees(np.arccos(np.clip(abs(B[2, 2]), 0, 1)))),
        "samples": samples, "workspace_camera": T_f0 @ X,
        "table_plane": plane, "table_camera": camera0, "image_shape": frame0.color.shape[:2],
        "table_check": table_check, "median_px": median, "p90_px": p90,
    }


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


# ----------------------------------------------------------------------------- fingertip touch-off
def surface_height(ex, frame: Frame, xy, radius: float = 0.02) -> float:
    """base_link z of whatever surface lies at ``xy`` (median of the depth points within ``radius``)."""
    Pc, _ = pc.deproject(frame.depth, frame.K)
    T = ex.T_base_cam(frame.q)
    Pb = Pc @ T[:3, :3].T + T[:3, 3]
    sel = (np.linalg.norm(Pb[:, :2] - np.asarray(xy)[None, :2], axis=1) < radius) & (Pc[:, 2] > 0.15)
    if sel.sum() < 200:
        raise CalibError("the camera does not see the table at the touch-off point")
    z = Pb[sel, 2]
    med = np.median(z)
    return float(np.mean(z[np.abs(z - med) < 0.003]))          # depth comes in 1 mm steps: average, don't pick


def touch_prepare(ex, xy, log=print, hover: float = 0.05) -> dict:
    """Measure the surface at ``xy`` exactly the way the build does (depth image from the scan height),
    then bring the fingertips ``hover`` above it, tool vertical.  The touch-off thereby ties
    "what the depth camera calls the table" to "where the fingertips touch" - the one relation
    every pick and place depends on - so a residual depth error cancels instead of adding up."""
    cfg = ex.cfg
    xy = np.asarray(xy, float)[:2]
    frame, _ = ex.look(xy, cfg["workspace"]["observe_height"], None, "look at the touch-off point")
    z_surf = surface_height(ex, frame, xy)
    q = ex.q()
    T = ex.world.fk(q)
    x_t = T[:3, 0] * [1, 1, 0]                               # tool exactly vertical, keep its heading
    x_t /= np.linalg.norm(x_t)
    z_t = np.array([0, 0, -1.0])
    best = None
    for yaw in (0.0, np.pi / 2, np.pi, -np.pi / 2):
        Tg = g.make_T(np.column_stack([x_t, np.cross(z_t, x_t), z_t]) @ g.rot_z(yaw), [xy[0], xy[1], z_surf + hover])
        try:
            qg = ex._ik_free(Tg, q, clearance=0.004, finger_clearance=0.004)
        except P.PlanError:
            continue
        cost = float(np.abs(qg - q).max())
        if best is None or cost < best[0]:
            best = (cost, qg)
    if best is None:
        raise CalibError("cannot reach the touch-off point with the gripper pointing straight down")
    ex.move_joint(best[1], "above the touch-off point", clearance=0.004, finger_clearance=0.004)
    log(f"touch-off point ({xy[0]:.3f}, {xy[1]:.3f}): the depth camera puts the surface at z = {z_surf * 1000:.1f} mm; "
        f"fingertips should now be ~{hover * 1000:.0f} mm above it")
    return {"xy": [float(xy[0]), float(xy[1])], "z_surf": z_surf, "hover": hover, "step": local_step(ex, frame, xy, z_surf)}


def local_step(ex, frame: Frame, xy, z_surf: float) -> float | None:
    """How far the surface at ``xy`` lies above the table plane fitted in the same depth image (None: no plane).
    A different camera calibration moves both by the same amount; something put on the point does not.
    The plane keeps only points within 2 mm of it, so a sheet or board a few mm thick does not pull it up."""
    Pc, _ = pc.deproject(frame.depth, frame.K)
    T = ex.T_base_cam(frame.q)
    Pb = (Pc @ T[:3, :3].T + T[:3, 3])[Pc[:, 2] > 0.22]
    plane = pc.fit_table(Pb, z_guess=z_surf, band=0.002)
    return None if plane is None else float(z_surf - plane.z_at(np.asarray(xy, float)[:2]))


def touch_result(ex, ref: dict, q=None) -> dict:
    """Gripper length from the pose in which the fingertips touch the surface measured by touch_prepare."""
    cfg = ex.cfg
    q = ex.q() if q is None else q
    length = float(ex.ur.fk_flange(q)[2, 3] - ref["z_surf"])
    gr = cfg["gripper"]
    nominal = gr["body_length"] + gr["finger_length"]
    return {"length": length, "trim": length - nominal, "nominal": nominal}


def _slow(ex, path, tcp_speed: float) -> P.Trajectory:
    return P.retime(path, ex.vmax, ex.amax, tcp_vmax=tcp_speed, fk=ex.world.fk, label="touch")


def auto_touch(ex, xy, log=print, force: float = 8.0, ref: dict | None = None) -> dict:
    """Fully automatic touch-off with the wrist force sensor: lower the fingertips at 5 mm/s until the
    force changes by ``force`` N, back off, touch again at 1 mm/s, read the joints at contact."""
    bk = ex.bk
    if not bk.has_force():
        raise CalibError("Auto touch needs fresh wrist force. Check the wrist force topic and press Auto touch "
                         "again once it is publishing.")
    ref = ref or touch_prepare(ex, xy, log)
    free = dict(clearance=-1.0, finger_clearance=-1.0)       # we are deliberately going to touch the table

    def descend(target_z: float, speed: float):
        q = ex.q()
        Tg = ex.world.fk(q)
        if target_z >= Tg[2, 3]:
            raise CalibError("the fingertips reached the bottom of the contact search. Repeat Approach.")
        Tg[2, 3] = target_z
        path = P.plan_cartesian(ex.world, q, Tg, step=0.002, **ex._kw(**free))
        tr = _slow(ex, path, speed)
        hit = bk.execute_guarded(tr, force)
        ex.robot_time += tr.duration
        return hit

    def rise(dz: float):
        q = ex.q()
        Tg = ex.world.fk(q)
        Tg[2, 3] += dz
        path = P.plan_cartesian(ex.world, q, Tg, step=0.002, **ex._kw(**free))
        tr = _slow(ex, path, 0.03)
        bk.execute(tr)
        ex.robot_time += tr.duration

    # A canceled descent or a manual jog leaves the measured surface valid, but
    # the current fingertips may already be at the table. Recover vertically
    # only within the original contact column, on a new operator request.
    hover_z = ref["z_surf"] + ref["hover"]
    floor_z = ref["z_surf"] - .035
    tip = ex.world.fk(ex.q())
    if (np.linalg.norm(tip[:2, 3] - ref["xy"]) > .003 or -tip[2, 2] < np.cos(np.radians(2))
            or not floor_z - .002 <= tip[2, 3] <= hover_z + .003):
        raise CalibError("the fingertips have moved outside the measured touch-off path. Press Approach "
                         "to measure the surface again.")
    if tip[2, 3] < hover_z - .002:
        log("returning vertically to the measured hover before restarting Auto touch")
        rise(hover_z - tip[2, 3])
    bk.annotate("Touch-off", "lowering the fingertips until they touch")
    hit = descend(floor_z, 0.005)
    if hit is None:
        rise(ref["hover"] + 0.035)
        raise CalibError("no contact within 35 mm below the expected surface - nothing was changed. "
                         "Check the camera calibration (step 4) or use the manual jog.")
    rise(0.003)
    hit2 = descend(max(floor_z, ex.world.fk(ex.q())[2, 3] - .007), .001)
    if hit2 is None:
        rise(0.05)
        raise CalibError("the first contact was not confirmed by the slow second touch (force noise, or something "
                         "soft under the fingertips) - nothing was changed. Try again or use the manual jog.")
    res = touch_result(ex, ref, hit2)
    res["coarse_fine_mm"] = float((ex.ur.fk_flange(hit2)[2, 3] - ex.ur.fk_flange(hit)[2, 3]) * 1000)
    q_c = hit2
    rise(0.06)
    if abs(res["coarse_fine_mm"]) > 1.5:
        raise CalibError(f"the fast and the slow touch disagree by {res['coarse_fine_mm']:+.1f} mm (force noise?) - "
                         f"nothing was changed. Try again or use the manual jog.")
    log(f"touch-off: contact at flange z = {ex.ur.fk_flange(q_c)[2, 3] * 1000:.1f} mm -> gripper length "
        f"{res['length'] * 1000:.1f} mm (nominal {res['nominal'] * 1000:.1f} mm, trim {res['trim'] * 1000:+.1f} mm)")
    return res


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
        # 38 cm apart: leaves ~11 cm of empty table in between, which is where blocks get knocked over
        "build": {"center": [float(v) for v in c + tang * 0.19], "yaw_deg": yaw, "size": ws["build"]["size"]},
        "supply": {"center": [float(v) for v in c - tang * 0.19], "yaw_deg": yaw, "size": ws["supply"]["size"]},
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
