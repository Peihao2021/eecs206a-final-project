"""One-time robot calibration, all driven from the web UI:

  1. hand-eye   T_flange_camera from an ArUco/AprilTag lying on the table.  Fully automatic:
                  a. the robot wiggles its wrist to get a rough estimate,
                  b. visits ~14 view points on a spherical cap around the tag (several distances) and
                     solves AX = XB (OpenCV) + a reprojection refinement,
                  c. checks the tag size against the robot's own motion (a wrong size shows up as a
                     scale conflict between the camera and the arm),
                  d. "spin check": looks straight down at the tag from the working distances with the
                     camera turned to four headings.  Any lateral error left in the result makes the
                     tag centre appear to move on a circle - its centre is the truth - so the error
                     is measured and removed exactly for the poses the robot later works in,
                  e. compares the depth image with the tag geometry -> depth scale correction.
  2. table      plane of the table from the depth image (in base_link).
  3. touch-off  true flange->fingertip length: lower the fingertips until they touch the table
                (automatic with the wrist force sensor, or by jogging).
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


def observe_tag(frame: Frame, size: float | None, want: dict | None = None) -> dict | None:
    """Detect the calibration tag in a frame -> {'dict','id','corners','size','T_cam_tag','err'}."""
    tags = find_tags(frame.color, [want["dict"]] if want else None)
    if want:
        tags = [t for t in tags if t["id"] == want["id"]]
    if not tags:
        return None
    t = tags[0]
    C3, n = tag_plane_from_depth(t["corners"], frame.depth, frame.K)
    sd = _mean_side(C3)
    s = size or sd
    if s is None:
        return None
    T, err = tag_pose(t["corners"], s, frame.K, frame.dist, n)
    t.update(size=float(s), T_cam_tag=T, err=err, normal=n, K=frame.K, size_depth=sd, depth_corners=C3,
             depth_dist=None if C3 is None else float(np.linalg.norm(C3.mean(0))))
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


def _probe_handeye(samples, size):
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
    if best is None or not np.isfinite(best[0]) or best[0] > 3.0:
        raise CalibError("the initial tag views disagree; centre the marker and keep the entire square visible")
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


def _log_view(log, prefix, label, errors, count, kept):
    # Match refine_handeye's per-coordinate RMS, but show all four corners, even rejected ones.
    rms = np.sqrt(np.mean(errors ** 2) / 2)
    corners = ", ".join(f"{e:.2f}" for e in errors)
    log(f"{prefix} {label}: {'KEEP' if kept else 'DROP'} rms_xy={rms:.2f}px "
        f"corners_px=[{corners}] inliers={count}/4")


def _fit_views(X, B, samples, size, K, *, log=print, stage="initial"):
    """Fit the stationary square across viewpoints, masking independently occluded corner observations."""
    keep = np.ones((len(samples), 4), bool)
    ceilings = (float("inf"), 8.0, 5.0, 3.0, 2.5)
    required = max(8, len(samples) // 2)
    for iteration, ceiling in enumerate(ceilings, 1):
        errors = _corner_errors(X, B, samples, size, K)
        typical = np.median(errors)
        deviation = np.median(np.abs(errors - typical))
        threshold = min(ceiling, max(1.5, typical + 3.0 * 1.4826 * deviation))
        valid = errors <= threshold
        counts = valid.sum(axis=1)
        valid[counts < 3] = False
        kept = np.count_nonzero(valid.any(axis=1))
        prefix = f"[fit {stage} {iteration}/{len(ceilings)}]"
        for i, (sample, err, count) in enumerate(zip(samples, errors, counts), 1):
            _log_view(log, prefix, sample.get("label", f"sample {i}"), err, count, count >= 3)
        log(f"{prefix} kept={kept}/{len(samples)} required={required} threshold={threshold:.3f}px "
            f"median={typical:.3f}px size={size * 1000:.1f}mm")
        if kept < required:
            raise CalibError(f"too few consistent tag views {prefix} ({kept}/{len(samples)}, need {required}); "
                             "clear the marker corners and repeat calibration")
        keep = valid
        X, B, rms, _, _ = refine_handeye(X, B, [s["T_bf"] for s in samples], [s["corners"] for s in samples],
                                         size, K, corner_mask=keep)
    return X, B, rms, keep


def _tag_centres(sample, valid, size):
    """Independent metric tag centre and raw depth at its centre from observed diagonals.

    Each ray intersects the plane measured inside the marker. A visible pair of
    opposite corners has known metric separation, so their midpoint yields range
    even when a neighbouring part hides the fourth corner. No hand-eye estimate
    enters this range or subsequent 3-D spread check.
    """
    points = sample.get("depth_corners")
    if points is None:
        return (sample["T_cam_tag"][:3, 3], None) if all(valid) else (None, None)
    true, raw = [], []
    for i, j in ((0, 2), (1, 3)):
        if valid[i] and valid[j]:
            mid = (points[i] + points[j]) / 2
            span = np.linalg.norm(points[i] - points[j])
            if span > size * 0.8:
                true.append(mid * (size * np.sqrt(2) / span))
                raw.append(mid)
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


def spin_correction(T_bc: list[np.ndarray], p_cam: list[np.ndarray]):
    """Lateral refinement of the hand-eye result from views of ONE static point (the tag centre).

    T_bc[k]: camera pose in base_link according to the current estimate, p_cam[k]: the point measured
    in that camera frame.  If the true mount is X_est * E with a small E = (tx, ty, rx, ry) - a lateral
    shift and a tilt of the optical axis - the point reconstructs to  p = p_est_k + R_k (t + w x p_cam_k)
    for every view.  Solve the linear least squares for E and p.
    Returns (E 4x4, p (3,), rms_before [m], rms_after [m]) - rms of the lateral scatter of the point."""
    rows, rhs = [], []
    reg = 1e-3                                     # tiny preference for a shift over a tilt (one distance only)
    for T, pc_ in zip(T_bc, p_cam):
        R = T[:3, :3]
        M = np.array([[1, 0, 0, pc_[2]], [0, 1, -pc_[2], 0], [0, 0, pc_[1], -pc_[0]]], float)
        rows.append(np.hstack([R @ M, -np.eye(3)]))
        rhs.append(-(R @ pc_ + T[:3, 3]))
    A = np.vstack(rows + [np.hstack([np.zeros((2, 2)), reg * np.eye(2), np.zeros((2, 3))])])
    y = np.concatenate(rhs + [np.zeros(2)])
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    th, p = sol[:4], sol[4:]
    E = g.make_T(g.rotvec_to_R(np.array([th[2], th[3], 0.0])), [th[0], th[1], 0.0])
    est0 = np.array([T[:3, :3] @ pc_ + T[:3, 3] for T, pc_ in zip(T_bc, p_cam)])
    est1 = np.array([(T @ E)[:3, :3] @ pc_ + (T @ E)[:3, 3] for T, pc_ in zip(T_bc, p_cam)])
    zc = np.mean([T[:3, 2] for T in T_bc], axis=0)                 # mean viewing direction
    zc /= np.linalg.norm(zc)

    def lateral(est):
        d = est - est.mean(0)
        d = d - np.outer(d @ zc, zc)                               # range noise along the view axis does not count
        return float(np.sqrt(np.mean(np.sum(d ** 2, axis=1))))

    return E, est1.mean(0), lateral(est0), lateral(est1)


def fit_depth(z_meas: np.ndarray, z_true: np.ndarray) -> tuple[tuple[float, float] | None, dict]:
    """Depth correction  z_true = k1 z + k2 z^2  from (measured, true) distance pairs.

    A stereo camera that lost its factory calibration is off by a scale and/or by a disparity
    offset (error growing with z^2); both are covered.  Returns (None, info) if the depth is fine."""
    z_meas, z_true = np.asarray(z_meas, float), np.asarray(z_true, float)
    info = {"n": int(len(z_meas))}
    if len(z_meas) < 6:
        return None, info
    ratio = z_meas / z_true
    info["ratio_median"] = float(np.median(ratio))
    info["ratio_spread"] = float(np.std(ratio))
    keep = np.abs(ratio - np.median(ratio)) < max(3 * np.std(ratio), 0.004)
    zm, zt = z_meas[keep], z_true[keep]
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
    info.update(k1=fit[0], k2=fit[1], residual_mm=res * 1000,
                error_at_40cm_mm=float((0.4 - (fit[0] * 0.4 + fit[1] * 0.16)) * 1000))
    if abs(info["error_at_40cm_mm"]) < 4.0:                        # < 1 %: what a healthy camera does; the
        return None, info                                          # touch-off absorbs it. Leave the depth alone.
    return fit, info


# ----------------------------------------------------------------------------- the procedure
def run_handeye(ex, log=print, tag_size: float | None = None, n_views: int = 14, progress=None,
                spin: bool = True) -> dict:
    """``ex`` is an Executor bound to the (real or simulated) robot standing at a pose where the
    camera sees the tag.  Returns the calibration result; the caller stores it."""
    bk, ur, cfg = ex.bk, ex.ur, ex.cfg
    progress = progress or (lambda **k: None)
    settle = max(cfg["motion"]["settle"], 0.5)
    q0 = ex.q()
    raw_before = bk.raw_depth
    bk.raw_depth = True                              # the depth correction is one of the things we measure
    try:
        return _run_handeye(ex, bk, ur, cfg, log, tag_size, n_views, progress, spin, settle, q0)
    finally:
        bk.raw_depth = raw_before


def _run_handeye(ex, bk, ur, cfg, log, tag_size, n_views, progress, spin, settle, q0) -> dict:
    bk.wait(settle)
    first = observe_tag(bk.capture(), tag_size)
    if first is None:
        raise CalibError("no ArUco / AprilTag marker with valid depth is visible. Put a tag flat on the table "
                         "under the camera (20-45 cm away) and try again.")
    want = {"dict": first["dict"], "id": first["id"]}
    size = first["size"]
    size_depth = first.get("size_depth")
    log(f"tag {first['dict']} id {first['id']}, side {size * 1000:.1f} mm "
        f"({'given' if tag_size else 'measured from depth'}), {first['T_cam_tag'][2, 3] * 100:.0f} cm from the camera"
        + (f"; the depth camera sees it as {size_depth * 1000:.1f} mm" if tag_size and size_depth else ""))
    samples: list[dict] = []
    total = 8 + n_views + (6 if spin else 0)

    def grab(tag: str, kind: str = "cap") -> bool:
        bk.wait(settle)
        f = bk.capture()
        ob = observe_tag(f, size, want)
        if ob is None:
            log(f"  {tag}: tag not visible - skipped")
            return False
        ob["T_bf"] = ur.fk_flange(f.q)
        ob["q"] = f.q
        ob["kind"] = kind
        ob["label"] = tag
        samples.append(ob)
        bk.show_debug(draw_tag(f.color, ob), 1.0)
        return True

    def goto(T_flange: np.ndarray, tag: str) -> bool:
        try:
            # always the IK solution nearest to the START pose: the wrist cannot wind up the camera cable
            q = ex._ik_free(T_flange @ cfg.T_flange_tcp, q0, clearance=0.02, finger_clearance=0.02)
            if abs(q[5] - q0[5]) > np.radians(140):
                log(f"  {tag}: would turn the wrist {np.degrees(abs(q[5] - q0[5])):.0f} deg from the start pose - skipped")
                return False
            ex.move_joint(q, tag, clearance=0.02, finger_clearance=0.02)
            return True
        except P.PlanError as e:
            log(f"  {tag}: unreachable ({e}) - skipped")
            return False

    grab("start", "probe")
    # --- stage 1: small wrist rotations about the flange -> rough X without knowing the camera mount
    T_f0 = ur.fk_flange(q0)
    probes = [((0, 0, 1), 22), ((0, 0, 1), -22), ((1, 0, 0), 9), ((1, 0, 0), -9), ((0, 1, 0), 9), ((0, 1, 0), -9),
              ((1, 1, 0), 8), ((1, -1, 0), -8)]
    for k, (ax, deg) in enumerate(probes):
        bk.check_stop()
        progress(stage="probe", done=k, total=total)
        ax = np.array(ax, float) / np.linalg.norm(ax)
        if goto(T_f0 @ g.make_T(g.rotvec_to_R(ax * np.radians(deg))), f"probe {k + 1}"):
            grab(f"probe {k + 1}", "probe")
    if len(samples) < 5:
        raise CalibError("the tag left the image during the first wrist motions - centre it under the camera")
    X, B, probe_error = _probe_handeye(samples, size)
    log(f"rough hand-eye from {len(samples)} views (corner reprojection {probe_error:.2f} px)")

    # --- stage 2: well-spread views on a spherical cap around the tag, at several distances
    tagp = pc.Plane.from_frame(B)
    if tagp.n[2] < 0:
        tagp = pc.Plane(-tagp.n, -tagp.d)
    ex.table = ex.table_build = None
    ex.world.set_table(tagp.n, tagp.d)             # keep clear of the (roughly known) table while moving
    cam0 = T_f0 @ X
    r = float(np.clip(np.linalg.norm(cam0[:3, 3] - B[:3, 3]), 0.32, 0.44))
    up = B[:3, 2] if B[2, 2] > 0 else -B[:3, 2]
    e1 = cam0[:3, 0] - up * (cam0[:3, 0] @ up)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    for k in range(n_views):
        bk.check_stop()
        progress(stage="views", done=len(probes) + k, total=total)
        polar = np.radians([14.0, 27.0, 21.0][k % 3])
        az = 2 * np.pi * k / n_views + 0.3
        roll = np.radians([0.0, 25.0, -25.0, 45.0, -45.0][k % 5])
        rk = r * [1.0, 0.84, 1.14, 0.92][k % 4]                  # distance variety: makes scale observable
        dvec = np.sin(polar) * (np.cos(az) * e1 + np.sin(az) * e2) + np.cos(polar) * up
        z_c = -dvec
        x_c = e1 - z_c * (e1 @ z_c)
        x_c /= np.linalg.norm(x_c)
        Rc = np.column_stack([x_c, np.cross(z_c, x_c), z_c]) @ g.rot_z(roll)
        T_cam = g.make_T(Rc, B[:3, 3] + rk * dvec)
        if goto(T_cam @ g.inv_T(X), f"view {k + 1}/{n_views}"):
            grab(f"view {k + 1}/{n_views}")
    if len(samples) < 10:
        raise CalibError(f"only {len(samples)} usable views - make sure the tag stays visible and the arm has room")

    K = samples[0]["K"]
    X, B, rms, mask = _fit_views(X, B, samples, size, K, log=log)

    # --- is the tag really that big?  The arm's own motion is the ruler.
    size_given = size
    _, _, rms_s, scale, sig = refine_handeye(X, B, [s["T_bf"] for s in samples], [s["corners"] for s in samples],
                                            size, K, True, mask)
    size_motion = size * scale
    scale_used = False
    log(f"tag size check: {'entered' if tag_size else 'depth says'} {size * 1000:.1f} mm, the robot's own motion says "
        f"{size_motion * 1000:.1f} +- {sig * size * 1000:.1f} mm")
    if sig < 0.008 and abs(scale - 1) > max(0.02, 4 * sig) and rms_s < 0.8 * rms:
        scale_used = True
        size = size_motion
        log(f"WARNING: the tag is {size * 1000:.1f} mm, not {size_given * 1000:.1f} mm, judging from how the image changes when "
            f"the arm moves by a known amount (reprojection {rms:.2f} -> {rms_s:.2f} px). Using {size * 1000:.1f} mm. "
            f"Measure the black square with a ruler to be sure.")
        for s_ in samples:
            s_["T_cam_tag"], s_["err"] = tag_pose(s_["corners"], size, K, None, s_.get("normal"))
            s_["size"] = size
        X, B, rms, mask = _fit_views(X, B, samples, size, K, log=log, stage="rescaled")
    good, depth_pairs, devs = [], [], []
    for s, valid in zip(samples, mask):
        centre, raw = _tag_centres(s, valid, size)
        if centre is None:
            continue
        good.append(s)
        camera = s["T_bf"] @ X
        devs.append(np.linalg.norm(camera[:3, :3] @ centre + camera[:3, 3] - B[:3, 3]))
        if raw is not None:
            depth_pairs.append((np.linalg.norm(raw), np.linalg.norm(centre)))
    if len(good) < 6 or len(depth_pairs) < 6 or sum(s["kind"] == "cap" for s in good) < 4:
        raise CalibError("too few observed tag diagonals to verify range; move blocks clear of the marker")
    devs = np.asarray(devs)
    spread_mm = float(np.sqrt(np.mean(devs ** 2)) * 1000)
    log(f"hand-eye: {int(mask.any(axis=1).sum())} views, {int(mask.sum())}/{mask.size} corners, "
        f"reprojection RMS {rms:.2f} px, tag position spread {spread_mm:.2f} mm, "
        f"camera at {np.round(X[:3, 3] * 1000, 1)} mm in the flange frame")
    if not np.isfinite(rms + spread_mm) or rms > 1.5 or spread_mm > 2.5:
        raise CalibError("tag views failed the final accuracy check; clear the marker and repeat calibration")

    # --- stage 3: spin check at the working distances
    # Straight down at the tag with the camera turned -90 / 0 / +90 deg (the wrist stays within a quarter
    # turn of the start pose), at two heights that bracket the scan and close-up distances.
    lateral = None
    if spin:
        up = B[:3, 2] if B[2, 2] > 0 else -B[:3, 2]
        cam0 = T_f0 @ X
        e1 = cam0[:3, 0] - up * (cam0[:3, 0] @ up)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(up, e1)
        h1 = float(np.clip(2.0 * size, 0.27, 0.36))
        n0 = len(samples)
        k = 0
        for h, order in ((h1, (-1, 0, 1)), (h1 + 0.13, (1, 0, -1))):
            for j in order:
                bk.check_stop()
                progress(stage="spin", done=len(probes) + n_views + k, total=total)
                k += 1
                phi = j * np.pi / 2
                x_c = np.cos(phi) * e1 + np.sin(phi) * e2
                Rc = np.column_stack([x_c, np.cross(-up, x_c), -up])
                T_cam = g.make_T(Rc, B[:3, 3] + h * up)
                if goto(T_cam @ g.inv_T(X), f"spin {k}/6"):
                    grab(f"spin {k}/6", "spin")
        sp, centres = [], []
        for s in samples[n0:]:
            errors = _corner_errors(X, B, [s], size, K)[0]
            valid = errors <= 2.5
            centre, raw = _tag_centres(s, valid, size)
            accepted = valid.sum() >= 3 and centre is not None
            _log_view(log, "[spin]", s["label"], errors, valid.sum(), accepted)
            if accepted:
                sp.append(s)
                centres.append(centre)
                if raw is not None:
                    depth_pairs.append((np.linalg.norm(raw), np.linalg.norm(centre)))
        log(f"[spin] kept={len(sp)}/{len(samples) - n0} threshold=2.500px")
        heads = {int(round(np.degrees(np.arctan2((s_["T_bf"] @ X)[:3, 0] @ e2, (s_["T_bf"] @ X)[:3, 0] @ e1)) / 90.0)) % 4 for s_ in sp}
        if len(sp) >= 3 and len(heads) >= 2:
            E, p_tag, before, after = spin_correction([s_["T_bf"] @ X for s_ in sp], centres)
            sh, tilt = np.linalg.norm(E[:2, 3]) * 1000, np.degrees(np.linalg.norm(g.R_to_rotvec(E[:3, :3])))
            if sh < 25.0 and tilt < 3.0:
                X = X @ E
                B = B.copy()
                B[:3, 3] = p_tag
                lateral = {"before_mm": before * 1000, "after_mm": after * 1000, "shift_mm": float(sh), "tilt_deg": float(tilt),
                           "views": len(sp), "headings": len(heads)}
                log(f"spin check ({len(sp)} views straight down, {len(heads)} headings): the tag centre wandered "
                    f"{before * 1000:.2f} mm -> {after * 1000:.2f} mm after a {sh:.1f} mm / {tilt:.2f} deg correction")
                if after > 0.0015:
                    raise CalibError("spin views disagree by more than 1.5 mm; check the camera mount and repeat calibration")
            else:
                log(f"WARNING: spin check wants an implausible correction ({sh:.0f} mm / {tilt:.1f} deg) - ignored")
        else:
            log("spin check skipped (the arm could not reach enough headings above the tag) - the result is still "
                "usable; for the best accuracy put the tag where the arm can turn above it and calibrate again")

    # --- depth vs. tag geometry
    pairs = np.asarray(depth_pairs).reshape(-1, 2)
    z_meas, z_true = pairs.T
    dfit, dinfo = fit_depth(z_meas, z_true)
    if dinfo.get("ratio_median") is not None:
        log(f"depth check over {dinfo['n']} views ({z_true.min() * 100:.0f}-{z_true.max() * 100:.0f} cm): the depth image reads "
            f"{(dinfo['ratio_median'] - 1) * 100:+.1f} % vs. the tag geometry"
            + (f" -> correcting it (k1 {dfit[0]:.4f}, k2 {dfit[1]:+.4f}; that was {dinfo['error_at_40cm_mm']:+.1f} mm at 40 cm)"
               if dfit else " - fine, no correction needed"))
    res = {
        "X": X, "B": B, "rms_px": rms, "spread_mm": spread_mm, "views": len(good),
        "tag": {"dict": want["dict"], "id": want["id"], "size": size, "size_given": size_given,
                "size_motion": size_motion, "size_sigma": sig * size_given, "size_depth": size_depth,
                "scale_used": scale_used},
        "table_z": float(B[2, 3]), "depth_ratio": dinfo.get("ratio_median"), "depth_fit": dfit, "depth_info": dinfo,
        "lateral": lateral, "K": K, "tilt_deg": float(np.degrees(np.arccos(np.clip(abs(B[2, 2]), 0, 1)))),
        "samples": samples,
    }
    try:
        ex.move_joint(q0, "back to start", clearance=0.02, finger_clearance=0.02)
    except P.PlanError:
        pass
    # Validate a fresh, independent tabletop observation using the proposed
    # transform and depth correction before the server can persist either.
    bk.settle_for_camera(settle)
    frame = bk.capture()
    corrected = frame.depth if dfit is None else dfit[0] * frame.depth + dfit[1] * frame.depth**2
    points, _ = pc.deproject(corrected, frame.K)
    camera = ur.fk_flange(frame.q) @ X
    base_points = points @ camera[:3, :3].T + camera[:3, 3]
    near_tag = (points[:, 2] > 0.22) & (np.linalg.norm(base_points[:, :2] - B[:2, 3], axis=1) < size * 1.3)
    plane = pc.fit_table(base_points[near_tag], z_guess=B[2, 3])
    if plane is None or abs(plane.z_at(B[:2, 3]) - B[2, 3]) > 0.004:
        raise CalibError("the observed table and tag disagree in height; clear and flatten the marker before repeating calibration")
    res.update(table_plane=plane, table_camera=camera, image_shape=frame.color.shape[:2])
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
    return {"xy": [float(xy[0]), float(xy[1])], "z_surf": z_surf, "hover": hover}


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
        raise CalibError("no wrist force signal (is /force_torque_sensor_broadcaster/wrench published?) - "
                         "use the manual jog buttons instead")
    ref = ref or touch_prepare(ex, xy, log)
    free = dict(clearance=-1.0, finger_clearance=-1.0)       # we are deliberately going to touch the table

    def descend(depth: float, speed: float):
        q = ex.q()
        Tg = ex.world.fk(q)
        Tg[2, 3] -= depth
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

    bk.annotate("Touch-off", "lowering the fingertips until they touch")
    hit = descend(ref["hover"] + 0.035, 0.005)
    if hit is None:
        rise(ref["hover"] + 0.035)
        raise CalibError("no contact within 35 mm below the expected surface - nothing was changed. "
                         "Check the camera calibration (step 4) or use the manual jog.")
    rise(0.003)
    hit2 = descend(0.007, 0.001)                             # the slow second touch is the measurement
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
