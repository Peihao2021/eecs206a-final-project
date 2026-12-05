"""Block detection from one wrist RGB-D frame (classical, no learning).

Pipeline:  depth -> 3D points in base_link -> robust table plane -> orthographic height map
(1 mm cells) -> one height layer per resting orientation (upright 50 mm / side 25 mm / flat 10 mm)
-> connected components -> PCA rectangle fit -> metric size check -> block pose.

Working in a metric top-down height map makes the footprint tests independent of perspective and
of the table colour (white PLA on a light desk has almost no RGB contrast, but 10 mm of height
is easy for a depth camera at 40 cm).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import geometry as g
from .config import Config

COLORS = {"upright": (255, 90, 60), "side": (60, 200, 90), "flat": (70, 140, 255)}   # RGB


@dataclass
class Detection:
    orient: str
    xy: np.ndarray                 # centre on the table, base_link
    yaw: float                     # heading of the long footprint edge
    height: float                  # measured top height above the table
    size: tuple[float, float]      # measured (long, short) footprint
    score: float
    T: np.ndarray = field(default_factory=lambda: np.eye(4))   # block pose in base_link

    def to_json(self) -> dict:
        return {"orient": self.orient, "x": float(self.xy[0]), "y": float(self.xy[1]), "yaw": float(self.yaw),
                "height": float(self.height), "size": [float(self.size[0]), float(self.size[1])],
                "score": float(self.score)}


@dataclass
class Plane:
    n: np.ndarray                  # unit normal (pointing up)
    d: float                       # n . p + d = 0

    def height(self, p: np.ndarray) -> np.ndarray:
        return p @ self.n + self.d

    def z_at(self, xy) -> float:
        return float(-(self.d + self.n[0] * xy[0] + self.n[1] * xy[1]) / self.n[2])


def deproject(depth: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Depth image -> (N, 3) points in the camera optical frame + their pixel indices (N, 2)[v, u]."""
    v, u = np.nonzero(depth > 0)
    z = depth[v, u].astype(np.float64)
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    return np.column_stack([x, y, z]), np.column_stack([v, u])


def fit_table(P: np.ndarray, z_guess: float | None = None, band: float = 0.006) -> Plane | None:
    """Robust plane fit: dominant height (histogram mode) then trimmed least squares."""
    if len(P) < 500:
        return None
    z = P[:, 2]
    if z_guess is not None:
        sel = np.abs(z - z_guess) < 0.08
        if sel.sum() > 500:
            z = z[sel]
    lo, hi = np.percentile(z, [1, 99])
    hist, edges = np.histogram(z, bins=max(int((hi - lo) / 0.002), 8), range=(lo, hi + 1e-6))
    k = int(np.argmax(hist))
    z0 = (edges[k] + edges[k + 1]) / 2
    sel = np.abs(P[:, 2] - z0) < 0.012
    plane = None
    for it in range(4):
        Q = P[sel]
        if len(Q) < 300:
            return plane
        A = np.column_stack([Q[:, 0], Q[:, 1], np.ones(len(Q))])
        coef, *_ = np.linalg.lstsq(A, Q[:, 2], rcond=None)
        n = np.array([-coef[0], -coef[1], 1.0])
        s = np.linalg.norm(n)
        plane = Plane(n / s, -coef[2] / s)
        sel = np.abs(plane.height(P)) < band
    return plane


def _pca_rect(pts: np.ndarray) -> tuple[np.ndarray, float, float, float]:
    """(centre, yaw, long, short) of the oriented rectangle around 2D points (robust to stray cells)."""
    c = pts.mean(0)
    X = pts - c
    w, V = np.linalg.eigh(X.T @ X / len(X))
    ax = V[:, 1]                                   # principal axis
    a = X @ ax
    b = X @ np.array([-ax[1], ax[0]])
    lo_a, hi_a = np.percentile(a, [1.5, 98.5])
    lo_b, hi_b = np.percentile(b, [1.5, 98.5])
    # re-centre on the box (robust against a few missing cells on one side)
    c = c + ax * (lo_a + hi_a) / 2 + np.array([-ax[1], ax[0]]) * (lo_b + hi_b) / 2
    return c, float(np.arctan2(ax[1], ax[0])), float(hi_a - lo_a), float(hi_b - lo_b)


def detect_blocks(frame, T_base_cam: np.ndarray, cfg: Config, roi: np.ndarray | None = None,
                  orients=("upright", "side", "flat"), table: Plane | None = None,
                  ) -> tuple[list[Detection], np.ndarray, Plane | None, dict]:
    """Returns (detections, debug RGB image, table plane, info)."""
    pc = cfg["perception"]
    dims = cfg.dims
    cell = pc["cell"]
    info: dict = {"warnings": []}
    debug = frame.color.copy()
    Pc, pix = deproject(frame.depth, frame.K)
    if len(Pc) < 1000:
        info["warnings"].append("almost no valid depth pixels")
        return [], debug, table, info
    P = Pc @ T_base_cam[:3, :3].T + T_base_cam[:3, 3]

    if roi is None:
        lo, hi = np.percentile(P[:, :2], 1, axis=0), np.percentile(P[:, :2], 99, axis=0)
        roi = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    roi = np.asarray(roi, float)
    x0, y0 = roi.min(0) - 0.01
    x1, y1 = roi.max(0) + 0.01
    inbox = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)

    if table is None:
        table = fit_table(P[inbox] if inbox.sum() > 2000 else P, z_guess=cfg.table_z)
    if table is None:
        info["warnings"].append("could not find the table plane")
        return [], debug, None, info
    info["table_z"] = table.z_at(roi.mean(0))
    info["table_tilt_deg"] = float(np.degrees(np.arccos(np.clip(table.n[2], -1, 1))))

    h = table.height(P)
    sel = inbox & (h > -0.01) & (h < dims[0] + 0.03)
    Ps, hs = P[sel], h[sel]
    W, H = int(np.ceil((x1 - x0) / cell)), int(np.ceil((y1 - y0) / cell))
    ix = np.clip(((Ps[:, 0] - x0) / cell).astype(int), 0, W - 1)
    iy = np.clip(((Ps[:, 1] - y0) / cell).astype(int), 0, H - 1)
    hmap = np.full((H, W), -1.0, np.float32)
    np.maximum.at(hmap, (iy, ix), hs.astype(np.float32))
    seen = hmap > -0.5
    # fill pin holes (cells that received no depth sample) with the local max
    filled = cv2.dilate(hmap, np.ones((3, 3), np.uint8))
    hmap = np.where(seen, hmap, filled)
    # depth speckle is the enemy of the 10 mm "flat" layer: a 5 mm median keeps edges, kills speckle
    hmap = cv2.medianBlur(hmap, 5)
    # only cells inside the ROI polygon
    roi_px = np.round((roi - [x0, y0]) / cell).astype(np.int32)
    roi_mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(roi_mask, [roi_px], 1)

    dets: list[Detection] = []
    taken = np.zeros((H, W), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    for orient in ("upright", "side", "flat"):
        if orient not in orients:
            continue
        Hh = g.block_height(orient, dims)
        long_e, short_e = g.block_footprint(orient, dims)
        tol = min(pc["h_tol"], Hh * 0.48)
        mask = ((np.abs(hmap - Hh) < tol) & (roi_mask > 0) & (taken == 0)).astype(np.uint8)
        k = max(int(round(0.001 / cell)), 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2 * k + 1, 2 * k + 1), np.uint8))    # speckle first
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2 * k + 1, 2 * k + 1), np.uint8))   # then pin holes
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        A_exp = long_e * short_e / cell**2
        for ci in range(1, n):
            area = stats[ci, cv2.CC_STAT_AREA]
            if area < pc["min_fill"] * A_exp:
                continue
            comp = lab == ci
            pts = np.column_stack([xx[comp], yy[comp]]).astype(np.float64) * cell + [x0 + cell / 2, y0 + cell / 2]
            c, yaw, le, se = _pca_rect(pts)
            ok_size = (abs(le - long_e) < max(0.30 * long_e, 0.006)) and (abs(se - short_e) < max(0.40 * short_e, 0.005))
            solid = area * cell**2 / max(le * se, 1e-9)          # a block top is a filled rectangle
            if solid < 0.70:
                continue
            if area > pc["max_fill"] * A_exp or not ok_size:
                if area > 0.8 * A_exp:
                    info["warnings"].append(
                        f"blob at ({c[0]:.3f}, {c[1]:.3f}) looks like {orient} blocks touching each other "
                        f"({le * 1000:.0f} x {se * 1000:.0f} mm) - spread the blocks apart")
                continue
            hh = float(np.median(hmap[comp]))
            score = float(np.clip(1.0 - abs(le - long_e) / long_e - abs(se - short_e) / short_e - abs(hh - Hh) / Hh, 0, 1))
            T = g.block_pose(orient, yaw, c, table.z_at(c), dims)
            dets.append(Detection(orient, c, yaw, hh, (le, se), score, T))
            # lower layers must not re-detect the skirt of this block
            grow = max(int(round(0.004 / cell)), 1)
            taken |= cv2.dilate(comp.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))

    info["hmap_shape"] = [int(H), int(W)]
    debug = draw_detections(debug, dets, T_base_cam, frame.K, cfg, table)
    return dets, debug, table, info


def project(Pb: np.ndarray, T_base_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """base_link points (N, 3) -> pixels (N, 2)."""
    Tcb = g.inv_T(T_base_cam)
    Pc = Pb @ Tcb[:3, :3].T + Tcb[:3, 3]
    z = np.maximum(Pc[:, 2], 1e-6)
    return np.column_stack([K[0, 0] * Pc[:, 0] / z + K[0, 2], K[1, 1] * Pc[:, 1] / z + K[1, 2]])


def draw_detections(img: np.ndarray, dets: list[Detection], T_base_cam, K, cfg: Config, table: Plane | None) -> np.ndarray:
    out = img.copy()
    dims = cfg.dims
    for i, dt in enumerate(dets):
        le, se = g.block_footprint(dt.orient, dims)
        Hh = g.block_height(dt.orient, dims)
        z = (table.z_at(dt.xy) if table is not None else cfg.table_z) + Hh
        c, s = np.cos(dt.yaw), np.sin(dt.yaw)
        corners = [dt.xy + np.array([c * a * le / 2 - s * b * se / 2, s * a * le / 2 + c * b * se / 2])
                   for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
        px = project(np.array([[p[0], p[1], z] for p in corners]), T_base_cam, K)
        col = COLORS[dt.orient]
        cv2.polylines(out, [np.round(px).astype(np.int32)], True, col, 2, cv2.LINE_AA)
        ctr = np.round(px.mean(0)).astype(int)
        cv2.putText(out, str(i), (int(ctr[0]) + 6, int(ctr[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, str(i), (int(ctr[0]) + 6, int(ctr[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return out


def draw_polygon(img: np.ndarray, poly_xy: np.ndarray, z: float, T_base_cam, K, color, thickness: int = 2,
                 label: str | None = None) -> np.ndarray:
    """Overlay a table-plane polygon (base_link xy) on a camera image (in place)."""
    P = np.column_stack([poly_xy, np.full(len(poly_xy), z)])
    Tcb = g.inv_T(T_base_cam)
    Pc = P @ Tcb[:3, :3].T + Tcb[:3, 3]
    if np.any(Pc[:, 2] < 0.05):
        return img
    px = np.round(project(P, T_base_cam, K)).astype(np.int32)
    cv2.polylines(img, [px], True, color, thickness, cv2.LINE_AA)
    if label:
        p = px[np.argmin(px[:, 1])]
        cv2.putText(img, label, (int(p[0]), int(p[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (int(p[0]), int(p[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return img


def measure_structure(frame, T_base_cam: np.ndarray, cfg: Config, T_base_build: np.ndarray, blocks_mm: list,
                      table: Plane | None = None) -> dict:
    """Compare the measured top-height map of the build area with the expected one.

    ``blocks_mm`` = [(lo(3), hi(3))] axis-aligned boxes in the build frame [mm] that should be present.
    For every block returns the fraction of its visible top face found at the right height and the
    mean height error; used to verify a placement.
    """
    Pc, _ = deproject(frame.depth, frame.K)
    out = {"blocks": [], "ok": False}
    if len(Pc) < 1000 or not blocks_mm:
        return out
    P = Pc @ T_base_cam[:3, :3].T + T_base_cam[:3, 3]
    Tbb = g.inv_T(T_base_build)
    Q = (P @ Tbb[:3, :3].T + Tbb[:3, 3]) * 1000.0           # build frame, mm
    size = np.array(cfg["workspace"]["build"]["size"]) * 1000.0
    sel = (np.abs(Q[:, 0]) < size[0] / 2 + 20) & (np.abs(Q[:, 1]) < size[1] / 2 + 20) & (Q[:, 2] > -8) & (Q[:, 2] < 200)
    Q = Q[sel]
    if len(Q) < 500:
        return out
    W, H = int(size[0]) + 40, int(size[1]) + 40
    ix = np.clip((Q[:, 0] + W / 2).astype(int), 0, W - 1)
    iy = np.clip((Q[:, 1] + H / 2).astype(int), 0, H - 1)
    hmap = np.full((H, W), -100.0, np.float32)
    np.maximum.at(hmap, (iy, ix), Q[:, 2].astype(np.float32))
    seen = hmap > -50
    # expected top height per cell
    exp = np.zeros((H, W), np.float32)
    owner = -np.ones((H, W), int)
    for bi, (lo, hi) in enumerate(blocks_mm):
        xa, xb = int(round(lo[0] + W / 2)), int(round(hi[0] + W / 2))
        ya, yb = int(round(lo[1] + H / 2)), int(round(hi[1] + H / 2))
        reg = exp[ya:yb, xa:xb]
        upd = hi[2] > reg
        reg[upd] = hi[2]
        owner[ya:yb, xa:xb][upd] = bi
    ok_all = True
    for bi, (lo, hi) in enumerate(blocks_mm):
        m = (owner == bi)
        m_in = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # ignore the 2 mm rim
        vis = m_in & seen
        if vis.sum() < 12:
            out["blocks"].append({"index": bi, "visible": False})
            continue
        err = hmap[vis] - hi[2]
        good = float((np.abs(err) < 4.0).mean())
        res = {"index": bi, "visible": True, "match": good, "dz_mm": float(np.median(err))}
        out["blocks"].append(res)
        if good < 0.55:
            ok_all = False
    out["ok"] = ok_all
    return out
