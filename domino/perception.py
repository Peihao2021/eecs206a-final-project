"""Block detection from one wrist RGB-D frame (classical, no learning).

Pipeline:  depth -> 3D points in base_link -> robust table plane -> orthographic height map
(1 mm cells) -> one height layer per resting orientation (upright 50 mm / side 25 mm / flat 10 mm)
-> connected components -> PCA rectangle fit -> metric size check -> block pose.

Stock scans also fit aligned colour edges to known faces when stereo rounds or truncates an
outline. The four edge lengths, top height and depth drop around the perimeter establish the pose
and stock type. Colour contrast is measured locally.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import geometry as g
from .config import Config

COLORS = {"upright": (255, 90, 60), "side": (60, 200, 90), "flat": (70, 140, 255)}   # RGB


@dataclass(eq=False)
class Detection:
    orient: str
    xy: np.ndarray                 # centre on the table, base_link
    yaw: float                     # heading of the long footprint edge
    height: float                  # measured top height above the table
    size: tuple[float, float]      # measured (long, short) footprint
    score: float
    T: np.ndarray = field(default_factory=lambda: np.eye(4))   # block pose in base_link
    kind: str | None = None        # selected physical stock type (thin / thick)
    outline_source: str = "depth"

    def to_json(self) -> dict:
        return {"orient": self.orient, "kind": self.kind, "x": float(self.xy[0]), "y": float(self.xy[1]),
                "yaw": float(self.yaw), "height": float(self.height), "size": [float(self.size[0]), float(self.size[1])],
                "score": float(self.score), "outline_source": self.outline_source}


@dataclass
class Plane:
    n: np.ndarray                  # unit normal (pointing up)
    d: float                       # n . p + d = 0

    def height(self, p: np.ndarray) -> np.ndarray:
        return p @ self.n + self.d

    def z_at(self, xy) -> float:
        return float(-(self.d + self.n[0] * xy[0] + self.n[1] * xy[1]) / self.n[2])

    def frame(self, xy, yaw: float = 0.0) -> np.ndarray:
        """Frame sitting on the plane above ``xy``: z = normal, x = heading ``yaw`` projected onto it."""
        h = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        x = h - self.n * (h @ self.n)
        x /= np.linalg.norm(x)
        return g.make_T(np.column_stack([x, np.cross(self.n, x), self.n]), [xy[0], xy[1], self.z_at(xy)])

    @property
    def tilt_deg(self) -> float:
        return float(np.degrees(np.arccos(np.clip(self.n[2], -1, 1))))

    @staticmethod
    def level(z: float) -> "Plane":
        return Plane(np.array([0.0, 0.0, 1.0]), -float(z))

    @staticmethod
    def from_frame(T: np.ndarray) -> "Plane":
        n = T[:3, 2] / np.linalg.norm(T[:3, 2])
        return Plane(n, -float(n @ T[:3, 3]))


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


def _split_flat_pair(pts, hmap, origin, cell, dims, max_rim):
    """Two flat blocks that lie end to end share one depth outline (typically after a fall, one end
    may rest on the other block). Returns [(centre, inward unit axis, slope)] for both members, or
    None if the outline is not one block wide and two blocks long. The inward axis points from the
    member's outer end towards the junction; slope is the rise of its top along that axis."""
    L, W, _ = dims
    c0, yaw0, le, se = _pca_rect(pts)
    if not (1.7 * L <= le <= 2 * L + 2 * max_rim + 0.004 and 0.7 * W <= se <= W + 2 * max_rim + 0.003):
        return None
    ax = np.array([np.cos(yaw0), np.sin(yaw0)])
    rim = float(np.clip((se - W) / 2, 0.0, max_rim))
    H, Wd = hmap.shape
    members = []
    for sign in (-1.0, 1.0):
        half = pts[sign * ((pts - c0) @ ax) > 0.006]           # the junction itself belongs to neither
        if len(half) < 20:
            return None
        c, yaw, length, _ = _pca_rect(half)
        if abs(g.wrap_pi(2 * (yaw - yaw0))) / 2 > np.radians(12) or length < 0.6 * L:
            return None
        out = np.array([np.cos(yaw), np.sin(yaw)])
        out = out if out @ ax * sign > 0 else -out                 # towards this member's outer end
        far = c + out * length / 2
        centre = far - out * (L / 2 + rim)
        across = np.array([-out[1], out[0]])
        # Top height profile along the member, over its middle half width, from every height layer.
        s = np.linspace(0.15, 0.85, 8) * L
        w = np.linspace(-0.25, 0.25, 5) * W
        tops = []
        for si in s:
            xy = far - out * (rim + si) + w[:, None] * across
            ix = np.clip(((xy[:, 0] - origin[0]) / cell).astype(int), 0, Wd - 1)
            iy = np.clip(((xy[:, 1] - origin[1]) / cell).astype(int), 0, H - 1)
            tops.append(float(np.median(hmap[iy, ix])))
        slope = float(np.polyfit(s, tops, 1)[0])
        members.append((centre, -out, slope))
    return members


def _fit_rect(pts: np.ndarray, c0: np.ndarray, yaw0: float, L: float, S: float, iters: int = 12):
    """Robust fit of the outline of a rectangle of KNOWN size (L x S, grown by an unknown rim ``f``
    on every side) to boundary points.  Much steadier than measuring the extents of a noisy blob:
    stereo depth bleeds a few pixels over every edge and a 10 mm wide face is only ~12 pixels.
    Returns (centre, yaw, f, rms)."""
    c, yaw, f = np.array(c0, float), float(yaw0), 0.0
    rms = 1e9
    for _ in range(iters):
        ax = np.array([np.cos(yaw), np.sin(yaw)])
        ay = np.array([-ax[1], ax[0]])
        X = pts - c
        xl, yl = X @ ax, X @ ay
        dx, dy = np.abs(xl) - (L / 2 + f), np.abs(yl) - (S / 2 + f)
        short = dx > dy                                   # point belongs to an end (short) edge
        sx, sy = np.sign(xl), np.sign(yl)
        r = np.where(short, dx, dy)
        # d r / d (cx, cy, yaw, f)
        J = np.empty((len(pts), 4))
        J[:, :2] = np.where(short[:, None], -sx[:, None] * ax, -sy[:, None] * ay)
        J[:, 2] = np.where(short, sx * yl, -sy * xl)
        J[:, 3] = -1.0
        w = np.where(np.abs(r) < 0.0015, 1.0, 0.0015 / np.maximum(np.abs(r), 1e-9))     # Huber
        w = np.where(np.abs(dx - dy) < 0.0008, w * 0.2, w)                               # corners are ambiguous
        A = J * w[:, None]
        H = A.T @ J + np.diag([1e-9, 1e-9, 1e-9, 1e-9])
        try:
            step = np.linalg.solve(H, -A.T @ r)
        except np.linalg.LinAlgError:
            break
        step[2] = float(np.clip(step[2], -0.3, 0.3))
        c, yaw, f = c + step[:2], yaw + step[2], float(np.clip(f + step[3], -0.004, 0.006))
        rms = float(np.sqrt(np.sum(w * r * r) / max(np.sum(w), 1e-9)))
        if np.abs(step[:2]).max() < 2e-5 and abs(step[2]) < 2e-4:
            break
    return c, float(g.wrap_pi(yaw)), f, rms


def _stock_components(mask, flat_areas, min_fill, heights, ix, iy, local_floor):
    """Label stock outlines, reopening a filled gap only with measured local table returns."""
    components = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if not flat_areas:
        return components
    _, labels, stats, _ = components
    oversized = 1 + np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] > 1.55 * max(flat_areas))
    if not len(oversized):
        return components
    # Stereo bleed and hole filling can connect separate corners. Four independent
    # table cells within 3 x 3 supply the evidence; invalid or filled cells do not vote.
    measured_floor = np.zeros_like(mask)
    low_return = np.abs(heights - local_floor[iy, ix]) < 0.0035
    measured_floor[iy[low_return], ix[low_return]] = 1
    gap = cv2.boxFilter(measured_floor, cv2.CV_16U, (3, 3), normalize=False,
                        borderType=cv2.BORDER_CONSTANT) >= 4
    split = False
    for component in oversized:
        left, top, width, height = stats[component, :4]
        region = np.s_[top:top + height, left:left + width]
        blob = labels[region] == component
        observed = (blob & ~gap[region]).astype(np.uint8)
        _, _, pieces, _ = cv2.connectedComponentsWithStats(observed, connectivity=8)
        if np.count_nonzero(pieces[1:, cv2.CC_STAT_AREA] >= min_fill * min(flat_areas)) >= 2:
            crop = mask[region]
            crop[blob & gap[region]] = 0
            split = True
    return cv2.connectedComponentsWithStats(mask, connectivity=8) if split else components


def _face_quads(colour, height_image, edges):
    """Propose closed edges and locally uniform faces, independent of the filament's RGB value."""
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) >= 36:
            quad = cv2.approxPolyDP(contour, 0.025 * cv2.arcLength(contour, True), True)
            if len(quad) == 4 and cv2.isContourConvex(quad):
                yield quad[:, 0].astype(np.float32)

    # Speckle, a reflection or a low-contrast side face can break a Canny contour.
    # Grow from measured foreground pixels inside faces, first sampling the most
    # uniform interiors so a highlight cannot claim an entire face.
    smooth = cv2.cvtColor(cv2.GaussianBlur(colour, (5, 5), 1.05), cv2.COLOR_RGB2LAB)
    lab_edges = cv2.Canny(smooth, 12, 36, L2gradient=True)
    interior = cv2.distanceTransform((lab_edges == 0).astype(np.uint8), cv2.DIST_L2, 3)[4::8, 4::8]
    seeds = np.argwhere((height_image[4::8, 4::8] > .005) & (interior > 3))
    seeds = seeds[np.argsort(-interior[seeds[:, 0], seeds[:, 1]])] * 8 + 4
    for tolerance in (4, 6, 9, 15):
        mask = np.zeros((edges.shape[0] + 2, edges.shape[1] + 2), np.uint8)
        delta = (tolerance,) * 3
        for y, x in seeds:
            if mask[y + 1, x + 1]:
                continue
            area, _, _, (left, top, w, h) = cv2.floodFill(
                smooth, mask, (int(x), int(y)), 0, delta, delta,
                cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (2 << 8) | 4)
            region = mask[top + 1:top + h + 1, left + 1:left + w + 1]
            component = region == 2
            region[component] = 1
            if area < 48 or area > .08 * edges.size or min(w, h) < 6:
                continue
            rows, cols = np.nonzero(component)
            points = np.column_stack((cols + left, rows + top)).astype(np.float32)
            box = cv2.minAreaRect(points)
            if min(box[1]) >= 5 and area >= .80 * np.prod(box[1]):
                yield cv2.boxPoints(box)


def _median_appearance(rgb_pixels):
    """Appearance of a face as (0.5 L, a, b). Lightness must stay: white and grey prints share
    nearly the same chroma. Its weight is halved because shading varies more than hue."""
    rgb = np.median(rgb_pixels, axis=0).astype(np.uint8).reshape(1, 1, 3)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[0, 0].astype(float)
    return np.array([LIGHT_WEIGHT * lab[0], lab[1], lab[2]])


# Colour evidence. No colour is tied to a stock type: one filament colour can be printed in
# both thicknesses, and new colours appear. RGB only answers scene-local questions:
#   * is an unmeasured pixel beyond an edge more of the same top face, or something else?
#   * does an ambiguous top match tops whose thickness was measured in the same frame?
# 8-bit Lab separates lightness (white vs grey prints, shaded side faces) from chroma.
LIGHT_WEIGHT = 0.5       # lightness weight in colour distances; shadows mostly change lightness
SAME_COLOUR = 12.0       # appearance distance between equally lit faces of one material in one frame
DISTINCT_COLOUR = 20.0   # appearance distance beyond which two faces are clearly different


def _lab_image(colour):
    if colour is None or colour.ndim != 3 or colour.shape[2] != 3:
        return None
    lab = cv2.cvtColor(cv2.GaussianBlur(colour, (3, 3), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= LIGHT_WEIGHT
    return lab


def _colour_distance(p, q):
    return np.linalg.norm(np.asarray(p, float) - np.asarray(q, float), axis=-1)


def _polygon_colour(lab, px, min_pixels=12):
    """Median appearance inside an image polygon, or None when it leaves the image."""
    h, w = lab.shape[:2]
    x, y, bw, bh = cv2.boundingRect(np.rint(px).astype(np.int32))
    if x < 0 or y < 0 or x + bw > w or y + bh > h or bw < 2 or bh < 2:
        return None
    mask = np.zeros((bh, bw), np.uint8)
    cv2.fillConvexPoly(mask, np.rint(px - [x, y]).astype(np.int32), 1)
    values = lab[y:y + bh, x:x + bw][mask > 0]
    return np.median(values, axis=0) if len(values) >= min_pixels else None


def _top_colour(lab, table, T_base_cam, K, det, long_edge, short_edge, shrink=0.6):
    """Appearance of the middle of a top face; the shrink keeps clear of stereo-shifted edges."""
    corners = _top_corners(table, det.xy, det.yaw, long_edge * shrink, short_edge * shrink, det.height)
    return _polygon_colour(lab, project(corners, T_base_cam, K))


def _colour_stock(frame, camera, table, roi, shapes, height_image, floor_map, origin, cell, overview, depth_dets):
    """Recover a closed top outline in aligned RGB. Raw depth must support its height and exterior."""
    colour = frame.color
    if colour.shape[:2] != frame.depth.shape or colour.ndim != 3 or colour.shape[2] != 3:
        return [], []
    origin_cam = camera[:3, 3]
    # Local contrast works for differently coloured prints, including equally bright hues.
    blur = cv2.GaussianBlur(colour, (3, 3), 0)
    noise = float(np.median(cv2.absdiff(colour, blur)[::4, ::4]))
    low = max(8., 5 * noise)
    edges = cv2.Canny(blur, low, 2.5 * low, L2gradient=True)
    possible = []
    appearance = {}
    needs_material = set()
    kinds = {kind for kind, _ in shapes}
    flat_heights = {kind: g.block_height(orient, dims) for (kind, orient), dims in shapes.items() if orient == "flat"}
    roi_cv = roi.astype(np.float32)
    channels = frame.K.diagonal()[:2]
    principal = frame.K[:2, 2]
    for quad in _face_quads(colour, height_image, edges):
        x, y, w, h = cv2.boundingRect(quad)
        if x < 2 or y < 2 or x + w >= edges.shape[1] - 2 or y + h >= edges.shape[0] - 2:
            continue
        px = quad.astype(float)
        rays = np.column_stack(((px - principal) / channels, np.ones(4))) @ camera[:3, :3].T
        denom = rays @ table.n
        if np.any(denom >= -0.1):
            continue
        distances = -(origin_cam @ table.n + table.d) / denom
        # Restrict the colour search to the imaged supply, including parallax at the upright top.
        approx_xy = (origin_cam + distances[:, None] * rays).mean(axis=0)[:2]
        if cv2.pointPolygonTest(roi_cv, tuple(approx_xy), True) < -0.035:
            continue
        inside = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(inside, np.rint(px - [x, y]).astype(np.int32), 1)
        inside = cv2.erode(inside, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        heights = height_image[y:y + h, x:x + w][inside]
        valid = heights[np.isfinite(heights)]
        if len(valid) < max(24, (.50 if overview else .30) * len(heights)):
            continue
        # Invalid stereo correspondences at a foreground edge tend towards the
        # lower background. Read the upper supported top and require a spatially
        # distributed band of returns, so a few high speckles cannot set the height.
        # Upright faces are narrow and can lose stereo returns on one long edge.
        # Flat faces share a footprint, so their depth needs stronger corroboration.
        high_face = np.median(valid) > .035
        # Narrow upright tops in a wide view can lose nearly half their stereo
        # samples. Accept sparse coverage only with returns in all four parts
        # of the top. Flat stock still needs the denser depth to tell its thickness.
        sparse_overview = overview and len(valid) < .60 * len(heights)
        if sparse_overview and not high_face:
            continue
        top = float(np.percentile(valid, 70 if high_face else 90))
        support = abs(valid - top) < .0035
        if np.mean(support) < (.35 if high_face else .50):
            continue
        rows, cols = np.nonzero(inside)
        offsets = np.column_stack((cols + x, rows + y)) - px.mean(axis=0)
        quadrants = 2 * (offsets @ (px[1] - px[0]) > 0) + (offsets @ (px[2] - px[1]) > 0)
        counts = np.bincount(quadrants, minlength=4)
        supported = np.bincount(quadrants[abs(heights - top) < .0035], minlength=4)
        required_quadrants, min_support = (3 if overview else 2), .10
        if sparse_overview:
            required_quadrants, min_support = 4, .25
        if np.count_nonzero(supported >= np.maximum(3, counts * min_support)) < required_quadrants:
            continue
        corners = origin_cam + ((distances + top / denom)[:, None] * rays)
        feet = corners - top * table.n
        xy = feet.mean(axis=0)[:2]
        if cv2.pointPolygonTest(roi_cv, tuple(xy), False) < 0:
            continue
        ix, iy = ((xy - origin) / cell).astype(int)
        local = float(floor_map[iy, ix])
        sides = np.roll(corners, -1, axis=0) - corners
        lengths = np.linalg.norm(sides, axis=1)
        if np.min(lengths) < 0.005:
            continue
        directions = sides / lengths[:, None]
        if np.max(abs(np.sum(directions * np.roll(directions, -1, axis=0), axis=1))) > 0.18:
            continue
        # Each of the four observed edges must agree with one physical face. Missing depth
        # on half a thick top cannot turn its full-colour outline into a 10 mm jaw opening.
        first = int(np.mean(lengths[1::2]) > np.mean(lengths[::2]))
        ordered = np.roll(lengths, -first)
        fits = []
        for (kind, orient), dims in shapes.items():
            long, short = g.block_footprint(orient, dims)
            size_error = np.max(abs(ordered - [long, short, long, short]))
            height_error = abs(top - local - g.block_height(orient, dims))
            height_tol = .007 if orient == "upright" else .0035
            if size_error <= 0.0028 and height_error <= height_tol:
                fits.append((kind, orient, dims, size_error + height_error))
        if len(fits) != 1:
            continue
        # Require lower measured surfaces outside all four edges. Reject interior paint
        # edges on a larger face, and contours with no depth on one side.
        centre = corners.mean(axis=0)
        for index, edge in enumerate(sides):
            outward = corners[index] + edge / 2 - centre
            outward /= np.linalg.norm(outward)
            along = corners[index] + np.linspace(0.2, 0.8, 7)[:, None] * edge
            probes = (along[None, :, :] + np.array([0.004, 0.007, 0.010])[:, None, None] * outward).reshape(-1, 3)
            uv = np.rint(project(probes, camera, frame.K)).astype(int)
            in_image = np.all((uv >= 0) & (uv < [edges.shape[1], edges.shape[0]]), axis=1)
            samples = frame.depth[uv[in_image, 1], uv[in_image, 0]]
            dz = samples - (probes[in_image] - origin_cam) @ camera[:3, 2]
            # One complete row can be all that survives the stereo shadow beside an
            # upright block. Require a measured drop across the edge, not a pile
            # of returns concentrated at one corner.
            below = np.zeros(len(probes), bool)
            below[in_image] = dz > 0.004
            if below.reshape(3, 7).any(axis=0).sum() < 5 or np.count_nonzero(abs(dz) < 0.0025) > 0.40 * len(probes):
                break
        else:
            kind, orient, dims, error = fits[0]
            axis = directions[first] - directions[first + 2]
            yaw = float(np.arctan2(axis[1], axis[0]))
            F = table.frame(xy, yaw)
            F[:3, 3] += local * table.n
            size = (float(ordered[::2].mean()), float(ordered[1::2].mean()))
            det = Detection(orient, xy, yaw, top - local, size, 1.0 - error / 0.01,
                            g.block_pose_on(F, orient, dims), kind, "rgb+depth")
            # Both flat materials have the same 50 x 25 mm outline. If stereo puts
            # the median between their heights, the upper band alone cannot assign
            # a material. Learn its appearance from other well-measured faces.
            middle = np.median(valid) - local
            if orient == "flat" and abs(middle - flat_heights[kind]) > .0035:
                toward = [height for other, height in flat_heights.items()
                          if other != kind and (height - flat_heights[kind]) * (middle - flat_heights[kind]) > 0]
                if any(abs(middle - height) <= .0035 for height in toward):
                    continue
                if toward:
                    needs_material.add(det)
            appearance[det] = _median_appearance(colour[y:y + h, x:x + w][inside])
            possible.append(det)
    # Multiple thresholds can describe the same face. Discard conflicting dimensions or jaw headings.
    recovered = []
    for det in sorted(possible, key=lambda d: -d.score):
        near = [d for d in possible if np.linalg.norm(d.xy - det.xy) < 0.015]
        if all((d.kind, d.orient) == (det.kind, det.orient) and np.linalg.norm(d.xy - det.xy) < 0.003
               and abs(g.wrap_pi(2 * (d.yaw - det.yaw))) <= np.radians(30) for d in near):
            if all(np.linalg.norm(d.xy - det.xy) >= 0.015 for d in recovered):
                recovered.append(det)
    references = [d for d in recovered if d not in needs_material]

    def material_supported(sample, kind):
        same = sorted(np.linalg.norm(sample - appearance[d]) for d in references if d.kind == kind)
        other = [np.linalg.norm(sample - appearance[d]) for d in references if d.kind != kind]
        return len(same) >= 2 and bool(other) and same[1] <= 10 and min(other) >= same[1] + 6

    uncertain = [d for d in recovered if d in needs_material and not material_supported(appearance[d], d.kind)]
    faces = [d for d in recovered if d not in uncertain]
    disputed = []
    for det in depth_dets:
        if any(np.linalg.norm(det.xy - d.xy) < .015 for d in faces):
            continue
        if any(np.linalg.norm(det.xy - d.xy) < .015 for d in uncertain):
            disputed.append((det, kinds))
            continue
        # Stereo can report half a grey upright as a complete thin top. Sample
        # well inside the depth outline. A conflicting same-frame material is
        # reason to reobserve the region, never proof of the missing outer edge.
        if len(references) < 3:
            continue
        dims = shapes[(det.kind, det.orient)]
        long, short = g.block_footprint(det.orient, dims)
        if (np.max(abs(np.array(det.size) - [long, short])) < .002
                and abs(det.height - g.block_height(det.orient, dims)) < .002):
            continue
        px = project(_top_corners(table, det.xy, det.yaw, long * .45, short * .45, det.height), camera, frame.K)
        x, y, w, h = cv2.boundingRect(px.astype(np.float32))
        if x < 0 or y < 0 or x + w > colour.shape[1] or y + h > colour.shape[0]:
            continue
        patch = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(patch, np.rint(px - [x, y]).astype(np.int32), 1)
        sample = _median_appearance(colour[y:y + h, x:x + w][patch > 0])
        alternatives = {kind for kind in kinds if kind != det.kind and material_supported(sample, kind)}
        if alternatives:
            disputed.append((det, alternatives))
    return faces, disputed


def _settle_by_colour(lab, table, T_base_cam, K, dets, pending, footprints, rejected):
    """Resolve tops whose depth fits two thicknesses equally well, by appearance.

    Colour is learned from this frame only. An ambiguous top takes a stock type when at least
    two measured tops of the same appearance all have that type, and no measured top of another
    type looks similar. Both thicknesses must have depth references. If they look alike, the block
    stays a re-observation candidate."""
    references = []
    for det in dets:
        if det.outline_source != "depth":
            continue
        colour = _top_colour(lab, table, T_base_cam, K, det, *footprints[(det.kind, det.orient)])
        if colour is not None:
            references.append((det.kind, colour))
    settled = []
    for entry, options in pending:
        narrowest = min(options, key=lambda d: np.prod(footprints[(d.kind, d.orient)]))
        colour = _top_colour(lab, table, T_base_cam, K, narrowest, *footprints[(narrowest.kind, narrowest.orient)], shrink=0.5)
        if colour is None:
            continue
        distance = [(kind, float(_colour_distance(colour, ref))) for kind, ref in references]
        alike = [kind for kind, d in distance if d <= SAME_COLOUR]
        other = {kind for kind, d in distance if d <= DISTINCT_COLOUR} - set(alike)
        if len(set(alike)) != 1 or len(alike) < 2 or other or len({kind for kind, _ in references}) < 2:
            continue
        # Colour tells materials apart, never resting poses: settle only a choice between types.
        chosen = [d for d in options if d.kind == alike[0]]
        if len(chosen) != 1 or len({d.orient for d in options}) != 1:
            continue
        kind, det = alike[0], chosen[0]
        # Geometry keeps a veto: the measured width across the top may not favour the other type.
        # A colour seen in only one thickness in this frame can still be printed in both.
        width = det.size[1]
        fit = {d.kind: abs(width - footprints[(d.kind, d.orient)][1]) for d in options}
        if fit[kind] > min(fit.values()) + 0.002:
            continue
        det.outline_source = "depth+colour"
        rejected.remove(entry)
        settled.append(det)
    return settled


# A lying top identified by its appearance may read this far from the stock height.
FLAT_MATERIAL_TOL = 0.009


def _flat_material(lab, table, T_base_cam, K, dets, rejected, footprints, shapes, floor_at):
    """Check the thickness of lying tops against standing tops of the same appearance.

    Lying 50 x 25 mm tops differ only in height (10 vs 20 mm), and PLA often reads a few mm low in
    stereo. A thick top can then fit the thin height or neither. Standing and side tops are typed by
    their measured width instead, so in this frame they show what each stock looks like. A lying top
    whose appearance matches only one type takes that type when its height is still plausible for
    it; otherwise it is kept for re-observation. Appearances seen in both types decide nothing."""
    references = []
    for det in dets:
        if det.orient == "flat":
            continue
        colour = _top_colour(lab, table, T_base_cam, K, det, *footprints[(det.kind, det.orient)])
        if colour is not None:
            references.append((det.kind, colour))
    if len({kind for kind, _ in references}) < 2:
        return

    def material(det, shape=None, single=False):
        """The one stock this top looks like. ``single`` accepts one matching reference when every
        reference of another stock is at least twice the distinct-colour distance away."""
        colour = _top_colour(lab, table, T_base_cam, K, det, *footprints[shape or (det.kind, "flat")], shrink=0.5)
        if colour is None:
            return None
        distance = [(kind, float(_colour_distance(colour, ref))) for kind, ref in references]
        alike = [kind for kind, d in distance if d <= SAME_COLOUR]
        other = {kind for kind, d in distance if d <= DISTINCT_COLOUR} - set(alike)
        if len(set(alike)) != 1 or other:
            return None
        if len(alike) < 2 and not (single and all(d > 2 * DISTINCT_COLOUR for kind, d in distance if kind != alike[0])):
            return None
        return alike[0]

    def candidates(entry):
        return [{"kind": kind, "orient": "flat"} for kind in sorted({k for k, o in shapes if o == "flat"})]

    for det in [d for d in dets if d.orient == "flat"]:
        kind = material(det)
        if kind is None or kind == det.kind or (kind, "flat") not in shapes:
            continue
        stock = g.block_height("flat", shapes[(kind, "flat")])
        dets.remove(det)
        if abs(det.height - stock) <= FLAT_MATERIAL_TOL:
            T = det.T.copy()
            T[:3, 3] += table.n * (stock - g.block_height("flat", shapes[(det.kind, "flat")])) / 2
            dets.append(Detection("flat", det.xy, det.yaw, det.height, det.size, det.score, T, kind,
                                  det.outline_source + "+colour"))
        else:
            entry = {"orient": "flat", "x": float(det.xy[0]), "y": float(det.xy[1]), "yaw": float(det.yaw),
                     "height": float(det.height), "size_mm": np.round(np.array(det.size) * 1000, 1).tolist(),
                     "why": "uncertain material", "reobserve": True}
            entry["candidates"] = candidates(entry)
            rejected.append(entry)
    # A lying top whose height fits neither stock, or whose depth and outline disagree about the
    # material: accept it only with a complete 50 x 25 mm outline.
    for entry in list(rejected):
        if entry["why"] not in ("height", "uncertain material"):
            continue
        le, se = np.array(entry["size_mm"]) / 1000
        for (kind, orient), dims in shapes.items():
            if orient != "flat":
                continue
            long_e, short_e = footprints[(kind, orient)]
            if not (0.85 * long_e <= le <= long_e + 0.010 and 0.80 * short_e <= se <= short_e + 0.009):
                continue
            xy = np.array([entry["x"], entry["y"]])
            if any(np.linalg.norm(d.xy - xy) < 0.015 for d in dets):
                break
            probe = Detection("flat", xy, entry["yaw"], entry["height"], (le, se), 0.0, np.eye(4), kind)
            if material(probe) != kind or abs(entry["height"] - g.block_height("flat", dims)) > FLAT_MATERIAL_TOL:
                continue
            F = table.frame(xy, entry["yaw"])
            F[:3, 3] += table.n * floor_at(xy)
            score = float(np.clip(1.0 - abs(le - long_e) / long_e - abs(se - short_e) / short_e, 0, 1))
            dets.append(Detection("flat", xy, entry["yaw"], entry["height"], (le, se), score,
                                  g.block_pose_on(F, "flat", dims), kind, "depth+colour"))
            rejected.remove(entry)
            break
    # A standing top that reads 11-15 mm wide fits neither jaw model with confidence, and a blind
    # stereo band beside it can hide the drop that proves it is not half of a thick top. When it
    # looks like the thin stock and unlike every thick top in this frame, it is the thin stock.
    # Colour never makes a narrow top thick: that could be half of a thick top or a thin print
    # in the thick colour. Those stay for a closer look.
    thin = [kind for kind, o in shapes if o == "upright"]
    thin = min(thin, key=lambda kind: footprints[(kind, "upright")][1]) if len(thin) > 1 else None
    for entry in list(rejected) if thin else []:
        if entry["why"] not in ("ambiguous", "unseen edge") or entry["orient"] != "upright":
            continue
        dims = shapes[(thin, "upright")]
        long_e, short_e = footprints[(thin, "upright")]
        le, se = np.array(entry["size_mm"]) / 1000
        xy = np.array([entry["x"], entry["y"]])
        if (not (0.75 * long_e <= le <= long_e + 0.006 and se <= 0.015)
                or abs(entry["height"] - g.block_height("upright", dims)) > 0.015
                or any(np.linalg.norm(d.xy - xy) < 0.015 for d in dets)):
            continue
        probe = Detection("upright", xy, entry["yaw"], entry["height"], (le, se), 0.0, np.eye(4), thin)
        if material(probe, (thin, "upright"), single=True) != thin:
            continue
        F = table.frame(xy, entry["yaw"])
        F[:3, 3] += table.n * floor_at(xy)
        score = float(np.clip(1.0 - abs(le - long_e) / long_e - abs(se - short_e) / short_e, 0, 1))
        dets.append(Detection("upright", xy, entry["yaw"], entry["height"], (le, se), score,
                              g.block_pose_on(F, "upright", dims), thin, "depth+colour"))
        rejected.remove(entry)


def detect_blocks(frame, T_base_cam: np.ndarray, cfg: Config, roi: np.ndarray | None = None,
                  orients=("upright", "side", "flat"), table: Plane | None = None, *, colour_edges=False,
                  target=None, stock_overview=False) -> tuple[list[Detection], np.ndarray, Plane | None, dict]:
    """Returns (detections, debug RGB image, table plane, info)."""
    pc = cfg["perception"]
    shapes = {(kind, orient): cfg.dims_for(kind)
              for kind in cfg.block_kinds for orient in orients}
    cell = pc["cell"]
    info: dict = {"warnings": []}
    debug = frame.color.copy()
    if not shapes:
        return [], debug, table, info
    Pc, pixels = deproject(frame.depth, frame.K)
    if len(Pc) < 1000:
        info["warnings"].append("almost no valid depth pixels")
        return [], debug, table, info
    P = Pc @ T_base_cam[:3, :3].T + T_base_cam[:3, 3]

    if roi is None:
        lo, hi = np.percentile(P[:, :2], 1, axis=0), np.percentile(P[:, :2], 99, axis=0)
        roi = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]])
    roi = np.asarray(roi, float)
    # the height map covers a margin around the region: a block on the border is then seen whole
    # (a blob cut by the border would pass for a smaller block with a wrong pose)
    pad = 0.035
    x0, y0 = roi.min(0) - pad
    x1, y1 = roi.max(0) + pad
    inbox = (P[:, 0] > x0) & (P[:, 0] < x1) & (P[:, 1] > y0) & (P[:, 1] < y1)

    if table is None:
        table = fit_table(P[inbox] if inbox.sum() > 2000 else P, z_guess=cfg.table_z)
    if table is None:
        info["warnings"].append("could not find the table plane")
        return [], debug, None, info
    info["table_z"] = table.z_at(roi.mean(0))
    info["table_tilt_deg"] = table.tilt_deg

    h = table.height(P)
    max_height = max(g.block_height(o, dims) for (_, o), dims in shapes.items())
    sel = inbox & (h > -0.01) & (h < max_height + 0.03)
    hs = h[sel]
    # A top face moves sideways in base_link by height * table.normal when the
    # table tilts. Measure its outline at the foot of the block, where poses are defined.
    Ps = P[sel] - hs[:, None] * table.n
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
    # A mat seam or slight table bow can change the support height within the
    # supply rectangle. Estimate its local offset from nearby *bare* cells only.
    # The gate ends below the 10 mm top; gaps and block pixels cannot vote. A
    # window wider than a domino also has floor samples at the middle of a top.
    bare = (np.abs(hmap) < 0.0048).astype(np.float32)
    span = 2 * int(np.ceil(0.035 / cell)) + 1
    window = (span, span)
    support = cv2.boxFilter(bare, -1, window, borderType=cv2.BORDER_CONSTANT)
    level = cv2.boxFilter(bare * hmap, -1, window, borderType=cv2.BORDER_CONSTANT)
    local_floor = np.divide(level, support, out=np.zeros_like(level), where=support >= 0.20)
    hmap -= local_floor
    roi_cv = roi.astype(np.float32).reshape(-1, 1, 2)
    img_h, img_w = frame.depth.shape[:2]

    dets: list[Detection] = []
    rejected: list[dict] = []
    merged_components = []
    rims: list[float] = []
    taken = np.zeros((H, W), np.uint8)
    yy, xx = np.mgrid[0:H, 0:W]
    k1 = max(int(round(0.001 / cell)), 1)
    k2 = max(int(round(0.002 / cell)), 1)
    max_rim = pc.get("max_rim", 0.004)
    heights = {shape: g.block_height(shape[1], dims) for shape, dims in shapes.items()}
    footprints = {shape: g.block_footprint(shape[1], dims) for shape, dims in shapes.items()}
    tols = {shape: min(pc["h_tol"], hgt * 0.48) for shape, hgt in heights.items()}
    # Resting orientations whose heights are too close to separate pixel by pixel (thick block: 25 mm on
    # its side, 20 mm flat) share one height layer; the blob's median height and its footprint decide.
    groups: list[list[tuple[str, str]]] = []
    for o in sorted(heights, key=lambda o_: -heights[o_]):
        if groups and heights[groups[-1][0]] - heights[o] < pc["h_tol"]:
            groups[-1].append(o)
        else:
            groups.append([o])
    # Ambiguous widths can be compared to the appearance of measured tops from this view.
    lab_img = _lab_image(frame.color) if frame.color.shape[:2] == frame.depth.shape else None
    by_colour: list[tuple[dict, list[Detection]]] = []
    for gi, grp in enumerate(groups):
        low, high = heights[grp[-1]] - tols[grp[-1]], heights[grp[0]] + tols[grp[0]]
        # One resting height (upright 50 mm): the layer reaches down to the midpoint of the next
        # one. A narrow top often reads 5-10 mm low in stereo; a fixed tolerance left a band
        # (32-43 mm) that no layer claimed, and such a block vanished without a rejection.
        uniform = len({heights[s] for s in grp}) == 1 and grp[0][1] != "flat"
        if gi + 1 < len(groups):
            mid = (heights[grp[-1]] + heights[groups[gi + 1][0]]) / 2
            low = mid if uniform else max(low, mid)
        if gi > 0:
            high = min(high, (heights[grp[0]] + heights[groups[gi - 1][-1]]) / 2)
        mask = ((hmap > low) & (hmap <= high) & (taken == 0)).astype(np.uint8)
        # bridge the holes a glossy / narrow top face gets in stereo depth, then drop the speckle
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2 * k2 + 1, 2 * k2 + 1), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2 * k1 + 1, 2 * k1 + 1), np.uint8))
        flat_areas = [np.prod(footprints[s]) / cell**2 for s in grp if s[1] == "flat"]
        n, lab, stats, _ = _stock_components(mask, flat_areas, pc["min_fill"], hs, ix, iy, local_floor)
        A_min = min(float(np.prod(footprints[shape])) for shape in grp) / cell**2
        for ci in range(1, n):
            area = stats[ci, cv2.CC_STAT_AREA]
            if area < pc["min_fill"] * A_min:
                continue
            x_, y_, w_, h_ = (stats[ci, k] for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
            comp = np.zeros((H, W), bool)
            sub = lab[y_:y_ + h_, x_:x_ + w_] == ci
            comp[y_:y_ + h_, x_:x_ + w_] = sub
            top_count = 1
            if uniform:
                # The wide layer finds a top that reads low. Measure only the cells near the
                # blob's own top: the lower cells are stereo smear from its side faces, which would
                # make a 10 mm standing top look 20 mm wide.
                top = float(np.percentile(hmap[comp], 75))
                core = (sub & (hmap[y_:y_ + h_, x_:x_ + w_] > top - tols[grp[0]])).astype(np.uint8)
                _, core_lab, core_stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
                roots = np.flatnonzero(core_stats[1:, cv2.CC_STAT_AREA] >= pc["min_fill"] * A_min) + 1
                top_count = len(roots)
                if top_count == 1:
                    best = roots[0]
                    sub = core_lab == best
                    comp[y_:y_ + h_, x_:x_ + w_] = sub
                    area = core_stats[best, cv2.CC_STAT_AREA]
            pts = np.column_stack([xx[comp], yy[comp]]).astype(np.float64) * cell + [x0 + cell / 2, y0 + cell / 2]
            c0, yaw0, le, se = _pca_rect(pts)
            side = cv2.pointPolygonTest(roi_cv, (float(c0[0]), float(c0[1])), True)     # > 0 inside [m]
            if side < 0:
                if side > -0.03 and area > 0.6 * A_min:
                    info["warnings"].append(f"a block at ({c0[0]:.3f}, {c0[1]:.3f}) is just outside the area - it is ignored")
                taken |= cv2.dilate(comp.astype(np.uint8), np.ones((9, 9), np.uint8))
                continue
            hh = float(np.median(hmap[comp]))
            bnd = None
            matches, first, cut = [], None, None
            for shape in grp:
                kind, orient = shape
                dims = shapes[shape]
                Hh = heights[shape]
                long_e, short_e = footprints[shape]
                A_exp = long_e * short_e / cell**2
                c, yaw, why, warn, rim_ok = c0, yaw0, None, None, None
                # cut off by the edge of the camera image (or of the height map)?  Then the pose would be wrong.
                cor = _top_corners(table, c0, yaw0, long_e, short_e, Hh)
                px = project(cor, T_base_cam, frame.K)
                # stereo depth "fattens" foreground edges by a few pixels: accept a generous rim, but not two blocks
                # Keep a wide pixel band for stereo noise, but identify material by
                # the median of the top after subtracting the measured local floor.
                # A 14–16 mm return from a flat footprint proves neither stock thickness.
                median_tol = min(tols[shape], 0.0035) if orient == "flat" else tols[shape]
                if top_count > 1:
                    why, warn = "merged", f"several top faces share a depth outline at ({c0[0]:.3f}, {c0[1]:.3f})"
                elif top_count == 0:
                    why = "depth patch too small"
                elif not uniform and abs(hh - Hh) > median_tol:      # a uniform layer is its own height check
                    why = "height"
                elif le > long_e + 2 * max_rim + 0.002 or se > short_e + 2 * max_rim + 0.001:
                    why = "merged" if area > 1.3 * A_exp else "too big"
                    if area > 1.3 * A_exp:
                        warn = (f"blob at ({c0[0]:.3f}, {c0[1]:.3f}) looks like {orient} blocks touching each other "
                                f"({le * 1000:.0f} x {se * 1000:.0f} mm) - spread the blocks apart")
                elif (px[:, 0].min() < 3 or px[:, 1].min() < 3 or px[:, 0].max() > img_w - 4 or px[:, 1].max() > img_h - 4
                        or x_ <= 0 or y_ <= 0 or x_ + w_ >= W or y_ + h_ >= H):
                    why, warn = "cut off", f"a block at ({c0[0]:.3f}, {c0[1]:.3f}) is only partly visible - it is ignored"
                elif le < 0.55 * long_e or se < 0.45 * short_e or area < pc["min_fill"] * A_exp:
                    why = "depth patch too small"
                elif area * cell**2 / max(le * se, 1e-9) < 0.55:               # a block top is a filled rectangle
                    why = "not solid"
                else:
                    # pose: fit the outline of the known rectangle to the blob boundary
                    if bnd is None:
                        cnts, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        bnd = np.concatenate([cn.reshape(-1, 2) for cn in cnts]).astype(np.float64)
                        bnd = (bnd + [x_, y_]) * cell + [x0 + cell / 2, y0 + cell / 2]
                    fits = [_fit_rect(bnd, c0, yaw0, long_e, short_e)]
                    if long_e / short_e < 1.6:           # nearly square face: which side is the long one? try both
                        fits.append(_fit_rect(bnd, c0, yaw0 + np.pi / 2, long_e, short_e))
                    c2, yaw2, rim, rms = min(fits, key=lambda f_: f_[3])
                    if np.linalg.norm(c2 - c0) < 0.004 and rms < 0.0025:
                        c, yaw, rim_ok = c2, yaw2, rim + cell / 2          # the contour runs through cell centres
                    elif rms > 0.004:
                        why = "odd shape"
                if why is None:
                    score = float(np.clip(1.0 - abs(le - long_e) / long_e - abs(se - short_e) / short_e - abs(hh - Hh) / Hh, 0, 1))
                    F = table.frame(c, yaw)
                    F[:3, 3] += table.n * float(np.median(local_floor[comp]))
                    T = g.block_pose_on(F, orient, dims)
                    det = Detection(orient, c, yaw, hh, (le, se), score, T, kind)
                    # Stereo bleed enlarges BOTH horizontal extents. Remove the
                    # same rim from each edge before comparing 10 and 20 mm jaws.
                    spread = pts - c
                    ax = np.array([np.cos(yaw), np.sin(yaw)])
                    ay = np.array([-ax[1], ax[0]])
                    spans = np.diff(np.percentile(spread @ np.column_stack([ax, ay]), [1, 99], axis=0), axis=0)[0] + cell
                    span_err = np.sort(spans)[::-1] - [long_e, short_e]
                    # Splitting a partly reflective top can leave a rectangular island.
                    # Also reject a 10 mm face against the 20 mm jaw model even if
                    # fitting a smaller rim makes its contour residual look competitive.
                    partial_flat = orient == "flat" and (min(span_err) < -0.007 or abs(np.diff(span_err)[0]) > 0.007)
                    narrow_face = le > 1.65 * se and se < short_e - 0.0075
                    # A truncated upright top can be nearly square. Its PCA heading
                    # then points across a corner and can produce a grasp 90 degrees off.
                    if span_err[0] < -0.007 or partial_flat or narrow_face:
                        if first is None or first[1] == "height":
                            first = (orient, "partial top", None)
                        continue
                    rim = np.clip(span_err.mean(), -2 * cell, 2 * max_rim)
                    loss = abs(hh - Hh) + np.max(np.abs(span_err - rim)) + rms
                    matches.append((loss, det, rim_ok, span_err[0]))
                    continue
                if why == "cut off":
                    cut = (orient, why, warn)
                if first is None or first[1] == "height":
                    first = (orient, why, warn)
            # A block at the image border fails the smaller models as "merged" or "too big" first.
            # Report the cause that applies to every model.
            if cut is not None and not matches:
                first = cut
            matches.sort(key=lambda match: match[0])
            alternatives, pending = [], []
            # Two thicknesses in the same resting pose differ only across the top. When the long
            # edge reads short, the top is truncated and the bleed estimated from it is not a
            # measurement of the short edge: a 10 mm top with a lost end can fit the 20 mm model.
            truncated = (len(matches) >= 2 and matches[0][1].orient == matches[1][1].orient
                         and matches[0][1].kind != matches[1][1].kind and min(matches[0][3], matches[1][3]) < -0.004)
            if len(matches) >= 2 and (matches[1][0] - matches[0][0] < 0.002 or truncated):
                first = (matches[0][1].orient, "ambiguous", None)
                pending = [m[1] for m in matches if m[0] - matches[0][0] < 0.002 or truncated]
                alternatives = [{"kind": detection.kind, "orient": detection.orient} for detection in pending]
                matches.clear()
            if matches and len(cfg.block_kinds) > 1:
                candidate = matches[0][1]
                if candidate.kind == "thin" and candidate.orient in ("upright", "side"):
                    # Half of a thick narrow face with missing stereo returns can look
                    # exactly like a thin one. Look for a depth drop beyond BOTH long edges.
                    ax = np.array([np.cos(yaw0), np.sin(yaw0)])
                    ay = np.array([-ax[1], ax[0]])
                    a, b = np.meshgrid(np.linspace(-0.35, 0.35, 9) * le, se / 2 + np.array([0.004, 0.006, 0.008]))
                    top_height = float(np.median(hmap[comp] + local_floor[comp]))
                    top_colour = None
                    if lab_img is not None:
                        top_colour = _top_colour(lab_img, table, T_base_cam, frame.K, candidate,
                                                 *footprints[(candidate.kind, candidate.orient)])
                    for sign in (-1, 1):
                        probes = c0 + a.ravel()[:, None] * ax + sign * b.ravel()[:, None] * ay
                        # Project at TOP height: the ray past a real edge can land on
                        # table several mm sideways, especially at the edge of a wide scan.
                        zfloor = -(probes @ table.n[:2] + table.d) / table.n[2]
                        world = np.column_stack((probes, zfloor)) + table.n * top_height
                        u, v = np.round(project(world, T_base_cam, frame.K)).astype(int).T
                        valid = (u >= 0) & (v >= 0) & (u < img_w) & (v < img_h)
                        top_depth = (world[valid] - T_base_cam[:3, 3]) @ T_base_cam[:3, 2]
                        depth = frame.depth[v[valid], u[valid]]
                        below = depth > top_depth + 0.005
                        if np.count_nonzero(below) >= 0.35 * len(probes):
                            continue
                        # A shadow across a partly measured thick top can have its own
                        # colour. Accept missing-depth rays only if they resemble a measured
                        # lower surface farther out on the same side and differ from the top.
                        level = (depth > 0) & (np.abs(depth - top_depth) < 0.004)
                        if top_colour is not None and np.count_nonzero(level) < 0.15 * len(probes) and np.any(depth <= 0):
                            offset = sign * .015 * ay
                            outer = world + [offset[0], offset[1], -(offset @ table.n[:2]) / table.n[2]]
                            ou, ov = np.round(project(outer, T_base_cam, frame.K)).astype(int).T
                            both = valid & (ou >= 0) & (ov >= 0) & (ou < img_w) & (ov < img_h)
                            outer_top_depth = (outer[both] - T_base_cam[:3, 3]) @ T_base_cam[:3, 2]
                            background = frame.depth[ov[both], ou[both]] > outer_top_depth + .005
                            blind = frame.depth[v[both], u[both]] <= 0
                            seen = lab_img[v[both], u[both]]
                            reference = lab_img[ov[both], ou[both]]
                            agrees = ((_colour_distance(seen, reference) <= SAME_COLOUR)
                                      & (_colour_distance(seen, top_colour) > 1.5 * SAME_COLOUR))
                            if np.count_nonzero(below) + np.count_nonzero(blind & background & agrees) >= .6 * len(probes):
                                candidate.outline_source = "depth+colour"
                                continue
                        first = (candidate.orient, "unseen edge", "missing depth beside a narrow supply face")
                        alternatives = [{"kind": kind, "orient": candidate.orient} for kind in cfg.block_kinds]
                        matches.clear()
                        break
            if not matches and first[1] == "merged" and top_count == 1 and not uniform and not (colour_edges or stock_overview):
                # Blocks knocked over in the build area often end up end to end, one leaning on the
                # other. Split such an outline; only an unobstructed member can be picked.
                nearest = min(grp, key=lambda s_: abs(hh - heights[s_]))
                flat = [nearest] if nearest[1] == "flat" and abs(hh - heights[nearest]) <= tols[nearest] else []
                pair = (_split_flat_pair(pts, hmap, (x0, y0), cell, shapes[flat[0]], max_rim)
                        if len(flat) == 1 else None)
                if pair is not None and sum(m[2] > 0.08 for m in pair) <= 1:
                    kind, orient = flat[0]
                    dims = shapes[flat[0]]
                    floor = float(np.median(local_floor[comp]))
                    leaning = any(m[2] > 0.08 for m in pair)
                    for centre, inward, slope in pair:
                        yaw = float(np.arctan2(inward[1], inward[0]))
                        if leaning and slope <= 0.08:
                            rejected.append({"orient": orient, "x": float(centre[0]), "y": float(centre[1]), "yaw": yaw,
                                             "height": hh, "size_mm": [round(float(dims[0]) * 1000, 1), round(float(dims[1]) * 1000, 1)],
                                             "why": "under another block", "reobserve": False, "candidates": []})
                            continue
                        F = table.frame(centre, yaw)
                        F[:3, 3] += table.n * floor
                        T = g.block_pose_on(F, orient, dims)
                        if slope > 0.08:
                            # Pivot about the bottom edge of its outer end, which still rests on the table.
                            tilt = np.arctan(slope)
                            u, up = F[:3, 0], F[:3, 2]
                            k = np.cross(u, up)
                            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                            R = np.eye(3) + np.sin(tilt) * K + (1 - np.cos(tilt)) * K @ K
                            pivot = T[:3, 3] - u * dims[0] / 2 - up * dims[2] / 2
                            T[:3, :3] = R @ T[:3, :3]
                            T[:3, 3] = pivot + R @ (T[:3, 3] - pivot)
                        dets.append(Detection(orient, np.asarray(T[:2, 3]), yaw, hh, (dims[0], dims[1]), 0.5, T, kind,
                                              outline_source="depth split"))
                    grow = max(int(round(0.005 / cell)), 1)
                    taken |= cv2.dilate(comp.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
                    continue
            if not matches:
                if first[1] == "merged" and (colour_edges or stock_overview):
                    # A colour face can identify one member, but cannot resolve a
                    # shared depth outline when the gap between two blocks is blind.
                    merged_components.append((hh, le, area * cell**2, x_, y_, sub, top_count > 1))
                rejected.append({"orient": first[0], "x": float(c0[0]), "y": float(c0[1]), "yaw": float(yaw0),
                                 "height": hh, "size_mm": [round(le * 1000, 1), round(se * 1000, 1)], "why": first[1],
                                 "reobserve": bool(alternatives), "candidates": alternatives})
                if pending:
                    by_colour.append((rejected[-1], pending))
                if first[2]:
                    info["warnings"].append(first[2])
                continue
            _, det, rim_ok, _ = matches[0]
            if rim_ok is not None:
                rims.append(rim_ok)
            dets.append(det)
            # lower layers must not re-detect the skirt of this block
            grow = max(int(round(0.005 / cell)), 1)
            taken |= cv2.dilate(comp.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))

    if by_colour and lab_img is not None:
        for det in _settle_by_colour(lab_img, table, T_base_cam, frame.K, dets, by_colour, footprints, rejected):
            dets.append(det)
    if colour_edges or stock_overview:
        height_image = np.full(frame.depth.shape, np.nan, np.float32)
        height_image[pixels[inbox, 0], pixels[inbox, 1]] = h[inbox]
        faces, disputed = _colour_stock(frame, T_base_cam, table, roi, shapes, height_image, local_floor,
                                         np.array([x0, y0]), cell, stock_overview, dets)
        for det, alternatives in disputed:
            dets.remove(det)
            rejected.append({"orient": det.orient, "x": float(det.xy[0]), "y": float(det.xy[1]), "yaw": det.yaw,
                             "height": det.height, "size_mm": np.round(np.array(det.size) * 1000, 1).tolist(),
                             "why": "uncertain material", "reobserve": True,
                             "candidates": [{"kind": kind, "orient": det.orient} for kind in sorted(alternatives)]})
        # A close-up only refines its intended jaw target. Sector searches and the
        # overview also use independently supported outlines to correct stock types.
        if target is not None:
            faces = [face for face in faces if np.linalg.norm(face.xy - target[2]) < .030]
        confirmed = []
        for face in faces:
            # Only veto a face whose centre lies on the very same foreground
            # component, too large for a single face even with stereo bleed.
            # Comparing its longest span with the diagonal also covers noisy PCA headings.
            fx, fy = np.floor((face.xy - [x0, y0]) / cell).astype(int)
            largest = np.array(footprints[(face.kind, face.orient)]) + 2 * max_rim + 2 * cell
            if any(abs(level - face.height) <= pc["h_tol"]
                   and (multiple_tops or length > np.linalg.norm(largest) or area > np.prod(largest))
                   and 0 <= fy - y < blob.shape[0] and 0 <= fx - x < blob.shape[1] and blob[fy - y, fx - x]
                   for level, length, area, x, y, blob, multiple_tops in merged_components):
                continue
            near = [d for d in dets if np.linalg.norm(d.xy - face.xy) < .015]
            if len(near) > 1:
                continue
            confirmed.append(face)
            if not near:
                dets.append(face)
            else:
                d = near[0]
                yaw_error = abs(g.wrap_pi(2 * (d.yaw - face.yaw))) / 2
                if ((d.kind, d.orient) != (face.kind, face.orient)
                        or np.linalg.norm(d.xy - face.xy) > .002 or yaw_error > np.radians(6)):
                    dets[dets.index(d)] = face
        # A partial depth top and the lower stereo skirt can belong to the same
        # confirmed cuboid. Keep merged, cut-off or larger regions as collision obstacles.
        def explained(fragment, face):
            if fragment["why"] in ("merged", "cut off") or np.linalg.norm(face.xy - [fragment["x"], fragment["y"]]) >= .012:
                return False
            dims = shapes[(face.kind, face.orient)]
            footprint = np.array(g.block_footprint(face.orient, dims))
            return (fragment["height"] <= g.block_height(face.orient, dims) + .008
                    and np.all(np.array(fragment["size_mm"]) / 1000 <= footprint + 4 * max_rim))

        rejected = [r for r in rejected if not any(explained(r, face) for face in confirmed)]
    if lab_img is not None and len(cfg.block_kinds) > 1:
        def floor_at(xy):
            fx, fy = np.clip(((np.asarray(xy) - [x0, y0]) / cell).astype(int), 0, [W - 1, H - 1])
            return float(local_floor[fy, fx])
        _flat_material(lab_img, table, T_base_cam, frame.K, dets, rejected, footprints, shapes, floor_at)
    for entry in rejected:
        if entry["why"] == "ambiguous":
            info["warnings"].append(f"block at ({entry['x']:.3f}, {entry['y']:.3f}) has an ambiguous size or orientation")
    info["rejected"] = [r for r in rejected]
    info["rim_mm"] = float(np.median(rims) * 1000) if rims else None
    info["valid_depth"] = float((frame.depth > 0).mean())
    info["hmap_shape"] = [int(H), int(W)]
    debug = draw_detections(debug, dets, T_base_cam, frame.K, cfg, table)
    for r in rejected:                                   # show what was seen but not accepted, and why
        z = table.z_at((r["x"], r["y"])) + r["height"]
        px = project(np.array([[r["x"], r["y"], z]]), T_base_cam, frame.K)[0]
        if 0 <= px[0] < debug.shape[1] and 0 <= px[1] < debug.shape[0]:
            p_ = (int(px[0]), int(px[1]))
            cv2.drawMarker(debug, p_, (255, 220, 0), cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
            label = r["why"]
            if label == "depth patch too small":
                label = f"small depth patch {r['size_mm'][0]:.0f} x {r['size_mm'][1]:.0f} mm"
            cv2.putText(debug, label, (p_[0] + 8, p_[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(debug, label, (p_[0] + 8, p_[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 0), 1, cv2.LINE_AA)
    return dets, debug, table, info


def project(Pb: np.ndarray, T_base_cam: np.ndarray, K: np.ndarray) -> np.ndarray:
    """base_link points (N, 3) -> pixels (N, 2)."""
    Tcb = g.inv_T(T_base_cam)
    Pc = Pb @ Tcb[:3, :3].T + Tcb[:3, 3]
    z = np.maximum(Pc[:, 2], 1e-6)
    return np.column_stack([K[0, 0] * Pc[:, 0] / z + K[0, 2], K[1, 1] * Pc[:, 1] / z + K[1, 2]])


def _top_corners(table: Plane, xy, yaw, long_edge, short_edge, height):
    T = table.frame(xy, yaw)
    corners = np.array([[a * long_edge / 2, b * short_edge / 2, height]
                        for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])
    return corners @ T[:3, :3].T + T[:3, 3]


def draw_detections(img: np.ndarray, dets: list[Detection], T_base_cam, K, cfg: Config, table: Plane | None) -> np.ndarray:
    out = img.copy()
    plane = table or Plane.level(cfg.table_z)
    for i, dt in enumerate(dets):
        dims = cfg.dims_for(dt.kind)
        le, se = g.block_footprint(dt.orient, dims)
        Hh = g.block_height(dt.orient, dims)
        px = project(_top_corners(plane, dt.xy, dt.yaw, le, se, Hh), T_base_cam, K)
        col = COLORS[dt.orient]
        cv2.polylines(out, [np.round(px).astype(np.int32)], True, col, 2, cv2.LINE_AA)
        ctr = np.round(px.mean(0)).astype(int)
        label = f"{i} {dt.kind}" if len(cfg.block_kinds) > 1 else str(i)
        cv2.putText(out, label, (int(ctr[0]) + 6, int(ctr[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (int(ctr[0]) + 6, int(ctr[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return out


def draw_polygon(img: np.ndarray, poly_xy: np.ndarray, z: float | np.ndarray, T_base_cam, K, color, thickness: int = 2,
                 label: str | None = None) -> np.ndarray:
    """Overlay a table-plane polygon (base_link xy) on a camera image (in place)."""
    P = np.column_stack([poly_xy, np.broadcast_to(z, len(poly_xy))])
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


def _measure_top(mask, lo, hi, centre, neighbour_centres=()):
    """Measure a separated, fully visible rectangular top in the build frame [mm]."""
    expected = np.asarray(hi[:2]) - lo[:2]
    target = (np.asarray(lo[:2]) + hi[:2]) / 2
    # The window may include a neighbour. Accept only a complete outline with this
    # physical size and with one unambiguous association to the predicted target.
    x0, y0 = np.maximum(np.floor(lo[:2] + centre - 24).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(hi[:2] + centre + 24).astype(int), mask.shape[::-1])
    sub = mask[y0:y1, x0:x1].astype(np.uint8)
    if not sub.size:
        return None
    sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = []
    long_e, short_e = sorted(expected, reverse=True)
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 0.65 * np.prod(expected) <= area <= 1.4 * np.prod(expected):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w >= sub.shape[1] or y + h >= sub.shape[0]:
            continue
        pts = contour[:, 0, :].astype(float) + [x0 + 0.5, y0 + 0.5] - centre
        c, yaw, le, se = _pca_rect(pts / 1000)
        if abs(le * 1000 - long_e) > 6 or abs(se * 1000 - short_e) > 6:
            continue
        c, yaw, rim, rms = _fit_rect(pts / 1000, c, yaw, long_e / 1000, short_e / 1000)
        delta = c * 1000 - target
        if abs(rim) > 0.003 or rms > 0.0018 or np.linalg.norm(delta) > 22:
            continue
        # A nearby block of the same height can also fit inside the search window.
        # Never use its contour to repair the absent block next to it.
        if any(np.linalg.norm(c * 1000 - neighbour) <= np.linalg.norm(delta) + 2 for neighbour in neighbour_centres):
            continue
        angle = yaw - (np.pi / 2 if expected[0] < expected[1] else 0)
        angle = float(np.degrees(g.wrap_pi(2 * angle)) / 2)
        candidates.append((np.linalg.norm(delta), delta, angle))
    candidates.sort(key=lambda v: v[0])
    if not candidates or len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 5:
        return None
    _, delta, angle = candidates[0]
    return {"offset_mm": delta.tolist(), "yaw_error_deg": angle}


def _partial_top(mask, lo, hi, centre, neighbours):
    """Fit two or more visible ends of a covered rectangle, only with depth at all four physical corners."""
    xy = (lo[:2] + hi[:2]) / 2
    x0, y0 = np.maximum(np.floor(lo[:2] + centre - 10).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(hi[:2] + centre + 10).astype(int), mask.shape[::-1])
    sub = mask[y0:y1, x0:x1].astype(np.uint8)
    if not sub.size:
        return None
    sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(sub)
    area = np.prod(hi[:2] - lo[:2])
    ids = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= max(12, 0.025 * area)) + 1
    ys, xs = np.nonzero(np.isin(labels, ids))
    touches_crop = np.any((xs == 0) | (ys == 0) | (xs + 1 == x1 - x0) | (ys + 1 == y1 - y0))
    if len(xs) < 0.28 * area or touches_crop:
        return None
    pix = np.column_stack([xs + x0, ys + y0]).astype(np.int32)
    pts = pix + 0.5 - centre
    if any(np.any(np.linalg.norm(pts - other, axis=1) + 2 < np.linalg.norm(pts - xy, axis=1)) for other in neighbours):
        return None
    # The middle of the face may be completely hidden. The convex hull proposes a rectangle;
    # only points from the original depth returns can supply the corner evidence below.
    hull = np.zeros_like(mask, np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(pix), 1)
    fit = _measure_top(hull, lo, hi, centre, neighbours)
    if fit is None:
        return None
    R = g.rot_z(np.radians(fit["yaw_error_deg"]))[:2, :2]
    half = (hi[:2] - lo[:2]) / 2
    corners = (np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) * half) @ R.T + xy + fit["offset_mm"]
    raw = mask[pix[:, 1], pix[:, 0]].astype(bool)
    if min(np.count_nonzero(np.linalg.norm(pts[raw] - p, axis=1) <= 3) for p in corners) < 3:
        return None
    return fit


def _top_plane(hmap, seen, centre, lo, hi, z0, outline):
    """Fit the exposed inner face away from stereo edges. All coordinates are in build-frame mm."""
    xy = (lo[:2] + hi[:2]) / 2 + np.asarray(outline.get("offset_mm", (0, 0)))
    R = g.rot_z(np.radians(outline.get("yaw_error_deg", 0)))[:2, :2]
    inner = (hi[:2] - lo[:2]) / 2 - 2
    extent = np.abs(R) @ inner
    x0, y0 = np.maximum(np.floor(xy + centre - extent).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(xy + centre + extent).astype(int), hmap.shape[::-1])
    ys, xs = np.nonzero(seen[y0:y1, x0:x1])
    uv = (np.column_stack([xs + x0, ys + y0]) + 0.5 - centre - xy) @ R
    z = hmap[y0 + ys, x0 + xs] - z0 - hi[2]
    take = (np.all(abs(uv) <= inner, axis=1) & (abs(z) < 13)
            & (z + hi[2] > lo[2] + 3))  # exclude table or supporting top visible past a displaced edge
    uv, z = uv[take], z[take]
    min_cells = max(12, int(4 * np.prod(inner) * 0.35))
    if len(z) < min_cells:
        return {}
    X = np.column_stack([uv, np.ones(len(z))])
    fit = np.linalg.lstsq(X, z, rcond=None)[0]
    residual = z - X @ fit
    keep = abs(residual - np.median(residual)) < 2.5
    if keep.sum() < min_cells:
        return {}
    # A small contiguous patch or just one end cannot establish that a bridge is level.
    quadrants = 2 * (uv[keep, 0] > 0).astype(int) + (uv[keep, 1] > 0)
    if np.min(np.bincount(quadrants, minlength=4)) < max(2, min_cells // 8):
        return {}
    slope_x, slope_y, dz = np.linalg.lstsq(X[keep], z[keep], rcond=None)[0]
    rise = float(abs(slope_x) * (hi[0] - lo[0]) + abs(slope_y) * (hi[1] - lo[1]))
    return {"top_dz_mm": float(dz), "top_rise_mm": rise,
            "top_tilt_deg": float(np.degrees(np.arctan(np.hypot(slope_x, slope_y))))}


def _mask_foreground_returns(visible, hmap, z0, top, boxes, camera, centre, rim, tol):
    """Exclude measured canopy/side returns that project into a partially covered support."""
    ys, xs = np.nonzero(visible & (hmap - z0 > top + tol))
    if not xs.size or camera[2] <= top:
        return
    xy = np.column_stack([xs + 0.5, ys + 0.5]) - centre
    z = hmap[ys, xs] - z0
    # The camera ray through a cell on the support crosses an overlying part
    # at a different XY. Stereo foreground bleed broadens that boundary.
    fraction = (z - top) / (camera[2] - top)
    at_foreground = xy + (camera[:2] - xy) * fraction[:, None]
    for lo, hi in boxes:
        if hi[2] <= top:
            continue
        fits = ((z >= lo[2] - tol) & (z <= hi[2] + tol)
                & np.all(at_foreground >= np.asarray(lo[:2]) - rim, axis=1)
                & np.all(at_foreground <= np.asarray(hi[:2]) + rim, axis=1))
        visible[ys[fits], xs[fits]] = False


def measure_structure(frame, T_base_cam: np.ndarray, cfg: Config, T_base_build: np.ndarray, blocks_mm: list,
                      table: Plane | None = None) -> dict:
    """Compare the measured top-height map of the build area with the expected one.

    ``blocks_mm`` = [(lo(3), hi(3))] axis-aligned boxes in the build frame [mm] that should be present.
    For every block returns the fraction of its visible top face found at the right height and the
    mean height error; used to verify a placement.
    """
    Pc, _ = deproject(frame.depth, frame.K)
    out = {"blocks": [{"index": i, "visible": False, "pose_verified": False, "status": "unknown"} for i in range(len(blocks_mm))],
           "ok": False}
    if len(Pc) < 1000 or not blocks_mm:
        return out
    P = Pc @ T_base_cam[:3, :3].T + T_base_cam[:3, 3]
    Tbb = g.inv_T(T_base_build)
    Q = (P @ Tbb[:3, :3].T + Tbb[:3, 3]) * 1000.0           # build frame, mm
    size = np.array(cfg["workspace"]["build"]["size"]) * 1000.0
    max_height = max(hi[2] for _, hi in blocks_mm)
    sel = (np.abs(Q[:, 0]) < size[0] / 2 + 20) & (np.abs(Q[:, 1]) < size[1] / 2 + 20) & (Q[:, 2] > -12) & (Q[:, 2] < max_height + 35)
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
    # Heights are judged against the table as it appears in this very image (bare table around the
    # structure), so a few mm of depth bias between two camera poses cannot fake a wrong placement.
    bare = seen & (cv2.dilate((owner >= 0).astype(np.uint8), np.ones((31, 31), np.uint8)) == 0)
    bare_count = int(bare.sum())
    z0 = float(np.median(hmap[bare])) if bare_count > 400 else 0.0
    height_referenced = bare_count > 400 and abs(z0) <= 15.0
    if not height_referenced:
        z0 = 0.0
    out["table_mm"] = z0
    out["camera_xy"] = T_base_cam[:2, 3].tolist()
    tol = 5.0
    ok_all = True
    any_visible = False
    centre = np.array([W / 2, H / 2])
    camera = (Tbb @ T_base_cam)[:3, 3] * 1000
    rim_mm = cfg["perception"]["max_rim"] * 1000 + 0.5  # include the half-cell rasterization error
    for bi, (lo, hi) in enumerate(blocks_mm):
        m = (owner == bi)
        area = max(float(np.prod(np.asarray(hi[:2]) - lo[:2])), 1.0)
        exposed = min(float(m.sum()) / area, 1.0)
        out["blocks"][bi]["expected_visible_fraction"] = exposed
        m_in = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0     # ignore the 2 mm rim
        if m_in.sum() < 12:
            out["blocks"][bi]["status"] = "occluded"
            continue
        vis = m_in & seen
        if exposed < 0.95:
            _mask_foreground_returns(vis, hmap, z0, hi[2], blocks_mm, camera, centre, rim_mm, tol)
        if vis.sum() < max(12, 0.35 * m_in.sum()):
            if exposed < 0.65:
                # A cap leaves only a narrow rim on its support. Stereo cameras
                # lose depth at that discontinuity even when the cap itself is seen.
                out["blocks"][bi]["status"] = "occluded"
            else:
                ok_all = False
            continue
        err = hmap[vis] - z0 - hi[2]
        good = float((np.abs(err) < tol).mean())
        # is there a surface of that height at all, even if not exactly there (block shifted)?
        foot = np.zeros((H, W), np.uint8)
        foot[int(round(lo[1] + H / 2)):int(round(hi[1] + H / 2)), int(round(lo[0] + W / 2)):int(round(hi[0] + W / 2))] = 1
        grown = (cv2.dilate(foot, np.ones((25, 25), np.uint8)) > 0) & seen
        near = float(min((np.abs(hmap[grown] - z0 - hi[2]) < tol).sum() / max(int(foot.sum()), 1), 1.0))
        any_visible = True
        status = "ok" if good >= 0.55 else "missing"
        res = {"index": bi, "visible": True, "expected_visible_fraction": exposed, "match": good,
               "near": near, "dz_mm": float(np.median(err)),
               "above_support_fraction": float(np.mean(hmap[vis] - z0 > lo[2] + 3)),
               "height_referenced": height_referenced}
        res["pose_verified"] = False
        if exposed >= 0.25:
            neighbours = [(other_lo[:2] + other_hi[:2]) / 2 for i, (other_lo, other_hi) in enumerate(blocks_mm)
                          if i != bi and abs(other_hi[2] - hi[2]) < tol]
            lo, hi = np.asarray(lo), np.asarray(hi)
            covered = m.sum() < 0.95 * foot.sum()
            def outline_at(z):
                fit = _partial_top if covered else _measure_top
                return fit((abs(hmap - z0 - z) < tol) & seen, lo, hi, centre, neighbours)
            outline = outline_at(hi[2])
            median_z = hi[2] + res["dz_mm"]
            if outline is None and tol <= abs(res["dz_mm"]) < 12 and median_z > lo[2] + 3:
                outline = outline_at(median_z)
            if outline is not None:
                res.update(outline)
                res.update(pose_verified=True, outline="visible corners" if covered else "full")
                shifted = (np.linalg.norm(outline["offset_mm"]) > cfg["motion"]["check_tol"] * 1000
                           or abs(outline["yaw_error_deg"]) > cfg["motion"]["check_tol_deg"])
                status = "shifted" if shifted else "ok"
            if not covered:
                res.update(_top_plane(hmap, seen, centre, lo, hi, z0, outline or {}))
            if (abs(res.get("top_dz_mm", 0)) >= tol or res.get("top_rise_mm", 0) >= tol):
                status = "height"
            elif not covered and outline is not None and "top_dz_mm" not in res:
                status = "unknown"
        res["status"] = status
        out["blocks"][bi] = res
        if status != "ok":
            ok_all = False
    out["ok"] = ok_all and any_visible
    return out
