"""Placement check by render-and-compare.

The build area is not searched for unknown objects: every block placed so far has a known
size and an estimated pose. For the block just released, hypotheses (position, heading, lean,
stock type, not there) are rendered as boxes together with the other blocks and the table into
each wrist view and compared with independent cues:

* depth - the measured surface against the rendered one (robust, missing returns ignored);
* RGB edges - every visible edge of the hypothesised box against oriented image edges
  (silhouette and the crease between top and side faces, so a 10 mm top is not the only cue);
* table appearance - pixels rendered as table should look like the bare table in this frame and
  pixels rendered as a block should not (scene-local chroma, no colour tied to a stock type);
* face uniformity - each rendered face of the block is one printed surface under one light, so
  its pixels should share one appearance (a dark slot inside a "wide top" is two blocks).

Pixels the camera cannot measure for a given scene - the floor of a narrow slot between two
blocks, blind to stereo and in shadow - are neutral. The cost of a hypothesis is summed over
the views, so every view adds evidence instead of casting a vote, and a view that cannot fit
a top outline still constrains the pose.

Units: all costs are sums of per-sample costs in [0, 1] divided by 100.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import geometry as g

STRIDE = 2                 # rendered pixel grid [px]
DEPTH_TAU = 0.008          # truncation of the depth residual [m]
EDGE_TAU_PX = 6.0          # truncation of the edge distance [px]
EDGE_NEUTRAL = 0.6         # edge cost of an image point with no particular edge: below it is evidence for the box
EDGE_WEIGHT = 4.0          # one edge sample (1 mm of edge) against one rendered depth sample (2 x 2 px)
ORIENT_BINS = 6            # edge direction bins over 180 deg
FACE_TAU = 14.0            # appearance distance (Lab, lightness halved) that counts as a different surface
FACE_NEUTRAL = 0.5         # face-uniformity cost of a pixel that says nothing either way
SLOT_STEP = 0.010          # a surface this much deeper than both sides of ...
SLOT_WIDTH = 0.013         # ... a slot up to this wide [m] is blind to stereo depth and dark in colour
NEUTRAL = 0.5              # cost of a pixel whose depth or colour cannot be predicted
OVERLAP_COST = 1000.0      # a box inside another block is impossible

# Priors on the released block. It left the jaws at its target: shifts of a few mm and turns of a
# few degrees are common, more needs evidence. A lean adds two parameters and must pay for them.
SHIFT_SIGMA_MM = 6.0
TURN_SIGMA_DEG = 10.0
PRIOR_CAP = 3.0            # a large real error is still found when the views show it clearly
LEAN_OCCAM = 1.0           # cost of introducing a lean at all ...
LEAN_PER_DEG = 0.03        # ... and per degree

# Decisions (cost units).
PRESENT_MARGIN = 3.0       # absent must be this much worse (or better) to decide presence
KIND_MARGIN = 2.0          # another stock type must be this much worse to name the type
SPREAD_MARGIN = 1.0        # a pose within this cost of the best is indistinguishable from it
CONFIDENT_MM = 2.0
CONFIDENT_DEG = 4.0
UPRIGHT_TILT_DEG = 8.0     # a confident pose must also be resting, not leaning


@dataclass
class Box:
    T: np.ndarray          # centre pose in base frame
    half: np.ndarray       # half extents along the box axes [m]


@dataclass
class View:
    """One wrist frame with everything that does not depend on the hypothesis."""
    color: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    T_base_cam: np.ndarray
    edge_dt: list = field(init=False)
    chroma: np.ndarray = field(init=False)
    lab: np.ndarray = field(init=False)

    def __post_init__(self):
        grey = cv2.cvtColor(self.color, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(grey, (3, 3), 0)
        noise = float(np.median(cv2.absdiff(grey, blur)[::4, ::4]))
        low = max(10.0, 5 * noise)
        edges = cv2.Canny(blur, low, 2.5 * low, L2gradient=True) > 0
        gx = cv2.Sobel(blur.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        # Direction of the edge line (perpendicular to the gradient), folded to [0, pi).
        theta = np.mod(np.arctan2(gy, gx) + np.pi / 2, np.pi)
        bins = np.floor(theta / np.pi * ORIENT_BINS).astype(int) % ORIENT_BINS
        self.edge_dt = []
        for b in range(ORIENT_BINS):
            near = edges & ((bins == b) | (bins == (b + 1) % ORIENT_BINS) | (bins == (b - 1) % ORIENT_BINS))
            self.edge_dt.append(cv2.distanceTransform((~near).astype(np.uint8), cv2.DIST_L2, 3))
        lab = cv2.cvtColor(cv2.GaussianBlur(self.color, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
        lab[..., 0] *= 0.5                      # shading changes lightness more than hue
        self.lab = lab
        self.chroma = lab[..., 1:]


def _project(P, T_base_cam, K):
    Tcb = g.inv_T(T_base_cam)
    Pc = P @ Tcb[:3, :3].T + Tcb[:3, 3]
    z = Pc[:, 2]
    zz = np.maximum(z, 1e-6)
    return np.column_stack([K[0, 0] * Pc[:, 0] / zz + K[0, 2], K[1, 1] * Pc[:, 1] / zz + K[1, 2]]), z


def _box_hit(o, D, box: Box, faces: bool = False):
    """Ray parameter (= camera depth, the rays have unit optical-axis component) of the first hit, inf if
    none; with ``faces`` also the index of the entered face (2 * axis + side)."""
    R, p = box.T[:3, :3], box.T[:3, 3]
    ol = R.T @ (o - p)
    Dl = D @ R
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / np.where(np.abs(Dl) < 1e-12, 1e-12, Dl)
        t1 = (-box.half - ol) * inv
        t2 = (box.half - ol) * inv
    near = np.minimum(t1, t2)
    tmin = near.max(axis=1)
    tmax = np.maximum(t1, t2).min(axis=1)
    hit = (tmax >= tmin) & (tmin > 0)
    t = np.where(hit, tmin, np.inf)
    if not faces:
        return t
    axis = near.argmax(axis=1)
    side = (np.take_along_axis(Dl, axis[:, None], 1)[:, 0] < 0).astype(int)
    return t, 2 * axis + side


_EDGES = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
_CORNERS = np.array([[(i >> 0) & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], float) * 2 - 1


def box_edges(box: Box, spacing: float = 0.001):
    """Points every ``spacing`` along the 12 edges (N, 3), the edge index of each point and the corners."""
    corners = (_CORNERS * box.half) @ box.T[:3, :3].T + box.T[:3, 3]
    pts, ids = [], []
    for k, (a, b) in enumerate(_EDGES):
        n = max(4, int(np.linalg.norm(corners[b] - corners[a]) / spacing))
        s = (np.arange(n) + 0.5) / n
        pts.append(corners[a] + s[:, None] * (corners[b] - corners[a]))
        ids.append(np.full(n, k))
    return np.concatenate(pts), np.concatenate(ids), corners


class Scene:
    """The views, the table and the fixed blocks, cropped around the block under test."""

    def __init__(self, views: list[View], table, others: list[Box], region: np.ndarray, reference: Box | None = None):
        """``region``: (N, 3) base-frame points that bound every hypothesis of the block under test.
        ``reference``: the planned block; the blind slots are taken from the planned scene, so every
        hypothesis is judged on the same pixels."""
        self.views, self.table, self.others = views, table, others
        self.crops = []
        for v in views:
            c = self._crop(v, table, others, region)
            if c is not None:
                t = c["t_other"]
                if reference is not None:
                    t = np.minimum(t, _box_hit(c["o"], c["D"], reference))
                grid = np.where(np.isfinite(t), t, 10.0).reshape(c["shape"]).astype(np.float32)
                # The floor of a narrow slot between two blocks is out of sight of one stereo camera or
                # the projector and in shadow: its depth and colour are not predicted. An opening of the
                # rendered depth (min, then max) removes exactly the valleys narrower than the kernel.
                c["shadow"] = (grid - cv2.morphologyEx(grid, cv2.MORPH_OPEN, c["kernel"]) > SLOT_STEP).ravel()
            self.crops.append(c)

    @staticmethod
    def _crop(v: View, table, others, region):
        px, z = _project(region, v.T_base_cam, v.K)
        h, w = v.depth.shape
        if np.any(z <= 0.05):
            return None
        x0, y0 = np.floor(px.min(0) - 12).astype(int)
        x1, y1 = np.ceil(px.max(0) + 12).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        gu, gv = np.arange(x0, x1, STRIDE), np.arange(y0, y1, STRIDE)
        us, vs = np.meshgrid(gu, gv)
        us, vs = us.ravel(), vs.ravel()
        K = v.K
        Dc = np.column_stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(len(us))])
        D = Dc @ v.T_base_cam[:3, :3].T
        o = v.T_base_cam[:3, 3]
        # Table and fixed blocks: rendered once.
        n, d = table.n, table.d
        with np.errstate(divide="ignore", invalid="ignore"):
            t_tab = -(o @ n + d) / (D @ n)
        t_tab = np.where(t_tab > 0, t_tab, np.inf)
        t_other = t_tab.copy()
        lab_other = np.full(len(us), -1)
        for k, b in enumerate(others):
            t = _box_hit(o, D, b)
            upd = t < t_other
            t_other[upd] = t[upd]
            lab_other[upd] = k
        obs = v.depth[vs, us].astype(np.float64)
        valid = obs > 0
        # Anything well above the tallest hypothesis (fingers, cable) is not part of the comparison.
        top = max([region[:, 2].max()] + [b.T[2, 3] + (np.abs(b.T[:3, :3]) @ b.half)[2] for b in others])
        with np.errstate(divide="ignore", invalid="ignore"):
            t_top = (top + 0.015 - o[2]) / D[:, 2]
        valid &= ~(obs < t_top)
        # Bare table appearance in this frame: rendered table that also measures table depth.
        chroma = v.chroma[vs, us]
        bare = (lab_other == -1) & valid & (np.abs(obs - t_tab) < 0.003)
        table_like = None
        if bare.sum() > 30:
            ref = np.median(chroma[bare], axis=0)
            spread = float(np.median(np.linalg.norm(chroma[bare] - ref, axis=1)))
            table_like = np.linalg.norm(chroma - ref, axis=1) < max(6.0, 3.0 * spread)
        width = SLOT_WIDTH * K[0, 0] / max(float(np.median(t_other[np.isfinite(t_other)])), 0.1) / STRIDE
        kernel = np.ones((int(np.ceil(width)) | 1,) * 2, np.uint8)
        return dict(o=o, D=D, us=us, vs=vs, t_other=t_other, lab_other=lab_other, obs=obs, kernel=kernel,
                    valid=valid, table_like=table_like, lab=v.lab[vs, us], shape=(len(gv), len(gu)), x0=x0, y0=y0)

    def cost(self, box: Box | None, detail: bool = False):
        """Summed cost of the block under test at ``box`` (None: not there) over all views."""
        total, parts = 0.0, []
        for v, c in zip(self.views, self.crops):
            if c is None:
                parts.append(None)
                continue
            n = len(c["us"])
            if box is not None:
                t_box, face = _box_hit(c["o"], c["D"], box, faces=True)
            else:
                t_box, face = np.full(n, np.inf), np.zeros(n, int)
            mine = t_box < c["t_other"]
            t = np.where(mine, t_box, c["t_other"])
            shadow = c["shadow"]
            # Sums, not means: the evidence is what this block changes, not the share of the crop it covers.
            r = np.minimum(np.abs(c["obs"] - t), DEPTH_TAU) / DEPTH_TAU
            r = np.where(shadow, NEUTRAL, r)
            depth_cost = float(r[c["valid"]].sum()) / 100
            colour_cost = 0.0
            if c["table_like"] is not None:
                rendered_table = ~mine & (c["lab_other"] == -1)
                miss = np.where(shadow, NEUTRAL, (rendered_table != c["table_like"]).astype(float))
                colour_cost = float(miss.sum()) / 100
            face_cost = 0.0
            edge_cost = 0.0
            if box is not None and mine.any():
                # One printed face under one light has one appearance; its middle is measured away
                # from the silhouette, where pixels mix with whatever lies behind.
                inner = mine.reshape(c["shape"]).astype(np.uint8)
                inner = (cv2.erode(inner, np.ones((3, 3), np.uint8)) > 0).ravel()
                for f in np.unique(face[inner]):
                    sel = inner & (face == f)
                    if sel.sum() < 6:
                        continue
                    lab = c["lab"][sel]
                    dist = np.linalg.norm(lab - np.median(lab, axis=0), axis=1)
                    face_cost += float(np.sum(np.minimum(dist / FACE_TAU, 1.0) - FACE_NEUTRAL)) / 100
                # edges of the hypothesised box that this view can see
                pts, ids, corners = box_edges(box)
                px, z = _project(pts, v.T_base_cam, v.K)
                cx, cy = px[:, 0], px[:, 1]
                gi = np.clip(np.round((cy - c["y0"]) / STRIDE).astype(int), 0, c["shape"][0] - 1)
                gj = np.clip(np.round((cx - c["x0"]) / STRIDE).astype(int), 0, c["shape"][1] - 1)
                rendered = t.reshape(c["shape"])[gi, gj]
                h, w = v.depth.shape
                inside = (cx >= 0) & (cy >= 0) & (cx < w - 1) & (cy < h - 1)
                visible = inside & (z <= rendered + 0.003)
                if visible.sum() >= 6:
                    cpx, _ = _project(corners, v.T_base_cam, v.K)
                    edge_a = np.array([e[0] for e in _EDGES])[ids]
                    edge_b = np.array([e[1] for e in _EDGES])[ids]
                    direction = cpx[edge_b] - cpx[edge_a]
                    theta = np.mod(np.arctan2(direction[:, 1], direction[:, 0]), np.pi)
                    bins = np.floor(theta / np.pi * ORIENT_BINS).astype(int) % ORIENT_BINS
                    xi = np.clip(np.round(cx).astype(int), 0, w - 1)
                    yi = np.clip(np.round(cy).astype(int), 0, h - 1)
                    stack = np.stack(v.edge_dt)
                    dt = stack[bins[visible], yi[visible], xi[visible]]
                    edge_cost = EDGE_WEIGHT * float(np.sum(np.minimum(dt, EDGE_TAU_PX) / EDGE_TAU_PX - EDGE_NEUTRAL)) / 100
            view_cost = depth_cost + colour_cost + face_cost + edge_cost
            total += view_cost
            parts.append(dict(depth=depth_cost, colour=colour_cost, face=face_cost, edge=edge_cost))
        return (total, parts) if detail else total


_GRID = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], float)


def overlaps(a: Box, b: Box, slack: float = 0.0015) -> bool:
    """Whether two boxes interpenetrate by more than ``slack`` (sampled corners, edge midpoints, centres)."""
    for p, q in ((a, b), (b, a)):
        pts = (_GRID * p.half) @ p.T[:3, :3].T + p.T[:3, 3]
        local = (pts - q.T[:3, 3]) @ q.T[:3, :3]
        if np.any(np.all(np.abs(local) < q.half - slack, axis=1)):
            return True
    return False


def _support_z(T, half, support_z):
    """Lift or lower a pose so its lowest corner rests at ``support_z``."""
    corners = (_CORNERS * half) @ T[:3, :3].T + T[:3, 3]
    T = T.copy()
    T[2, 3] += support_z - corners[:, 2].min()
    return T


def pose(T0, half, dx=0.0, dy=0.0, dyaw=0.0, lean=0.0, lean_dir=0.0, support_z=None):
    """The planned pose moved on its support: shift, turn, and lean about a horizontal axis (degrees).
    A lean tips the box about its foot, up to lying on its side (90 deg)."""
    T = T0.copy()
    T[:3, :3] = g.rot_z(np.radians(dyaw)) @ T0[:3, :3]
    foot = None
    if lean:
        axis = np.array([-np.sin(np.radians(lean_dir)), np.cos(np.radians(lean_dir)), 0.0])
        Rl = g.rotvec_to_R(axis * np.radians(lean))
        # Pivot about the bottom edge on the side it falls towards.
        corners = (_CORNERS * half) @ T[:3, :3].T
        toward = np.array([np.cos(np.radians(lean_dir)), np.sin(np.radians(lean_dir)), 0.0])
        low = corners[:, 2] <= corners[:, 2].min() + 1e-6
        foot = corners[low][np.argmax(corners[low] @ toward)]
        T[:3, :3] = Rl @ T[:3, :3]
        T[:3, 3] = T0[:3, 3] + foot + Rl @ (-foot)
    T[:2, 3] += [dx, dy]
    if support_z is not None:
        T = _support_z(T, half, support_z)
    return T


@dataclass
class Hypothesis:
    kind: str
    T: np.ndarray
    cost: float            # scene cost, without priors
    objective: float       # scene cost plus priors: what the search minimised
    params: dict


_KEYS = ("dx", "dy", "dyaw", "lean", "lean_dir")


def prior(p: dict) -> float:
    shift = 0.5 * (np.hypot(p["dx"], p["dy"]) / SHIFT_SIGMA_MM) ** 2
    turn = 0.5 * (np.degrees(g.wrap_pi(2 * np.radians(p["dyaw"])) / 2) / TURN_SIGMA_DEG) ** 2
    lean = (LEAN_OCCAM + LEAN_PER_DEG * p["lean"]) if p["lean"] > 0 else 0.0
    return min(shift, PRIOR_CAP) + min(turn, PRIOR_CAP) + lean


class _Search:
    def __init__(self, scene: Scene, T0, half, support_z):
        self.scene, self.T0, self.half, self.support_z = scene, T0, half, support_z
        self.seen = {}

    def __call__(self, p) -> float:
        key = tuple(round(float(p[k]), 2) for k in _KEYS)
        if key not in self.seen:
            T = pose(self.T0, self.half, p["dx"] / 1000, p["dy"] / 1000, p["dyaw"], p["lean"], p["lean_dir"],
                     self.support_z)
            box = Box(T, self.half)
            cost = self.scene.cost(box)
            if any(overlaps(box, o) for o in self.scene.others):
                cost += OVERLAP_COST
            self.seen[key] = (cost + prior(p), cost, T, dict(p))
        return self.seen[key][0]

    def entry(self, p):
        self(p)
        return self.seen[tuple(round(float(p[k]), 2) for k in _KEYS)]

    def descend(self, p, steps, keys):
        for scale in steps:
            improved = True
            while improved:
                improved = False
                for key, s in keys:
                    for sign in (-1, 1):
                        q = dict(p, **{key: p[key] + sign * s * scale})
                        if key == "lean":
                            q["lean"] = min(max(q["lean"], 0.0), 90.0)
                        if self(q) < self(p) - 1e-6:
                            p, improved = q, True
        return p


def localise(scene: Scene, T0: np.ndarray, half: np.ndarray, support_z: float, kind: str,
             search_mm: float = 12.0, search_deg: float = 20.0):
    """Best pose of one box near T0 (coarse grid, coordinate descent, then lean up to lying).
    Returns (best Hypothesis, search object holding every evaluated hypothesis)."""
    S = _Search(scene, T0, half, support_z)
    base = dict(dx=0.0, dy=0.0, dyaw=0.0, lean=0.0, lean_dir=0.0)
    step_xy = search_mm / 2
    for dx in np.arange(-search_mm, search_mm + 1e-6, step_xy):
        for dy in np.arange(-search_mm, search_mm + 1e-6, step_xy):
            for dyaw in (-search_deg, -search_deg / 2, 0.0, search_deg / 2, search_deg, 90.0):
                S(dict(base, dx=dx, dy=dy, dyaw=dyaw))
    best = None
    for *_, p in sorted(S.seen.values(), key=lambda e: e[0])[:2]:
        p = S.descend(dict(p), (2.0, 1.0, 0.5, 0.25), (("dx", 1.0), ("dy", 1.0), ("dyaw", 2.0)))
        if best is None or S(p) < S(best):
            best = p
    # Lean: a block resting against a neighbour or knocked over keeps its foot and tips its top.
    starts = [dict(best)] + ([dict(base)] if any(abs(best[k] - base[k]) > 1.0 for k in ("dx", "dy", "dyaw")) else [])
    for start in starts:
        for lean in (4.0, 8.0, 14.0, 22.0, 35.0, 55.0, 75.0, 90.0):
            for lean_dir in range(0, 360, 45):
                S(dict(start, lean=lean, lean_dir=float(lean_dir)))
    leaning = min((e for e in S.seen.values() if e[3]["lean"] > 0), key=lambda e: e[0])[3]
    leaning = S.descend(dict(leaning), (2.0, 1.0, 0.5),
                        (("dx", 1.0), ("dy", 1.0), ("dyaw", 2.0), ("lean", 2.0), ("lean_dir", 8.0)))
    if S(leaning) < S(best):
        best = leaning
    objective, cost, T, p = S.entry(best)
    return Hypothesis(kind, T, cost, objective, p), S


def _profile(S: _Search, best: dict, key: str, offsets, margin: float) -> float:
    """Half-width along one parameter of the region within ``margin`` of the best objective
    (interpolated; the last offset when the objective never rises that far)."""
    f0 = S(best)
    width = 0.0
    for sign in (-1, 1):
        prev_o, prev_d = 0.0, 0.0
        reached = offsets[-1]
        for o in offsets:
            d = S(dict(best, **{key: best[key] + sign * o})) - f0
            if d > margin:
                reached = prev_o + (o - prev_o) * (margin - prev_d) / max(d - prev_d, 1e-9)
                break
            prev_o, prev_d = o, max(d, 0.0)
        width = max(width, reached)
    return float(width)


def _region(T_target, dims: dict, support_z, reach=0.035):
    """Base-frame points bounding every hypothesis: the largest stock at the target, shifted and tipped."""
    half = max(dims.values(), key=lambda d: np.prod(d)) / 2
    corners = (_CORNERS * half) @ T_target[:3, :3].T + T_target[:3, 3]
    pts = [corners + [dx, dy, 0] for dx in (-reach, reach) for dy in (-reach, reach)]
    pts.append(np.array([[T_target[0, 3], T_target[1, 3], support_z]]))
    return np.concatenate(pts)


def assess(views: list[View], table, others: list[Box], T_target: np.ndarray, kind: str, dims: dict,
           support_z: float, max_views_hint=None) -> dict:
    """Where is the block just released, and is it the planned stock, upright, at its target?

    ``views``: wrist views of the build area; ``table``: the measured build-plate plane; ``others``: the
    other placed blocks at their current estimates; ``T_target``: planned pose of the block (base frame);
    ``kind``: planned stock type; ``dims``: {kind: [L, W, T]} of every stock type; ``support_z``: height
    of the surface under the block. ``max_views_hint`` is unused (kept for the caller's bookkeeping)."""
    scene = Scene(views, table, others, _region(T_target, dims, support_z),
                  reference=Box(T_target, np.asarray(dims[kind], float) / 2))
    used = sum(c is not None for c in scene.crops)
    result = {"present": None, "kind": None, "T": T_target.copy(), "offset_mm": [0.0, 0.0], "yaw_error_deg": 0.0,
              "tilt_deg": 0.0, "confident": False, "spread_mm": float("inf"), "spread_deg": float("inf"),
              "costs": {}, "views": used}
    if not used:
        return result
    hyps, searches = {}, {}
    for k, d in dims.items():
        hyps[k], searches[k] = localise(scene, T_target, np.asarray(d, float) / 2, support_z, k)
    absent = scene.cost(None)
    result["costs"] = {k: float(h.cost) for k, h in hyps.items()}
    result["costs"]["absent"] = float(absent)
    best = hyps[kind]
    lowest = min(h.cost for h in hyps.values())
    if absent - lowest > PRESENT_MARGIN:
        result["present"] = True
    elif lowest - absent > PRESENT_MARGIN:
        result["present"] = False
    others_k = [h.cost for k, h in hyps.items() if k != kind]
    winner = min(hyps.values(), key=lambda h: h.cost)
    rivals = [h.cost for h in hyps.values() if h is not winner]
    if result["present"] and (not rivals or min(rivals) - winner.cost > KIND_MARGIN):
        result["kind"] = winner.kind
    T = best.T
    result["T"] = T
    result["offset_mm"] = ((T[:2, 3] - T_target[:2, 3]) * 1000).tolist()
    _, yaw, tilt = g.classify_block_R(T[:3, :3])
    _, yaw0, _ = g.classify_block_R(T_target[:3, :3])
    result["yaw_error_deg"] = float(np.degrees(g.wrap_pi(2 * (yaw - yaw0)) / 2))
    result["tilt_deg"] = float(np.degrees(tilt))
    S = searches[kind]
    p = best.params
    spread_mm = max(_profile(S, p, "dx", (0.5, 1.0, 2.0, 3.0, 4.0, 6.0), SPREAD_MARGIN),
                    _profile(S, p, "dy", (0.5, 1.0, 2.0, 3.0, 4.0, 6.0), SPREAD_MARGIN))
    spread_deg = _profile(S, p, "dyaw", (1.0, 2.0, 4.0, 6.0, 10.0), SPREAD_MARGIN)
    result["spread_mm"], result["spread_deg"] = spread_mm, spread_deg
    result["confident"] = bool(result["present"] and result["kind"] in (None, kind)
                               and (not others_k or min(others_k) > best.cost)
                               and spread_mm <= CONFIDENT_MM and spread_deg <= CONFIDENT_DEG)
    return result
