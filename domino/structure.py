"""Target structure representation + the design rules.

Design frame ("build frame"): origin at the centre of the build plate on the table, z up, units = mm.
A block has a material kind, an orientation, yaw in {0, 90}, and a centre (x, y, z).  Rules:

  R1  at most ``max_count`` blocks
  R2  axis aligned, all faces on a 2.5 mm lattice, inside the build plate
  R3  no interpenetration
  R4  every block rests on the table or on the top face(s) of other blocks
  R5  static stability: the centre of mass (of the block and of everything it carries) projects
      inside the convex hull of its support contacts

Gripper reachability and physics are checked later by the assembly planner (assembly.py).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np

from . import geometry as g
from .config import Config

GRID = 2.5           # mm lattice (all block dimensions are multiples of it)
EPS = 1e-3           # mm
STAB_ERR = 1.0       # mm: COM closer than this to the support edge -> unstable
STAB_WARN = 3.0      # mm: ... -> warning


@dataclass
class Block:
    orient: str
    yaw: int
    x: float
    y: float
    z: float
    id: int = -1
    kind: str | None = None

    def ext(self, dims_mm) -> np.ndarray:
        dims = dims_mm.dims_for(self.kind) * 1000 if isinstance(dims_mm, Config) else dims_mm
        return g.block_extents(self.orient, self.yaw, dims)

    def lo(self, dims_mm) -> np.ndarray:
        return np.array([self.x, self.y, self.z]) - self.ext(dims_mm) / 2

    def hi(self, dims_mm) -> np.ndarray:
        return np.array([self.x, self.y, self.z]) + self.ext(dims_mm) / 2

    def pose_build(self, dims_mm) -> np.ndarray:
        """4x4 pose in the build frame, metres."""
        return g.make_T(g.block_R(self.orient, np.radians(self.yaw)), np.array([self.x, self.y, self.z]) * 1e-3)


def _hull(pts: np.ndarray) -> np.ndarray:
    """2D convex hull (counter-clockwise), Andrew monotone chain."""
    pts = np.unique(np.round(pts, 6), axis=0)
    if len(pts) <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-9:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-9:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _inside_margin(hull: np.ndarray, p: np.ndarray) -> float:
    """Signed distance from p to the hull boundary (positive inside).  Degenerate hull -> -inf."""
    if len(hull) < 3:
        return -np.inf
    d = np.inf
    n = len(hull)
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        e = b - a
        nrm = np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-12)   # inward normal for CCW hull
        d = min(d, float(nrm @ (p - a)))
    return d


def _contact_loads(rects: np.ndarray, hull: np.ndarray, com: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a unit vertical load over the contact patches, preserving its total force and moment."""
    if len(rects) == 1:
        return np.ones(1), com[None, :]
    centres = (rects[:, :2] + rects[:, 2:]) / 2
    areas = np.prod(rects[:, 2:] - rects[:, :2], axis=1)
    weights = areas / areas.sum()
    moments = weights[:, None] * centres
    # Uniform pressure on every patch balances a load at their combined area centroid.
    # Move a fraction of that pressure to the hull edge lying in the direction of the actual COM.
    centre = moments.sum(axis=0)
    edge = np.roll(hull, -1, axis=0) - hull
    outward = np.column_stack((edge[:, 1], -edge[:, 0]))
    ratio = (outward @ (com - centre)) / np.sum(outward * (hull - centre), axis=1)
    side = int(np.argmax(ratio))
    fraction = float(np.clip(ratio[side], 0, 1))
    if fraction < 1e-12:
        return weights, moments
    boundary = centre + (com - centre) / fraction
    along = np.clip((boundary - hull[side]) @ edge[side] / (edge[side] @ edge[side]), 0, 1)
    weights = weights * (1 - fraction)
    moments = moments * (1 - fraction)
    for vertex, share in ((hull[side], 1 - along), (hull[(side + 1) % len(hull)], along)):
        touching = np.all((rects[:, :2] - EPS <= vertex) & (vertex <= rects[:, 2:] + EPS), axis=1)
        force = fraction * share * areas[touching] / areas[touching].sum()
        weights[touching] += force
        moments[touching] += force[:, None] * vertex
    return weights, moments


@dataclass
class Structure:
    blocks: list[Block] = field(default_factory=list)
    name: str = ""

    # ------------------------------------------------------------------ io
    @classmethod
    def from_json(cls, data: dict) -> "Structure":
        blocks = []
        for i, b in enumerate(data.get("blocks", [])):
            blocks.append(Block(orient=str(b["orient"]), yaw=int(round(float(b.get("yaw", 0)))) % 180,
                                x=float(b["x"]), y=float(b["y"]), z=float(b["z"]), id=int(b.get("id", i)),
                                kind=b.get("kind")))
        s = cls(blocks, name=str(data.get("name", "")))
        s.renumber()
        return s

    def to_json(self) -> dict:
        return {"name": self.name, "blocks": [asdict(b) for b in self.blocks]}

    def renumber(self):
        for i, b in enumerate(self.blocks):
            b.id = i

    def copy(self) -> "Structure":
        return Structure([Block(**asdict(b)) for b in self.blocks], self.name)

    # ------------------------------------------------------------------ geometry helpers
    def supporters(self, i: int, dims_mm) -> list[tuple[int, np.ndarray]]:
        """Blocks directly under block i with their contact rectangles [(j, (x0, y0, x1, y1))]."""
        b = self.blocks[i]
        lo, hi = b.lo(dims_mm), b.hi(dims_mm)
        out = []
        for j, o in enumerate(self.blocks):
            if j == i:
                continue
            olo, ohi = o.lo(dims_mm), o.hi(dims_mm)
            if abs(ohi[2] - lo[2]) > EPS:
                continue
            x0, x1 = max(lo[0], olo[0]), min(hi[0], ohi[0])
            y0, y1 = max(lo[1], olo[1]), min(hi[1], ohi[1])
            if x1 - x0 > EPS and y1 - y0 > EPS:
                out.append((j, np.array([x0, y0, x1, y1])))
        return out

    def drop_height(self, orient: str, yaw: int, x: float, y: float, dims_mm, ignore: int | None = None,
                    kind: str | None = None) -> float:
        """Centre z a block would have if dropped straight down at (x, y)."""
        dims = dims_mm.dims_for(kind) * 1000 if isinstance(dims_mm, Config) else dims_mm
        e = g.block_extents(orient, yaw, dims)
        top = 0.0
        for j, o in enumerate(self.blocks):
            if j == ignore:
                continue
            olo, ohi = o.lo(dims_mm), o.hi(dims_mm)
            if min(x + e[0] / 2, ohi[0]) - max(x - e[0] / 2, olo[0]) > EPS and \
               min(y + e[1] / 2, ohi[1]) - max(y - e[1] / 2, olo[1]) > EPS:
                top = max(top, ohi[2])
        return top + e[2] / 2

    # ------------------------------------------------------------------ rules
    def validate(self, dims_mm, max_count: int | None = None, plate_mm=None) -> dict:
        errors, warnings = [], []
        n = len(self.blocks)
        cfg = dims_mm if isinstance(dims_mm, Config) else None
        if max_count is None:
            max_count = cfg["block"]["max_count"] if cfg else 10
        if plate_mm is None:
            plate_mm = np.array(cfg["workspace"]["build"]["size"]) * 1000 if cfg else (240.0, 200.0)

        def err(block, code, msg):
            errors.append({"block": block, "code": code, "msg": msg})

        if n == 0:
            err(None, "empty", "The structure is empty.")
        if n > max_count:
            err(None, "count", f"{n} blocks used, but only {max_count} are available.")

        counts = {}
        for i, b in enumerate(self.blocks):
            if b.orient not in g.ORIENTS or b.yaw not in (0, 90):
                err(i, "orient", f"Block {i}: orientation must be upright/side/flat with yaw 0 or 90.")
            if not np.isfinite([b.x, b.y, b.z]).all():
                err(i, "coordinate", f"Block {i} needs finite centre coordinates.")
            kind = b.kind
            if kind is None and cfg:
                kind = cfg.default_kind
            if kind is not None:
                if kind not in (cfg.block_kinds if cfg else ("thin", "thick")):
                    err(i, "kind", f"Block {i} has kind '{kind}', unavailable in this block set.")
                else:
                    counts[kind] = counts.get(kind, 0) + 1
        if cfg:
            for kind, used in counts.items():
                available = cfg.inventory[kind]
                if used > available:
                    err(None, "inventory", f"The design uses {used} {kind} blocks, but only {available} are available.")
        if any(e["code"] in ("orient", "coordinate", "kind") for e in errors):
            return {"ok": False, "errors": errors, "warnings": [], "supports": {}, "margins": {},
                    "count": n, "counts": counts, "height_mm": None}
        los = [b.lo(dims_mm) for b in self.blocks]
        his = [b.hi(dims_mm) for b in self.blocks]
        for i, b in enumerate(self.blocks):
            off = np.abs(los[i] / GRID - np.round(los[i] / GRID)) * GRID
            if np.any(off > EPS):
                err(i, "grid", f"Block {i} is not aligned to the {GRID:g} mm grid.")
            if los[i][2] < -EPS:
                err(i, "below", f"Block {i} is below the table.")
            if abs(los[i][0]) > plate_mm[0] / 2 + EPS or abs(his[i][0]) > plate_mm[0] / 2 + EPS or \
               abs(los[i][1]) > plate_mm[1] / 2 + EPS or abs(his[i][1]) > plate_mm[1] / 2 + EPS:
                err(i, "bounds", f"Block {i} sticks out of the build plate.")

        for i in range(n):
            for j in range(i + 1, n):
                if np.all(np.minimum(his[i], his[j]) - np.maximum(los[i], los[j]) > EPS):
                    err(i, "overlap", f"Blocks {i} and {j} overlap.")

        # support graph
        supports: dict[int, list[int]] = {}
        contact: dict[int, list[tuple[int, np.ndarray]]] = {}
        for i in range(n):
            if los[i][2] <= EPS:
                supports[i], contact[i] = [], []
                continue
            sup = self.supporters(i, dims_mm)
            supports[i] = [j for j, _ in sup]
            contact[i] = sup
            if not sup:
                err(i, "floating", f"Block {i} is floating: it must rest on the table or on top of another block.")

        # stability, top-down: load = (mass, mass-weighted xy) carried by each block
        mass = np.array([cfg.block_spec(b.kind)["mass"] for b in self.blocks], dtype=float) if cfg else np.ones(n)
        mom = np.array([[b.x, b.y] for b in self.blocks], float) if n else np.zeros((0, 2))
        mom *= mass[:, None]
        order = sorted(range(n), key=lambda i: -los[i][2])
        margins: dict[int, float] = {}
        for i in order:
            com = mom[i] / mass[i]
            if los[i][2] <= EPS:
                rect = np.array([los[i][0], los[i][1], his[i][0], his[i][1]])
                hull = _hull(np.array([[rect[0], rect[1]], [rect[2], rect[1]], [rect[2], rect[3]], [rect[0], rect[3]]]))
            else:
                if not contact[i]:
                    continue
                corners = []
                for _, r in contact[i]:
                    corners += [[r[0], r[1]], [r[2], r[1]], [r[2], r[3]], [r[0], r[3]]]
                hull = _hull(np.array(corners))
            m = _inside_margin(hull, com)
            own = _inside_margin(hull, np.array([self.blocks[i].x, self.blocks[i].y]))
            margins[i] = float(min(m, own))
            if margins[i] < STAB_ERR:
                what = "its own centre of mass" if own < STAB_ERR else "the load it carries"
                err(i, "unstable", f"Block {i} would tip over: {what} is not above its support.")
            elif margins[i] < STAB_WARN:
                warnings.append({"block": i, "code": "marginal",
                                 "msg": f"Block {i} is only marginally stable ({margins[i]:.1f} mm)."})
            if contact[i] and m >= 0:
                # With the load outside the hull there is no static reaction, already flagged above.
                reactions, moments = _contact_loads(np.array([r for _, r in contact[i]]), hull, com)
                for (j, _), force, moment in zip(contact[i], reactions, moments):
                    mass[j] += mass[i] * force
                    mom[j] += mass[i] * moment

        height = max((h[2] for h in his), default=0.0)
        return {"ok": not errors, "errors": errors, "warnings": warnings, "supports": supports,
                "margins": margins, "count": n, "counts": counts, "height_mm": float(height)}


# ----------------------------------------------------------------------------- construction helper
def make(spec: list[tuple], dims_mm, name: str = "", kinds: list[str] | None = None) -> Structure:
    """Build a structure from (orient, yaw, x, y) tuples dropped in order (z from gravity), or
    (orient, yaw, x, y, z) tuples with an explicit centre height."""
    s = Structure(name=name)
    if kinds is not None and len(kinds) != len(spec):
        raise ValueError("one block kind is required for each placement")
    for i, item in enumerate(spec):
        orient, yaw, x, y = item[:4]
        kind = kinds[i] if kinds is not None else (dims_mm.default_kind if isinstance(dims_mm, Config) else None)
        dims = dims_mm.dims_for(kind) * 1000 if isinstance(dims_mm, Config) else dims_mm
        e = g.block_extents(orient, yaw, dims)
        x = round((x - e[0] / 2) / GRID) * GRID + e[0] / 2        # snap faces to the lattice
        y = round((y - e[1] / 2) / GRID) * GRID + e[1] / 2
        z = item[4] if len(item) > 4 else s.drop_height(orient, yaw, x, y, dims_mm, kind=kind)
        s.blocks.append(Block(orient, int(yaw), float(x), float(y), float(z), kind=kind))
    s.renumber()
    return s
