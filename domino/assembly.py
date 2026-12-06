"""Assembly planning: in which order can the Hand-E build a structure, and with which grasps?

Search (depth-first with memoisation over the set of already placed blocks) for an order such that
  * every block is placed after everything that supports it,
  * nothing already placed sits above the block's slot (blocks are inserted from above),
  * at least one grasp exists whose closed fingers, *fully opened* fingers (the lab gripper can only
    toggle open/closed) and retreat path do not touch the blocks placed so far.

Geometry is checked with the same MuJoCo collision model the motion planner uses, on a free-flying
gripper, so no inverse kinematics is needed here and the search takes milliseconds.
The final structure (and every intermediate stage) is then verified in a small physics simulation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import geometry as g
from . import grasps as G
from .config import Config
from .structure import Structure
from .world import GripperWorld

MODE_TEXT = {
    "upright": "place on the short end, long axis vertical",
    "side": "place on the long edge, width vertical",
    "flat": "place on the broad face, thickness vertical",
}


class AssemblyError(Exception):
    def __init__(self, msg: str, details: list | None = None):
        super().__init__(msg)
        self.details = details or []


@dataclass
class Step:
    block: int
    orient: str
    T_target: np.ndarray                                   # block pose in base_link
    options: list = field(default_factory=list)            # [(Grasp, T_tcp_place, finger clearance)], best first
    supports: list = field(default_factory=list)           # structure ids of the blocks underneath
    slide: np.ndarray = field(default_factory=lambda: np.zeros(3))   # unit vector (base_link) pointing away
    #                                                        from already placed blocks that touch this one sideways
    touch: list = field(default_factory=list)              # [(unit vector away from neighbour, neighbour id)]
    kind: str | None = None

    @property
    def clearance(self) -> float:
        """Finger clearance [m] to the already placed blocks of the roomiest way to place this block."""
        return max((o[2] for o in self.options), default=0.0)

    def to_json(self) -> dict:
        kinds = []
        for o in self.options:
            if o[0].kind not in kinds:
                kinds.append(o[0].kind)
        return {"block": self.block, "orient": self.orient, "kind": self.kind, "mode": MODE_TEXT[self.orient], "grasps": kinds,
                "supports": self.supports, "clearance_mm": round(self.clearance * 1000, 1)}


def target_poses(structure: Structure, cfg: Config, T_base_build: np.ndarray | None = None) -> list[np.ndarray]:
    Tb = cfg.T_base_build if T_base_build is None else T_base_build
    return [Tb @ b.pose_build(cfg) for b in structure.blocks]


SLIDE = 0.004        # descend this far away from a touching neighbour, then slide in sideways
LEVELS = (0.006, 0.004, 0.002)     # finger clearance classes [m]: roomy / ok / tight
MIN_PLAY = 6.0                     # mm of total side play a block needs to be lowered between two others
MIN_PLAY_TOUCH = 9.0               # ... if it is meant to touch one of them (it comes down beside it and slides in)


def _place_ok(gw: GripperWorld, cfg: Config, grasp: G.Grasp, T: np.ndarray, soft: tuple = (),
              slide: np.ndarray | None = None, fc: float = 0.002) -> str | None:
    """None if the gripper can hold the block at T, open fully and leave while its fingers stay
    ``fc`` away from the blocks already placed; else the obstacle."""
    open_w = cfg["gripper"]["open_width"]
    closed_w = min(grasp.width + 0.002, open_w)
    up = np.array([0, 0, 1.0])
    off = np.zeros(3) if slide is None else slide * SLIDE
    _v = gw.violation
    gw_violation = lambda T_, w_, soft=(): _v(T_, w_, soft=soft, finger_clearance=fc, clearance=max(fc, 0.003))  # noqa: E731
    v = gw_violation(T, closed_w, soft=soft)
    if v:
        return v
    for dz in (0.0, 0.012, 0.03, 0.05):                  # descent from above (offset if sliding in)
        if dz == 0.0 and slide is None:
            continue
        Ta = T.copy()
        Ta[:3, 3] += up * dz + off
        v = gw_violation(Ta, closed_w, soft=soft if dz == 0.0 else ())
        if v:
            return v
    v = gw_violation(T, open_w, soft=soft)                # the toggle opens the jaws completely
    if v:
        return v
    for dz in (0.015, 0.035, 0.06):                      # retreat along the tool axis
        Tr = T.copy()
        Tr[:3, 3] -= T[:3, 2] * dz
        v = gw_violation(Tr, open_w)
        if v:
            return v
    return None


def _place_class(gw: GripperWorld, cfg: Config, grasp: G.Grasp, T: np.ndarray, soft: tuple, slide) -> tuple[float, str | None]:
    """Largest clearance class this placement satisfies (0.0 + obstacle if none)."""
    why = None
    for fc in LEVELS:
        why = _place_ok(gw, cfg, grasp, T, soft, slide, fc)
        if why is None:
            return fc, None
    return 0.0, why


def plan_assembly(structure: Structure, cfg: Config, gw: GripperWorld | None = None,
                  T_base_build: np.ndarray | None = None, max_options: int = 10, placed=(),
                  occupied=None, skipped=(), stock_orients=None) -> list[Step]:
    """Order feasible remaining placements, using measured obstacles for an occupied plate."""
    rep = structure.validate(cfg)
    if not rep["ok"]:
        raise AssemblyError(rep["errors"][0]["msg"], rep["errors"])
    blocks = structure.blocks
    n = len(blocks)
    gw = gw or GripperWorld(cfg, max(n, 12))
    placed = set(placed)
    T_tgt = target_poses(structure, cfg, T_base_build)
    lo = [b.lo(cfg) for b in blocks]
    hi = [b.hi(cfg) for b in blocks]
    supports = {i: set(rep["supports"][i]) for i in range(n)}
    kinds = [b.kind or cfg.default_kind for b in blocks]
    cand_grasps = {(k, o): G.grasps_for_target(cfg.for_kind(k), o)
                   for k, o in set(zip(kinds, (b.orient for b in blocks)))}
    if occupied and stock_orients:
        for (kind, target), grasps in cand_grasps.items():
            for source in sorted(set(stock_orients.get(kind, ())) - {target}):
                grasps.extend(G.turning_grasps(cfg.for_kind(kind), source, target))
    reach = [float(np.linalg.norm(T[:2, 3])) for T in T_tgt]
    cache: dict[tuple[int, int], list] = {}
    reason: dict[int, str] = {}

    def covered(i: int, mask: int) -> int | None:
        for j in range(n):
            if (mask >> j) & 1 and lo[j][2] >= hi[i][2] - 1.0:
                if min(hi[i][0], hi[j][0]) - max(lo[i][0], lo[j][0]) > 1.0 and \
                   min(hi[i][1], hi[j][1]) - max(lo[i][1], lo[j][1]) > 1.0:
                    return j
        return None

    R_bb = (cfg.T_base_build if T_base_build is None else T_base_build)[:3, :3]
    slides: dict[tuple[int, int], np.ndarray] = {}
    touches: dict[tuple[int, int], list] = {}

    def side_touch(i: int, mask: int):
        """Directions (build frame) away from placed blocks whose side faces touch block i."""
        dirs = []
        for j in range(n):
            if not (mask >> j) & 1:
                continue
            ov = np.minimum(hi[i], hi[j]) - np.maximum(lo[i], lo[j])
            for ax in (0, 1):
                o = [k for k in (0, 1, 2) if k != ax]
                if ov[o[0]] > 1.0 and ov[o[1]] > 1.0:
                    if abs(lo[i][ax] - hi[j][ax]) < 0.6:
                        dirs.append((ax, +1.0, j))
                    elif abs(hi[i][ax] - lo[j][ax]) < 0.6:
                        dirs.append((ax, -1.0, j))
        return dirs

    # Building a touching row from one end adds the release gap at each step.
    # Prefer its centre so adjacent parts can approach outwards on both sides.
    adjacent = [{j for _, _, j in side_touch(i, (1 << n) - 1) if abs(lo[i][2] - lo[j][2]) <= 1}
                for i in range(n)]
    touch_radius = []
    for i in range(n):
        seen, frontier, distance = {i}, {i}, 0
        while frontier:
            frontier = {j for k in frontier for j in adjacent[k]} - seen
            seen.update(frontier)
            distance += bool(frontier)
        touch_radius.append(distance)

    def slot_play(i: int, mask: int, touching: bool):
        """(axis, play_mm, j_minus, j_plus) if block i sits between two placed blocks with too little
        room to be lowered in (the gripper cannot place better than a few mm), else None."""
        need = MIN_PLAY_TOUCH if touching else MIN_PLAY
        for ax in (0, 1):
            o = 1 - ax
            minus, plus = None, None
            for j in range(n):
                if not (mask >> j) & 1:
                    continue
                if min(hi[i][o], hi[j][o]) - max(lo[i][o], lo[j][o]) <= 1.0 or \
                   min(hi[i][2], hi[j][2]) - max(lo[i][2], lo[j][2]) <= 1.0:
                    continue
                if hi[j][ax] <= lo[i][ax] + 0.6:
                    gap = lo[i][ax] - hi[j][ax]
                    if minus is None or gap < minus[0]:
                        minus = (gap, j)
                elif lo[j][ax] >= hi[i][ax] - 0.6:
                    gap = lo[j][ax] - hi[i][ax]
                    if plus is None or gap < plus[0]:
                        plus = (gap, j)
            if minus and plus and minus[0] + plus[0] < need:
                return ax, minus[0] + plus[0], minus[1], plus[1]
        return None

    def options(i: int, mask: int) -> list:
        key = (i, mask)
        if key in cache:
            return cache[key]
        out = []
        j = covered(i, mask)
        if j is not None:
            reason[i] = f"block {j} is already above its slot, so block {i} cannot be lowered in"
            cache[key] = out
            return out
        touch = side_touch(i, mask)
        tight = slot_play(i, mask, bool(touch))
        if tight is not None:
            ax, play, a, b = tight
            reason[i] = (f"block {i} would have to be lowered into a slot between blocks {a} and {b} with only "
                         f"{max(play, 0):.1f} mm to spare - leave at least {MIN_PLAY_TOUCH if touch else MIN_PLAY:g} mm "
                         f"in total, or let it touch on one side only")
            cache[key] = out
            return out
        v = np.zeros(3)
        for ax, sgn, j in touch:
            v[ax] = sgn
        slide = None
        if touch:
            slide = R_bb @ (v / np.linalg.norm(v))
            slides[key] = slide
            touches[key] = [(R_bb @ (np.eye(3)[ax] * sgn), j) for ax, sgn, j in touch]
        placed = [k for k in range(n) if (mask >> k) & 1]
        if occupied:
            poses = [occupied[k][0] if k in occupied else T_tgt[k] for k in placed]
            dims = [occupied[k][1] if k in occupied else cfg.dims_for(kinds[k]) for k in placed]
            gw.set_blocks(poses, dims=dims)
        else:
            gw.set_blocks([T_tgt[k] for k in placed], kinds=[kinds[k] for k in placed])
        why = {}
        soft = tuple(placed.index(k) for k in supports[i])
        n_best = 0
        # a side grasp only works from some directions of the supply block: keep many variants to choose from
        max_opt = max_options * (5 if blocks[i].orient == "side" else 1)
        for gr in cand_grasps[kinds[i], blocks[i].orient]:
            for T in G.place_poses(T_tgt[i], gr):
                fc, v = _place_class(gw, cfg, gr, T, soft, slide)
                if v is None:
                    out.append((gr, T, fc))
                    n_best += fc == LEVELS[0]
                else:
                    if v.startswith("block "):
                        v = f"block {placed[int(v.split()[1])]}"
                    why[v] = why.get(v, 0) + 1
            if n_best >= max_opt or len(out) >= 3 * max_opt:
                break
        out.sort(key=lambda o: -o[2])                      # roomiest first (stable: keeps grasp preference)
        del out[max_opt:]
        if not out and why:
            worst = max(why, key=why.get)
            reason[i] = (f"the gripper cannot place block {i}: its fingers (which open to "
                         f"{cfg['gripper']['open_width'] * 1000:.0f} mm on release) would hit {worst}")
        cache[key] = out
        return out

    dead: set[int] = set()
    best = {"mask": 0, "count": -1}
    masks: dict[int, int] = {}

    mask0 = 0
    for i in placed:
        mask0 |= 1 << int(i)

    def dfs(mask: int, order: list) -> list | None:
        if len(order) == n - bin(mask0).count("1") - len(skipped):
            m = mask0
            for i, _ in order:
                masks[i] = m
                m |= 1 << i
            return order
        if mask in dead:
            return None
        if len(order) > best["count"]:
            best["mask"], best["count"] = mask, len(order)
        cands = [i for i in range(n) if i not in skipped and not (mask >> i) & 1
                 and all((mask >> s) & 1 for s in supports[i])]
        # lowest first; among those, blocks that can be placed with roomy finger clearance right now
        cands.sort(key=lambda i: (round(lo[i][2]), -max((o[2] for o in options(i, mask)), default=0.0),
                                  touch_radius[i], -reach[i]))
        for i in cands:
            opts = options(i, mask)
            if opts:
                r = dfs(mask | (1 << i), order + [(i, opts)])
                if r is not None:
                    return r
        dead.add(mask)
        return None

    skipped = set(skipped) - placed
    order = dfs(mask0, [])
    if order is None:
        stuck = [i for i in range(n) if not (best["mask"] >> i) & 1]
        details = [{"block": i, "code": "unreachable", "msg": reason.get(i, f"block {i} cannot be placed")}
                   for i in stuck if i in reason]
        msg = details[0]["msg"] if details else "no feasible build order"
        raise AssemblyError(msg, details)
    steps = [Step(i, blocks[i].orient, T_tgt[i], opts, sorted(supports[i]),
                  slides.get((i, masks[i]), np.zeros(3)), touches.get((i, masks[i]), []), kinds[i]) for i, opts in order]
    # Keep dependent layers in the executor's progress report without adding fictitious obstacles
    # to the gripper search for the independent work. Lower skipped supports precede their dependants.
    for i in sorted(skipped, key=lambda j: (lo[j][2], j)):
        steps.append(Step(i, blocks[i].orient, T_tgt[i], supports=sorted(supports[i]), kind=kinds[i]))
    return steps


# ----------------------------------------------------------------------------- physics verification
def physics_check(cfg: Config, poses: list[np.ndarray], settle: float = 0.6, kinds=None) -> dict:
    """Add the blocks one by one (in build order) to a table-only MuJoCo world and let it settle.
    Returns {'ok', 'max_drift_mm', 'failed_at'} - catches unstable intermediate stages."""
    from . import scene as S
    mj = S._mj()
    spec = mj.MjSpec()
    spec.option.timestep = 0.002
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 3
    w = spec.worldbody
    mu = cfg["block"]["friction"]
    tz = cfg.table_z
    w.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=[3, 3, 0.05], pos=[0, 0, tz - 0.05], friction=[mu, 0.005, 0.0001])
    n = len(poses)
    for i in range(n):
        kind = None if kinds is None else kinds[i]
        dims = cfg.dims_for(kind)
        spec_block = cfg.block_spec(kind)
        b = w.add_body(name=f"b{i}", pos=[4 + 0.2 * i, 4, tz + dims[2] / 2])
        b.add_freejoint()
        b.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=dims / 2, mass=spec_block["mass"],
                   friction=[spec_block["friction"], 0.004, 0.0001], condim=4, solref=[0.003, 1],
                   solimp=[0.95, 0.995, 0.0005, 0.5, 2])
    m = spec.compile()
    d = mj.MjData(m)
    worst, failed = 0.0, None
    for k in range(n):
        T = poses[k].copy()
        T[2, 3] += 0.0008
        d.qpos[7 * k:7 * k + 3] = T[:3, 3]
        d.qpos[7 * k + 3:7 * k + 7] = g.quat_from_R(T[:3, :3])
        d.qvel[6 * k:6 * k + 6] = 0
        for _ in range(int(settle / 0.002)):
            mj.mj_step(m, d)
        for j in range(k + 1):
            p = d.qpos[7 * j:7 * j + 3]
            R = g.R_from_quat(d.qpos[7 * j + 3:7 * j + 7])
            drift = float(np.linalg.norm(p - poses[j][:3, 3]))
            ang = g.rot_angle(R, poses[j][:3, :3])
            worst = max(worst, drift)
            if (drift > 0.003 or ang > np.radians(4)) and failed is None:
                failed = k
        if failed is not None:
            break
    return {"ok": failed is None, "max_drift_mm": worst * 1000, "failed_at": failed}


def robust_check(structure: Structure, order: list[int], cfg: Config, tol_mm: float | None = None) -> dict:
    """Physics check of the build sequence, first with perfect placement and then with every block
    misplaced by ``tol_mm`` in adversarial patterns (alternating direction from one support level to
    the next, along x, y and both diagonals) - a real robot never places better than a couple of mm.

    Returns {'ok', 'failed_block', 'delicate', 'max_drift_mm'}; 'delicate' means it only fails with
    the misplacement."""
    tol = cfg["design"]["tolerance_mm"] if tol_mm is None else tol_mm
    blocks = structure.blocks
    n = len(blocks)
    sup = {i: [j for j, _ in structure.supporters(i, cfg)] for i in range(n)}
    depth: dict[int, int] = {}

    def level(i):
        if i not in depth:
            depth[i] = 0 if not sup[i] else 1 + max(level(j) for j in sup[i])
        return depth[i]

    lo = [b.lo(cfg) for b in blocks]
    hi = [b.hi(cfg) for b in blocks]
    Tb = cfg.T_base_build
    patterns = [None] if tol <= 0 else [None, (1, 0), (0, 1), (0.7071, 0.7071), (0.7071, -0.7071)]
    worst = 0.0
    for pat in patterns:
        off = np.zeros((n, 2))
        if pat is not None:
            placed: list[int] = []
            for i in order:
                off[i] = np.array(pat) * tol * (1 if level(i) % 2 == 0 else -1)
                for j in placed:                       # never push two blocks into each other
                    a_lo, a_hi = lo[i][:2] + off[i], hi[i][:2] + off[i]
                    b_lo, b_hi = lo[j][:2] + off[j], hi[j][:2] + off[j]
                    zov = min(hi[i][2], hi[j][2]) - max(lo[i][2], lo[j][2])
                    if zov > 0.5 and np.all(np.minimum(a_hi, b_hi) - np.maximum(a_lo, b_lo) > 0.05):
                        off[i] = off[j]
                placed.append(i)
        poses = []
        for i in order:
            T = blocks[i].pose_build(cfg)
            T[:2, 3] += off[i] * 1e-3
            poses.append(Tb @ T)
        res = physics_check(cfg, poses, kinds=[blocks[i].kind for i in order])
        worst = max(worst, res["max_drift_mm"])
        if not res["ok"]:
            return {"ok": False, "failed_block": order[res["failed_at"]], "delicate": pat is not None,
                    "max_drift_mm": res["max_drift_mm"], "tol_mm": tol}
    return {"ok": True, "failed_block": None, "delicate": False, "max_drift_mm": worst, "tol_mm": tol}


def feasible_last(structure: Structure, cfg: Config, gw: GripperWorld) -> bool:
    """Can the LAST block of ``structure`` be placed when all the others are already there?
    (cheap incremental test used by the random generator)"""
    blocks = structure.blocks
    i = len(blocks) - 1
    lo = [b.lo(cfg) for b in blocks]
    hi = [b.hi(cfg) for b in blocks]
    T_tgt = target_poses(structure, cfg)
    sup = [j for j, _ in structure.supporters(i, cfg)]
    touch = []
    for j in range(i):
        ov = np.minimum(hi[i], hi[j]) - np.maximum(lo[i], lo[j])
        if lo[j][2] >= hi[i][2] - 1.0 and ov[0] > 1.0 and ov[1] > 1.0:
            return False
        for ax in (0, 1):
            o = [k for k in (0, 1, 2) if k != ax]
            if ov[o[0]] > 1.0 and ov[o[1]] > 1.0:
                if abs(lo[i][ax] - hi[j][ax]) < 0.6:
                    touch.append((ax, +1.0))
                elif abs(hi[i][ax] - lo[j][ax]) < 0.6:
                    touch.append((ax, -1.0))
    v = np.zeros(3)
    for ax, sgn in touch:
        if (ax, -sgn) in touch:
            return False
        v[ax] = sgn
    slide = cfg.T_base_build[:3, :3] @ (v / np.linalg.norm(v)) if touch else None
    gw.set_blocks(T_tgt[:i], kinds=[b.kind for b in blocks[:i]])
    for gr in G.grasps_for_target(cfg.for_kind(blocks[i].kind), blocks[i].orient):
        for T in G.place_poses(T_tgt[i], gr):
            if _place_ok(gw, cfg, gr, T, tuple(sup), slide, LEVELS[1]) is None:
                return True
    return False
