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
    "upright": "pick from above, place standing",
    "side": "pick from the side, rotate 90 deg, place on its long edge",
    "flat": "knock down, re-detect, pinch from above, place flat",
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
    options: list = field(default_factory=list)            # [(Grasp, T_tcp_place)] feasible when planned
    supports: list = field(default_factory=list)           # structure ids of the blocks underneath
    slide: np.ndarray = field(default_factory=lambda: np.zeros(3))   # unit vector (base_link) pointing away
    #                                                        from already placed blocks that touch this one sideways

    def to_json(self) -> dict:
        kinds = []
        for gr, _ in self.options:
            if gr.kind not in kinds:
                kinds.append(gr.kind)
        return {"block": self.block, "orient": self.orient, "mode": MODE_TEXT[self.orient], "grasps": kinds,
                "supports": self.supports}


def target_poses(structure: Structure, cfg: Config, T_base_build: np.ndarray | None = None) -> list[np.ndarray]:
    Tb = cfg.T_base_build if T_base_build is None else T_base_build
    dims_mm = cfg.dims * 1000
    return [Tb @ b.pose_build(dims_mm) for b in structure.blocks]


SLIDE = 0.003        # descend this far away from a touching neighbour, then slide in sideways


def _place_ok(gw: GripperWorld, cfg: Config, grasp: G.Grasp, T: np.ndarray, soft: tuple = (),
              slide: np.ndarray | None = None) -> str | None:
    """None if the gripper can hold the block at T, open fully and leave; else the obstacle."""
    open_w = cfg["gripper"]["open_width"]
    closed_w = min(grasp.width + 0.002, open_w)
    up = np.array([0, 0, 1.0])
    off = np.zeros(3) if slide is None else slide * SLIDE
    v = gw.violation(T, closed_w, soft=soft)
    if v:
        return v
    for dz in (0.0, 0.012, 0.03, 0.05):                  # descent from above (offset if sliding in)
        if dz == 0.0 and slide is None:
            continue
        Ta = T.copy()
        Ta[:3, 3] += up * dz + off
        v = gw.violation(Ta, closed_w, soft=soft if dz == 0.0 else ())
        if v:
            return v
    v = gw.violation(T, open_w, soft=soft)                # the toggle opens the jaws completely
    if v:
        return v
    for dz in (0.015, 0.035, 0.06):                      # retreat along the tool axis
        Tr = T.copy()
        Tr[:3, 3] -= T[:3, 2] * dz
        v = gw.violation(Tr, open_w)
        if v:
            return v
    return None


def plan_assembly(structure: Structure, cfg: Config, gw: GripperWorld | None = None,
                  T_base_build: np.ndarray | None = None, max_options: int = 10) -> list[Step]:
    dims_mm = cfg.dims * 1000
    rep = structure.validate(dims_mm, cfg["block"]["max_count"], np.array(cfg["workspace"]["build"]["size"]) * 1000)
    if not rep["ok"]:
        raise AssemblyError(rep["errors"][0]["msg"], rep["errors"])
    blocks = structure.blocks
    n = len(blocks)
    gw = gw or GripperWorld(cfg, max(n, 12))
    T_tgt = target_poses(structure, cfg, T_base_build)
    lo = [b.lo(dims_mm) for b in blocks]
    hi = [b.hi(dims_mm) for b in blocks]
    supports = {i: set(rep["supports"][i]) for i in range(n)}
    cand_grasps = {o: G.grasps_for_target(cfg, o) for o in set(b.orient for b in blocks)}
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
        v = np.zeros(3)
        for ax, sgn, j in touch:
            if any(a2 == ax and s2 == -sgn for a2, s2, _ in touch):
                reason[i] = (f"block {i} would have to be squeezed into a slot with zero clearance "
                             f"(touching blocks on both sides) - leave a gap or change the design")
                cache[key] = out
                return out
            v[ax] = sgn
        slide = None
        if touch:
            slide = R_bb @ (v / np.linalg.norm(v))
            slides[key] = slide
        placed = [k for k in range(n) if (mask >> k) & 1]
        gw.set_blocks([T_tgt[k] for k in placed])
        why = {}
        soft = tuple(placed.index(k) for k in supports[i])
        for gr in cand_grasps[blocks[i].orient]:
            for T in G.place_poses(T_tgt[i], gr):
                v = _place_ok(gw, cfg, gr, T, soft, slide)
                if v is None:
                    out.append((gr, T))
                    if len(out) >= max_options:
                        break
                else:
                    if v.startswith("block "):
                        v = f"block {placed[int(v.split()[1])]}"
                    why[v] = why.get(v, 0) + 1
            if len(out) >= max_options:
                break
        if not out and why:
            worst = max(why, key=why.get)
            reason[i] = (f"the gripper cannot place block {i}: its fingers (which open to "
                         f"{cfg['gripper']['open_width'] * 1000:.0f} mm on release) would hit {worst}")
        cache[key] = out
        return out

    dead: set[int] = set()
    best = {"mask": 0, "count": -1}
    masks: dict[int, int] = {}

    def dfs(mask: int, order: list) -> list | None:
        if len(order) == n:
            m = 0
            for i, _ in order:
                masks[i] = m
                m |= 1 << i
            return order
        if mask in dead:
            return None
        if len(order) > best["count"]:
            best["mask"], best["count"] = mask, len(order)
        cands = [i for i in range(n) if not (mask >> i) & 1 and all((mask >> s) & 1 for s in supports[i])]
        cands.sort(key=lambda i: (round(lo[i][2]), -reach[i]))
        for i in cands:
            opts = options(i, mask)
            if opts:
                r = dfs(mask | (1 << i), order + [(i, opts)])
                if r is not None:
                    return r
        dead.add(mask)
        return None

    order = dfs(0, [])
    if order is None:
        stuck = [i for i in range(n) if not (best["mask"] >> i) & 1]
        details = [{"block": i, "code": "unreachable", "msg": reason.get(i, f"block {i} cannot be placed")}
                   for i in stuck if i in reason]
        msg = details[0]["msg"] if details else "no feasible build order"
        raise AssemblyError(msg, details)
    return [Step(i, blocks[i].orient, T_tgt[i], opts, sorted(supports[i]),
                 slides.get((i, masks[i]), np.zeros(3))) for i, opts in order]


# ----------------------------------------------------------------------------- physics verification
def physics_check(cfg: Config, poses: list[np.ndarray], settle: float = 0.6) -> dict:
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
        b = w.add_body(name=f"b{i}", pos=[4 + 0.2 * i, 4, tz + cfg.dims[2] / 2])
        b.add_freejoint()
        b.add_geom(type=mj.mjtGeom.mjGEOM_BOX, size=cfg.dims / 2, mass=cfg["block"]["mass"],
                   friction=[mu, 0.004, 0.0001], condim=4, solref=[0.003, 1], solimp=[0.95, 0.995, 0.0005, 0.5, 2])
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


def feasible_last(structure: Structure, cfg: Config, gw: GripperWorld) -> bool:
    """Can the LAST block of ``structure`` be placed when all the others are already there?
    (cheap incremental test used by the random generator)"""
    dims_mm = cfg.dims * 1000
    blocks = structure.blocks
    i = len(blocks) - 1
    lo = [b.lo(dims_mm) for b in blocks]
    hi = [b.hi(dims_mm) for b in blocks]
    T_tgt = target_poses(structure, cfg)
    sup = [j for j, _ in structure.supporters(i, dims_mm)]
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
    gw.set_blocks(T_tgt[:i])
    for gr in G.grasps_for_target(cfg, blocks[i].orient):
        for T in G.place_poses(T_tgt[i], gr):
            if _place_ok(gw, cfg, gr, T, tuple(sup), slide) is None:
                return True
    return False
