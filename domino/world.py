"""Planning world: the robot's *belief* about the scene + collision checking.

Used identically for the simulated and the real robot.  It never runs physics - it only places
geometry (MuJoCo kinematics) and queries exact signed distances between convex shapes
(``mj_geomDistance``) for the pairs that pass a bounding-sphere broad phase.
"""
from __future__ import annotations

import numpy as np

from . import geometry as g
from . import scene as S
from .config import Config
from .kinematics import UR

_ROBOT = (S.K_ARM, S.K_GRIPPER, S.K_FINGER, S.K_CAMERA)
_NAME = {S.K_FINGER: "fingers", S.K_GRIPPER: "gripper body", S.K_CAMERA: "camera", S.K_ARM: "arm"}


def _compatible(m, g1: int, g2: int) -> bool:
    return bool((m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1]))


class _Dist:
    """Shared distance machinery for the two worlds."""

    def _init_dist(self):
        m, sc = self.m, self.sc
        kind = sc.geom_kind
        self.table_gid = int(np.where(kind == S.K_TABLE)[0][0])
        self.robot_g = np.array([i for i in range(m.ngeom) if kind[i] in _ROBOT], int)
        self.robot_k = kind[self.robot_g]
        bracket = self.cfg["camera"]["bracket"]
        # camera_clearance: mount vs robot links; camera_scene_clearance: mount vs table / blocks / held block
        self.camera_clearance = float(bracket["clearance"])
        self.camera_scene_clearance = float(bracket.get("scene_clearance", bracket["clearance"]))
        self.camera_dmax = max(self.camera_clearance, self.camera_scene_clearance)
        self.block_g = sc.block_gid.copy()
        self.rb = m.geom_rbound
        self.block_kinds = [self.cfg.default_kind] * sc.n_blocks
        self.robot_table_ok = np.array([_compatible(m, i, self.table_gid) for i in self.robot_g])

        self.set_table(np.array([0.0, 0.0, 1.0]), -self.cfg.table_z)

    def set_table(self, n, d: float):
        """Put the table slab's top face on the plane  n . p + d = 0  (the measured table, which is
        in general slightly tilted w.r.t. base_link)."""
        n = np.asarray(n, float)
        self.tn = n / np.linalg.norm(n)
        self.td = float(d) / float(np.linalg.norm(n))
        x = np.array([1.0, 0, 0]) - self.tn * self.tn[0]
        x /= np.linalg.norm(x)
        R = np.column_stack([x, np.cross(self.tn, x), self.tn])
        half = float(self.m.geom_size[self.table_gid][2])
        p0 = np.array([0.0, 0.0, -self.td / self.tn[2]])
        self.m.geom_pos[self.table_gid] = p0 - self.tn * half
        self.m.geom_quat[self.table_gid] = g.quat_from_R(R)
        # MuJoCo skips geom_quat for geoms it compiled as "same orientation as the body"
        self.m.geom_sameframe[self.table_gid] = 0

    def table_height(self, X: np.ndarray) -> np.ndarray:
        """Signed height of points above the table plane."""
        return X @ self.tn + self.td

    def _dist(self, g1: int, g2: int, dmax: float) -> float:
        return float(self.mj.mj_geomDistance(self.m, self.d, int(g1), int(g2), dmax, None))

    def _part(self, gid):
        if self.sc.geom_kind[gid] == S.K_CAMERA:
            return self.m.geom(gid).name.replace("_", " ")
        return _NAME[self.sc.geom_kind[gid]]

    def _robot_clearance(self, kind, body, finger):
        if kind == S.K_FINGER:
            return finger
        if kind == S.K_CAMERA:
            return max(self.camera_scene_clearance, body)
        return body

    def _resize_block(self, i: int, kind: str):
        """Slots represent detections; only these kinematic worlds change size after compilation."""
        if kind != self.block_kinds[i]:
            self._resize_box(i, self.cfg.dims_for(kind))
            self.block_kinds[i] = kind

    def _resize_box(self, i: int, dims):
        gi = self.block_g[i]
        half = np.asarray(dims) / 2
        self.m.geom_size[gi] = half
        self.m.geom_rbound[gi] = np.linalg.norm(half)
        self.m.geom_aabb[gi, 3:] = half


class PlanningWorld(_Dist):
    def __init__(self, cfg: Config, n_blocks: int = 12):
        self.cfg = cfg
        self.sc = S.build(cfg, n_blocks, "plan")
        self.mj = self.sc.mj
        self.m = self.sc.model
        self.d = self.sc.new_data()
        self.ur = UR.from_config(cfg)
        self.n_blocks = n_blocks
        self.block_T: dict[int, np.ndarray] = {}
        self.held: tuple[int, np.ndarray] | None = None       # (block index, T_tcp_block)
        self.open_width = cfg["gripper"]["open_width"]
        self.seed = cfg.seed_q.copy()
        self.set_seed(self.seed)
        for i in range(n_blocks):
            self.sc.park_block(self.d, i)
        self.checks = 0
        self._init_dist()
        # self-collision pairs: robot geoms on different, non-adjacent, non-excluded bodies
        m = self.m
        excl = set()
        for s in m.exclude_signature:
            b1, b2 = int(s) >> 16, int(s) & 0xFFFF
            excl.add((b1, b2))
            excl.add((b2, b1))
        pairs = []
        for a in range(len(self.robot_g)):
            for b in range(a + 1, len(self.robot_g)):
                g1, g2 = self.robot_g[a], self.robot_g[b]
                b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
                if b1 == b2 or m.body_parentid[b1] == b2 or m.body_parentid[b2] == b1 or (b1, b2) in excl:
                    continue
                if self.robot_k[a] == self.robot_k[b] == S.K_FINGER:
                    continue                              # opposing jaws close against one another
                if not _compatible(m, g1, g2):
                    continue
                pairs.append((g1, g2))
        self.self_pairs = np.array(pairs, int).reshape(-1, 2)
        camera_pair = (self.sc.geom_kind[self.self_pairs] == S.K_CAMERA).any(axis=1)
        # The camera mount keeps its own margin from the other links (the real plate hit wrist 1). A pair
        # whose distance no joint motion changes (the plate root vs the wrist-2 capsule coaxial with the
        # tool) is a fixed fit of the clamp, not an approach: it only has to stay apart.
        fixed = self._fixed_pairs(camera_pair & (self.sc.geom_kind[self.self_pairs] == S.K_ARM).any(axis=1))
        self.self_clearances = np.where(camera_pair, max(0.002, self.camera_clearance),
                                        float(self.cfg["robot"].get("self_clearance", 0.002)))
        self.self_clearances[fixed] = 0.002

    def _fixed_pairs(self, mask) -> np.ndarray:
        """Self pairs (among ``mask``) whose distance is the same in every arm posture."""
        rng = np.random.default_rng(0)
        lo, hi = self.sc.joint_lo, self.sc.joint_hi
        D = []
        for q in [self.seed] + [rng.uniform(np.maximum(lo, -np.pi), np.minimum(hi, np.pi)) for _ in range(6)]:
            self.sc.set_arm(self.d, q)
            self.mj.mj_kinematics(self.m, self.d)
            D.append([self._dist(a, b, 0.5) if k else 0.0 for (a, b), k in zip(self.self_pairs, mask)])
        self.sc.set_arm(self.d, self.seed)
        self.mj.mj_kinematics(self.m, self.d)
        D = np.array(D)
        # mj_geomDistance on box/capsule pairs is only converged to a fraction of a millimetre
        return mask & (D.max(axis=0) - D.min(axis=0) < 1.5e-3) & (D.min(axis=0) < 0.5)

    # ------------------------------------------------------------------ joint limits
    def set_seed(self, seed):
        """Nominal posture; IK solutions and planner samples stay inside seed +- joint_window."""
        self.seed = np.asarray(seed, float).copy()
        win = np.asarray(self.cfg["robot"]["joint_window"], float)
        self.lo = np.maximum(self.sc.joint_lo, self.seed - win)
        self.hi = np.minimum(self.sc.joint_hi, self.seed + win)
        # A nearly closed elbow folds the forearm back onto the upper arm; the capsule model and the
        # unmodelled cables make that range unsafe even where the geometry reports a few mm of clearance.
        fold = np.radians(float(self.cfg["robot"].get("elbow_max_deg", 180.0)))
        self.lo[2], self.hi[2] = max(self.lo[2], -fold), min(self.hi[2], fold)

    def in_limits(self, q) -> bool:
        return bool(np.all(q >= self.lo - 1e-6) and np.all(q <= self.hi + 1e-6))

    # ------------------------------------------------------------------ belief
    def set_block(self, i: int, T: np.ndarray | None, kind: str | None = None):
        if T is None:
            self.block_T.pop(i, None)
            self.sc.park_block(self.d, i)
        else:
            if kind is not None:
                self._resize_block(i, kind)
            self.block_T[i] = np.array(T, float)
            self.sc.set_block(self.d, i, T)

    def clear_blocks(self):
        for i in list(self.block_T):
            self.set_block(i, None)
        self.held = None

    def set_observed_obstacle(self, i: int, T: np.ndarray, dims):
        """A depth-measured occupied volume with no recognised material and no graspable identity."""
        self._resize_box(i, dims)
        self.block_kinds[i] = None
        self.set_block(i, T)

    def block_dims(self, i: int) -> np.ndarray:
        return self.m.geom_size[self.block_g[i]] * 2

    def attach(self, i: int, T_tcp_block: np.ndarray):
        self.held = (i, np.array(T_tcp_block, float))

    def detach(self, T_world: np.ndarray | None = None):
        if self.held is None:
            return
        i, _ = self.held
        self.held = None
        if T_world is not None:
            self.set_block(i, T_world)
        else:
            self.sc.park_block(self.d, i)

    # ------------------------------------------------------------------ kinematics
    def fk(self, q) -> np.ndarray:
        return self.ur.fk(q)

    def ik(self, T_tcp: np.ndarray, seed=None) -> list[np.ndarray]:
        seed = self.seed if seed is None else np.asarray(seed, float)
        return self.ur.ik(T_tcp, seed=seed, limits=(self.lo, self.hi))

    # ------------------------------------------------------------------ collision checking
    def violation(self, q, opening: float | None = None, clearance: float | None = None,
                  finger_clearance: float | None = None, held_clearance: float = 0.002,
                  ignore: tuple = (), held_ignore: tuple = (), held_table: bool = True, soft: tuple = (),
                  soft_clearance: float = 0.0005, held_support_penetration: float = 0.0015) -> str | None:
        """Return a human readable description of the first collision, or None if ``q`` is free.

        clearance         min distance between the arm/gripper body/camera and anything
        finger_clearance  min distance between the fingers and the table / blocks
        held_clearance    min distance between the block in the hand and the scene
        ignore            grasp / push targets. The camera and bracket must still clear them.
        held_ignore       block indices the held block may touch (its supports when placing)
        held_support_penetration  permitted depth into those modelled bearings during a monitored contact search
        held_table        whether held block <-> table contact counts
        soft              blocks (and 'table') the fingertips may come within ``soft_clearance`` of
        """
        clearance = self.cfg["motion"]["clearance"] if clearance is None else clearance
        finger_clearance = clearance if finger_clearance is None else finger_clearance
        if not self.in_limits(q):
            return "joint limits"
        sc, d, m = self.sc, self.d, self.m
        sc.set_arm(d, q)
        sc.set_opening(d, self.open_width if opening is None else opening)
        held_i = -1
        if self.held is not None:
            held_i, T_tb = self.held
            sc.set_block(d, held_i, self.ur.fk(q) @ T_tb)
        self.mj.mj_kinematics(m, d)
        self.checks += 1
        X = d.geom_xpos
        rb = self.rb
        dmax = max(clearance, finger_clearance, held_clearance, self.camera_dmax, 0.002) + 2e-4
        Xr = X[self.robot_g]
        rr = rb[self.robot_g]
        # --- robot vs table
        soft_table = "table" in soft
        low = np.nonzero(self.robot_table_ok & (self.table_height(Xr) - rr < dmax))[0]
        for a in low:
            k = self.robot_k[a]
            lim = self._robot_clearance(k, clearance, finger_clearance)
            if k == S.K_FINGER and soft_table:
                lim = min(lim, soft_clearance)
            if self._dist(self.robot_g[a], self.table_gid, dmax) < lim:
                return self._part(self.robot_g[a]) + " hit the table"
        # --- robot vs blocks
        active = [i for i in self.block_T if i != held_i]
        if active:
            gb = self.block_g[active]
            D = np.linalg.norm(Xr[:, None, :] - X[gb][None, :, :], axis=2) - rr[:, None] - rb[gb][None, :]
            for a, b in zip(*np.nonzero(D < dmax)):
                k = self.robot_k[a]
                bi = active[b]
                if bi in ignore and k != S.K_CAMERA:
                    continue
                lim = self._robot_clearance(k, clearance, finger_clearance)
                if k == S.K_FINGER and bi in soft:
                    lim = min(lim, soft_clearance)
                if self._dist(self.robot_g[a], gb[b], dmax) < lim:
                    return self._part(self.robot_g[a]) + f" hit block {bi}"
        # --- held block vs scene / robot
        if held_i >= 0:
            gh = self.block_g[held_i]
            xh, rh = X[gh], rb[gh]
            if held_table and self.table_height(xh) - rh < dmax:
                if self._dist(gh, self.table_gid, dmax) < held_clearance:
                    return "held block hits the table"
            for i in self.block_T:
                if i == held_i:
                    continue
                go = self.block_g[i]
                if np.linalg.norm(xh - X[go]) - rh - rb[go] > dmax:
                    continue
                dist = self._dist(gh, go, dmax)
                if i in held_ignore:
                    if dist < -held_support_penetration:
                        return f"held block penetrates block {i}"
                elif dist < held_clearance:
                    return f"held block hits block {i}"
            Dh = np.linalg.norm(Xr - xh, axis=1) - rr - rh
            for a in np.nonzero(Dh < self.camera_scene_clearance)[0]:
                if self.robot_k[a] == S.K_FINGER:
                    continue
                limit = self.camera_scene_clearance if self.robot_k[a] == S.K_CAMERA else -0.0005
                if Dh[a] < limit and self._dist(self.robot_g[a], gh, dmax) < limit:
                    return "held block hits the " + self._part(self.robot_g[a])
        # --- self collision
        if len(self.self_pairs):
            p1, p2 = self.self_pairs[:, 0], self.self_pairs[:, 1]
            Ds = np.linalg.norm(X[p1] - X[p2], axis=1) - rb[p1] - rb[p2]
            for k in np.nonzero(Ds < self.self_clearances)[0]:
                limit = self.self_clearances[k]
                if self._dist(p1[k], p2[k], limit + 2e-4) < limit:
                    for mount, arm in ((p1[k], p2[k]), (p2[k], p1[k])):
                        if sc.geom_kind[mount] == S.K_CAMERA:
                            return f"{self._part(mount)} near {m.body(m.geom_bodyid[arm]).name}"
                    return "self collision"
        return None

    def free(self, q, **kw) -> bool:
        return self.violation(q, **kw) is None


class GripperWorld(_Dist):
    """Free-flying gripper + blocks: fast feasibility checks for grasps / placements (no IK)."""

    def __init__(self, cfg: Config, n_blocks: int = 12):
        self.cfg = cfg
        self.sc = S.build(cfg, n_blocks, "gripper")
        self.mj = self.sc.mj
        self.m = self.sc.model
        self.d = self.sc.new_data()
        self.n_blocks = n_blocks
        for i in range(n_blocks):
            self.sc.park_block(self.d, i)
        self.n_active = 0
        self._init_dist()
        self.camera_g = self.robot_g[self.robot_k == S.K_CAMERA]
        self.finger_g = self.robot_g[self.robot_k == S.K_FINGER]

    def set_blocks(self, poses: list[np.ndarray], kinds: list[str] | None = None, dims=None):
        if (len(poses) > self.n_blocks or kinds is not None and len(kinds) != len(poses)
                or dims is not None and len(dims) != len(poses)):
            raise ValueError("each active pose needs a gripper-world slot and one block kind")
        for i in range(self.n_blocks):
            if i < len(poses):
                kind = kinds[i] if kinds is not None else None
                self._resize_block(i, kind or self.cfg.default_kind)
                if dims is not None:
                    self._resize_box(i, dims[i])
                    self.block_kinds[i] = None  # restore the nominal size on next set_blocks() call
                self.sc.set_block(self.d, i, poses[i])
            else:
                self.sc.park_block(self.d, i)
        self.n_active = len(poses)

    def violation(self, T_tcp: np.ndarray, opening: float, ignore: tuple = (), clearance: float = 0.003,
                  finger_clearance: float = 0.002, table_clearance: float = 0.0005, soft: tuple = ()) -> str | None:
        """``soft`` = blocks the fingertips may hover just above (the supports of the block in hand)."""
        sc, d = self.sc, self.d
        sc.set_gripper_pose(d, T_tcp)
        sc.set_opening(d, opening)
        self.mj.mj_kinematics(self.m, d)
        X, rb = d.geom_xpos, self.rb
        dmax = max(clearance, finger_clearance, table_clearance, self.camera_dmax) + 2e-4
        for cam in self.camera_g:
            distances = np.linalg.norm(X[self.finger_g] - X[cam], axis=1) - rb[self.finger_g] - rb[cam]
            for finger in self.finger_g[distances < self.camera_clearance]:
                if self._dist(cam, finger, dmax) < self.camera_clearance:
                    return self._part(cam) + " near the fingers"
        for a, gr in enumerate(self.robot_g):
            k = self.robot_k[a]
            if self.table_height(X[gr]) - rb[gr] < dmax:
                if self._dist(gr, self.table_gid, dmax) < self._robot_clearance(k, clearance, table_clearance):
                    if k == S.K_CAMERA:
                        return self._part(gr) + " hit the table"
                    return "table"
            for bi in range(self.n_active):
                if bi in ignore and k != S.K_CAMERA:
                    continue
                gb = self.block_g[bi]
                if np.linalg.norm(X[gr] - X[gb]) - rb[gr] - rb[gb] > dmax:
                    continue
                lim = self._robot_clearance(k, clearance, finger_clearance)
                if k == S.K_FINGER and bi in soft:
                    lim = table_clearance
                if self._dist(gr, gb, dmax) < lim:
                    if k == S.K_CAMERA:
                        return self._part(gr) + f" hit block {bi}"
                    return f"block {bi}"
        return None
