"""Task executor: the same code drives the simulated and the real UR7e.

    scan (wrist RGB-D) -> assembly order -> for every block:
        upright target : top-down pick                     -> place
        side target    : tilted side pick, wrist pitches   -> place on the long edge
        flat target    : knock the block over, re-detect,
                         pinch it from above               -> place flat

Every motion is planned classically (closed-form IK, collision-checked joint-space planning with an
RRT-Connect fallback, Cartesian straight lines, time parameterisation) on the planning world, which
holds the robot's *belief* of the scene.  A whole pick-and-place cycle is planned before the robot
moves, so an infeasible candidate is discarded without touching anything.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import assembly as A
from . import geometry as g
from . import grasps as G
from . import perception as pc
from . import planner as P
from .backends.base import RobotBackend, RobotError, Stopped
from .config import Config
from .structure import Structure
from .world import GripperWorld, PlanningWorld


class TaskError(Exception):
    pass


@dataclass
class SupplyBlock:
    idx: int                      # slot in the planning world
    orient: str
    T: np.ndarray                 # believed pose in base_link
    used: bool = False
    failed: int = 0


@dataclass
class Action:
    kind: str                     # 'traj' | 'grip' | 'note'
    traj: P.Trajectory | None = None
    closed: bool = False
    text: str = ""


@dataclass
class Report:
    ok: bool = False
    error: str = ""
    steps: list = field(default_factory=list)
    duration: float = 0.0
    robot_time: float = 0.0
    verify: dict | None = None
    placement: list | None = None     # sim only: ground-truth placement errors

    def to_json(self) -> dict:
        return {"ok": self.ok, "error": self.error, "steps": self.steps, "duration": self.duration,
                "robot_time": self.robot_time, "verify": self.verify, "placement": self.placement}


class Executor:
    def __init__(self, cfg: Config, backend: RobotBackend, log=print, on_event=None, verify: bool = False):
        self.cfg = cfg
        self.bk = backend
        self.log = log
        self.on_event = on_event or (lambda e: None)
        self.verify_each = verify
        self.world = PlanningWorld(cfg, max(cfg["block"]["max_count"] + 6, 16))
        self.gw = GripperWorld(cfg, max(cfg["block"]["max_count"] + 6, 16))
        self.ur = self.world.ur
        self.mo = cfg["motion"]
        self.open_w = cfg["gripper"]["open_width"]
        self.closed_w = cfg["gripper"]["closed_width"]
        self.table: pc.Plane | None = None
        self.supply: list[SupplyBlock] = []
        self.slot_of: dict[int, int] = {}          # structure block id -> world slot
        self.T_base_build = cfg.T_base_build
        self.opening = self.open_w                 # believed finger gap (for collision checks)
        self.robot_time = 0.0
        self._label = ""
        self.set_speed(self.mo["speed"])
        self.world.set_seed(self._home_seed())

    # ------------------------------------------------------------------ basics
    def set_speed(self, s: float):
        s = float(np.clip(s, 0.05, 1.0))
        self.speed = s
        self.vmax = np.array(self.cfg["robot"]["vmax"]) * s
        self.amax = np.array(self.cfg["robot"]["amax"]) * (0.35 + 0.65 * s)

    def _home_seed(self) -> np.ndarray:
        obs = self.cfg["workspace"].get("observe_q")
        return np.array(obs, float) if obs is not None else self.cfg.seed_q

    def emit(self, **e):
        try:
            self.on_event(e)
        except Exception:
            pass

    def note(self, text: str, sub: str | None = None):
        self.log(text if sub is None else f"{text} - {sub}")
        self._label = text
        self.bk.annotate(text, sub)

    def q(self) -> np.ndarray:
        return self.bk.get_q()

    def _kw(self, **over) -> dict:
        kw = dict(opening=self.opening)
        kw.update(over)
        return kw

    def _traj(self, path, fine: bool = False, carry: bool = False, label: str = "") -> P.Trajectory:
        tcp_v = None
        if fine:
            tcp_v = self.mo["tcp_speed_fine"] * float(np.clip(self.speed / 0.5, 0.4, 1.6))
        elif carry:
            tcp_v = self.mo["tcp_speed_carry"] * float(np.clip(self.speed / 0.5, 0.3, 2.0))
        return P.retime(path, self.vmax, self.amax, tcp_vmax=tcp_v, fk=self.world.fk, label=label)

    def _ik_free(self, T: np.ndarray, seed, **kw) -> np.ndarray:
        """Closest collision-free IK solution; raises PlanError with the reason."""
        sols = self.world.ik(T, seed=seed)
        if not sols:
            raise P.PlanError("pose out of reach")
        why = None
        for q in sols:
            why = self.world.violation(q, **kw)
            if why is None:
                return q
        raise P.PlanError(why or "no collision-free IK solution")

    def run_actions(self, acts: list[Action]):
        for a in acts:
            self.bk.check_stop()
            if a.kind == "traj":
                self.bk.execute(a.traj)
                self.robot_time += a.traj.duration
            elif a.kind == "grip":
                self.bk.set_gripper(a.closed)
                self.robot_time += self.cfg["gripper"]["toggle_time"]
            elif a.kind == "note":
                self.bk.annotate(self._label, a.text)
                self.emit(type="phase", phase=a.text)

    def move_joint(self, q_goal, label: str = "", carry: bool = False, **kw):
        path = P.plan_joint(self.world, self.q(), q_goal, **self._kw(**kw))
        self.run_actions([Action("traj", self._traj(path, carry=carry, label=label))])

    def go_home(self):
        q = self.home_q()
        self.move_joint(q, "home")

    def home_q(self) -> np.ndarray:
        obs = self.cfg["workspace"].get("observe_q")
        if obs is not None:
            return np.array(obs, float)
        ws = self.cfg["workspace"]
        mid = (np.array(ws["build"]["center"]) + np.array(ws["supply"]["center"])) / 2
        return self.look_q(mid, ws["observe_height"], seed=self.world.seed)[0]

    # ------------------------------------------------------------------ camera poses
    def T_base_cam(self, q) -> np.ndarray:
        return self.ur.fk_flange(q) @ self.cfg.T_flange_cam

    def look_q(self, center_xy, height: float, long_axis: float | None = None, seed=None) -> tuple[np.ndarray, float]:
        """Joint config that puts the camera ``height`` above the table point, looking straight down."""
        seed = self.q() if seed is None else seed
        z = (self.table.z_at(center_xy) if self.table else self.cfg.table_z) + height
        phi0 = 0.0 if long_axis is None else long_axis
        best = None
        for k, dphi in enumerate((0.0, np.pi, np.pi / 2, -np.pi / 2)):
            if long_axis is not None and k >= 2 and best is not None:
                break                                  # prefer the image long axis along the region
            phi = phi0 + dphi
            Rc = np.column_stack([[np.cos(phi), np.sin(phi), 0], [np.sin(phi), -np.cos(phi), 0], [0, 0, -1.0]])
            T_cam = g.make_T(Rc, [center_xy[0], center_xy[1], z])
            T_tcp = T_cam @ g.inv_T(self.cfg.T_flange_cam) @ self.cfg.T_flange_tcp
            try:
                q = self._ik_free(T_tcp, seed, **self._kw())
            except P.PlanError:
                continue
            cost = float(np.abs(q - seed).max())
            if best is None or cost < best[0]:
                best = (cost, q, phi)
        if best is None:
            raise TaskError(f"cannot reach a camera pose above ({center_xy[0]:.2f}, {center_xy[1]:.2f}) - "
                            f"is the area inside the robot workspace?")
        return best[1], best[2]

    def look(self, center_xy, height: float, long_axis: float | None = None, label: str = "look"):
        q, _ = self.look_q(center_xy, height, long_axis)
        self.move_joint(q, label)
        self.bk.wait(self.mo["settle"])
        frame = self.bk.capture()
        return frame, self.T_base_cam(frame.q)

    # ------------------------------------------------------------------ scanning
    def scan(self, need: int = 0, check_build: bool = True) -> list[pc.Detection]:
        ws = self.cfg["workspace"]
        sup = ws["supply"]
        long_axis = np.radians(sup.get("yaw_deg", 0.0)) + (0.0 if sup["size"][0] >= sup["size"][1] else np.pi / 2)
        self.note("Scanning the supply area", "wrist RGB-D -> height map -> block poses")
        frame, Tbc = self.look(sup["center"], ws["observe_height"], long_axis, "scan supply")
        dets, dbg, table, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=self.cfg.supply_polygon())
        pc.draw_polygon(dbg, self.cfg.supply_polygon(), table.z_at(sup["center"]) if table else self.cfg.table_z,
                        Tbc, frame.K, (90, 160, 255), 1, "supply")
        self.bk.show_debug(dbg, 2.5)
        self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
        for wmsg in info["warnings"]:
            self.log("perception warning: " + wmsg)
        if table is None:
            raise TaskError("could not see the table in the depth image")
        self.table = table
        self._retable(table)
        if len(dets) > self.world.n_blocks:                 # more blobs than blocks can exist: keep the best
            self.log(f"perception warning: {len(dets)} detections, keeping the {self.world.n_blocks} most block-like")
            dets = sorted(dets, key=lambda d: -d.score)[:self.world.n_blocks]
        self.supply = []
        self.world.clear_blocks()
        for k, dt in enumerate(dets):
            self.supply.append(SupplyBlock(k, dt.orient, dt.T))
            self.world.set_block(k, dt.T)
        n_up = sum(d.orient == "upright" for d in dets)
        self.log(f"found {len(dets)} blocks in the supply area ({n_up} upright); table z = {self.cfg.table_z * 1000:.1f} mm")
        if need and len(dets) < need:
            raise TaskError(f"only {len(dets)} blocks detected in the supply area but the structure needs {need}. "
                            + ("; ".join(info["warnings"]) if info["warnings"] else "Stand the blocks upright, "
                               "a few cm apart, inside the supply area."))
        if check_build:
            b = ws["build"]
            frame, Tbc = self.look(b["center"], ws["observe_height"], np.radians(b["yaw_deg"]), "scan build area")
            junk, dbg, _, _ = pc.detect_blocks(frame, Tbc, self.cfg, roi=self.cfg.build_polygon(), table=self.table)
            pc.draw_polygon(dbg, self.cfg.build_polygon(), self.cfg.table_z, Tbc, frame.K, (120, 255, 140), 1, "build")
            self.bk.show_debug(dbg, 1.5)
            self.emit(type="detect", image=dbg, detections=[], warnings=[])
            if junk:
                raise TaskError(f"the build area is not empty ({len(junk)} block(s) seen there) - clear it first")
        return dets

    def _retable(self, table: pc.Plane):
        """Adopt the measured table height: rebuild the collision worlds around it."""
        ws = self.cfg["workspace"]
        zb = table.z_at(ws["build"]["center"])
        if abs(zb - self.cfg.table_z) > 2e-4:
            self.cfg = self.cfg.copy({"workspace": {"table_z": float(zb)}})
            seed = self.world.seed
            self.world = PlanningWorld(self.cfg, self.world.n_blocks)
            self.world.set_seed(seed)
            self.gw = GripperWorld(self.cfg, self.gw.n_blocks)
            self.ur = self.world.ur
        self.T_base_build = self.cfg.T_base_build

    # ------------------------------------------------------------------ pick & place cycle
    def _held_span(self, T_tcp_block: np.ndarray, T_tcp: np.ndarray) -> tuple[float, float]:
        """(lowest, highest) world z of the held block when the TCP is at T_tcp."""
        Tb = T_tcp @ T_tcp_block
        ext = np.abs(Tb[:3, :3]) @ (self.cfg.dims / 2)
        return float(Tb[2, 3] - ext[2]), float(Tb[2, 3] + ext[2])

    def _scene_top(self, exclude: int | None = None) -> float:
        """Highest block point in the belief world, relative to the table."""
        top = 0.0
        for i, T in self.world.block_T.items():
            if i == exclude:
                continue
            top = max(top, float(T[2, 3] + (np.abs(T[:3, :3]) @ (self.cfg.dims / 2))[2] - self.cfg.table_z))
        return top

    def plan_cycle(self, q0, sb: SupplyBlock, grasp: G.Grasp, T_place: np.ndarray, T_target: np.ndarray,
                   supports: tuple, on_table: bool, slide: np.ndarray | None = None) -> tuple[list[Action], np.ndarray]:
        """Plan pick(sb, grasp) + place at T_place.  Mutates the belief world (caller snapshots)."""
        w, mo = self.world, self.mo
        i = sb.idx
        if not G.pick_ok(sb.T, grasp):
            raise P.PlanError("grasp does not fit the block's resting pose")
        acts: list[Action] = []
        T_pick = sb.T @ grasp.T_block_tcp
        up = np.array([0, 0, 1.0])
        tz = self.cfg.table_z
        kw_pick = self._kw(opening=self.open_w, ignore=(i,), finger_clearance=0.0015, clearance=0.003,
                           soft=("table",), soft_clearance=0.0008)
        # --- approach
        T_pre = T_pick.copy()
        if grasp.kind == "side":
            T_pre[:3, 3] -= T_pick[:3, 2] * 0.075
        else:
            top = sb.T[2, 3] + (np.abs(sb.T[:3, :3]) @ (self.cfg.dims / 2))[2]
            T_pre[2, 3] = top + mo["pregrasp_up"]
        q_grasp = self._ik_free(T_pick, q0, **kw_pick)
        q_pre = self._ik_free(T_pre, q_grasp, **self._kw(opening=self.open_w, clearance=0.003))
        acts.append(Action("note", text="pick"))
        acts.append(Action("traj", self._traj(P.plan_joint(w, q0, q_pre, **self._kw(opening=self.open_w)), label="to pre-grasp")))
        path = P.plan_cartesian(w, q_pre, T_pick, **kw_pick)
        acts.append(Action("traj", self._traj(path, fine=True, label="approach")))
        acts.append(Action("grip", closed=True))
        q = path[-1]
        w.attach(i, grasp.T_tcp_block)
        w.block_T.pop(i, None)
        # --- lift: clear the neighbours in the supply area
        kw_hold = dict(opening=grasp.width, held_table=False, held_clearance=0.0, ignore=(i,), clearance=0.003,
                       finger_clearance=0.0015)
        lo, _ = self._held_span(grasp.T_tcp_block, T_pick)
        dz = max(mo["lift"], (self.cfg.dims[0] + 0.022) - (lo - tz))
        T_lift = T_pick.copy()
        T_lift[:3, 3] += up * dz
        path = P.plan_cartesian(w, q, T_lift, **kw_hold)
        acts.append(Action("traj", self._traj(path, fine=True, label="lift")))
        q = path[-1]
        # --- transfer above the slot (offset sideways if the block will touch a neighbour)
        sliding = slide is not None and np.linalg.norm(slide) > 0.5
        T_set = T_place.copy()
        if sliding:
            T_place = T_place.copy()
            T_place[:3, 3] += slide * 0.0004                       # leave a hair of a gap to the neighbour
            T_set = T_place.copy()
            T_set[:3, 3] += slide * A.SLIDE
        lo_p, _ = self._held_span(grasp.T_tcp_block, T_place)
        hover = max(0.04, (self._scene_top(exclude=i) + 0.025) - (lo_p - tz))
        T_hover = T_set.copy()
        T_hover[:3, 3] += up * hover
        kw_place = dict(opening=grasp.width, held_ignore=supports, held_table=not on_table, held_clearance=-0.0006,
                        soft=supports + (("table",) if on_table else ()), soft_clearance=0.0008,
                        finger_clearance=0.0015, clearance=0.003)
        q_place = self._ik_free(T_set, q, **kw_place)
        q_hover = self._ik_free(T_hover, q_place, **dict(kw_place, held_clearance=0.002))
        acts.append(Action("note", text="carry"))
        path = P.plan_joint(w, q, q_hover, opening=grasp.width, held_clearance=0.003)
        acts.append(Action("traj", self._traj(path, carry=True, label="carry")))
        # --- lower: fast until 15 mm above, then slow
        T_near = T_set.copy()
        T_near[:3, 3] += up * min(0.015, hover)
        acts.append(Action("note", text="place"))
        path = P.plan_cartesian(w, q_hover, T_near, **dict(kw_place, held_clearance=0.0015))
        acts.append(Action("traj", self._traj(path, carry=True, label="lower")))
        path = P.plan_cartesian(w, path[-1], T_set, **kw_place)
        acts.append(Action("traj", self._traj(path, fine=True, label="set down")))
        if sliding:
            path = P.plan_cartesian(w, path[-1], T_place, step=0.001, **kw_place)
            acts.append(Action("traj", self._traj(path, fine=True, label="slide in")))
        acts.append(Action("grip", closed=False))
        q = path[-1]
        w.detach(T_target)
        # --- retreat along the tool axis with the jaws fully open
        T_out = T_place.copy()
        T_out[:3, 3] -= T_place[:3, 2] * max(mo["lift"], 0.06)
        kw_out = dict(opening=self.open_w, ignore=(i,), soft=supports + (("table",) if on_table else ()),
                      soft_clearance=0.0008, finger_clearance=0.0015, clearance=0.003)
        path = P.plan_cartesian(w, q, T_out, **kw_out)
        acts.append(Action("traj", self._traj(path, fine=True, label="retreat")))
        return acts, path[-1]

    def _snapshot(self):
        return dict(self.world.block_T), self.world.held, self.opening

    def _restore(self, snap):
        blocks, held, opening = snap
        for i in list(self.world.block_T):
            if i not in blocks:
                self.world.set_block(i, None)
        for i, T in blocks.items():
            self.world.set_block(i, T)
        self.world.held = held
        self.opening = opening

    def _isolation(self, sb: SupplyBlock) -> float:
        d = [np.linalg.norm(o.T[:2, 3] - sb.T[:2, 3]) for o in self.supply if o is not sb and not o.used]
        return min(d) if d else 1.0

    def _place_options(self, step: A.Step) -> list[tuple[G.Grasp, np.ndarray]]:
        """Grasp / place-pose candidates for a step, raised by the release height."""
        out = []
        for gr, T in step.options:
            Tp = T.copy()
            Tp[2, 3] += self.mo["place_drop"]
            out.append((gr, Tp))
        return out

    def do_pick_place(self, step: A.Step, sb_filter: str, label: str) -> SupplyBlock:
        """Find a feasible (supply block, grasp, place pose), then execute the whole cycle."""
        supports = tuple(self.slot_of[s] for s in step.supports)
        on_table = not step.supports
        cands = [s for s in self.supply if not s.used and s.orient == sb_filter]
        if not cands:
            raise TaskError(f"no {sb_filter} block left in the supply area for block {step.block}")
        cands.sort(key=lambda s: (s.failed, self._isolation(s)))
        opts = self._place_options(step)
        q0 = self.q()
        last = "no candidates"
        t0 = time.time()
        for sb in cands:
            for gr, T_place in opts:
                snap = self._snapshot()
                try:
                    acts, _ = self.plan_cycle(q0, sb, gr, T_place, step.T_target, supports, on_table, step.slide)
                except P.PlanError as e:
                    if "resting pose" not in str(e):
                        last = str(e)
                    self._restore(snap)
                    continue
                self.log(f"  plan: supply #{sb.idx} with grasp '{gr.kind}'"
                         + (f" tilt {gr.params['tilt_deg']:.0f} deg" if gr.kind == "side" else "")
                         + f" ({(time.time() - t0) * 1000:.0f} ms)")
                self.opening = self.open_w
                self.run_actions(acts)
                sb.used = True
                sb.T = step.T_target
                self.slot_of[step.block] = sb.idx
                return sb
        raise TaskError(f"no feasible pick-and-place for block {step.block} ({label}): {last}")

    # ------------------------------------------------------------------ knock-down
    def _swept_clear(self, sb: SupplyBlock, d: np.ndarray, margin: float = 0.012) -> bool:
        """Is the strip the block falls into (and the pusher start zone) free of other blocks?"""
        L, W, T = self.cfg.dims
        gr = self.cfg["gripper"]
        back = T / 2 + self.mo["push_standoff"] + 2 * gr["finger_thickness"] + self.closed_w + margin
        front = T / 2 + L + margin + 0.006
        half = max(W, gr["finger_width"]) / 2 + margin
        n = np.array([-d[1], d[0]])
        c = sb.T[:2, 3]
        for o in self.supply:
            if o is sb or o.used:
                continue
            r = 0.0145 if o.orient == "upright" else 0.028
            v = o.T[:2, 3] - c
            a, b = v @ d, v @ n
            if -back - r < a < front + r and abs(b) < half + r:
                return False
        # stay on the table side of the supply area: do not push blocks towards the build plate
        poly = self.cfg.build_polygon(0.04)
        far = c + d * front
        if poly[:, 0].min() < far[0] < poly[:, 0].max() and poly[:, 1].min() < far[1] < poly[:, 1].max():
            return False
        return True

    def plan_knock(self, q0, sb: SupplyBlock, d: np.ndarray) -> tuple[list[Action], np.ndarray]:
        w, mo, gr = self.world, self.mo, self.cfg["gripper"]
        L, W, T = self.cfg.dims
        i = sb.idx
        blade = self.closed_w / 2 + gr["finger_thickness"]
        d3 = np.array([d[0], d[1], 0.0])
        c = sb.T[:3, 3].copy()
        tz = self.table.z_at(c[:2]) if self.table else self.cfg.table_z
        z_t = np.array([0, 0, -1.0])
        Rt = np.column_stack([np.cross(d3, z_t), d3, z_t])           # closing axis along the push
        p0 = np.array([c[0], c[1], tz + mo["push_height"]]) - d3 * (T / 2 + mo["push_standoff"] + blade)
        T_start = g.make_T(Rt, p0)
        T_above = g.make_T(Rt, p0 + [0, 0, L + 0.03 - mo["push_height"]])
        T_end = g.make_T(Rt, p0 + d3 * (mo["push_standoff"] + mo["push_travel"]))
        T_up = g.make_T(Rt, T_end[:3, 3] + [0, 0, 0.07])
        kw = dict(opening=self.closed_w, ignore=(i,), finger_clearance=0.003, clearance=0.003)
        q_start = self._ik_free(T_start, q0, **kw)
        q_above = self._ik_free(T_above, q_start, **kw)
        acts = [Action("note", text="knock down"), Action("grip", closed=True)]
        acts.append(Action("traj", self._traj(P.plan_joint(w, q0, q_above, opening=self.closed_w), label="to push start")))
        path = P.plan_cartesian(w, q_above, T_start, **kw)
        acts.append(Action("traj", self._traj(path, carry=True, label="lower")))
        path = P.plan_cartesian(w, path[-1], T_end, **kw)
        acts.append(Action("traj", self._traj(path, fine=True, label="push")))
        path = P.plan_cartesian(w, path[-1], T_up, **kw)
        acts.append(Action("traj", self._traj(path, carry=True, label="retreat")))
        acts.append(Action("grip", closed=False))
        T_pred = g.block_pose("flat", float(np.arctan2(d[1], d[0])), c[:2] + d * (L / 2 + T / 2), tz, self.cfg.dims)
        return acts, T_pred

    def redetect(self, sb: SupplyBlock, T_pred: np.ndarray, origin_xy: np.ndarray) -> bool:
        """Look at the predicted landing spot; update the block's belief.  False if it is still standing."""
        c = (T_pred[:2, 3] + origin_xy) / 2
        frame, Tbc = self.look(c, 0.32, None, "re-detect")
        roi = np.array([c + v for v in ((-0.085, -0.085), (0.085, -0.085), (0.085, 0.085), (-0.085, 0.085))])
        dets, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=roi, table=self.table)
        self.bk.show_debug(dbg, 2.0)
        self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
        known = [o.T[:2, 3] for o in self.supply if o is not sb and not o.used]
        fresh = [d for d in dets if not any(np.linalg.norm(d.xy - k) < 0.012 for k in known)]
        flat = [d for d in fresh if d.orient == "flat" and np.linalg.norm(d.xy - T_pred[:2, 3]) < 0.06]
        if flat:
            dt = min(flat, key=lambda d: np.linalg.norm(d.xy - T_pred[:2, 3]))
            sb.orient, sb.T = "flat", dt.T
            self.world.set_block(sb.idx, dt.T)
            self.log(f"  block landed {np.linalg.norm(dt.xy - T_pred[:2, 3]) * 1000:.0f} mm from the prediction")
            return True
        other = [d for d in fresh if np.linalg.norm(d.xy - origin_xy) < 0.06 or np.linalg.norm(d.xy - T_pred[:2, 3]) < 0.06]
        if other:
            dt = min(other, key=lambda d: np.linalg.norm(d.xy - origin_xy))
            sb.orient, sb.T = dt.orient, dt.T
            self.world.set_block(sb.idx, dt.T)
            return False
        raise TaskError("lost track of the block after the knock-down (not visible near the expected spot)")

    def do_flat(self, step: A.Step) -> SupplyBlock:
        """Flat target: use a block that already lies flat, otherwise knock an upright one over."""
        if any(s.orient == "flat" and not s.used for s in self.supply):
            try:
                return self.do_pick_place(step, "flat", "flat block")
            except TaskError as e:
                self.log(f"  flat block on the table not usable ({e}); knocking another one down")
        supports = tuple(self.slot_of[s] for s in step.supports)
        on_table = not step.supports
        opts = self._place_options(step)
        cands = [s for s in self.supply if not s.used and s.orient == "upright"]
        cands.sort(key=lambda s: (s.failed, -self._isolation(s)))
        last = "no upright block left"
        for sb in cands:
            Tb = sb.T
            axis = Tb[:3, 2]                                  # block T axis (horizontal for an upright block)
            dirs = [axis[:2] / np.linalg.norm(axis[:2]), -axis[:2] / np.linalg.norm(axis[:2])]
            mid = (np.array(self.cfg["workspace"]["supply"]["center"]))
            dirs.sort(key=lambda d: -float(d @ (mid - Tb[:2, 3])))        # prefer falling towards the supply centre
            for d in dirs:
                if not self._swept_clear(sb, d):
                    last = "no free space to knock a block over (spread the supply blocks out)"
                    continue
                q0 = self.q()
                snap = self._snapshot()
                try:
                    acts, T_pred = self.plan_knock(q0, sb, d)
                    # dry-run the follow-up pick & place with the predicted landing pose
                    ghost = SupplyBlock(sb.idx, "flat", T_pred)
                    self.world.set_block(sb.idx, T_pred)
                    ok = False
                    for gr, T_place in opts:
                        s2 = self._snapshot()
                        try:
                            self.plan_cycle(acts[-2].traj.q[-1], ghost, gr, T_place, step.T_target, supports,
                                            on_table, step.slide)
                            ok = True
                        except P.PlanError as e:
                            if "resting pose" not in str(e):
                                last = str(e)
                        self._restore(s2)
                        if ok:
                            break
                    if not ok:
                        raise P.PlanError(last)
                except P.PlanError as e:
                    last = str(e)
                    self._restore(snap)
                    continue
                self._restore(snap)
                origin = sb.T[:2, 3].copy()
                self.log(f"  knocking supply #{sb.idx} over")
                self.opening = self.closed_w
                self.run_actions(acts)
                self.opening = self.open_w
                self.world.set_block(sb.idx, T_pred)
                sb.orient, sb.T = "flat", T_pred
                self.bk.wait(0.3)
                if not self.redetect(sb, T_pred, origin):
                    sb.failed += 1
                    self.log("  the block did not fall flat - trying again")
                    return self.do_flat(step) if sb.failed < 3 else self._fail("knock-down failed 3 times")
                return self.do_pick_place(step, "flat", "after knock-down")
        raise TaskError(f"cannot produce a flat block for block {step.block}: {last}")

    def _fail(self, msg: str):
        raise TaskError(msg)

    # ------------------------------------------------------------------ verification
    def verify(self, structure: Structure, upto: list[int] | None = None) -> dict:
        ws = self.cfg["workspace"]
        dims_mm = self.cfg.dims * 1000
        ids = list(range(len(structure.blocks))) if upto is None else upto
        boxes = [(structure.blocks[i].lo(dims_mm), structure.blocks[i].hi(dims_mm)) for i in ids]
        top = max((b[1][2] for b in boxes), default=0.0) / 1000.0
        frame, Tbc = self.look(ws["build"]["center"], max(ws["observe_height"], top + 0.33),
                               np.radians(ws["build"]["yaw_deg"]), "verify")
        res = pc.measure_structure(frame, Tbc, self.cfg, self.T_base_build, boxes, self.table)
        for r, i in zip(res["blocks"], ids):
            r["block"] = i
        return res

    # ------------------------------------------------------------------ the task
    def run(self, structure: Structure, final_verify: bool = True) -> Report:
        rep = Report()
        t_start = time.time()
        n = len(structure.blocks)
        try:
            self.bk.set_gripper(False)
            self.opening = self.open_w
            self.emit(type="stage", stage="scan")
            self.scan(need=n)
            self.emit(type="stage", stage="plan")
            steps = A.plan_assembly(structure, self.cfg, self.gw, self.T_base_build)
            self.emit(type="plan", steps=[s.to_json() for s in steps])
            self.log("build order: " + ", ".join(f"#{s.block}({s.orient})" for s in steps))
            for k, step in enumerate(steps):
                self.bk.check_stop()
                t0 = time.time()
                rt0 = self.robot_time
                self.note(f"Step {k + 1}/{n}: block #{step.block} -> {step.orient}", A.MODE_TEXT[step.orient])
                self.emit(type="step", index=k, total=n, block=step.block, orient=step.orient, state="running")
                if step.orient == "flat":
                    self.do_flat(step)
                else:
                    try:
                        self.do_pick_place(step, "upright", step.orient)
                    except TaskError:
                        if step.orient == "side" and any(s.orient == "side" and not s.used for s in self.supply):
                            self.do_pick_place(step, "side", "side block")
                        else:
                            raise
                info = {"block": step.block, "orient": step.orient, "plan_s": round(time.time() - t0, 2),
                        "robot_s": round(self.robot_time - rt0, 1)}
                if self.verify_each:
                    v = self.verify(structure, [s.block for s in steps[:k + 1]])
                    info["verify"] = v
                    bad = [b for b in v["blocks"] if b.get("visible") and b["match"] < 0.55]
                    if bad:
                        raise TaskError(f"verification failed after placing block {step.block} "
                                        f"(block {bad[0]['block']} is not where it should be)")
                rep.steps.append(info)
                self.emit(type="step", index=k, total=n, block=step.block, orient=step.orient, state="done", info=info)
            if final_verify:
                self.note("Verifying the structure", "wrist depth vs. expected height map")
                rep.verify = self.verify(structure)
            self.note("Done", f"{n} blocks placed")
            self.go_home()
            rep.ok = True
        except Stopped:
            rep.error = "stopped by the user"
            self.log("stopped")
        except (TaskError, A.AssemblyError, P.PlanError, RobotError) as e:
            rep.error = str(e)
            self.log(f"FAILED: {e}")
            self.bk.annotate("FAILED", str(e)[:90])
        rep.duration = time.time() - t_start
        rep.robot_time = self.robot_time
        self.emit(type="done", report=rep.to_json())
        return rep
