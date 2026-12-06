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
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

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


class UncertainPlacement(TaskError):
    """The occupied slot cannot be re-grasped safely from the available images."""


class GraspError(TaskError):
    """The gripper reports that there is nothing between its fingers."""


class _stage:
    """Prefix planning errors with the phase they came from ('place: fingers hit block 3')."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is P.PlanError and not str(ev).startswith(tuple(f"{n}: " for n in ("reach", "pick", "lift", "carry", "place", "retreat", "push"))):
            raise P.PlanError(f"{self.name}: {ev}") from None
        return False


def _inside(poly: np.ndarray, p: np.ndarray) -> bool:
    """Point in convex polygon (corners in order)."""
    sign = 0
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        c = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        if abs(c) < 1e-12:
            continue
        if sign == 0:
            sign = 1 if c > 0 else -1
        elif (c > 0) != (sign > 0):
            return False
    return True


@dataclass
class SupplyBlock:
    idx: int                      # slot in the planning world
    orient: str
    T: np.ndarray                 # believed pose in base_link
    used: bool = False
    failed: int = 0
    refined: bool = False         # pose comes from a close-up look (not only from the overview scan)
    kind: str | None = None
    support_slots: tuple[int, ...] = ()   # original supports of a displaced upper-storey block


# no collision checks: for the last millimetres of a move that is meant to end in contact
FREE = dict(clearance=-1.0, finger_clearance=-1.0, held_clearance=-1.0, held_table=False)
SpeedCap = float | Callable[[np.ndarray], np.ndarray]


@dataclass
class Action:
    kind: str                     # 'traj' | 'touch' | 'grip' | 'note'
    traj: P.Trajectory | None = None
    closed: bool = False
    text: str = ""
    # --- 'touch': a move watched by the wrist force sensor; it stops as soon as something is felt
    force: float = 0.0            # contact threshold [N]
    alt: P.Trajectory | None = None    # the open-loop move the rest of the plan starts from (None: same as traj)
    on_hit: str = "ok"            # 'ok': go on from where the arm stopped | 'release': skip to the next gripper action
    z_ref: float | None = None    # TCP height at which contact is expected (reported in the log)
    miss: str = ""                # what to log if nothing was felt
    backoff: float = 0.0          # lift this much after the contact
    check: bool = False           # 'grip': afterwards ask the gripper whether it really holds something
    tcp_v: SpeedCap | None = None
    checks: dict | None = None    # collision limits for a retreat re-planned after guarded contact
    world_state: tuple | None = None   # held block geometry during a lift re-planned after contact


@dataclass
class Report:
    ok: bool = False
    error: str = ""
    steps: list = field(default_factory=list)
    duration: float = 0.0
    robot_time: float = 0.0
    verify: dict | None = None
    placement: list | None = None     # sim only: ground-truth placement errors
    final_repairs: list[int] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"ok": self.ok, "error": self.error, "steps": self.steps, "duration": self.duration,
                "robot_time": self.robot_time, "verify": self.verify, "placement": self.placement,
                "final_repairs": self.final_repairs}


class Executor:
    def __init__(self, cfg: Config, backend: RobotBackend, log=print, on_event=None, verify: bool = False):
        self.cfg = cfg
        self.bk = backend
        self.log = log
        self.on_event = on_event or (lambda e: None)
        self.verify_each = verify
        slots = max(sum(cfg.inventory.values()) + 6, 16)
        self.world = PlanningWorld(cfg, slots)
        self.gw = GripperWorld(cfg, slots)
        self.ur = self.world.ur
        self.mo = cfg["motion"]
        self.open_w = cfg["gripper"]["open_width"]
        self.closed_w = cfg["gripper"]["closed_width"]
        self.table: pc.Plane | None = None            # table plane fitted in the supply area
        self.table_build: pc.Plane | None = None      # ... and in the build area (they differ by mm)
        self.supply: list[SupplyBlock] = []
        self._unidentified: set[int] = set()
        self.slot_of: dict[int, int] = {}          # structure block id -> world slot
        self.shift: dict[int, np.ndarray] = {}     # structure block id -> deliberate offset from its design pose
        self.supply_dirty = False                  # set when a neighbour in the supply area may have been nudged
        self.refine_on = bool(cfg["perception"].get("refine_before_pick", True))
        self._side_ok: set[int] = set()            # supply blocks that can be taken with a side grasp
        self._side_left: Counter = Counter()
        self._guard_on: bool | None = None         # wrist force available -> blocks are set down by feel
        self._build_view = None                    # (frame, T_base_cam, detections) of the last look at the build area
        self.release_bias: dict[tuple, np.ndarray] = {}   # offset (TCP x,y) by material and grasp family
        self._bias_used = np.zeros(2)
        self._bias_on = True
        self._last_place: dict | None = None
        self._latest_verification: dict | None = None
        self._camera_half_fov: np.ndarray | None = None
        self.contacts: list[float] = []            # where the support was felt, relative to the expected height [m]
        self._pick_fc = 0.006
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

    def _tcp_v(self, fine: bool = False, carry: bool = False) -> float | None:
        if fine:
            return self.mo["tcp_speed_fine"] * float(np.clip(self.speed / 0.5, 0.4, 1.6))
        if carry:
            return self.mo["tcp_speed_carry"] * float(np.clip(self.speed / 0.5, 0.3, 2.0))
        return None

    def _traj(self, path, fine: bool = False, carry: bool = False, label: str = "", tcp_v: SpeedCap | None = None) -> P.Trajectory:
        tcp_v = self._tcp_v(fine, carry) if tcp_v is None else tcp_v
        return P.retime(path, self.vmax, self.amax, tcp_vmax=tcp_v, fk=self.world.fk, label=label)

    def _exit_speed(self, clear_z: float) -> SpeedCap:
        """Stay slow while fingertips or the held block are among obstacles; ramp up only above them."""
        fine, carry = self._tcp_v(fine=True), self._tcp_v(carry=True)
        return lambda xyz: fine + (carry - fine) * np.clip((xyz[:, 2] - clear_z) / 0.020, 0, 1)

    def _holding(self) -> bool | None:
        """Ask the gripper whether something is between its fingers (None: it cannot tell)."""
        if not self.mo.get("gripper_feedback", True):
            return None
        try:
            return self.bk.holding()
        except (RobotError, Stopped):
            return None

    def _guard(self) -> bool:
        """Is there a wrist force signal to set blocks down by feel?"""
        if self._guard_on is None:
            try:
                self._guard_on = bool(self.mo.get("guarded_place", True)) and bool(self.bk.has_force())
            except (RobotError, Stopped):
                self._guard_on = False
        return self._guard_on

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

    def _transit(self, q0, T_goal: np.ndarray, seed, base: float | None = None, **kw) -> tuple[list, np.ndarray]:
        """Free-space move to a TCP pose with the largest clearance that works (crowded supply areas
        sometimes leave less than the preferred margin).  Returns (joint path, goal configuration)."""
        base = self.mo["clearance"] if base is None else base
        err = None
        for c in (base, 0.006, 0.003):
            if c > base:
                continue
            k = dict(kw, clearance=c, finger_clearance=c)
            if "held_clearance" in kw:
                k["held_clearance"] = min(kw["held_clearance"], c)
            try:
                q1 = self._ik_free(T_goal, seed, **k)
                return P.plan_joint(self.world, q0, q1, **k), q1
            except P.PlanError as e:
                err = e
        raise err

    def _from_here(self, tr: P.Trajectory, tcp_v: SpeedCap | None, checks: dict | None = None) -> P.Trajectory:
        """``tr`` re-planned as a straight TCP line from where the arm really is to the planned end pose
        (after a contact the arm stands a few mm away from where the plan continues)."""
        q = self.q()
        if np.abs(q - tr.q[0]).max() < 1e-4:
            return tr
        limits = dict(FREE, opening=self.opening) if checks is None else checks
        path = P.plan_cartesian(self.world, q, self.world.fk(tr.q[-1]), step=0.002, **limits)
        return P.retime(path, self.vmax, self.amax, tcp_vmax=self._tcp_v(fine=True) if tcp_v is None else tcp_v,
                        fk=self.world.fk, label=tr.label)

    def _nudge_up(self, dz: float):
        q = self.q()
        T = self.world.fk(q)
        T[2, 3] += dz
        path = P.plan_cartesian(self.world, q, T, step=0.0005, **dict(FREE, opening=self.opening))
        tr = P.retime(path, self.vmax, self.amax, tcp_vmax=0.01, fk=self.world.fk, label="back off")
        self.bk.execute(tr)
        self.robot_time += tr.duration

    def run_actions(self, acts: list[Action]):
        off = False              # the arm is not where the plan continues (a guarded move ended somewhere else)
        skip = False             # something was felt well above the expected height: let go right there
        for a in acts:
            self.bk.check_stop()
            if a.kind in ("traj", "touch"):
                if skip:
                    continue
                guarded = a.kind == "touch" and self._guard()
                tr = a.traj if (a.kind == "traj" or guarded or a.alt is None) else a.alt
                if off:
                    snapshot = self._snapshot()
                    try:
                        if a.world_state is not None:
                            self._restore(a.world_state)
                        tr = self._from_here(tr, a.tcp_v, a.checks)
                    finally:
                        self._restore(snapshot)
                    off = False
                if not guarded:
                    self.bk.execute(tr)
                    self.robot_time += tr.duration
                    continue
                hit = self.bk.execute_guarded(tr, a.force)
                self.robot_time += tr.duration
                off = hit is not None or a.alt is not None
                if hit is None:
                    if a.miss:
                        self.log("  " + a.miss)
                    continue
                if a.z_ref is not None:
                    dz = float(self.world.fk(hit)[2, 3] - a.z_ref)
                    self.contacts.append(dz)
                    if abs(dz) > 0.0015:
                        self.log(f"  felt the support {abs(dz) * 1000:.1f} mm {'above' if dz > 0 else 'below'} the expected height")
                if a.on_hit == "release":
                    skip = True
                    self.log(f"  contact during '{tr.label}', well above the expected height - letting go here")
                if a.backoff > 0:
                    self._nudge_up(a.backoff)
            elif a.kind == "grip":
                skip = False
                self.bk.set_gripper(a.closed)
                self.robot_time += self.cfg["gripper"]["toggle_time"]
                if a.closed and a.check and self._holding() is False:
                    self.bk.set_gripper(False)
                    raise GraspError("the gripper closed on nothing (gripper feedback)")
            elif a.kind == "held":
                if self._holding() is False:
                    self.bk.set_gripper(False)
                    raise GraspError("the block was lost on the way (gripper feedback)")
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

    def plane_at(self, xy) -> pc.Plane:
        """The table plane that is valid around ``xy`` (build-area fit near the plate, supply fit elsewhere)."""
        if self.table_build is not None:
            poly = self.cfg.build_polygon(0.05)
            c = poly.mean(0)
            r = np.linalg.norm(poly[0] - c)
            if np.linalg.norm(np.asarray(xy[:2]) - c) < r:
                return self.table_build
        return self.table or self.table_build or pc.Plane.level(self.cfg.table_z)

    def z_table(self, xy) -> float:
        return self.plane_at(xy).z_at(xy)

    def look_q(self, center_xy, height: float, long_axis: float | None = None, seed=None) -> tuple[np.ndarray, float]:
        """Joint config that puts the camera ``height`` above the table point, looking straight down."""
        seed = self.q() if seed is None else seed
        z = self.z_table(center_xy) + height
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
        if self.mo.get("adaptive_camera_settle", True):
            self.bk.settle_for_camera(self.mo["settle"])
        else:
            self.bk.wait(self.mo["settle"])
        frame = self.bk.capture()
        h, w = frame.depth.shape
        self._camera_half_fov = np.array([
            min(frame.K[0, 2], w - frame.K[0, 2]) / frame.K[0, 0],
            min(frame.K[1, 2], h - frame.K[1, 2]) / frame.K[1, 1],
        ])
        return frame, self.T_base_cam(frame.q)

    # ------------------------------------------------------------------ scanning
    def _reobserve_supply(self, dets: list[pc.Detection], rejected: list[dict]):
        """Acquire one closer depth view of an isolated, plausible but ambiguous outline."""
        for slot in self._unidentified:
            self.world.set_block(slot, None)
        self._unidentified.clear()
        if not rejected:
            return
        pending = []
        for item in rejected:
            if not item.get("reobserve"):
                continue
            slot = self._free_slot()
            if slot is None:
                break
            xy = np.array([item["x"], item["y"]])
            # Use the observed outline as an obstacle until the closer image identifies it. A
            # bounding volume does not enter stock counts or become available for a pick.
            size = np.array([*(np.array(item["size_mm"]) / 1000), item["height"]]) + 0.006
            T = self.table.frame(xy, item["yaw"])
            T[:3, 3] += T[:3, 2] * size[2] / 2
            self.world.set_observed_obstacle(slot, T, size)
            self._unidentified.add(slot)
            # The top might have been split from a neighbour. Look only at separated components.
            neighbours = [(d.xy, np.linalg.norm(d.size) / 2) for d in dets]
            neighbours += [(np.array([r["x"], r["y"]]), np.linalg.norm(r["size_mm"]) / 2000)
                           for r in rejected if r is not item]
            radius = np.linalg.norm(size[:2]) / 2 + 0.006
            if all(np.linalg.norm(xy - centre) > radius + r for centre, r in neighbours):
                pending.append((slot, xy, item))
        limit = min(3, max(0, sum(self.cfg.inventory.values()) - len(dets)))
        for slot, xy, item in pending[:limit]:
            try:
                frame, Tbc = self.look(xy, self.cfg["perception"]["refine_height"], None, "identify supply block")
            except (TaskError, P.PlanError) as e:
                self.log(f"  close-up of ambiguous stock unavailable: {e}")
                continue
            roi = xy + np.array([[-0.06, -0.06], [0.06, -0.06], [0.06, 0.06], [-0.06, 0.06]])
            observed, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=roi)
            allowed = {(h["kind"], h["orient"]) for h in item["candidates"]}
            near = [d for d in observed if np.linalg.norm(d.xy - xy) <= 0.012]
            self.bk.show_debug(dbg, 1.2)
            self.emit(type="detect", image=dbg, detections=[d.to_json() for d in observed], warnings=info["warnings"])
            if len(near) != 1 or (near[0].kind, near[0].orient) not in allowed:
                continue
            d = near[0]
            if not _inside(self.cfg.supply_polygon(), d.xy) or any(np.linalg.norm(d.xy - old.xy) <= 0.018 for old in dets):
                continue
            self.world.set_block(slot, d.T, d.kind)
            self._unidentified.remove(slot)
            self.supply.append(SupplyBlock(slot, d.orient, d.T, kind=d.kind))
            dets.append(d)
            self.log(f"  close-up confirmed another {d.kind} {d.orient} supply block")

    def scan(self, need: int = 0, check_build: bool = True) -> list[pc.Detection]:
        ws = self.cfg["workspace"]
        self._build_view = None
        self.slot_of.clear()
        self.shift.clear()
        self.supply_dirty = False
        sup = ws["supply"]
        long_axis = np.radians(sup.get("yaw_deg", 0.0)) + (0.0 if sup["size"][0] >= sup["size"][1] else np.pi / 2)
        self.table_build = None
        self.note("Scanning the supply area", "wrist RGB-D -> height map -> block poses")
        frame, Tbc = self.look(sup["center"], self.cfg.supply_observe_height, long_axis, "scan supply")
        dets, dbg, table, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=self.cfg.supply_polygon())
        pc.draw_polygon(dbg, self.cfg.supply_polygon(), table.z_at(sup["center"]) if table else self.cfg.table_z,
                        Tbc, frame.K, (90, 160, 255), 1, "supply")
        self.bk.show_debug(dbg, 2.5)
        self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
        for wmsg in info["warnings"]:
            self.log("perception warning: " + wmsg)
        if table is None:
            raise TaskError("could not see the table in the depth image")
        rej = info.get("rejected", [])
        if rej:
            self.log(f"  {len(rej)} blob(s) seen but not accepted as blocks: " + "; ".join(
                f"{r['why']} ({r['size_mm'][0]:.0f} x {r['size_mm'][1]:.0f} mm, {r['orient']} height) at "
                f"({r['x']:.3f}, {r['y']:.3f})" for r in rej[:5]))
        self.table = table
        self._retable()
        if len(dets) > self.world.n_blocks:                 # more blobs than blocks can exist: keep the best
            self.log(f"perception warning: {len(dets)} detections, keeping the {self.world.n_blocks} most block-like")
            dets = sorted(dets, key=lambda d: -d.score)[:self.world.n_blocks]
        self.supply = []
        self.world.clear_blocks()
        self._unidentified.clear()
        for k, dt in enumerate(dets):
            self.supply.append(SupplyBlock(k, dt.orient, dt.T, kind=dt.kind))
            self.world.set_block(k, dt.T, dt.kind)
        self._reobserve_supply(dets, rej)
        n_up = sum(d.orient == "upright" for d in dets)
        self.log(f"found {len(dets)} blocks in the supply area ({n_up} upright); table z = "
                 f"{table.z_at(sup['center']) * 1000:.1f} mm, tilt {table.tilt_deg:.2f} deg")
        if need and len(dets) < need:
            raise TaskError(f"only {len(dets)} blocks detected in the supply area but the structure needs {need}. "
                            + ("; ".join(info["warnings"]) if info["warnings"] else "Stand the blocks upright, "
                               "a few cm apart, inside the supply area."))
        if check_build:
            b = ws["build"]
            frame, Tbc = self.look(b["center"], ws["observe_height"], np.radians(b["yaw_deg"]), "scan build area")
            junk, dbg, tb, _ = pc.detect_blocks(frame, Tbc, self.cfg, roi=self.cfg.build_polygon())
            if tb is not None and abs(tb.z_at(b["center"]) - self.table.z_at(b["center"])) < 0.015 and tb.tilt_deg < 4:
                self.table_build = tb               # the plate has its own, locally accurate plane
                self._retable()
                self.log(f"build plate: table z = {tb.z_at(b['center']) * 1000:.1f} mm, tilt {tb.tilt_deg:.2f} deg")
            pc.draw_polygon(dbg, self.cfg.build_polygon(), self.z_table(b["center"]), Tbc, frame.K, (120, 255, 140), 1, "build")
            self.bk.show_debug(dbg, 1.5)
            self.emit(type="detect", image=dbg, detections=[], warnings=[])
            self._build_view = (frame, Tbc, junk)        # run() decides what the blocks seen there are
        return dets

    def refresh_supply(self):
        """Look at the supply area again and update the belief about the blocks still waiting there
        (they may have been nudged by a tight pick or a knock-down)."""
        ws = self.cfg["workspace"]
        sup = ws["supply"]
        long_axis = np.radians(sup.get("yaw_deg", 0.0)) + (0.0 if sup["size"][0] >= sup["size"][1] else np.pi / 2)
        self.note(self._label, "re-scanning the supply area")
        frame, Tbc = self.look(sup["center"], self.cfg.supply_observe_height, long_axis, "re-scan supply")
        dets, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=self.cfg.supply_polygon(), table=self.table)
        self.bk.show_debug(dbg, 1.5)
        self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
        poly = self.cfg.supply_polygon(0.02)
        mine = [s for s in self.supply if not s.used and _inside(poly, s.T[:2, 3])]
        free = list(dets)
        moved = 0
        for sb in mine:
            same = [d for d in free if d.kind == sb.kind]
            if not same:
                self.world.set_block(sb.idx, None)
                self.supply.remove(sb)
                continue
            dt = min(same, key=lambda d: np.linalg.norm(d.xy - sb.T[:2, 3]))
            dist = float(np.linalg.norm(dt.xy - sb.T[:2, 3]))
            if dist > 0.05:
                self.world.set_block(sb.idx, None)       # gone from where we left it
                self.supply.remove(sb)
                continue
            free.remove(dt)
            changed = dist > 0.004 or dt.orient != sb.orient
            moved += changed
            if changed:
                sb.refined = False
            sb.orient, sb.T = dt.orient, dt.T
            self.world.set_block(sb.idx, dt.T)
        for dt in free:                                   # blocks we did not know about (or that moved far)
            taken = {s.idx for s in self.supply} | set(self.world.block_T)
            slot = next((k for k in range(self.world.n_blocks) if k not in taken), None)
            if slot is None:
                break
            self.supply.append(SupplyBlock(slot, dt.orient, dt.T, kind=dt.kind))
            self.world.set_block(slot, dt.T, dt.kind)
        self._reobserve_supply(dets, info.get("rejected", []))
        self.supply_dirty = False
        if moved:
            self.log(f"  supply re-scan: {moved} block(s) were not where they had been left")

    def refine(self, sb: SupplyBlock) -> bool:
        """Close-up look at one supply block right before it is picked.  The block then sits in the
        image centre, where calibration errors (hand-eye rotation, depth scale, lens) matter least, it
        is seen from a pose next to the pick pose, and the picture is fresh.  Neighbours in view are
        updated too. A failed close-up makes this candidate ineligible until a fresh overview."""
        c = sb.T[:2, 3].copy()
        self.bk.annotate(self._label, "close-up look at the block")
        r = 0.07
        roi = np.array([c + v for v in ((-r, -r), (r, -r), (r, r), (-r, r))])
        others = [o for o in self.supply if o is not sb and not o.used]
        for dz in (0.0, 0.045):
            try:
                frame, Tbc = self.look(c, self.cfg["perception"]["refine_height"] + dz, None, "close-up")
            except (TaskError, P.PlanError):
                continue
            dets, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=roi)
            self.bk.show_debug(dbg, 1.2)
            self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
            mine = [d for d in dets if d.kind == sb.kind and d.orient == sb.orient and np.linalg.norm(d.xy - c) < 0.03
                    and not any(np.linalg.norm(d.xy - o.T[:2, 3]) < np.linalg.norm(d.xy - c) for o in others)]
            if mine:
                break
        else:
            sb.failed += 1
            self.log(f"  close-up: could not confirm supply #{sb.idx} ({sb.kind} {sb.orient}) in two views")
            return False
        sb.refined = True
        dt = min(mine, key=lambda d: np.linalg.norm(d.xy - c))

        def adopt(o: SupplyBlock, d: pc.Detection):
            o.T = g.block_pose_on(self.plane_at(d.xy).frame(d.xy, d.yaw), o.orient, self.cfg.dims_for(o.kind))
            self.world.set_block(o.idx, o.T)

        shift = float(np.linalg.norm(dt.xy - c))
        adopt(sb, dt)
        for d in dets:                                   # neighbours seen in the same picture
            if d is dt:
                continue
            near = [o for o in others if o.kind == d.kind and o.orient == d.orient and not o.refined
                    and np.linalg.norm(d.xy - o.T[:2, 3]) < 0.012]
            if near:
                adopt(min(near, key=lambda o: np.linalg.norm(d.xy - o.T[:2, 3])), d)
        if shift > 0.0015:
            self.log(f"  close-up: supply #{sb.idx} is {shift * 1000:.1f} mm from where the overview scan put it")
        return True

    def _retable(self):
        """Adopt the measured table: build frame on the build-area plane, collision slab on a plane
        that is never above either local fit (so legitimate table-skimming grasps are not rejected)."""
        b = self.cfg["workspace"]["build"]
        pb = self.plane_at(b["center"])
        self.T_base_build = pb.frame(b["center"], np.radians(b["yaw_deg"]))
        self.cfg = self.cfg.copy({"workspace": {"table_z": float(pb.z_at(b["center"]))}})
        pts = []
        for poly in (self.cfg.build_polygon(), self.cfg.supply_polygon()):
            for xy in poly:
                pts.append([xy[0], xy[1], self.z_table(xy)])
        pts = np.array(pts)
        A_ = np.column_stack([pts[:, 0], pts[:, 1], np.ones(len(pts))])
        coef, *_ = np.linalg.lstsq(A_, pts[:, 2], rcond=None)
        over = float(np.max(A_ @ coef - pts[:, 2]))            # how far the common plane pokes above a local fit
        n = np.array([-coef[0], -coef[1], 1.0])
        d = -(coef[2] - max(over, 0.0))
        self.world.set_table(n, d)
        self.gw.set_table(n, d)

    # ------------------------------------------------------------------ pick & place cycle
    def _held_span(self, T_tcp_block: np.ndarray, T_tcp: np.ndarray, kind: str | None) -> tuple[float, float]:
        """(lowest, highest) world z of the held block when the TCP is at T_tcp."""
        Tb = T_tcp @ T_tcp_block
        ext = np.abs(Tb[:3, :3]) @ (self.cfg.dims_for(kind) / 2)
        return float(Tb[2, 3] - ext[2]), float(Tb[2, 3] + ext[2])

    def _scene_top(self, exclude: int | None = None) -> float:
        """Highest block point in the belief world, relative to the table underneath it."""
        top = 0.0
        for i, T in self.world.block_T.items():
            if i == exclude:
                continue
            half = self.world.block_dims(i) / 2
            top = max(top, float(T[2, 3] + (np.abs(T[:3, :3]) @ half)[2] - self.z_table(T[:2, 3])))
        return top

    def touch_shift(self, step: A.Step) -> np.ndarray:
        """Leave a positive gap to measured neighbours without accumulating unnecessary error along a row."""
        disp = np.zeros(3)
        gap = self.mo["touch_gap"]
        if not step.touch:
            return disp
        axes = 1 if all(abs(a @ step.touch[0][0]) > 0.99 for a, _ in step.touch) else 2
        budget = 0.75 * self.mo["check_tol"] / np.sqrt(axes)
        for a, j in step.touch:
            occupied = max(0.0, float(self.shift.get(j, np.zeros(3)) @ a))
            # Keep at least 1.5 mm (or the configured gap if smaller). The collision checker still
            # validates the complete descent, lateral slide and retreat against the measured poses.
            margin = max(min(gap, 0.0015), min(gap, budget - occupied))
            need = occupied + margin
            disp += a * max(0.0, need - float(disp @ a))
        return disp

    def plan_cycle(self, q0, sb: SupplyBlock, grasp: G.Grasp, T_place: np.ndarray, T_target: np.ndarray,
                   supports: tuple, on_table: bool, slide: np.ndarray | None = None,
                   place_fc: float = 0.002, disp: np.ndarray | None = None,
                   pick_levels: tuple = (0.006, 0.003, 0.0015)) -> tuple[list[Action], np.ndarray]:
        """Plan pick(sb, grasp) + place at T_place.  Mutates the belief world (caller snapshots).
        The fingers keep as much distance to the *other* supply blocks as the layout allows."""
        if not G.pick_ok(sb.T, grasp):
            raise P.PlanError("grasp does not fit the block's resting pose")
        err = None
        for fc in pick_levels:
            snap = self._snapshot()
            try:
                out = self._plan_cycle(q0, sb, grasp, T_place, T_target, supports, on_table, slide, fc, place_fc,
                                       np.zeros(3) if disp is None else disp)
                self._pick_fc = fc
                return out
            except P.PlanError as e:
                err = e
                self._restore(snap)
        raise err

    def _plan_cycle(self, q0, sb, grasp, T_place, T_target, supports, on_table, slide, pick_fc, place_fc, disp):
        w, mo = self.world, self.mo
        i = sb.idx
        acts: list[Action] = []
        T_pick = sb.T @ grasp.T_block_tcp
        up = np.array([0, 0, 1.0])
        tz = self.z_table(sb.T[:2, 3])
        dims = self.cfg.dims_for(sb.kind)
        source_supports = sb.support_slots
        kw_pick = self._kw(opening=self.open_w, ignore=(i,), finger_clearance=pick_fc, clearance=0.003,
                           soft=("table",) + source_supports, soft_clearance=0.0008)
        # --- approach
        T_pre = T_pick.copy()
        if grasp.kind == "side":
            T_pre[:3, 3] -= T_pick[:3, 2] * 0.09
        else:
            top = sb.T[2, 3] + (np.abs(sb.T[:3, :3]) @ (dims / 2))[2]
            T_pre[2, 3] = top + mo["pregrasp_up"]
        with _stage("pick"):
            q_grasp = self._ik_free(T_pick, q0, **kw_pick)
            # free-space move: keep clear of everything, the target block included (it is only
            # approached by the straight-line move that follows)
            path, q_pre = self._transit(q0, T_pre, q_grasp, opening=self.open_w)
        acts.append(Action("note", text="pick"))
        acts.append(Action("traj", self._traj(path, label="to pre-grasp")))
        guard = self._guard()
        if guard and grasp.kind == "flat":
            # the fingertips have to skim the table: feel for it instead of trusting the measured height
            T_hi = T_pick.copy()
            T_hi[:3, 3] += up * mo["place_search"]
            with _stage("pick"):
                path = P.plan_cartesian(w, q_pre, T_hi, **kw_pick)
                nominal = P.plan_cartesian(w, path[-1], T_pick, step=0.001, **kw_pick)
            acts.append(Action("traj", self._traj(path, fine=True, label="approach")))
            # the last millimetres slowly; if the table is felt before the planned height: stop, lift 1 mm, grip there
            acts.append(Action("touch", self._traj(nominal, tcp_v=mo["touch_speed"], label="feel for the table"),
                               force=mo["place_force"], backoff=0.001))
            path = nominal
        else:
            with _stage("pick"):
                path = P.plan_cartesian(w, q_pre, T_pick, **kw_pick)
            acts.append(Action("traj", self._traj(path, fine=True, label="approach")))
        acts.append(Action("grip", closed=True, check=True))
        q = path[-1]
        w.attach(i, grasp.T_tcp_block)
        w.block_T.pop(i, None)
        # --- lift: clear the neighbours in the supply area
        kw_hold = dict(opening=grasp.width, held_table=False, held_clearance=min(pick_fc, 0.002), ignore=(i,),
                       clearance=0.003, finger_clearance=pick_fc, soft=("table",) + source_supports,
                       held_ignore=source_supports, soft_clearance=0.0008)
        lo, _ = self._held_span(grasp.T_tcp_block, T_pick, sb.kind)
        dz = max(mo["lift"], (dims[0] + mo["carry_clearance"] + 0.012) - (lo - tz))
        T_lift = T_pick.copy()
        T_lift[:3, 3] += up * dz
        with _stage("lift"):
            path = P.plan_cartesian(w, q, T_lift, **kw_hold)
        lift_speed = self._exit_speed(tz + self._scene_top(exclude=i) + mo["clearance"] + T_pick[2, 3] - lo)
        acts.append(Action("traj", self._traj(path, tcp_v=lift_speed, label="lift"), tcp_v=lift_speed,
                           checks=kw_hold, world_state=self._snapshot() if guard and grasp.kind == "flat" else None))
        q = path[-1]
        # --- transfer above the slot (offset sideways if the block will touch a neighbour)
        sliding = slide is not None and np.linalg.norm(slide) > 0.5
        # blocks get a (learned) offset when the fingers let go, e.g. because one pad sticks: aim against it
        self._bias_used = np.zeros(2)
        bias = self.release_bias.get((sb.kind, grasp.kind))
        if self._bias_on and not sliding and bias is not None and self.mo.get("learn_release", True):
            self._bias_used = bias.copy()
            T_place = T_place.copy()
            T_place[:3, 3] -= T_place[:3, :3] @ np.array([self._bias_used[0], self._bias_used[1], 0.0])
        T_set = T_place.copy()
        if sliding:
            # come down beside the neighbour and a little high, slide in, then lower the last bit:
            # nothing is dragged along if the block is a millimetre or two off
            T_place = T_place.copy()
            T_place[:3, 3] += disp
            T_target = T_target.copy()
            T_target[:3, 3] += disp                                # ... and that is where we believe it is
            T_set = T_place.copy()
            T_set[:3, 3] += slide * A.SLIDE + up * mo["slide_height"]
        lo_p, _ = self._held_span(grasp.T_tcp_block, T_place, sb.kind)
        cc = mo["carry_clearance"]
        hover = max(0.045, (self._scene_top(exclude=i) + cc + 0.02) - (lo_p - self.z_table(T_target[:2, 3])))
        T_hover = T_set.copy()
        T_hover[:3, 3] += up * hover
        pfc = max(place_fc - 0.0006, 0.0012)               # the class the assembly planner promised, minus slack
        kw_place = dict(opening=grasp.width, held_ignore=supports, held_table=not on_table, held_clearance=-0.0006,
                        soft=supports + (("table",) if on_table else ()), soft_clearance=0.0008,
                        finger_clearance=pfc, clearance=0.003)
        with _stage("place"):
            q_place = self._ik_free(T_set, q, **kw_place)
        acts.append(Action("note", text="carry"))
        with _stage("carry"):
            path, q_hover = self._transit(q, T_hover, q_place, base=cc, opening=grasp.width, held_clearance=cc)
        acts.append(Action("traj", self._traj(path, carry=True, label="carry")))
        acts.append(Action("held"))                        # still there?  (only if the gripper can tell)
        # --- lower: fast until 15 mm above, then slow
        T_near = T_set.copy()
        T_near[:3, 3] += up * min(0.015, hover)
        acts.append(Action("note", text="place"))
        with _stage("place"):
            path = P.plan_cartesian(w, q_hover, T_near, **dict(kw_place, held_clearance=0.0015))
        acts.append(Action("traj", self._traj(path, carry=True, label="lower")))
        # With a wrist force signal the block is not released at a computed height: it is lowered slowly
        # until the support is felt (searching +-place_search around the expected height), then let go.
        T_pre = T_set.copy()
        if guard and not sliding:
            T_pre[:3, 3] += up * mo["place_search"]
        with _stage("place"):
            path = P.plan_cartesian(w, path[-1], T_pre, **kw_place)
        tr = self._traj(path, fine=True, label="set down")
        # anything felt on this faster stretch means the support is much higher than believed: stop, let go
        acts.append(Action("touch", tr, force=mo["place_force_fast"], on_hit="release") if guard else Action("traj", tr))
        if sliding:
            T_in = T_place.copy()
            T_in[:3, 3] += up * mo["slide_height"]
            path = P.plan_cartesian(w, path[-1], T_in, step=0.001, **kw_place)
            acts.append(Action("traj", self._traj(path, fine=True, label="slide in")))
        q_above = path[-1]
        if np.linalg.norm(w.fk(q_above)[:3, 3] - T_place[:3, 3]) > 1e-5:
            with _stage("place"):
                path = P.plan_cartesian(w, q_above, T_place, step=0.001, **kw_place)
        lower = self._traj(path, fine=True, label="lower") if path[-1] is not q_above else None
        if guard:
            T_low = T_place.copy()
            T_low[:3, 3] -= up * (mo["place_drop"] + mo["place_search"])
            search = P.plan_cartesian(w, q_above, T_low, step=0.001, **dict(FREE, opening=grasp.width))
            acts.append(Action("touch", self._traj(search, tcp_v=mo["touch_speed"], label="touch down"), force=mo["place_force"],
                               alt=lower, z_ref=float(T_place[2, 3] - mo["place_drop"]), backoff=mo.get("place_backoff", 0.0007),
                               miss=f"nothing felt within {mo['place_search'] * 1000:.0f} mm below the expected height - "
                                    f"let go there (the measured heights are off: redo the touch-off)"))
        elif lower is not None:
            acts.append(Action("traj", lower))
        acts.append(Action("grip", closed=False))
        q = path[-1]
        w.detach(T_target)
        # --- retreat along the tool axis with the jaws fully open
        # ... far enough that the next free-space move starts with its full clearance over the structure
        tip = T_place[2, 3] - self.z_table(T_target[:2, 3])
        rise = max(mo["lift"], 0.06, self._scene_top() + mo["clearance"] + 0.012 - tip)
        T_out = T_place.copy()
        T_out[:3, 3] -= T_place[:3, 2] * (rise / max(-T_place[2, 2], 0.5))
        kw_out = dict(opening=self.open_w, ignore=(i,), soft=supports + (("table",) if on_table else ()),
                      soft_clearance=0.0008, finger_clearance=pfc, clearance=0.003)
        with _stage("retreat"):
            path = P.plan_cartesian(w, q, T_out, **kw_out)
        retreat_speed = self._exit_speed(self.z_table(T_target[:2, 3]) + self._scene_top() + mo["clearance"])
        acts.append(Action("traj", self._traj(path, tcp_v=retreat_speed, label="retreat"),
                           tcp_v=retreat_speed, checks=kw_out))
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

    def _side_capable(self, sb: SupplyBlock, steps: list[A.Step]) -> bool:
        """Reserve only blocks pickable with a side grasp that actually fits a remaining target."""
        for gr in (opt[0] for step in steps if step.orient == "side" and step.kind == sb.kind for opt in step.options):
            if not G.pick_ok(sb.T, gr):
                continue
            T_pick = sb.T @ gr.T_block_tcp
            T_pre = T_pick.copy()
            T_pre[:3, 3] -= T_pick[:3, 2] * 0.09
            for q in self.world.ik(T_pick, seed=self.world.seed)[:2]:
                if self.world.violation(q, opening=self.open_w, ignore=(sb.idx,), finger_clearance=0.003, clearance=0.003,
                                        soft=("table",), soft_clearance=0.0008) is None and self.world.ik(T_pre, seed=q):
                    return True
        return False

    def _keep(self, sb: SupplyBlock) -> bool:
        """Is this block better left alone for now (it is one of the few a later 'side' step can use)?"""
        return self._side_left[sb.kind] > 0 and sb.idx in self._side_ok

    def _isolation(self, sb: SupplyBlock) -> float:
        d = [np.linalg.norm(o.T[:2, 3] - sb.T[:2, 3]) for o in self.supply if o is not sb and not o.used]
        return min(d) if d else 1.0

    def _place_options(self, step: A.Step, supply_orient: str | None = None) -> list[tuple[G.Grasp, np.ndarray, float]]:
        """(grasp, place pose raised by the release height, finger clearance class) candidates."""
        out = []
        choices = step.options
        if step.orient == "side" and supply_orient == "side":
            # Re-grasp a side block from above (a side grasp of an upright block cannot lift it).
            choices = [(gr, T, 0.003) for gr in G.edge_grasps(self.cfg.for_kind(step.kind))
                       for T in G.place_poses(step.T_target, gr)]
        for gr, T, fc in choices:
            Tp = T.copy()
            Tp[2, 3] += self.mo["place_drop"]
            out.append((gr, Tp, fc))
        return out

    def do_pick_place(self, step: A.Step, sb_filter: str, label: str, source_slot: int | None = None) -> SupplyBlock:
        """Find a feasible (supply block, grasp, place pose), take a close-up look at that block, plan
        again with the refined pose and execute the whole cycle."""
        supports = tuple(self.slot_of[s] for s in step.supports)
        on_table = not step.supports
        opts = self._place_options(step, sb_filter)
        disp = self.touch_shift(step)
        last = "no candidates"
        missed = set()
        for _ in range(len(self.supply) + 1):
            cands = [s for s in self.supply if not s.used and s.orient == sb_filter and s.kind == step.kind
                     and s.idx not in missed and (source_slot is None or s.idx == source_slot)]
            if not cands:
                raise TaskError(f"no confirmed {step.kind} {sb_filter} block available for block {step.block}")
            bpoly = self.cfg.build_polygon(0.03)
            stray = {s.idx for s in cands if _inside(bpoly, s.T[:2, 3])}        # standing in the build area: use it first
            # Clear the more crowded upright stock first. This preserves open approaches for the
            # sideways wrist later; used/failed candidates and displaced blocks take priority.
            cands.sort(key=lambda s: (s.idx not in stray, s.failed, s.idx not in self._side_ok if step.orient == "side" else self._keep(s),
                                      not s.refined, self._isolation(s)))
            q0 = self.q()
            t0 = time.time()
            look_at = None
            # first pass: only picks that keep the fingers well away from the neighbours in the supply area
            passes = [(True, (0.006,)), (True, (0.003, 0.0015))]
            if self.release_bias:
                passes += [(False, (0.006, 0.003, 0.0015))]          # last resort: without the release compensation
            for self._bias_on, levels in passes:
                for sb in cands:
                    for gr, T_place, fc in opts:
                        if self.refine_on and not sb.refined:
                            # Only pre-screen the pick. The complete collision-checked cycle needs the fresh pose.
                            if not G.pick_ok(sb.T, gr):
                                continue
                            try:
                                self._ik_free(sb.T @ gr.T_block_tcp, q0, opening=self.open_w, ignore=(sb.idx,),
                                              clearance=0.003, finger_clearance=min(levels), soft=("table",))
                            except P.PlanError as e:
                                last = str(e)
                                continue
                            look_at = sb
                            break
                        snap = self._snapshot()
                        try:
                            acts, _ = self.plan_cycle(q0, sb, gr, T_place, step.T_target, supports, on_table, step.slide,
                                                      fc, disp, levels)
                        except P.PlanError as e:
                            if "resting pose" not in str(e):
                                last = str(e)
                            self._restore(snap)
                            continue
                        tight = self._pick_fc < 0.006
                        self.log(f"  plan: supply #{sb.idx} with grasp '{gr.kind}'"
                                 + (f" tilt {gr.params['tilt_deg']:.0f} deg" if gr.kind == "side" else "")
                                 + (" (tight between its neighbours)" if tight else "")
                                 + f" ({(time.time() - t0) * 1000:.0f} ms)")
                        self.opening = self.open_w
                        try:
                            self.run_actions(acts)
                        except (TaskError, P.PlanError):
                            self._restore(snap)            # belief as before this cycle; the caller looks again
                            raise
                        self._last_place = {"R": T_place[:3, :3].copy(), "bias": self._bias_used.copy(),
                                            "key": (sb.kind, gr.kind),
                                            "learn": self.mo.get("learn_release", True) and not np.linalg.norm(step.slide) > 0.5}
                        sb.used = True
                        sb.support_slots = ()
                        sb.T = step.T_target.copy()
                        sb.T[:3, 3] += disp
                        self.slot_of[step.block] = sb.idx
                        self.shift[step.block] = disp
                        if tight and sb_filter != "flat":
                            self.supply_dirty = True       # the fingers passed close to other blocks: look again
                        return sb
                    if look_at is not None:
                        break
                if look_at is not None:
                    break
            if look_at is None:
                break
            if not self.refine(look_at):
                missed.add(look_at.idx)
        raise TaskError(f"no feasible pick-and-place for block {step.block} ({label}): {last}")

    # ------------------------------------------------------------------ knock-down
    def _corridor_clear(self, c: np.ndarray, d: np.ndarray, skip: int, kind: str, margin: float = 0.010) -> bool:
        """Room for a knock-down of an upright block at ``c`` falling along ``d``:
        behind it the closed fingers need space, in front the block lands flat, and around the landing
        zone the fully opened fingers must later fit on both sides of it."""
        L, W, T = self.cfg.dims_for(kind)
        gr = self.cfg["gripper"]
        back = T / 2 + self.mo["push_standoff"] + 2 * gr["finger_thickness"] + self.closed_w + margin
        front = T / 2 + L + margin + 0.008
        half_push = max(W, gr["finger_width"]) / 2 + margin
        half_pick = self.open_w / 2 + gr["finger_thickness"] + margin
        n = np.array([-d[1], d[0]])
        for i, Tb in self.world.block_T.items():
            if i == skip:
                continue
            dims = self.world.block_dims(i)
            horizontal_axes = np.argsort(np.abs(Tb[2, :3]))[:2]
            r = np.linalg.norm(dims[horizontal_axes]) / 2
            v = Tb[:2, 3] - c
            a, b = float(v @ d), float(v @ n)
            if -back - r < a < front + r and abs(b) < half_push + r:
                return False
            if -r < a < front + r and abs(b) < half_pick + r:
                return False
        # never let a block fall onto the build plate
        poly = self.cfg.build_polygon(0.01)
        for a in (0.0, front):
            pt = c + d * a
            if _inside(poly, pt):
                return False
        return True

    def staging_spot(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """(xy, u, v): a spot on the empty table between the supply area and the build plate where a
        block can be stood up and knocked over without neighbours; u points from supply to build,
        v across.  None if the two areas are too close together."""
        ws = self.cfg["workspace"]
        cb, cs = np.array(ws["build"]["center"], float), np.array(ws["supply"]["center"], float)
        u = (cb - cs) / max(np.linalg.norm(cb - cs), 1e-9)
        v = np.array([-u[1], u[0]])
        s_edge = float((self.cfg.supply_polygon() @ u).max())
        b_edge = float((self.cfg.build_polygon() @ u).min())
        need = self.open_w + 2 * self.cfg["gripper"]["finger_thickness"] + 0.02
        if b_edge - s_edge < need:
            return None
        return u * (s_edge + b_edge) / 2 + v * float(((cb + cs) / 2) @ v), u, v

    def _staging_sites(self):
        """Try the shared strip first, then interior patches of the scanned supply rectangle."""
        primary = self.staging_spot()
        if primary is not None:
            xy, u, v = primary
            # Stay within the table span shared by the calibrated work areas.
            spans = [p @ v for p in (self.cfg.supply_polygon(), self.cfg.build_polygon())]
            lo, hi = max(s.min() for s in spans), min(s.max() for s in spans)
            for off in (0.0, 0.05, -0.05, 0.09, -0.09):
                pt = xy + off * v
                if lo <= pt @ v <= hi:
                    yield pt, u, v
        sup = self.cfg.supply_polygon()
        edge = sup[1] - sup[0]
        u = edge / np.linalg.norm(edge)
        v = np.array([-u[1], u[0]])
        for pt in self._free_supply_spots():
            # Both possible landing positions stay on the calibrated supply surface.
            if all(_inside(self.cfg.supply_polygon(-0.032), pt + sign * 0.065 * v) for sign in (-1, 1)):
                yield pt, u, v

    def _staging_surface(self, xy, across, directions):
        """Confirm continuous, level table in each proposed working corridor using local RGB-D."""
        try:
            frame, Tbc = self.look(xy, self.cfg["workspace"]["observe_height"], None, "inspect staging area")
        except (TaskError, P.PlanError):
            return []
        cloud, _ = pc.deproject(frame.depth, frame.K)
        points = cloud @ Tbc[:3, :3].T + Tbc[:3, 3]
        plane = self.plane_at(xy)
        offset = points[:, :2] - xy
        lateral = offset @ across
        width = self.open_w / 2 + self.cfg["gripper"]["finger_thickness"] + 0.010
        clear = []
        for d in directions:
            along = offset @ d
            region = (abs(lateral) < width) & (along > -0.052) & (along < 0.076)
            heights = plane.height(points[region])
            # Reject raised objects and gaps in depth coverage, including table edges.
            if len(heights) < 100:
                continue
            args = dict(bins=(12, 18), range=((-width, width), (-0.052, 0.076)))
            samples = np.histogram2d(lateral[region], along[region], **args)[0]
            near = abs(heights) < 0.006
            coverage = np.histogram2d(lateral[region][near], along[region][near], **args)[0]
            if np.all(coverage >= 3) and np.all(coverage >= 0.80 * samples):
                clear.append(d)
        return clear

    def plan_knock(self, q0, sb: SupplyBlock, d: np.ndarray) -> tuple[list[Action], np.ndarray]:
        w, mo, gr = self.world, self.mo, self.cfg["gripper"]
        dims = self.cfg.dims_for(sb.kind)
        L, W, T = dims
        i = sb.idx
        blade = self.closed_w / 2 + gr["finger_thickness"]
        d3 = np.array([d[0], d[1], 0.0])
        c = sb.T[:3, 3].copy()
        plane = self.plane_at(c[:2])
        tz = plane.z_at(c[:2])
        z_t = np.array([0, 0, -1.0])
        Rt = np.column_stack([np.cross(d3, z_t), d3, z_t])           # closing axis along the push
        # A thick block slides instead of tipping if it is pushed too low (it tips when the push height
        # exceeds  T / (2 mu_table) + mu_finger T): push the thick ones near their top edge.
        h_push = max(mo["push_height"], min(L - 0.006, 2.2 * T))
        p0 = np.array([c[0], c[1], tz + h_push]) - d3 * (T / 2 + mo["push_standoff"] + blade)
        T_start = g.make_T(Rt, p0)
        T_above = g.make_T(Rt, p0 + [0, 0, L + 0.03 - h_push])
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
        T_pred = g.block_pose_on(plane.frame(c[:2] + d * (L / 2 + T / 2), float(np.arctan2(d[1], d[0]))), "flat", dims)
        return acts, T_pred

    def redetect(self, sb: SupplyBlock, T_pred: np.ndarray, origin_xy: np.ndarray) -> bool:
        """Look at the predicted landing spot; update the block's belief.  False if it is still standing."""
        c = (T_pred[:2, 3] + origin_xy) / 2
        frame, Tbc = self.look(c, 0.32, None, "re-detect")
        roi = np.array([c + v for v in ((-0.085, -0.085), (0.085, -0.085), (0.085, 0.085), (-0.085, 0.085))])
        dets, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=roi)      # table fitted locally, around the block
        self.bk.show_debug(dbg, 2.0)
        self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
        known = [o.T[:2, 3] for o in self.supply if o is not sb and not o.used]
        fresh = [d for d in dets if d.kind == sb.kind and not any(np.linalg.norm(d.xy - k) < 0.012 for k in known)]
        flat = [d for d in fresh if d.orient == "flat" and np.linalg.norm(d.xy - T_pred[:2, 3]) < 0.06]
        if flat:
            dt = min(flat, key=lambda d: np.linalg.norm(d.xy - T_pred[:2, 3]))
            sb.orient, sb.T, sb.refined = "flat", dt.T, True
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

    def _knock(self, step: A.Step, sb: SupplyBlock, d: np.ndarray, q0=None, execute: bool = True):
        """Plan (and optionally run) a knock-down of ``sb`` along ``d`` followed, in the plan only, by the
        flat pick-and-place with the predicted landing pose.  Raises PlanError if that is not feasible."""
        supports = tuple(self.slot_of[s] for s in step.supports)
        on_table = not step.supports
        q0 = self.q() if q0 is None else q0
        snap = self._snapshot()
        try:
            acts, T_pred = self.plan_knock(q0, sb, d)
            ghost = SupplyBlock(sb.idx, "flat", T_pred, kind=sb.kind)
            self.world.set_block(sb.idx, T_pred)
            last = None
            for gr, T_place, fc in self._place_options(step):
                s2 = self._snapshot()
                try:
                    self.plan_cycle(acts[-2].traj.q[-1], ghost, gr, T_place, step.T_target, supports, on_table,
                                    step.slide, fc, self.touch_shift(step))
                    last = None
                    break
                except P.PlanError as e:
                    if "resting pose" not in str(e):
                        last = e
                finally:
                    self._restore(s2)
            if last is not None:
                raise last
        finally:
            self._restore(snap)
        if not execute:
            return acts, T_pred
        return self._execute_knock(sb, acts, T_pred)

    def _execute_knock(self, sb: SupplyBlock, acts: list[Action], T_pred: np.ndarray) -> bool:
        origin = sb.T[:2, 3].copy()
        self.opening = self.closed_w
        self.run_actions(acts)
        self.opening = self.open_w
        self.world.set_block(sb.idx, T_pred)
        sb.orient, sb.T = "flat", T_pred
        self.bk.wait(0.3)
        return self.redetect(sb, T_pred, origin)

    def _stage(self, step: A.Step) -> tuple[SupplyBlock, np.ndarray]:
        """Reposition an upright so the complete next pick or knock-down can be planned."""
        if not any(not b.used and b.orient == "upright" and b.kind == step.kind for b in self.supply):
            raise TaskError(f"no upright {step.kind} block left to stage")
        last = "no observed patch with room for the gripper and block"
        for xy, u, v in self._staging_sites():
            headings = [(u, v), (v, -u)] if step.orient == "side" else [(u, v)]
            for heading, transverse in headings:
                dirs = [d for d in (transverse, -transverse) if self._corridor_clear(xy, d, skip=-1, kind=step.kind)]
                if dirs:
                    dirs = self._staging_surface(xy, heading, dirs)
                if dirs:
                    try:
                        return self._stage_at(step, xy, heading, dirs)
                    except P.PlanError as e:
                        last = str(e)
        raise TaskError(f"cannot stage a {step.kind} block for {step.orient} placement: {last}")

    def _stage_at(self, step: A.Step, xy, u, dirs) -> tuple[SupplyBlock, np.ndarray]:
        plane = self.plane_at(xy)
        T_stage = g.block_pose_on(plane.frame(xy, float(np.arctan2(u[1], u[0]))), "upright", self.cfg.dims_for(step.kind))
        grasps = G.grasps_for_target(self.cfg.for_kind(step.kind), "upright")
        last = "no upright block left in the supply area"
        missed = set()
        for _ in range(len(self.supply) + 1):
            cands = [s for s in self.supply if not s.used and s.orient == "upright" and s.kind == step.kind
                     and s.idx not in missed]
            cands.sort(key=lambda s: (s.failed, self._keep(s), not s.refined, self._isolation(s)))
            q0 = self.q()
            look_at = None
            for sb in cands:
                for gr in grasps:
                    for T_place in G.place_poses(T_stage, gr):
                        Tp = T_place.copy()
                        Tp[2, 3] += self.mo["place_drop"]
                        snap = self._snapshot()
                        try:
                            acts, q_end = self.plan_cycle(q0, sb, gr, Tp, T_stage, (), True)
                            ghost = SupplyBlock(sb.idx, "upright", T_stage, kind=sb.kind)
                            ok_dir = self._staged_followup(step, ghost, q_end, dirs)
                        except P.PlanError as e:
                            if "resting pose" not in str(e):
                                last = str(e)
                            self._restore(snap)
                            continue
                        if self.refine_on and not sb.refined:
                            self._restore(snap)
                            look_at = sb
                            break
                        purpose = "knock-down" if step.orient == "flat" else "isolated side grasp"
                        self.log(f"  moving supply #{sb.idx} to a depth-checked staging spot for {purpose}")
                        self.opening = self.open_w
                        try:
                            self.run_actions(acts)
                        except (P.PlanError, TaskError) as e:
                            self._restore(snap)
                            raise TaskError(f"staging motion was interrupted ({e}); re-scan before retrying") from e
                        sb.T, sb.refined, sb.support_slots = T_stage, False, ()
                        if not self.refine(sb):
                            raise TaskError("could not confirm the repositioned upright at the staging spot")
                        if step.orient == "flat":
                            # Use the measured thickness axis; a sticky release can turn the staged block.
                            axis = sb.T[:2, 2] / np.linalg.norm(sb.T[:2, 2])
                            ok_dir = axis if axis @ ok_dir >= 0 else -axis
                            if not self._corridor_clear(sb.T[:2, 3], ok_dir, skip=sb.idx, kind=sb.kind):
                                raise TaskError("the measured staged pose no longer has a clear knock-down corridor")
                        return sb, ok_dir
                    if look_at is not None:
                        break
                if look_at is not None:
                    break
            if look_at is None:
                break
            if not self.refine(look_at):
                missed.add(look_at.idx)
        raise P.PlanError(last)

    def _staged_followup(self, step, ghost, q_end, dirs):
        """Preflight the entire second operation before committing to relocation."""
        last = "no collision-free re-grasp from this heading"
        if step.orient == "flat":
            for d in dirs:
                try:
                    self._knock(step, ghost, d, q0=q_end, execute=False)
                    return d
                except P.PlanError as e:
                    last = str(e)
        else:
            supports = tuple(self.slot_of[s] for s in step.supports)
            for gr, T_place, fc in self._place_options(step):
                if not G.pick_ok(ghost.T, gr):
                    continue
                snap = self._snapshot()
                try:
                    self.plan_cycle(q_end, ghost, gr, T_place, step.T_target, supports, not supports,
                                    step.slide, fc, self.touch_shift(step))
                    return dirs[0]
                except P.PlanError as e:
                    last = str(e)
                finally:
                    self._restore(snap)
        raise P.PlanError(last)

    def do_flat(self, step: A.Step) -> SupplyBlock:
        """Flat target.  Preference: a block that already lies flat -> knock one over where it stands
        (only if there is generous room) -> carry one to the staging spot and knock it over there."""
        mode = self.mo.get("knock_mode", "auto")
        if any(s.orient == "flat" and s.kind == step.kind and not s.used for s in self.supply):
            try:
                return self.do_pick_place(step, "flat", "flat block")
            except TaskError as e:
                self.log(f"  the flat block on the table is not usable ({e})")
        last = "no upright block left in the supply area"
        for attempt in range(4):
            sb, d, planned = None, None, None
            if mode in ("auto", "inplace"):
                cands = [s for s in self.supply if not s.used and s.orient == "upright" and s.kind == step.kind]
                cands.sort(key=lambda s: (s.failed, self._keep(s), -self._isolation(s)))
                mid = np.array(self.cfg["workspace"]["supply"]["center"])
                for c in cands:
                    ax = c.T[:2, 2] / max(np.linalg.norm(c.T[:2, 2]), 1e-9)      # block T axis, horizontal
                    for dd in sorted((ax, -ax), key=lambda x: -float(x @ (mid - c.T[:2, 3]))):
                        if not self._corridor_clear(c.T[:2, 3], dd, skip=c.idx, kind=c.kind):
                            last = "no free space around the supply blocks to knock one over"
                            continue
                        try:
                            planned = self._knock(step, c, dd, execute=False)
                            sb, d = c, dd
                            break
                        except P.PlanError as e:
                            last = str(e)
                    if sb is not None:
                        break
            if sb is None and mode in ("auto", "staging"):
                try:
                    sb, d = self._stage(step)
                except TaskError as e:
                    last = str(e)
            if sb is None:
                break
            self.log(f"  knocking supply #{sb.idx} over")
            try:
                landed_flat = self._execute_knock(sb, *planned) if planned is not None else self._knock(step, sb, d)
            except P.PlanError as e:
                last = str(e)
                sb.failed += 1
                continue
            if not landed_flat:
                sb.failed += 1
                last = "the block did not fall flat"
                self.log("  the block did not fall flat - trying again")
                continue
            try:
                return self.do_pick_place(step, "flat", "after knock-down")
            except TaskError as e:
                last = str(e)
                sb.failed += 1
                self.log(f"  could not pick the knocked-down block ({e}) - trying another one")
        raise TaskError(f"cannot produce a flat block for block {step.block}: {last}")

    def _fail(self, msg: str):
        raise TaskError(msg)

    # ------------------------------------------------------------------ checking a placement, putting things right
    def _free_slot(self) -> int | None:
        taken = {s_.idx for s_ in self.supply} | set(self.world.block_T)
        return next((k for k in range(self.world.n_blocks) if k not in taken), None)

    def _check_view(self, boxes, target, height):
        """Nearest close view that contains all placed footprints, with bare table around them."""
        ws = self.cfg["workspace"]
        if self._camera_half_fov is None or not self.mo.get("compact_build_views", True):
            return ws["build"]["center"], height
        lows, highs = np.array(boxes, dtype=float).transpose(1, 0, 2) / 1000
        low, high = lows[:, :2].min(axis=0) - 0.03, highs[:, :2].max(axis=0) + 0.03
        top = highs[:, 2].max()
        depth = max(0.28, float(np.max((high - low) / (2 * self._camera_half_fov))))
        if depth + top >= height:
            return ws["build"]["center"], height
        half = depth * self._camera_half_fov
        local = g.inv_T(self.T_base_build) @ np.array([*target[:3, 3], 1.0])
        centre = np.clip(local[:2], high - half, low + half)
        xy = (self.T_base_build @ np.array([*centre, 0, 1]))[:2]
        return xy, depth + top

    def check_placed(self, structure: Structure, step: A.Step, placed_ids: list[int], design_reference: bool = False) -> str:
        """Measure a release. Reuse a displaced block only after locating it unambiguously."""
        ws = self.cfg["workspace"]
        boxes = [(structure.blocks[i].lo(self.cfg), structure.blocks[i].hi(self.cfg)) for i in placed_ids]
        top = max(b[1][2] for b in boxes) / 1000.0
        height = max(ws["observe_height"], top + 0.33)
        yaw = np.radians(ws["build"]["yaw_deg"])
        self.bk.annotate(self._label, "checking the placement")
        idx = placed_ids.index(step.block)
        views = (self._check_view(boxes, step.T_target, height), (ws["build"]["center"], height + 0.035))
        for v, (centre, h) in enumerate(views):
            frame, Tbc = self.look(centre, h, yaw, "check")
            res = pc.measure_structure(frame, Tbc, self.cfg, self.T_base_build, boxes, self.table)
            r = res["blocks"][idx]
            if r["status"] != "unknown" and (r["status"] != "missing" or v == 1):
                break
        else:
            raise UncertainPlacement(f"cannot verify block {step.block} in two depth views; its slot is still occupied")
        for entry, bi in zip(res["blocks"], placed_ids):
            entry["block"] = bi
        self._latest_verification = res
        sb = next(s_ for s_ in self.supply if s_.idx == self.slot_of[step.block])

        def forget(T=None, orient=None, supports=()):
            del self.slot_of[step.block]
            self.shift.pop(step.block, None)
            self.world.set_block(sb.idx, T)
            if T is None:
                self.supply.remove(sb)
            else:
                sb.used, sb.orient, sb.T, sb.refined = False, orient, T, True
                sb.support_slots = supports

        dets, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=self.cfg.build_polygon(0.04))
        self.bk.show_debug(dbg, 1.2)
        self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
        known = [s_.T[:2, 3] for s_ in self.supply if s_ is not sb]
        free = [d for d in dets if d.kind == sb.kind and np.linalg.norm(d.xy - sb.T[:2, 3]) < 0.085
                and not any(np.linalg.norm(d.xy - xy) < 0.012 for xy in known)]
        d = min(free, key=lambda d_: np.linalg.norm(d_.xy - sb.T[:2, 3])) if free else None
        measured = None
        if not step.supports and d is not None:
            if d.orient != step.orient:
                forget(d.T, d.orient)
                return f"fell over (it lies {d.orient} now)"
            measured = d.T
        elif "offset_mm" in r:
            measured = step.T_target.copy()
            delta = np.array([*r["offset_mm"], 0.0]) / 1000
            Rbb = self.T_base_build[:3, :3]
            measured[:3, 3] += Rbb @ delta
            turn = Rbb @ g.rot_z(np.radians(r["yaw_error_deg"])) @ Rbb.T
            measured[:3, :3] = turn @ measured[:3, :3]
        elif r["status"] == "ok":
            self.log(f"  check: block #{step.block} matches its expected top surface")
            return "ok"

        if measured is None:
            if r["status"] == "missing":
                if d is not None and step.supports:
                    forget(d.T, d.orient)
                    return f"fell off its supports (it lies {d.orient} on the table)"
                if r.get("near", 0.0) < 0.4:
                    forget()
                    return "is missing (nothing at the target height)"
            raise UncertainPlacement(f"cannot localise block {step.block} for repair ({r['status']})")

        desired = step.T_target if design_reference else sb.T
        residual = measured[:3, 3] - desired[:3, 3]
        exy = float(np.linalg.norm(residual[:2]))
        _, yaw_t, _ = g.classify_block_R(desired[:3, :3])
        _, yaw_m, _ = g.classify_block_R(measured[:3, :3])
        eyaw = float(np.degrees(abs(g.wrap_pi(2 * (yaw_m - yaw_t))) / 2))
        lp = self._last_place
        if lp and lp["learn"] and exy < 0.015:
            off = (lp["R"].T @ residual)[:2] + lp["bias"]
            n = float(np.linalg.norm(off))
            off *= min(1.0, 0.008 / max(n, 1e-9))
            key = lp["key"]
            self.release_bias[key] = 0.5 * (self.release_bias[key] + off) if key in self.release_bias else off
            self._last_place = None

        what = f"{exy * 1000:.1f} mm / {eyaw:.0f} deg from its target"
        if exy <= self.mo["check_tol"] and eyaw <= self.mo["check_tol_deg"]:
            self.world.set_block(sb.idx, measured)
            self.shift[step.block] = measured[:3, 3] - step.T_target[:3, 3]
            sb.T = measured
            self.log(f"  check: block #{step.block} is {what}")
            return "ok"
        # If another part is sitting on this block, it is unsafe to pull it out from underneath.
        if r["status"] == "occluded":
            raise UncertainPlacement(f"block {step.block} is obstructed; cannot re-grasp it")
        supports = tuple(self.slot_of[k] for k in step.supports)
        forget(measured, step.orient, supports)
        return f"ended up {what}"

    def _scan_between(self):
        """Look at the strip of table between the two areas: a block dropped on the way lies there."""
        spot = self.staging_spot()
        if spot is None:
            return
        xy = spot[0]
        try:
            frame, Tbc = self.look(xy, self.cfg["workspace"]["observe_height"], None, "look between the areas")
        except (TaskError, P.PlanError):
            return
        r = 0.10
        roi = np.array([xy + v for v in ((-r, -r), (r, -r), (r, r), (-r, r))])
        dets, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=roi)
        self.bk.show_debug(dbg, 1.2)
        self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
        sup, bld = self.cfg.supply_polygon(0.02), self.cfg.build_polygon(0.03)
        for d in dets:
            if _inside(sup, d.xy) or _inside(bld, d.xy) or any(np.linalg.norm(d.xy - o.T[:2, 3]) < 0.02 for o in self.supply):
                continue
            slot = self._free_slot()
            if slot is None:
                break
            self.supply.append(SupplyBlock(slot, d.orient, d.T, refined=True, kind=d.kind))
            self.world.set_block(slot, d.T, d.kind)
            self.log(f"  found a block lying {d.orient} between the areas - it can be used")

    def _recover(self):
        """After a step went wrong: empty, open hand; then look at the supply area and the table between
        the areas again, so that the belief matches the table."""
        self.bk.set_gripper(False)
        self.opening = self.open_w
        self.world.held = None
        self.refresh_supply()
        self._scan_between()

    def _free_supply_spots(self) -> list[np.ndarray]:
        poly = self.cfg.supply_polygon(-0.045)
        ex, ey = poly[1] - poly[0], poly[3] - poly[0]
        pts = [poly[0] + ex * a + ey * b for a in np.linspace(0, 1, 6) for b in np.linspace(0, 1, 7)]
        known = [T[:2, 3] for T in self.world.block_T.values()]
        free = [p_ for p_ in pts if all(np.linalg.norm(p_ - k) > 0.075 for k in known)]
        goal = np.array(self.cfg["workspace"]["build"]["center"], float)
        free.sort(key=lambda p_: float(np.linalg.norm(p_ - goal)))
        return free

    def _evict(self, sb: SupplyBlock) -> bool:
        """Remove a misplaced block without changing its orientation. Keep it available for reuse."""
        block_cfg = self.cfg.for_kind(sb.kind)
        fam = {"flat": G.flat_grasps(block_cfg), "side": G.edge_grasps(block_cfg),
               "upright": G.grasps_for_target(block_cfg, "upright")}[sb.orient]
        _, yaw, _ = g.classify_block_R(sb.T[:3, :3])

        def destinations():
            for xy in self._free_supply_spots()[:8]:
                yield xy, yaw, "supply area"
            build = self.cfg.build_polygon(0.03)
            for xy, u, v in self._staging_sites():
                if _inside(build, xy):
                    continue
                if self._staging_surface(xy, u, (v, -v)):
                    yield xy, float(np.arctan2(v[1], v[0])), "depth-checked staging area"

        for xy, heading, destination in destinations():
            q0 = self.q()
            T_to = g.block_pose_on(self.plane_at(xy).frame(xy, heading), sb.orient, block_cfg.dims)
            for gr in fam:
                for T_place in G.place_poses(T_to, gr):
                    Tp = T_place.copy()
                    Tp[2, 3] += self.mo["place_drop"]
                    snap = self._snapshot()
                    try:
                        acts, _ = self.plan_cycle(q0, sb, gr, Tp, T_to, (), True)
                    except P.PlanError:
                        self._restore(snap)
                        continue
                    self.log(f"  moving the {sb.kind} block that lies {sb.orient} in the build area to the {destination}")
                    self.opening = self.open_w
                    try:
                        self.run_actions(acts)
                    except (TaskError, P.PlanError):
                        self._restore(snap)
                        raise
                    sb.T, sb.refined, sb.support_slots = T_to, False, ()
                    if not self.refine(sb):
                        raise TaskError("could not confirm the relocated block at its new position")
                    return True
        return False

    def _clear_build(self, step: A.Step):
        """Blocks lying in the build area that the next step cannot use where they are get carried away."""
        poly = self.cfg.build_polygon(0.03)
        for sb in [s_ for s_ in self.supply if not s_.used and _inside(poly, s_.T[:2, 3])]:
            if sb.kind == step.kind and (sb.orient == step.orient or step.orient == "side" and sb.orient == "upright"):
                continue
            if not self._evict(sb):
                raise TaskError(f"a block lies {sb.orient} in the build area and the arm cannot move it away - "
                                f"take it out by hand and press Execute again (the build continues where it stopped)")

    def _adopt_existing(self, structure: Structure) -> set[int]:
        """Resume: which blocks of the structure already stand in the build area?  They enter the belief as
        placed.  Any other block seen there becomes a supply block (it can be used or carried away)."""
        if self._build_view is None:
            return set()
        frame, Tbc, dets = self._build_view
        n = len(structure.blocks)
        T_tgt = A.target_poses(structure, self.cfg, self.T_base_build)
        sup = structure.validate(self.cfg, sum(self.cfg.inventory.values()),
                                 np.array(self.cfg["workspace"]["build"]["size"]) * 1000)["supports"]
        boxes = [(b.lo(self.cfg), b.hi(self.cfg)) for b in structure.blocks]
        res = pc.measure_structure(frame, Tbc, self.cfg, self.T_base_build, boxes, self.table)["blocks"]
        if len(res) != n:
            return set()
        present = {i for i in range(n) if res[i].get("status") == "ok" and res[i]["match"] >= 0.6}
        for i in list(present):
            if not sup[i]:
                near = [d for d in dets if np.linalg.norm(d.xy - T_tgt[i][:2, 3]) < 0.015]
                if near and not any(d.kind == (structure.blocks[i].kind or self.cfg.default_kind)
                                    and d.orient == structure.blocks[i].orient for d in near):
                    present.remove(i)
                elif len(self.cfg.block_kinds) > 1 and not near and res[i].get("expected_visible_fraction", 1) > 0.95:
                    # A 50 mm standing top matches either material. Without a dimension-checked
                    # footprint, accepting it or treating its occupied location as empty is unsafe.
                    if "offset_mm" not in res[i]:
                        raise UncertainPlacement(f"cannot identify the material of the existing block at target {i}")
        changed = True
        while changed:                           # what carries a block that is there must be there, too
            changed = False
            for i in range(n):
                if i not in present and res[i].get("status") == "occluded" and any(i in sup[j] and j in present for j in range(n)):
                    present.add(i)
                    changed = True
        placed: set[int] = set()
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if i in present and i not in placed and all(k in placed for k in sup[i]):
                    placed.add(i)
                    changed = True
        for i in sorted(placed):
            slot = self._free_slot()
            if slot is None:
                raise TaskError("too many detections to track the existing build")
            kind = structure.blocks[i].kind or self.cfg.default_kind
            self.world.set_block(slot, T_tgt[i], kind)
            self.slot_of[i] = slot
            self.shift[i] = np.zeros(3)
            self.supply.append(SupplyBlock(slot, structure.blocks[i].orient, T_tgt[i], used=True, refined=True, kind=kind))
        for d in dets:                           # table-level blocks that are not part of what stands: strays
            if any(not sup[i] and (structure.blocks[i].kind or self.cfg.default_kind) == d.kind
                   and structure.blocks[i].orient == d.orient and np.linalg.norm(d.xy - T_tgt[i][:2, 3]) < 0.015
                   for i in placed):
                continue
            slot = self._free_slot()
            if slot is None:
                break
            self.supply.append(SupplyBlock(slot, d.orient, d.T, refined=True, kind=d.kind))
            self.world.set_block(slot, d.T, d.kind)
            self.log(f"  a block stands {d.orient} in the build area where the structure has none - it will be used or moved away")
        return placed

    def _do_step(self, step: A.Step):
        if step.orient == "flat":
            self.do_flat(step)
            return
        if step.orient == "side" and any(s.orient == "side" and s.kind == step.kind and not s.used
                                         and _inside(self.cfg.build_polygon(0.03), s.T[:2, 3]) for s in self.supply):
            self.do_pick_place(step, "side", "correcting side block")
            return
        try:
            self.do_pick_place(step, "upright", step.orient)
        except GraspError:
            raise
        except TaskError:
            if step.orient != "side":
                raise
            if any(s_.orient == "side" and s_.kind == step.kind and not s_.used for s_ in self.supply):
                try:
                    self.do_pick_place(step, "side", "side block")
                    return
                except GraspError:
                    raise
                except TaskError as e:
                    self.log(f"  the side-lying block could not be picked directly ({e})")
            staged, _ = self._stage(step)
            self._side_ok.add(staged.idx)
            self.do_pick_place(step, "upright", "side after staging")

    # ------------------------------------------------------------------ verification
    def verify(self, structure: Structure, upto: list[int] | None = None, height_offset: float = 0.0) -> dict:
        ws = self.cfg["workspace"]
        ids = list(range(len(structure.blocks))) if upto is None else upto
        boxes = [(structure.blocks[i].lo(self.cfg), structure.blocks[i].hi(self.cfg)) for i in ids]
        top = max((b[1][2] for b in boxes), default=0.0) / 1000.0
        frame, Tbc = self.look(ws["build"]["center"], max(ws["observe_height"], top + 0.33) + height_offset,
                               np.radians(ws["build"]["yaw_deg"]), "verify")
        res = pc.measure_structure(frame, Tbc, self.cfg, self.T_base_build, boxes, self.table)
        for r, i in zip(res["blocks"], ids):
            r["block"] = i
        return res

    def _repair_final_shift(self, structure: Structure, report: Report):
        """One final correction for a uniquely localised, unloaded block. Keep all neighbours in the plan."""
        bad = [r for r in report.verify["blocks"] if r["status"] not in ("ok", "occluded")]
        if len(bad) != 1 or bad[0]["status"] != "shifted" or "offset_mm" not in bad[0]:
            return
        i = bad[0]["block"]
        ids = list(range(len(structure.blocks)))
        if any(any(k == i for k, _ in structure.supporters(j, self.cfg)) for j in ids if j != i):
            self.log(f"  final depth check: block #{i} carries another block; leaving it in place")
            return
        candidates = A.plan_assembly(structure, self.cfg, self.gw, self.T_base_build, placed=set(ids) - {i})
        if len(candidates) != 1 or candidates[0].block != i:
            return
        step = candidates[0]
        self._last_place = None          # this displacement happened after, or apart from, the last release
        self.note(f"Rechecking block #{i}", "final depth check found a shifted block")
        slot = self.slot_of[i]
        status = self.check_placed(structure, step, ids, design_reference=True)
        if status.startswith("ended up") and slot in self.world.block_T:
            self.log(f"  final repair: re-grasping the measured {step.kind} block #{i} once")
            self.do_pick_place(step, step.orient, "final correction", source_slot=slot)
            self.check_placed(structure, step, ids, design_reference=True)
            report.final_repairs.append(i)
        report.verify = self.verify(structure)

    # ------------------------------------------------------------------ the task
    def run(self, structure: Structure, final_verify: bool = True) -> Report:
        rep = Report()
        self._latest_verification = None
        self._last_place = None
        self.contacts.clear()
        self.robot_time = 0.0
        t_start = time.time()
        n = len(structure.blocks)
        try:
            self.bk.set_gripper(False)
            self.opening = self.open_w
            if self._guard():
                self.log("wrist contact feedback enabled: release when the support is felt")
            else:
                why = "contact feedback disabled" if not self.mo.get("guarded_place", True) else "no wrist force signal"
                self.log(f"{why}: release {self.mo['place_drop'] * 1000:.1f} mm above the expected support")
            self.emit(type="stage", stage="scan")
            self.scan(need=0)
            placed = self._adopt_existing(structure)
            for kind in self.cfg.block_kinds:
                have = sum(not s_.used and s_.kind == kind for s_ in self.supply)
                need = sum((b.kind or self.cfg.default_kind) == kind and i not in placed
                           for i, b in enumerate(structure.blocks))
                if have < need:
                    raise TaskError(f"only {have} usable {kind} block(s) seen but {need} are needed. "
                                    f"Stand the blocks upright, a few cm apart, inside the supply area.")
            self.emit(type="stage", stage="plan")
            steps = A.plan_assembly(structure, self.cfg, self.gw, self.T_base_build, placed=placed)
            self.emit(type="plan", steps=[s_.to_json() for s_ in steps])
            if placed:
                self.log(f"resuming: block(s) {sorted(placed)} of the structure already stand in the build area")
            self.log("build order: " + ", ".join(f"#{s_.block}({s_.orient})" for s_ in steps))
            self._side_left = Counter(st.kind for st in steps if st.orient == "side")
            if self._side_left:
                self._side_ok = {sb.idx for sb in self.supply if sb.orient == "upright" and self._side_left[sb.kind]
                                 and not sb.used and self._side_capable(sb, steps)}
                self.log(f"  {len(self._side_ok)} supply block(s) can be taken from the side - kept for the "
                         f"{sum(self._side_left.values())} 'side' step(s)")
            done = sorted(placed)
            unavailable: dict[int, str] = {}
            tries = max(1, 1 + int(self.mo.get("step_retries", 2)))
            for k, step in enumerate(steps):
                self.bk.check_stop()
                t0 = time.time()
                rt0 = self.robot_time
                blocked_supports = sorted(set(step.supports) & unavailable.keys())
                if blocked_supports:
                    reason = f"depends on unconfirmed support(s) {blocked_supports}"
                    unavailable[step.block] = reason
                    rep.steps.append({"block": step.block, "kind": step.kind, "state": "skipped", "reason": reason})
                    self.emit(type="step", index=k, total=len(steps), block=step.block, state="skipped", info={"reason": reason})
                    self.log(f"skipping block #{step.block}: {reason}")
                    continue
                self.note(f"Step {k + 1}/{len(steps)}: block #{step.block} -> {step.orient}", A.MODE_TEXT[step.orient])
                self.emit(type="step", index=k, total=len(steps), block=step.block, orient=step.orient, state="running")
                # A step that goes wrong does not end the build: look again, put things right, try again.
                repair_slot = None
                for attempt in range(tries):
                    final = attempt == tries - 1
                    try:
                        if self.supply_dirty:
                            self.refresh_supply()
                        if step.block not in self.slot_of:   # a failed camera move can leave a real block in the slot
                            self._clear_build(step)
                            if repair_slot is None:
                                self._do_step(step)
                            else:
                                self.do_pick_place(step, step.orient, "correcting a shifted block", source_slot=repair_slot)
                        slot = self.slot_of[step.block]
                        status = self.check_placed(structure, step, done + [step.block]) if self.verify_each else "ok"
                    except UncertainPlacement:
                        raise
                    except (TaskError, P.PlanError) as e:
                        if final:
                            raise
                        self.log(f"  {e} - looking at the table again and trying this step once more")
                        self._recover()
                        continue
                    if status == "ok":
                        break
                    if final:
                        item = next((s for s in self.supply if s.idx == slot), None)
                        if item is None or self.world.block_T.get(slot) is None:
                            raise TaskError(f"lost block {step.block} after {tries} attempts: {status}")
                        item.used = True        # keep its measured pose as an obstacle, never use it again
                        # A bias that could not correct this site is poor evidence for another site.
                        self.release_bias = {key: bias for key, bias in self.release_bias.items() if key[0] != item.kind}
                        unavailable[step.block] = status
                        rep.steps.append({"block": step.block, "kind": step.kind, "state": "failed",
                                          "attempts": tries, "reason": status})
                        self.emit(type="step", index=k, total=len(steps), block=step.block, state="failed", info={"reason": status})
                        self.log(f"  leaving block #{step.block} at its measured pose after {tries} attempts; continuing independent steps")
                        break
                    self.log(f"  block #{step.block} {status} - doing this step again")
                    repair_slot = slot if status.startswith("ended up") else None
                    if status.startswith("is missing"):
                        self._recover()
                if step.block in unavailable:
                    continue
                if step.orient == "side":
                    self._side_left[step.kind] -= 1
                done.append(step.block)
                info = {"block": step.block, "kind": step.kind, "orient": step.orient, "attempts": attempt + 1,
                        "plan_s": round(time.time() - t0, 2),
                        "robot_s": round(self.robot_time - rt0, 1)}
                rep.steps.append(info)
                self.emit(type="step", index=k, total=len(steps), block=step.block, orient=step.orient, state="done", info=info)
            for (kind, grasp), bias in self.release_bias.items():
                if np.linalg.norm(bias) > 0.001:
                    self.log(f"release offset of {kind} blocks with {grasp}: {np.round(bias * 1000, 1).tolist()} mm")
            if unavailable:
                rep.verify = self.verify(structure) if final_verify else None
                self.go_home()
                raise TaskError(f"partial build: {len(done)}/{n} blocks completed; unconfirmed blocks {sorted(unavailable)}")
            if final_verify:
                self.note("Verifying the structure", "wrist depth vs. expected height map")
                rep.verify = self._latest_verification or self.verify(structure)
                if not rep.verify.get("ok"):
                    # A second, slightly higher view distinguishes temporary dropout from a real miss.
                    rep.verify = self.verify(structure, height_offset=0.035)
                    if not rep.verify.get("ok"):
                        self._repair_final_shift(structure, rep)
                    if not rep.verify.get("ok"):
                        bad = [(r["block"], r["status"]) for r in rep.verify["blocks"] if r["status"] not in ("ok", "occluded")]
                        raise TaskError(f"final depth check did not confirm the structure: {bad}")
            if self.contacts:
                c = np.array(self.contacts) * 1000
                self.log(f"supports were felt {np.median(c):+.1f} mm from the expected height "
                         f"(median of {len(c)}, range {c.min():+.1f} .. {c.max():+.1f} mm)")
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
