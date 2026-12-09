"""Task executor: the same code drives the simulated and the real UR7e.

    scan (wrist RGB-D) -> assembly order -> select stock of the required material
    -> choose a direct grasp or stage, re-observe and re-grasp -> place and verify

Every motion is planned classically (closed-form IK, collision-checked joint-space planning with an
RRT-Connect fallback, Cartesian straight lines, time parameterisation) on the planning world, which
holds the robot's *belief* of the scene.  A whole pick-and-place cycle is planned before the robot
moves, so an infeasible candidate is discarded without touching anything.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from itertools import count, groupby, islice
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from . import assembly as A
from . import geometry as g
from . import grasps as G
from . import perception as pc
from . import placement_model as PM
from . import planner as P
from .backends.base import RobotBackend, RobotError, Stopped
from .config import Config
from .structure import Structure
from .world import GripperWorld, PlanningWorld


class TaskError(Exception):
    pass


class UncertainPlacement(TaskError):
    """The occupied slot cannot be re-grasped safely from the available images."""


class BoundedPlacement(UncertainPlacement):
    """An observed occupied volume can remain in the plan while independent steps continue."""


class FallenPost(BoundedPlacement):
    """A post fell over and the permitted routes cannot put an upright block at its target."""

    def __init__(self, msg, block=None):
        super().__init__(msg)
        self.block = block       # the fallen SupplyBlock, if known


class GraspError(TaskError):
    """The gripper reports that there is nothing between its fingers."""


class EmptyPick(GraspError):
    """Positive empty-jaw feedback at closure, before lifting this block."""

    def __init__(self, exit_pose):
        super().__init__("the gripper closed on nothing (gripper feedback)")
        self.exit_pose = exit_pose
        self.supply_slot: int | None = None


class LostOnCarry(GraspError):
    """The jaws reported empty after lifting, before commanded release."""
    source: SupplyBlock | None = None


class NoPickPlan(TaskError):
    """No pick-and-place could be planned. No grasp or release was attempted."""


class PlanBudget(NoPickPlan):
    """The search for a plan ran too long without the robot moving."""


# Ways a supply block may reach its resting pose in the structure (motion.routes). A step never uses a route
# that is not permitted. Among the permitted ones `same` comes first; `angled` is only tried for a standing
# target, right after the top-down pick of that standing stock has failed; see Executor._do_step for the rest.
#   same     pick it in the pose it will rest in: one top-down pick, one top-down release
#   turn     pinch it with a pitched wrist and rotate it in the hand on the way
#   knock    push a standing block over on a free patch of table, then pick it lying flat
#   regrasp  set it down on a free patch and pick it again with another grasp
#   angled   carry a standing block with a pitched wrist when no top-down pick reaches it
ROUTES = ("same", "turn", "knock", "regrasp", "angled")
POSE_TEXT = {"upright": "standing", "side": "on its long edge", "flat": "lying flat"}


def _route_summary(examples: dict[str, str], fallback: str) -> str:
    """Each named strategy or leg contributes one representative rejection."""
    return " | ".join(f"{route}: {reason}" for route, reason in examples.items()) or fallback


def _footprints_overlap(Ta: np.ndarray, da, Tb: np.ndarray, db, tol: float = 0.003) -> bool:
    """Separating axes of two resting boxes, in the table plane, with ``tol`` of noise allowed."""
    axes = np.vstack((Ta[:2, :3].T, Tb[:2, :3].T))
    axes = axes[np.linalg.norm(axes, axis=1) > 0.8]
    gap = np.abs(axes @ (Ta[:2, 3] - Tb[:2, 3]))
    radii = (np.abs(axes @ Ta[:2, :3]) @ np.asarray(da) + np.abs(axes @ Tb[:2, :3]) @ np.asarray(db)) / 2
    return bool(np.all(gap <= radii + tol))


def _clip(text: str, cap: int) -> str:
    return text if len(text) <= cap else text[:cap - 3].rstrip() + "..."


class _Failures:
    """Every candidate's rejection in one multi-candidate search, for the operator message.

    ``summary`` names each candidate once with its latest reason, grouping candidates that share
    one ('supply #1, #3: no free space ...; #5: fingers hit block 9'). ``frequent`` counts every
    rejection seen, most frequent first, for a search that ran out of planning time."""

    def __init__(self, cap: int = 420):
        self.cap = cap
        self.latest: dict[str, str] = {}
        self.counts: Counter = Counter()

    def __bool__(self) -> bool:
        return bool(self.latest)

    def add(self, candidate, reason) -> None:
        reason = " ".join(str(reason).split())
        self.latest.pop(str(candidate), None)          # insertion order follows the latest rejection
        self.latest[str(candidate)] = reason
        self.counts[reason] += 1

    def summary(self, prefix: str = "supply ") -> str:
        groups: dict[str, list[str]] = {}
        for candidate, reason in self.latest.items():
            groups.setdefault(reason, []).append(f"#{candidate}")
        parts = [f"{', '.join(names)}: {reason}"
                 for reason, names in sorted(groups.items(), key=lambda kv: -len(kv[1]))]
        return _clip(prefix + "; ".join(parts), self.cap) if parts else ""

    def frequent(self, top: int = 4) -> str:
        if not self.counts:
            return ""
        common = self.counts.most_common()
        text = "; ".join(f"{n}x {_clip(reason, 140)}" for reason, n in common[:top])
        if len(common) > top:
            text += f" (+{len(common) - top} other reason(s))"
        return _clip(f"rejections before the budget ran out: {text}", self.cap)


def _with_reasons(error: "PlanBudget", failures: "_Failures") -> "PlanBudget":
    """The same planning-budget stop, with what the search had rejected so far."""
    note = failures.frequent()
    return PlanBudget(f"{error}; {note}" if note else str(error))


class _stage:
    """Prefix planning errors with the phase they came from ('place: fingers hit block 3')."""

    def __init__(self, name: str):
        self.name = name

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        phases = ("reach", "pick", "pre-grasp approach", "lift", "carry", "place", "retreat", "push")
        if et is P.PlanError and not str(ev).startswith(tuple(f"{n}: " for n in phases)):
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


def _distinct_wrist_view(first, second, *, lateral=False):
    """Use the camera pose at exposure and its sensor timestamp, independently of the motion goal."""
    if first is None or second is None:
        return False
    prior, T1 = first
    frame, T2 = second
    axes = slice(0, 2 if lateral else 3)
    distance = np.linalg.norm(T2[axes, 3] - T1[axes, 3])
    if not np.isfinite(distance) or distance < 0.020:
        return False
    if prior.stamp or frame.stamp:
        return frame.stamp > prior.stamp
    # Some replay fixtures have no timestamps. Identical depth images then give
    # no evidence of a second exposure, even if the reported camera pose changed.
    return not np.array_equal(prior.depth, frame.depth)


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
    stale: bool = False           # identity kept from an earlier view; the last overview did not re-identify it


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
    on_hit: str = "ok"            # 'hold': unexpected obstruction on the way to a support
    z_ref: float | None = None    # expected TCP height at support contact or open-loop release
    miss: str = ""                # nonempty when contact must be confirmed before opening
    backoff: float = 0.0          # lift this much after the contact
    check: bool = False           # 'grip': afterwards ask the gripper whether it really holds something
    empty_exit: tuple[np.ndarray, dict] | None = None  # pre-grasp pose and approach limits for a missed pick
    tcp_v: SpeedCap | None = None
    checks: dict | None = None    # collision limits for a retreat re-planned after guarded contact
    world_state: tuple | None = None   # held block geometry during a lift re-planned after contact
    detail: str = ""                   # operator message attached to an executed phase
    grip_width: float | None = None    # jaw opening before release, for the measured-pose sweep
    release_site: int | None = None    # final design block, absent for intermediate moves
    search_depth: float | None = None  # collision-checked travel below the guarded release search centre [m]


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
    marker_checks: list[dict] = field(default_factory=list)
    inventory: dict | None = None    # stock confirmed in this run before assembly

    def to_json(self) -> dict:
        return {"ok": self.ok, "error": self.error, "steps": self.steps, "duration": self.duration,
                "robot_time": self.robot_time, "verify": self.verify, "placement": self.placement,
                "final_repairs": self.final_repairs, "marker_checks": self.marker_checks, "inventory": self.inventory}


class Executor:
    def __init__(self, cfg: Config, backend: RobotBackend, log=print, on_event=None, verify: bool = False):
        self.cfg = cfg
        self.bk = backend
        self.log = log
        self.on_event = on_event or (lambda e: None)
        self.verify_each = verify
        self.ask = None                  # callable(question) -> chosen value | None: a person at the robot decides
        self._pace: list[float] | None = []    # measured / planned duration of the first real trajectories
        slots = sum(cfg.inventory.values()) + 48    # stock, plus every unidentified outline of several views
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
        self._origin: dict[int, str] = {}          # world slot -> which observation put it there (diagnostics)
        self.slot_of: dict[int, int] = {}          # structure block id -> world slot
        self.shift: dict[int, np.ndarray] = {}     # structure block id -> deliberate offset from its design pose
        self.support_height_error: dict[int, float] = {}   # verified exposed top vs design [m], base Z
        self.unconfirmed_existing: dict[int, str] = {}
        self.supply_dirty = False                  # set when a neighbour in the supply area may have been nudged
        self.refine_on = bool(cfg["perception"].get("refine_before_pick", True))
        self._side_ok: set[int] = set()            # supply blocks that can be taken with a side grasp
        self._side_left: Counter = Counter()
        self._future_orients: Counter = Counter()
        self._guard_on: bool | None = None         # wrist force available -> blocks are set down by feel
        self._build_view = None                    # (frame, T_base_cam, detections) of the last look at the build area
        self.release_bias: dict[tuple, np.ndarray] = {}   # TCP-frame residual for a retry at the same site
        self.inventory: dict | None = None
        self._bias_used = np.zeros(2)
        self._bias_on = True
        self._last_place: dict | None = None
        self._latest_verification: dict | None = None
        self._camera_half_fov: np.ndarray | None = None
        self.contacts: list[float] = []            # where the support was felt, relative to the expected height [m]
        self._pick_fc = 0.006
        self.T_base_build = cfg.T_base_build
        self._configured_build = dict(cfg["workspace"]["build"])
        self.marker_checks: list[dict] = []
        self._raised_build_points = None
        self.opening = self.open_w                 # believed finger gap (for collision checks)
        self.robot_time = 0.0
        self._manipulated_this_attempt = False
        self._fallen_post = None                   # the post of the current step that fell over (SupplyBlock)
        self._stand_failed: set[int] = set()       # fallen posts that could not be turned upright this step
        self._plan_t0: float | None = None         # first plan candidate since the robot last moved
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

    def _report_inventory(self, need, shortfall: str | None = None):
        by_kind = {}
        for kind in self.cfg.block_kinds:
            poses = Counter(s.orient for s in self.supply if not s.used and s.kind == kind)
            by_kind[kind] = {"available": sum(poses.values()), "poses": dict(poses)}
            if need is not None:
                by_kind[kind]["needed"] = int(need.get(kind, 0))
        self.inventory = {"by_kind": by_kind, "already_placed": len(self.slot_of.keys() - self.unconfirmed_existing.keys()),
                          "unconfirmed_targets": sorted(self.unconfirmed_existing),
                          "unidentified_supply_regions": len(self._unidentified)}
        if shortfall:
            self.inventory["shortfall"] = shortfall
        self.emit(type="inventory", inventory=self.inventory)

    def _learn_release(self, step, sb, measured):
        """Called for a displaced block corroborated by independent wrist views, before updating sb.T."""
        last, self._last_place = self._last_place, None
        if not last or not last["learn"] or last["key"][0] != step.block:
            return
        residual = measured[:2, 3] - sb.T[:2, 3]
        if not self.mo["check_tol"] < np.linalg.norm(residual) < 0.015:
            return
        # Recover the release motion from the measured error and the horizontal correction
        # actually commanded. Camera height error must never become a commanded wrist offset.
        drag = residual + last["bias"]
        limit = 0.003 if step.supports else 0.006
        drag *= min(0.75, limit / max(np.linalg.norm(drag), 1e-9))
        self.release_bias[last["key"]] = last["R"].T @ np.r_[drag, 0.]

    def _release_offset(self, site, kind, grasp, R):
        bias = self.release_bias.get((site, kind, grasp.release_family))
        return (R @ bias)[:2] if bias is not None else np.zeros(2)

    def _support_height_adjustment(self, slots):
        """Use the highest bearing in this support group only when all have consistent measured tops."""
        if not slots:
            return 0.
        dz = [self.support_height_error[i] for i, slot in self.slot_of.items()
              if slot in slots and i in self.support_height_error]
        if len(dz) != len(slots) or not np.all(np.isfinite(dz)) or np.ptp(dz) > 0.002:
            return 0.
        highest = max(dz)
        if abs(highest) < 0.0015:  # smaller residuals need only one image and include depth noise
            return 0.
        return float(np.clip(highest, -0.002, 0.002))

    def q(self) -> np.ndarray:
        return self.bk.get_q()

    def _kw(self, **over) -> dict:
        kw = dict(opening=self.opening)
        kw.update(over)
        return kw

    def _tcp_v(self, fine: bool = False, carry: bool = False) -> float | None:
        if fine:
            # Approach, set-down and push moves end in contact: above 60 % only free-space motion gets faster.
            return self.mo["tcp_speed_fine"] * float(np.clip(self.speed / 0.5, 0.4, 1.2))
        if carry:
            return self.mo["tcp_speed_carry"] * float(np.clip(self.speed / 0.5, 0.3, 2.0))
        return None

    def _traj(self, path, fine: bool = False, carry: bool = False, label: str = "", tcp_v: SpeedCap | None = None) -> P.Trajectory:
        tcp_v = self._tcp_v(fine, carry) if tcp_v is None else tcp_v
        return P.retime(path, self.vmax, self.amax, tcp_vmax=tcp_v, fk=self.world.fk, label=label)

    def _close_motion_speed(self, path, opening, *, descending=False) -> SpeedCap:
        """Keep the approach speed near obstacles on a descending approach or ascending exit."""
        # Walk inwards from free space, with the entire gripper, held block and
        # observed obstacles in the collision check. Slow down before the first
        # waypoint that loses the transfer clearance.
        clearance = max(self.mo["carry_clearance"], self.mo["clearance"]) + 0.005
        clear_z = None
        for q in (path if descending else reversed(path)):
            if self.world.violation(q, opening=opening, clearance=clearance,
                                    finger_clearance=clearance, held_clearance=clearance):
                break
            clear_z = self.world.fk(q)[2, 3]
        fine, carry = self._tcp_v(fine=True), self._tcp_v(carry=True)
        if clear_z is None:
            return fine
        # Leave 6 mm for interpolation and calibration residuals at the slow boundary.
        return lambda xyz: fine + (carry - fine) * np.clip((xyz[:, 2] - clear_z - 0.006) / 0.020, 0, 1)

    def _holding(self) -> bool | None:
        """Ask the gripper whether something is between its fingers (None: it cannot tell)."""
        if not self.mo.get("gripper_feedback", True):
            return None
        return self.bk.holding()

    def _guard(self) -> bool:
        """Is there a wrist force signal to set blocks down by feel?"""
        if self._guard_on is None:
            requested = bool(self.mo.get("guarded_place", True))
            if requested and not self.bk.has_force():
                raise RobotError("contact-guided placement selected, but no fresh wrist force signal is available")
            self._guard_on = requested
        return self._guard_on

    def _routes(self) -> tuple[str, ...]:
        """The permitted routes, in the fixed order of ROUTES. Nothing configured: all of them."""
        chosen = self.mo.get("routes") or ROUTES
        if isinstance(chosen, str):
            chosen = [name.strip() for name in chosen.split(",") if name.strip()]
        unknown = sorted(set(chosen) - set(ROUTES))
        if unknown:
            raise TaskError(f"unknown pick route(s) {unknown}; choose from {', '.join(ROUTES)}")
        return tuple(name for name in ROUTES if name in chosen)

    def _route(self, source: str, target: str, staged: bool) -> str:
        """Name of the route that takes stock resting as ``source`` to a ``target`` resting pose."""
        if not staged:
            return "same" if source == target else "turn"
        return "knock" if (source, target) == ("upright", "flat") else "regrasp"

    def _stock_route(self, source: str, target: str) -> str | None:
        """First permitted route from a ``source`` resting pose to ``target``, or None."""
        allowed = self._routes()
        direct = {source, target} != {"side", "flat"}
        if (source, target) == ("upright", "flat") and self.mo.get("knock_mode", "auto") != "auto":
            direct = False
        for staged in ((False, True) if direct else (True,)):
            route = self._route(source, target, staged)
            if route in allowed:
                return route
        return None

    def _in_reach(self, sb) -> bool:
        """Does any top-down pick of this block, as it rests, have an arm solution at all?"""
        if sb.T is None:
            return True
        seed = self._home_seed()
        return any(G.pick_ok(sb.T, gr) and len(self.world.ik(sb.T @ gr.T_block_tcp, seed=seed)) > 0
                   for gr in G.grasps_for_target(self.cfg.for_kind(sb.kind), sb.orient, sb.orient))

    def _unsupplied(self, needed: Counter, reach: bool = True) -> Counter:
        """The (kind, resting pose) targets in ``needed`` that no unused stock reaches by a permitted route.
        ``reach``: stock that the arm cannot grip where it lies does not count.

        With every route permitted any pose can become any other, so only a restricted choice of
        routes can leave a target unsupplied here."""
        allowed = self._routes()
        if set(allowed) >= {"same", "turn", "knock", "regrasp"}:
            return Counter()
        items = [s for s in self.supply if not s.used]
        stock = [(s.kind, s.orient) for s in items]
        # A block that is picked as it rests has to be within the arm's reach where it lies.
        reach = [not reach or key not in needed or self._in_reach(s) for s, key in zip(items, stock)]
        wants = [key for key in sorted(needed) for _ in range(needed[key])]
        taken: dict[int, int] = {}                     # stock item -> index of the wanted block it serves

        def assign(w, seen):
            kind, target = wants[w]
            for j, (stock_kind, source) in enumerate(stock):
                route = None if stock_kind != kind or j in seen else self._stock_route(source, target)
                if route is None or (route == "same" and not reach[j]):
                    continue
                seen.add(j)
                if j not in taken or assign(taken[j], seen):
                    taken[j] = w
                    return True
            return False

        return Counter(wants[w] for w in range(len(wants)) if not assign(w, set()))

    def stock_shortfall(self, needed: Counter) -> str | None:
        """Can the measured stock supply every (kind, resting pose) in ``needed`` by a permitted route?
        Returns None, or what to put on the table."""
        short = self._unsupplied(needed)
        if not short:
            return None
        allowed = self._routes()
        have = Counter((s.kind, s.orient) for s in self.supply if not s.used)
        missing = ", ".join(f"{n} more {kind} {POSE_TEXT[pose]}" for (kind, pose), n in sorted(short.items()))
        table = ", ".join(f"{n} {kind} {POSE_TEXT[pose]}" for (kind, pose), n in sorted(have.items())) or "no usable block"
        wanted = ", ".join(f"{n} {kind} {POSE_TEXT[pose]}" for (kind, pose), n in sorted(needed.items()) if n)
        far = [s for s in self.supply if not s.used and (s.kind, s.orient) in short and not self._in_reach(s)]
        beyond = ("; out of reach where it lies: " + ", ".join(
            f"supply #{s.idx} ({s.kind} {POSE_TEXT[s.orient]}, {np.linalg.norm(s.T[:2, 3]):.2f} m from the base)" for s in far)
            + " - move it closer to the robot") if far else ""
        return (f"the supply does not match the design for the permitted pick routes ({', '.join(allowed)}): "
                f"needed {wanted}; seen {table}{beyond}; put down {missing}, or permit more routes")

    def _ik_free(self, T: np.ndarray, seed, **kw) -> np.ndarray:
        """Closest collision-free IK solution; raises PlanError with the reason."""
        sols = self.world.ik(T, seed=seed)
        if not sols:
            x, y, z = T[:3, 3]
            raise P.PlanError(f"pose out of reach at tool XYZ ({x:.3f}, {y:.3f}, {z:.3f}) m for this wrist orientation")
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
        if callable(tcp_v):
            # A guarded contact changed the start of this lift or retreat. Recheck
            # the free portion with the actual start and restored collision scene.
            tcp_v = self._close_motion_speed(path, limits.get("opening", self.opening))
        return P.retime(path, self.vmax, self.amax, tcp_vmax=self._tcp_v(fine=True) if tcp_v is None else tcp_v,
                        fk=self.world.fk, label=tr.label)

    def _nudge_up(self, dz: float, limits: dict | None = None):
        q = self.q()
        T = self.world.fk(q)
        T[2, 3] += dz
        path = P.plan_cartesian(self.world, q, T, step=0.0005, **(limits or dict(FREE, opening=self.opening)))
        tr = P.retime(path, self.vmax, self.amax, tcp_vmax=0.01, fk=self.world.fk, label="back off")
        self._execute_timed(tr)
        self.robot_time += tr.duration

    def _plan_tick(self):
        """Between plan candidates: honour Stop, and give up a search that keeps the arm standing still."""
        self.bk.check_stop()
        budget = self.mo.get("plan_budget_s", 60.0)
        now = time.monotonic()
        if self._plan_t0 is None:
            self._plan_t0 = now
        elif budget and now - self._plan_t0 > budget:
            raise PlanBudget(f"no plan found within {budget:.0f} s of planning without robot motion")

    def _closeup_first(self, sb: SupplyBlock) -> bool:
        """A pick of ``sb`` waits for a close-up: always for a block kept from an earlier view."""
        return not sb.refined and (self.refine_on or sb.stale)

    def _log_occupants(self, step: A.Step, radius: float = 0.09):
        """One line: what the planning world holds around this step's stock candidates, and why."""
        cands = [s for s in self.supply if not s.used and s.kind == step.kind]
        if not cands:
            return
        centres = np.array([s.T[:2, 3] for s in cands])
        built = {slot: i for i, slot in self.slot_of.items()}
        stock = {s.idx: s for s in self.supply}
        items = []
        for slot, T in sorted(self.world.block_T.items()):
            if np.min(np.linalg.norm(centres - T[:2, 3], axis=1)) > radius:
                continue
            sb = stock.get(slot)
            kind = self.world.block_kinds[slot]
            if slot in built:
                role = f"{kind} build #{built[slot]}"
            elif sb is not None and not sb.used:
                role = (f"{kind} {sb.orient} supply" + (" (close-up)" if sb.refined else "")
                        + (" (kept, not re-seen)" if sb.stale else ""))
            elif slot in self._unidentified:
                role = "untyped obstacle"
            elif sb is not None:
                role = f"{kind or 'untyped'} used block"
            else:
                role = f"{kind or 'untyped'} measured volume"
            source = self._origin.get(slot)
            size = "x".join(f"{v:.0f}" for v in self.world.block_dims(slot) * 1000)
            items.append(f"#{slot} {role} ({T[0, 3] * 1000:.0f}, {T[1, 3] * 1000:.0f}) {size}"
                         + (f" [{source}]" if source else ""))
        names = ", ".join(f"#{s.idx}" for s in cands)
        self.log(f"  planning world (centre / size mm) near the {step.kind} candidates ({names}) of block #{step.block}: "
                 + ("; ".join(items) or "nothing else"))

    def _execute_timed(self, traj, force=None):
        started = time.monotonic()
        outcome = "interrupted"
        try:
            if force is None:
                self.bk.execute(traj)
                hit = None
            else:
                hit = self.bk.execute_guarded(traj, force)
            outcome = "contact" if hit is not None else "finished"
            return hit
        finally:
            self._plan_t0 = None
            if self.bk.name == "real":
                wall = time.monotonic() - started
                self.emit(type="trajectory_time", label=traj.label, guarded=force is not None,
                          outcome=outcome, planned_s=traj.duration, wall_s=wall)
                if outcome == "finished" and traj.duration > 1.0 and self._pace is not None:
                    self._pace.append(wall / traj.duration)
                    if len(self._pace) == 3:
                        ratio = float(np.median(self._pace))
                        self._pace = None                   # say it once per run
                        if ratio > 1.5:
                            self.log(f"NOTE: the arm takes {ratio:.1f} x the planned time for each move - the speed "
                                     f"slider on the teach pendant is at about {100 / ratio:.0f} %. Raise it for a "
                                     "faster build (contact moves speed up by the same factor).")

    def run_actions(self, acts: list[Action]):
        if any(a.kind == "grip" for a in acts):
            self._manipulated_this_attempt = True
        try:
            self._run_actions(acts)
        except (RobotError, P.PlanError, Stopped) as e:
            # Planning preflights never get here. Do not let automatic task recovery, a new
            # Execute or a new Scan open the hand when execution stopped during a loaded cycle.
            if self.bk.gripper_closed is not False and any(a.kind == "grip" and a.z_ref is not None for a in acts):
                self.bk.release_hold = (f"{str(e) or 'Stopped during a loaded move'}. Gripper may still hold the block. "
                                        "Support or remove it and confirm the fingers are open before resuming.")
                if not isinstance(e, Stopped):
                    raise RobotError(self.bk.release_hold) from e
            raise

    def _run_actions(self, acts: list[Action]):
        off = False              # the arm is not where the plan continues (a guarded move ended somewhere else)
        contact_release_z = None
        contact_z = None
        for a in acts:
            self.bk.check_stop()
            if a.kind in ("traj", "touch"):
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
                    self._execute_timed(tr)
                    self.robot_time += tr.duration
                    continue
                hit = self._execute_timed(tr, a.force)
                self.robot_time += tr.duration
                off = hit is not None or a.alt is not None
                if hit is None:
                    if a.miss:
                        raise RobotError(a.miss)
                    continue
                if a.z_ref is not None:
                    if np.shape(hit) != (6,) or not np.all(np.isfinite(hit)):
                        raise RobotError("invalid joint feedback at wrist contact; release withheld")
                    contact_z = float(self.world.fk(hit)[2, 3])
                    dz = contact_z - a.z_ref
                    if a.on_hit == "hold":
                        raise RobotError(f"unexpected contact during '{tr.label}' at {dz * 1000:+.1f} mm "
                                         "relative to the expected support; release withheld")
                    if not np.isfinite(dz) or abs(dz) > self.mo["place_search"] + 0.001:
                        raise RobotError(f"wrist contact {dz * 1000:+.1f} mm from the expected support is "
                                         "outside the contact search; check touch-off and build height")
                    self.contacts.append(dz)
                    contact_release_z = contact_z + a.backoff
                    if abs(dz) > 0.0015:
                        self.log(f"  felt the support {abs(dz) * 1000:.1f} mm {'above' if dz > 0 else 'below'} the expected height")
                if a.backoff > 0:
                    snapshot = self._snapshot()
                    try:
                        if a.world_state is not None:
                            self._restore(a.world_state)
                        self._nudge_up(a.backoff, a.checks)
                    finally:
                        self._restore(snapshot)
            elif a.kind == "grip":
                release_height = None
                if a.z_ref is not None:
                    q = self.q()
                    if np.shape(q) != (6,) or not np.all(np.isfinite(q)):
                        raise RobotError("invalid joint feedback; gripper command withheld")
                    expected = contact_release_z if contact_release_z is not None else a.z_ref
                    measured = float(self.world.fk(q)[2, 3])
                    dz = measured - expected
                    if not np.isfinite(dz) or abs(dz) > 0.003:
                        if a.closed:
                            raise GraspError(f"measured TCP is {dz * 1000:+.1f} mm from the intended grasp height; "
                                             "gripper closure withheld")
                        raise RobotError(f"measured TCP is {dz * 1000:+.1f} mm from the intended opening height; "
                                         "release withheld; check fingertip touch-off and build surface")
                    if a.checks:
                        # The plan was accepted at exactly these limits; leave room for tracking error.
                        slack = {k: max(a.checks[k] - 0.001, 0.0005) for k in ("clearance", "finger_clearance")
                                 if a.checks.get(k) is not None}
                        for width in np.r_[np.arange(a.grip_width, self.open_w, 0.004), self.open_w]:
                            collision = self.world.violation(q, **dict(a.checks, opening=width, **slack))
                            if collision:
                                if self.mo.get("strict_checks", False) or abs(measured - a.z_ref) > 0.0015:
                                    # Set down by feel can stop well below the planned height: not what was checked.
                                    raise RobotError(f"cannot open at the measured release pose: {collision}")
                                # The plan opened here collision-free; the arm only tracked it slightly off.
                                self.log(f"  note: opening the fingers is tighter than planned ({collision}); opening anyway")
                                break
                    if not a.closed:
                        release_height = dict(planned_z_mm=a.z_ref * 1000, measured_z_mm=measured * 1000,
                                              expected_open_z_mm=expected * 1000, release_site=a.release_site,
                                              contact_z_mm=None if contact_z is None else contact_z * 1000)
                    contact_release_z = None
                    contact_z = None
                self.bk.set_gripper(a.closed)
                if release_height is not None:
                    self.emit(type="release_height", **release_height)
                self.robot_time += self.cfg["gripper"]["toggle_time"]
                if a.closed and a.check and self._holding() is False:
                    self.bk.set_gripper(False)
                    raise EmptyPick(a.empty_exit)
            elif a.kind == "held":
                if self._holding() is False:
                    self.bk.set_gripper(False)
                    raise LostOnCarry("the block was lost on the way (gripper feedback)")
            elif a.kind == "note":
                self.bk.annotate(self._label, a.text)
                self.emit(type="phase", phase=a.text)
                if a.detail:
                    self.log(a.detail)

    def _rise_clear(self, limits: dict):
        """A stop, a failed step or a withheld grip can leave the empty fingers within the transfer
        clearance of the table or a block, where no free-space plan may start.  Rise straight up, slowly,
        until the start satisfies ``limits``.  The transfer that follows is planned with them unchanged."""
        q = self.q()
        why = self.world.violation(q, **limits)
        if why is None or self.world.held is not None:
            return
        T = self.world.fk(q)
        body = self.mo["clearance"] if limits.get("clearance") is None else limits["clearance"]
        finger = body if limits.get("finger_clearance") is None else limits["finger_clearance"]
        # 2 mm more than the transfer needs: the measured end of the rise is its start state
        reached = dict(limits, clearance=body + 0.002, finger_clearance=finger + 0.002)
        for dz in np.arange(1, 21) * 0.005:
            Tg = T.copy()
            Tg[2, 3] += dz
            try:
                path = P.plan_cartesian(self.world, q, Tg, step=0.002, **dict(limits, clearance=-1.0, finger_clearance=-1.0))
            except P.PlanError:
                return                                   # plan_joint reports the blocked start
            if self.world.violation(path[-1], **reached) is None:
                self.log(f"  starting within the transfer clearance ({why}): rising {dz * 1000:.0f} mm straight up first")
                self.run_actions([Action("traj", self._traj(path, fine=True, label="rise clear"))])
                return

    def move_joint(self, q_goal, label: str = "", carry: bool = False, **kw):
        self._rise_clear(self._kw(**kw))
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
        started = time.monotonic()
        arrived = None
        captured = False
        try:
            q, _ = self.look_q(center_xy, height, long_axis)
            self.move_joint(q, label)
            arrived = time.monotonic()
            if self.mo.get("adaptive_camera_settle", True):
                self.bk.settle_for_camera(self.mo["settle"])
            else:
                self.bk.wait(self.mo["settle"])
            frame = self.bk.capture()
            captured = True
        finally:
            ended = time.monotonic()
            self.emit(type="camera_view_time", label=label, captured=captured, wall_s=ended - started,
                      move_s=(ended if arrived is None else arrived) - started,
                      settle_capture_s=0.0 if arrived is None else ended - arrived)
        h, w = frame.depth.shape
        self._camera_half_fov = np.array([
            min(frame.K[0, 2], w - frame.K[0, 2]) / frame.K[0, 0],
            min(frame.K[1, 2], h - frame.K[1, 2]) / frame.K[1, 1],
        ])
        return frame, self.T_base_cam(frame.q)

    # ------------------------------------------------------------------ scanning
    def _visible_supply_floor(self, frame, Tbc, pose, dims):
        """Depth must reach the table across a previously occupied footprint to clear a blind track."""
        horizontal = np.argsort(abs(pose[2, :3]))[:2]
        ax, ay = horizontal
        a, b = np.meshgrid(np.linspace(-0.4, 0.4, 7) * dims[ax], np.linspace(-0.4, 0.4, 5) * dims[ay])
        xy = pose[:2, 3] + a.ravel()[:, None] * pose[:2, ax] + b.ravel()[:, None] * pose[:2, ay]
        table_z = -(xy @ self.table.n[:2] + self.table.d) / self.table.n[2]
        points = np.column_stack((xy, table_z))
        u, v = np.round(pc.project(points, Tbc, frame.K)).astype(int).T
        ok = (u >= 0) & (u < frame.depth.shape[1]) & (v >= 0) & (v < frame.depth.shape[0])
        z = ((points - Tbc[:3, 3]) @ Tbc[:3, 2])[ok]
        seen = frame.depth[v[ok], u[ok]]
        return np.count_nonzero(abs(seen - z) < 0.005) >= 0.80 * len(points)

    def _reobserve_supply(self, dets: list[pc.Detection], rejected: list[dict], view=None):
        """Acquire one closer depth view of an isolated, plausible but ambiguous outline."""
        centres = [d.xy for d in dets] + [np.array([r["x"], r["y"]]) for r in rejected]
        for slot in list(self._unidentified):
            T, dims = self.world.block_T[slot], self.world.block_dims(slot)
            if view is not None:
                has_new_outline = any(np.all(abs((xy - T[:2, 3]) @ T[:2, :3]) <= dims / 2 + 0.004) for xy in centres)
                if not has_new_outline and not self._visible_supply_floor(*view, T, dims):
                    continue
            self.world.set_block(slot, None)
            self._unidentified.remove(slot)
        if not rejected:
            return
        pending = []
        for item in rejected:
            slot = self._free_slot()
            if slot is None:
                raise TaskError("too many occupied regions in the supply image to plan a checked reach")
            xy = np.array([item["x"], item["y"]])
            # Use the observed outline as an obstacle until the closer image identifies it. A
            # bounding volume does not enter stock counts or become available for a pick.
            size = np.array([*(np.array(item["size_mm"]) / 1000), item["height"]]) + 0.006
            T = self.table.frame(xy, item["yaw"])
            T[:3, 3] += T[:3, 2] * size[2] / 2
            self.world.set_observed_obstacle(slot, T, size)
            self._unidentified.add(slot)
            self._origin[slot] = f"region: {item['why']}"
            if not item.get("reobserve"):
                continue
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
            observed, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=roi,
                                                       colour_edges=item["why"] == "uncertain material")
            if view is not None and not _distinct_wrist_view(view, (frame, Tbc)):
                continue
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
            self._origin[slot] = "close-up of a region"
            dets.append(d)
            self.log(f"  close-up confirmed another {d.kind} {d.orient} supply block")

    def _merge_stock(self, d: pc.Detection, dets, confirmed: bool, origin: str = "1 sector view"):
        """Associate by occupied footprint, including the untyped obstacles from the first view."""
        dims = self.cfg.dims_for(d.kind)
        overlaps = []
        for slot, T in self.world.block_T.items():
            # Include calibration and outline noise in the widths; a nearby
            # centre alone cannot establish a second physical block.
            if _footprints_overlap(d.T, dims, T, self.world.block_dims(slot)):
                overlaps.append(slot)
        if len(overlaps) > 1:
            return
        if overlaps:
            slot = overlaps[0]
            T = self.world.block_T[slot]
            old = next((sb for sb in self.supply if sb.idx == slot), None)
            if old is not None:
                if (np.linalg.norm(T[:2, 3] - d.xy) > 0.012 or old.used or not confirmed
                        or (old.kind, old.orient) == (d.kind, d.orient)):
                    return
                index = next((i for i, dt in enumerate(dets) if np.linalg.norm(dt.xy - d.xy) <= 0.012
                              and (dt.kind, dt.orient) == (old.kind, old.orient)), None)
                if index is None:
                    return
                dets.pop(index)
                self.supply[:] = [sb for sb in self.supply if sb is not old]
                self.log(f"  two close views reclassified supply #{slot} from {old.kind} {old.orient} to {d.kind} {d.orient}")
            elif slot not in self._unidentified or not confirmed:
                return
            else:
                # Never replace a merged/foreign obstacle with just one of its pieces.
                # A fragment of a 50 mm face can sit farther than 12 mm from its true centre.
                # Both views localised the whole block: require containment of the observed fragment.
                # Obstacle boxes were inflated by 6 mm for collision checking. Only their
                # measured volume belongs inside the subsequently identified block.
                measured = self.world.block_dims(slot) - 0.006
                extents = np.abs(d.T[:3, :3].T @ T[:3, :3]) @ measured
                delta = np.abs(d.T[:3, :3].T @ (d.T[:3, 3] - T[:3, 3]))
                if np.any(extents / 2 + delta > dims / 2 + 0.008):
                    return
                self._unidentified.remove(slot)
        else:
            slot = self._free_slot()
            if slot is None:
                raise TaskError("no space in the planning world for a newly seen supply obstacle")
        if confirmed:
            self.world.set_block(slot, d.T, d.kind)
            self.supply.append(SupplyBlock(slot, d.orient, d.T, kind=d.kind))
            dets.append(d)
            self._origin[slot] = "2 sector views"
            self.log(f"  two close views confirmed supply #{slot}: {d.kind} {d.orient} ({d.outline_source} outline)")
        else:
            self.world.set_observed_obstacle(slot, d.T, dims + 0.006)
            self._unidentified.add(slot)
            self._origin[slot] = origin

    def _blocked_by_existing(self, structure):
        blocked = set(self.unconfirmed_existing)
        while blocked:
            dependants = {i for i in range(len(structure.blocks)) if any(
                j in blocked for j, _ in structure.supporters(i, self.cfg))}
            if dependants <= blocked:
                break
            blocked.update(dependants)
        return blocked

    def complete_supply_scan(self, structure: Structure, placed: set[int], dets: list[pc.Detection]) -> Counter:
        excluded = placed | self._blocked_by_existing(structure)
        need = Counter(b.kind or self.cfg.default_kind for i, b in enumerate(structure.blocks) if i not in excluded)
        poses = Counter((b.kind or self.cfg.default_kind, b.orient) for i, b in enumerate(structure.blocks)
                        if i not in excluded)
        self._search_stock(need, dets, poses=poses)
        return need

    def _search_stock(self, need: Counter, dets: list[pc.Detection], *, alternative=None, tried_slots=(), poses=None):
        """Search for missing stock, or one more directly usable pose after a failed plan."""
        def missing():
            short = need - Counter(s.kind for s in self.supply if not s.used)
            if poses:
                # Restricted pick routes: a block of the right material that rests the wrong way does not
                # stand in for one the overview did not accept. Look for that one before reporting a shortfall.
                by_pose = Counter()
                for (kind, _), n in self._unsupplied(poses, reach=False).items():
                    by_pose[kind] += n
                short = short | by_pose
            return short

        def want_alternative():
            if alternative is None:
                return False
            kind, orient = alternative
            for sb in self.supply:
                if sb.used or sb.idx in tried_slots or (sb.kind, sb.orient) != alternative:
                    continue
                q0 = self.q()
                material = self.cfg.for_kind(kind)
                grasps = G.grasps_for_target(material, orient, orient)
                if orient == "upright" and "angled" in self._routes():
                    grasps.extend(G.angled_upright_grasps(material))
                for gr in grasps:
                    if G.pick_ok(sb.T, gr):
                        try:
                            self._supply_pick_ik(sb, gr, q0, 0.0015)
                            return False
                        except P.PlanError:
                            continue
            return True

        deficit = missing()
        if not deficit and not want_alternative():
            return
        poly = self.cfg.supply_polygon()
        centre = poly.mean(axis=0)
        sup = self.cfg["workspace"]["supply"]
        long_axis = np.radians(sup.get("yaw_deg", 0)) + (0 if sup["size"][0] >= sup["size"][1] else np.pi / 2)
        short, long = sorted(sup["size"])
        cam = self.cfg["camera"]
        height = max(self.cfg["perception"]["refine_height"], 0.05 + max(
            (long / 2 + 0.06) * cam["fx"] / cam["width"], (short / 2 + 0.06) * cam["fy"] / cam["height"]))
        sectors = [(poly + corner) / 2 for corner in poly]
        hints = [self.world.block_T[i][:2, 3] for i in self._unidentified]
        pose_hints = []
        if alternative is not None:
            kind, orient = alternative
            height_goal = g.block_height(orient, self.cfg.dims_for(kind))
            for i in self._unidentified:
                pose = self.world.block_T[i]
                h = np.abs(pose[:3, :3].T @ self.table.n) @ self.world.block_dims(i)
                if abs(h - 0.006 - height_goal) <= 0.008:    # obstacles include a 6 mm collision allowance
                    pose_hints.append(pose[:2, 3])
        sectors.sort(key=lambda roi: (-sum(_inside(roi, xy) for xy in pose_hints),
                                      -sum(_inside(roi, xy) for xy in hints),
                                      np.linalg.norm(roi.mean(axis=0)) if alternative is not None else 0))
        if not deficit:
            sectors = sectors[:2]    # failed route with sufficient inventory: bounded extra viewpoints

        def observe(xy, sector, label):
            try:
                frame, Tbc = self.look(xy, height, long_axis, label)
            except (TaskError, P.PlanError) as e:
                self.log(f"  {label} unavailable: {e}")
                return [], None
            # Overlap sectors slightly: a centre within a few mm of their common
            # edge should survive a different view, but the physical supply boundary still applies.
            padded = sector.mean(axis=0) + 1.12 * (sector - sector.mean(axis=0))
            found, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=padded, colour_edges=True)
            found = [d for d in found if _inside(poly, d.xy)]
            self.bk.show_debug(dbg, 1.2)
            self.emit(type="detect", image=dbg, detections=[d.to_json() for d in found], warnings=info["warnings"])
            return found, (frame, Tbc)

        for roi in sectors:
            deficit = missing()
            if not deficit and not want_alternative():
                break
            self.bk.check_stop()
            view = roi.mean(axis=0)
            fragments = [xy for xy in hints if _inside(roi, xy)]
            if fragments:
                shift = np.mean(fragments, axis=0) - view
                # Aim closer to visible fragments to separate top edges from side walls.
                # The 60 mm field-of-view allowance leaves up to 30 mm on either side.
                view = view + shift * min(1.0, 0.025 / max(np.linalg.norm(shift), 1e-6))
            reason = (f"supply short {dict(deficit)}" if deficit else
                      f"seeking another {alternative[0]} {alternative[1]} candidate for the failed pick")
            self.log(f"  {reason}, checking sector at ({view[0]:.3f}, {view[1]:.3f})")
            new = []
            surveyed, first_view = observe(view, roi, "search supply sector")
            for d in surveyed:
                if any(np.linalg.norm(d.xy - old.xy) <= 0.012 and (d.kind, d.orient) == (old.kind, old.orient)
                       for old in dets):
                    continue
                self._merge_stock(d, dets, confirmed=False)
                if deficit or (d.kind, d.orient) == alternative:
                    new.append(d)
            if not new:
                continue
            # Re-image from a laterally displaced wrist position. A rectangular fragment or transient
            # depth island in only one image stays an obstacle and cannot satisfy the inventory gate.
            direction = np.mean([d.xy for d in new], axis=0) - view
            if np.linalg.norm(direction) < 0.012:
                direction = centre - view
            confirm_xy = view + 0.035 * direction / np.linalg.norm(direction)
            close, second_view = observe(confirm_xy, roi, "confirm supply sector")
            if not _distinct_wrist_view(first_view, second_view, lateral=True):
                self.log("  close-up stock confirmation lacks a fresh, laterally displaced camera view")
                continue
            for d in new:
                near = [other for other in close if np.linalg.norm(other.xy - d.xy) <= 0.006]
                if len(near) != 1:
                    continue
                other = near[0]
                if ((other.kind, other.orient) == (d.kind, d.orient)
                        and abs(other.height - d.height) <= 0.004
                        and abs(g.wrap_pi(2 * (other.yaw - d.yaw))) <= np.radians(22)
                        and sum(np.linalg.norm(x.xy - other.xy) <= 0.006 for x in new) == 1):
                    self._merge_stock(other, dets, confirmed=True)

    def scan(self, need: int = 0, check_build: bool = True) -> list[pc.Detection]:
        if self.cfg["workspace"].get("corner_marker"):
            # A correction belongs to one run. Resume starts from its saved calibration and fresh observations.
            self.cfg = self.cfg.copy({"workspace": {"build": self._configured_build}})
        ws = self.cfg["workspace"]
        self._build_view = None
        self._raised_build_points = None
        self.slot_of.clear()
        self.shift.clear()
        self.support_height_error.clear()
        self.supply_dirty = False
        sup = ws["supply"]
        long_axis = np.radians(sup.get("yaw_deg", 0.0)) + (0.0 if sup["size"][0] >= sup["size"][1] else np.pi / 2)
        self.table_build = None
        self.note("Scanning the supply area", "wrist RGB-D -> height map -> block poses")
        frame, Tbc = self.look(sup["center"], self.cfg.supply_observe_height, long_axis, "scan supply")
        dets, dbg, table, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=self.cfg.supply_polygon(), stock_overview=True)
        pc.draw_polygon(dbg, self.cfg.supply_polygon(), table.z_at(sup["center"]) if table else self.cfg.table_z,
                        Tbc, frame.K, (90, 160, 255), 1, "supply")
        self.supply_overlay = dbg
        self.bk.show_debug(dbg, 2.5)
        self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
        closer = None
        if table is not None:
            closer = self._closer_supply_views(sup, long_axis)
            if closer is not None:
                dets, info = closer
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
        self._origin.clear()
        for k, dt in enumerate(dets):
            self.supply.append(SupplyBlock(k, dt.orient, dt.T, kind=dt.kind))
            self.world.set_block(k, dt.T, dt.kind)
            self._origin[k] = "closer views" if closer is not None else "overview"

        self._reobserve_supply(dets, rej, view=(frame, Tbc))
        counts = Counter(d.orient for d in dets)
        orientations = ", ".join(f"{counts[o]} {o}" for o in g.ORIENTS)
        self.log(f"found {len(dets)} blocks in the supply area ({orientations}); table z = "
                 f"{table.z_at(sup['center']) * 1000:.1f} mm, tilt {table.tilt_deg:.2f} deg")
        if need and len(dets) < need:
            raise TaskError(f"only {len(dets)} blocks detected in the supply area but the structure needs {need}. "
                            + ("; ".join(info["warnings"]) if info["warnings"] else
                               "Separate the blocks so their exposed faces are visible inside the supply area."))
        if check_build:
            b = ws["build"]
            from . import corner_marker
            centre = corner_marker.overview_centre(self)
            try:
                frame, Tbc = self.look(centre, ws["observe_height"], np.radians(b["yaw_deg"]), "scan build area")
            except (TaskError, P.PlanError):
                if np.allclose(centre, b["center"]):
                    raise
                frame, Tbc = self.look(b["center"], ws["observe_height"], np.radians(b["yaw_deg"]), "scan build area")
            junk, dbg, tb, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=self.cfg.build_polygon())
            if tb is not None and abs(tb.z_at(b["center"]) - self.table.z_at(b["center"])) < 0.015 and tb.tilt_deg < 4:
                self.table_build = tb               # the plate has its own, locally accurate plane
                self._retable()
                self.log(f"build plate: table z = {tb.z_at(b['center']) * 1000:.1f} mm, tilt {tb.tilt_deg:.2f} deg")
            if ws.get("corner_marker"):
                self._preflight_marker(frame, Tbc, bool(junk or info.get("rejected")))
            elif self.table_build is not None:
                # No registered corner: still record the raised depth on the plate, so that anything
                # neither adopted nor identified stops the run before a block is carried there.
                cloud, _ = pc.deproject(frame.depth, frame.K)
                T = g.inv_T(self.T_base_build) @ Tbc
                points = cloud @ T[:3, :3].T + T[:3, 3]
                half = np.array(b["size"]) / 2 + 0.006
                raised = points[np.all(abs(points[:, :2]) < half, axis=1) & (points[:, 2] > 0.007)]
                self._raised_build_points = raised @ self.T_base_build[:3, :3].T + self.T_base_build[:3, 3]
            pc.draw_polygon(dbg, self.cfg.build_polygon(), self.z_table(b["center"]), Tbc, frame.K, (120, 255, 140), 1, "build")
            self.bk.show_debug(dbg, 1.5)
            self.emit(type="detect", image=dbg, detections=[], warnings=[])
            self._build_view = (frame, Tbc, junk)        # run() decides what the blocks seen there are
        return dets

    def _supply_tiles(self, sup, long_axis):
        """Two closer views that together show every supply top whole, as (height, centres).

        The overview must see the whole rectangle from ~48 cm, where stereo reads PLA tops several
        mm low and narrow tops several mm wide: thick tops then pass as thin, or fit nothing. At the
        close-up height (~33 cm) the same tops measure within ~1 mm. Two views split across the
        short side overlap by more than a domino's diagonal, so each block is whole in one of them."""
        if not self.cfg["perception"].get("closer_supply_views", True):
            return None
        cam = self.cfg["camera"]
        tallest = max(self.cfg.block_spec(k)["L"] for k in self.cfg.block_kinds)
        long_s, short_s = sorted(np.array(sup["size"], float))[::-1]
        d = max(self.cfg["perception"]["refine_height"] - tallest, (long_s + 0.020) * cam["fx"] / cam["width"])
        across = d * cam["height"] / cam["fy"]          # image extent across the region, at upright tops
        overlap = 2 * across - (short_s + 0.020)
        height = d + tallest
        if overlap < 0.060 or height > self.cfg.supply_observe_height - 0.05:
            return None
        offset = (short_s + 0.020 - across) / 2
        side = np.array([-np.sin(long_axis), np.cos(long_axis)])
        centre = np.asarray(sup["center"], float)
        return height, [centre - offset * side, centre + offset * side]

    def _closer_supply_views(self, sup, long_axis):
        """Detect the supply in two closer views; agreeing duplicates merge, disagreeing ones are re-observed."""
        tiles = self._supply_tiles(sup, long_axis)
        if tiles is None:
            return None
        height, centres = tiles
        views = []
        for i, c in enumerate(centres):
            try:
                frame, Tbc = self.look(c, height, long_axis, f"scan supply closer {i + 1}/{len(centres)}")
            except (TaskError, P.PlanError) as e:
                self.log(f"  closer supply view {i + 1} unavailable ({e}); keeping the overview")
                return None
            dets, dbg, table, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=self.cfg.supply_polygon(), stock_overview=True)
            if table is None:
                self.log(f"  closer supply view {i + 1} found no table; keeping the overview")
                return None
            pc.draw_polygon(dbg, self.cfg.supply_polygon(), table.z_at(sup["center"]), Tbc, frame.K, (90, 160, 255), 1, "supply")
            self.bk.show_debug(dbg, 1.5)
            self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
            views.append((c, dets, info, dbg))
        found = [(d, c) for c, dets, _, _ in views for d in dets]
        accepted, rejected, used = [], [], set()
        for k, (d, _) in enumerate(found):
            if k in used:
                continue
            group = [(j, e, c) for j, (e, c) in enumerate(found) if j not in used and np.linalg.norm(e.xy - d.xy) < 0.020]
            used.update(j for j, _, _ in group)
            types = sorted({(e.kind, e.orient) for _, e, _ in group})
            if len(types) == 1:
                # The same block in both views: keep the measurement nearer its image centre.
                accepted.append(min(group, key=lambda t: np.linalg.norm(t[1].xy - t[2]))[1])
            else:
                rejected.append({"orient": d.orient, "x": float(d.xy[0]), "y": float(d.xy[1]), "yaw": float(d.yaw),
                                 "height": float(d.height), "size_mm": np.round(np.array(d.size) * 1000, 1).tolist(),
                                 "why": "views disagree", "reobserve": True,
                                 "candidates": [{"kind": kind, "orient": orient} for kind, orient in types]})
        for _, _, info, _ in views:
            for r in info["rejected"]:
                xy = np.array([r["x"], r["y"]])
                if any(np.linalg.norm(a.xy - xy) < 0.020 for a in accepted):
                    continue                      # the other view saw this top whole
                if any(np.linalg.norm(np.array([q["x"], q["y"]]) - xy) < 0.020 for q in rejected):
                    continue
                rejected.append(r)
        warnings = list(dict.fromkeys(w for _, _, info, _ in views for w in info["warnings"]))
        self.supply_overlay = np.hstack([dbg for _, _, _, dbg in views])
        self.log(f"  closer supply views ({height * 100:.0f} cm): {len(accepted)} blocks, "
                 f"{len(rejected)} region(s) left for a closer look")
        return accepted, {"warnings": warnings, "rejected": rejected}

    def _preflight_marker(self, frame, Tbc, objects_seen):
        """Establish emptiness by depth, and protect an occupied plate during a marker-only camera move."""
        cloud, _ = pc.deproject(frame.depth, frame.K)
        T = g.inv_T(self.T_base_build) @ Tbc
        points = cloud @ T[:3, :3].T + T[:3, 3]
        half = np.array(self.cfg["workspace"]["build"]["size"]) / 2 + 0.006  # includes the bounded correction
        points = points[np.all(abs(points[:, :2]) < half, axis=1)]
        # A stack may be higher than any single recognised domino. Use depth coverage and occupancy,
        # independent of the stock classifier, so an unidentified object freezes the design frame too.
        bins = np.maximum(1, np.ceil(2 * half / 0.010).astype(int))
        bounds = [(-v, v) for v in half]
        counts = np.histogram2d(*points[:, :2].T, bins=bins, range=bounds)[0]
        bare = points[abs(points[:, 2]) < 0.005]
        floor = np.histogram2d(*bare[:, :2].T, bins=bins, range=bounds)[0]
        if self.table_build is None or np.count_nonzero(counts >= 3) < 0.80 * counts.size:
            raise UncertainPlacement("build plate depth is insufficient to identify occupied locations before assembly")
        empty = not objects_seen and np.all(floor >= 3) and np.all(floor >= 0.80 * counts)
        if empty:
            self._check_build_marker("preflight", frame, Tbc, empty=True)
            return
        raised = points[points[:, 2] > 0.007]
        self._raised_build_points = raised @ self.T_base_build[:3, :3].T + self.T_base_build[:3, 3]
        # Existing blocks have not yet been assigned identities. Keep camera replanning clear
        # of the entire observed stack until its components enter the belief world.
        slot = self._free_slot()
        if slot is None:
            raise UncertainPlacement("no collision-world slot available to protect the occupied build plate")
        top = max(float(points[:, 2].max()) + 0.015, 0.060)
        pose = self.T_base_build @ g.make_T(p=[0, 0, top / 2])
        self.world.set_observed_obstacle(slot, pose, np.r_[2 * half, top])
        try:
            self._check_build_marker("preflight", frame, Tbc)
        finally:
            self.world.set_block(slot, None)

    def _check_build_occupancy(self):
        """Depth above a registered board must belong to identified stock or already adopted blocks."""
        points = self._raised_build_points
        if points is None:
            return
        eye = self._build_view[1][:3, 3] if self._build_view is not None else None
        for slot, pose in self.world.block_T.items():
            local = (points - pose[:3, 3]) @ pose[:3, :3]
            # Account for the stereo rim and small placement error when checking identities.
            half = self.world.block_dims(slot) / 2 + 0.007
            inside = np.all(abs(local) < half, axis=1)
            if eye is not None and len(points):
                # Stereo smears the far edge of a standing block down towards the table. A point whose
                # line of sight from the camera crosses the block is that block or its depth shadow.
                origin = (eye - pose[:3, 3]) @ pose[:3, :3]
                ray = local - origin
                ray = np.where(abs(ray) < 1e-9, 1e-9, ray)
                t1, t2 = (-half - origin) / ray, (half - origin) / ray
                enter, leave = np.minimum(t1, t2).max(axis=1), np.maximum(t1, t2).min(axis=1)
                inside |= (enter <= leave) & (leave >= 0) & (enter <= 1)
            points = points[~inside]
        if len(points) >= 8:
            _, counts = np.unique(np.floor(points[:, :2] / 0.005).astype(int), axis=0, return_counts=True)
            if np.count_nonzero(counts >= 8) >= 2:
                raise UncertainPlacement("unidentified raised surface on the build plate; clear or identify it before assembly")

    def _check_build_marker(self, phase, frame, Tbc, *, block=None, empty=False):
        ref = self.cfg["workspace"].get("corner_marker")
        if not ref:
            return None
        from . import corner_marker

        # The arm is empty and stationary in each of these views. A missing or shifted tag must
        # never move the poses of blocks already present, or retarget a planned placement.
        frozen = None if phase == "preflight" and empty else self.T_base_build.copy()
        outcome = corner_marker.check(self, ref, frozen_frame=frozen, view=(frame, Tbc), preflight=phase == "preflight")
        entry = {**outcome, "phase": phase, "block": block}
        if outcome["status"] == "corrected" and frozen is None:
            pose = np.asarray(outcome["T_base_build"], dtype=float)
            xy = pose[:2, 3]
            yaw = float(np.arctan2(pose[1, 0], pose[0, 0]))
            self.cfg = self.cfg.copy({"workspace": {"build": {"center": xy.tolist(), "yaw_deg": float(np.degrees(yaw))}}})
            # The printed reference sets planar position and heading. The local depth plane
            # supplies support height and tilt for both the targets and collision checks.
            self._retable()
            entry["applied_T_base_build"] = self.T_base_build.tolist()
        elif outcome["status"] == "corrected":
            entry.update(status="unsafe", message="the registered build corner changed after the frame was frozen")
        entry["fallback"] = "block depth verification" if entry["status"] == "unavailable" else None
        self.marker_checks.append(entry)
        self.emit(type="build_marker", check=entry)
        self.log(f"build corner ({phase}): {entry['status']} — {entry['message']}"
                 + ("; retaining the build frame and checking blocks with depth" if entry["fallback"] else ""))
        if entry["status"] not in ("aligned", "corrected", "unavailable"):
            raise UncertainPlacement(f"build corner check stopped the run: {entry['message']}. "
                                     "Keep the marker flat and fixed to the build plate. If either moved, repeat "
                                     "Step 6 registration. For repeated disagreement with both fixed, export "
                                     "the latest task in Lab data.")
        return entry

    def refresh_supply(self, remaining=()):
        """Look at the supply area again and update the belief about the blocks still waiting there
        (they may have been nudged by a tight pick or a knock-down)."""
        ws = self.cfg["workspace"]
        sup = ws["supply"]
        long_axis = np.radians(sup.get("yaw_deg", 0.0)) + (0.0 if sup["size"][0] >= sup["size"][1] else np.pi / 2)
        self.note(self._label, "re-scanning the supply area")
        frame, Tbc = self.look(sup["center"], self.cfg.supply_observe_height, long_axis, "re-scan supply")
        dets, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=self.cfg.supply_polygon(), table=self.table,
                                             stock_overview=True)
        self.bk.show_debug(dbg, 1.5)
        self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
        poly = self.cfg.supply_polygon(0.02)
        mine = [s for s in self.supply if not s.used and _inside(poly, s.T[:2, 3])]
        free = list(dets)
        moved = 0
        pairs = sorted(((np.linalg.norm(dt.xy - sb.T[:2, 3]), sb, dt) for sb in mine for dt in free
                        if dt.kind == sb.kind), key=lambda pair: pair[0])
        matched = set()
        for dist, sb, dt in pairs:
            if dist > 0.05 or sb.idx in matched or dt not in free:
                continue
            free.remove(dt)
            matched.add(sb.idx)
            sb.stale = False
            changed = dist > 0.004 or dt.orient != sb.orient
            moved += changed
            if changed:
                sb.refined = False
            if not sb.refined:                            # an unchanged close-up pose stays: it is the finer one
                sb.orient, sb.T = dt.orient, dt.T
                self.world.set_block(sb.idx, dt.T)
        # Identified stock the overview did not re-identify. From ~48 cm stereo misses or misreads
        # narrow tops that the closer views identified; such a block is still there, usable, and
        # occupies its true footprint. Only bare table in valid depth at its site, or a detection
        # elsewhere that can only be this block, ends its track. A kept block is confirmed by a
        # close-up before any pick (see _closeup_first).
        obscured, kept, left = [], [], []
        claimed, confirmed = [], set()
        for sb in mine:
            if sb.idx in matched:
                continue
            dims = self.cfg.dims_for(sb.kind)
            bare = self._visible_supply_floor(frame, Tbc, sb.T, dims)
            elsewhere = self._moved_stock(sb, free, claimed)
            if not bare and elsewhere is None:
                kept.append(sb)
                continue
            if elsewhere is not None:
                claimed.append(elsewhere)
            left.append(f"#{sb.idx} " + ("gone from its site" if elsewhere is None else
                                          f"now at ({elsewhere.xy[0]:.3f}, {elsewhere.xy[1]:.3f})"))
            self.supply.remove(sb)
            self.world.set_block(sb.idx, None)
            self._origin.pop(sb.idx, None)
            if not bare:
                # Moved, but its old site still does not read as table: keep that volume occupied.
                orient, yaw, _ = g.classify_block_R(sb.T[:3, :3])
                obscured.append(pc.Detection(orient, sb.T[:2, 3], yaw, g.block_height(orient, dims),
                                             g.block_footprint(orient, dims), 0.0, sb.T, sb.kind))
        for dt in list(free):
            # The overview typed a kept block differently (thick tops pass as thin from far away).
            owners = [sb for sb in kept if _footprints_overlap(dt.T, self.cfg.dims_for(dt.kind),
                                                               sb.T, self.cfg.dims_for(sb.kind))]
            if not owners:
                continue
            if len(owners) == 1:
                sb = owners[0]
                self.log(f"  supply re-scan reads supply #{sb.idx} ({sb.kind} {sb.orient}) as {dt.kind} "
                         f"{dt.orient}; checking it in a close-up")
                if not self.refine(sb):
                    kept.remove(sb)
                    self.supply.remove(sb)
                    self.world.set_block(sb.idx, None)
                    self._origin.pop(sb.idx, None)
                    left.append(f"#{sb.idx} re-identified as {dt.kind} {dt.orient}")
                    continue
                confirmed.add(sb.idx)
            free.remove(dt)
        for sb in kept:
            if sb.idx not in confirmed:
                sb.refined, sb.stale = False, True     # its last measured pose, until a close-up
        for dt in free:                                   # blocks we did not know about (or that moved far)
            slot = self._free_slot()
            if slot is None:
                raise TaskError("no space in the planning world for a newly seen supply block")
            self.supply.append(SupplyBlock(slot, dt.orient, dt.T, kind=dt.kind))
            self.world.set_block(slot, dt.T, dt.kind)
            self._origin[slot] = "re-scan"
        # The overview can break a block that is still there into pieces it rejects. Keep such a
        # track as ONE obstacle, its last confirmed volume, so that two agreeing close views can
        # restore it. Its own pieces stacked on top would make that association ambiguous.
        held = []
        for dt in obscured:
            known = set(self._unidentified)
            self._merge_stock(dt, dets, confirmed=False, origin="old site of a moved block")
            if self._unidentified - known:
                held.append(dt)

        def own_piece(r):
            xy = np.array([r["x"], r["y"]])
            return r["why"] not in ("merged", "cut off") and any(
                np.all(abs((xy - dt.T[:2, 3]) @ dt.T[:2, :3]) <= self.cfg.dims_for(dt.kind) / 2 + 0.010) for dt in held)

        # An untyped region lying wholly on identified stock is that stock (e.g. two close thin
        # uprights merged into one outline). Anything else stays an untyped obstacle.
        current = {id(s) for s in self.supply}
        identified = [sb for sb in mine if id(sb) in current]
        regions = [r for r in info.get("rejected", []) if not own_piece(r) and not self._on_stock(r, identified)]
        self._reobserve_supply(dets, regions, view=(frame, Tbc))
        for dt in obscured:
            if all(dt is not h for h in held):
                self._merge_stock(dt, dets, confirmed=False, origin="old site of a moved block")
        for sb in kept:
            # Kept stock still counts as seen stock for the inventory and later association.
            orient, yaw, _ = g.classify_block_R(sb.T[:3, :3])
            dims = self.cfg.dims_for(sb.kind)
            dets.append(pc.Detection(orient, sb.T[:2, 3].copy(), yaw, g.block_height(orient, dims),
                                     g.block_footprint(orient, dims), 0.0, sb.T.copy(), sb.kind, outline_source="kept"))
        if remaining:
            need = Counter(st.kind for st in remaining if st.block not in self.slot_of)
            self._search_stock(need, dets)
            self._report_inventory(need)
        self.supply_dirty = False
        moved += len(left)
        if moved:
            self.log(f"  supply re-scan: {moved} block(s) were not where they had been left"
                     + (f" ({'; '.join(left)})" if left else ""))
        if kept:
            self.log(f"  supply re-scan: kept {len(kept)} identified block(s) the overview did not re-identify "
                     f"({', '.join(f'#{sb.idx} {sb.kind} {sb.orient}' for sb in kept)}); "
                     "each is confirmed in a close-up before it is picked")
        return dets

    def _moved_stock(self, sb: SupplyBlock, free: list[pc.Detection], claimed: list[pc.Detection]):
        """A detection away from ``sb``'s site that can only be ``sb``: same material and resting pose,
        within 8 cm, on a patch no other tracked volume (block, untyped region) explains."""
        def untracked(dt):
            dims = self.cfg.dims_for(dt.kind)
            return not any(_footprints_overlap(dt.T, dims, T, self.world.block_dims(i))
                           for i, T in self.world.block_T.items() if i != sb.idx)

        options = [dt for dt in free if (dt.kind, dt.orient) == (sb.kind, sb.orient)
                   and np.linalg.norm(dt.xy - sb.T[:2, 3]) <= 0.08
                   and all(dt is not c for c in claimed) and untracked(dt)]
        return min(options, key=lambda d: np.linalg.norm(d.xy - sb.T[:2, 3]), default=None)

    def _on_stock(self, region: dict, blocks: list[SupplyBlock]) -> bool:
        """Every part of an untyped overview region lies on one of these identified blocks."""
        if not blocks:
            return False
        xy = np.array([region["x"], region["y"]])
        half = np.maximum(np.array(region["size_mm"], float) / 2000 - 0.003, 0)
        u = np.array([np.cos(region["yaw"]), np.sin(region["yaw"])])
        v = np.array([-u[1], u[0]])
        a, b = np.meshgrid(np.linspace(-1, 1, 5) * half[0], np.linspace(-1, 1, 3) * half[1])
        points = xy + a.ravel()[:, None] * u + b.ravel()[:, None] * v
        covered = np.zeros(len(points), bool)
        for sb in blocks:
            local = (points - sb.T[:2, 3]) @ sb.T[:2, :3]
            covered |= np.all(np.abs(local) <= self.cfg.dims_for(sb.kind) / 2 + 0.010, axis=1)
        return bool(covered.all())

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
        _, prior_yaw, _ = g.classify_block_R(sb.T[:3, :3])
        tentative = None
        prior_view = None
        for dz in (0.0, 0.045):
            try:
                view_xy = c if tentative is None else tentative.xy
                if tentative is not None and tentative.outline_source != "depth":
                    view_xy = c + 0.025 * np.array([np.cos(prior_yaw), np.sin(prior_yaw)])
                elif tentative is not None and np.linalg.norm(view_xy - c) < 0.012:
                    view_xy = view_xy + 0.025 * np.array([np.cos(prior_yaw), np.sin(prior_yaw)])
                frame, Tbc = self.look(view_xy, self.cfg["perception"]["refine_height"] + dz, None, "close-up")
            except (TaskError, P.PlanError):
                continue
            dets, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=roi, colour_edges=True,
                                                   target=(sb.kind, sb.orient, c))
            self.bk.show_debug(dbg, 1.2)
            self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
            mine = [d for d in dets if d.kind == sb.kind and d.orient == sb.orient and np.linalg.norm(d.xy - c) < 0.03
                    and not any(np.linalg.norm(d.xy - o.T[:2, 3]) < np.linalg.norm(d.xy - c) for o in others)]
            if len(mine) != 1:
                continue
            dt = mine[0]
            # A close-up usually refines the centre by millimetres. When a whole block
            # width away, require a second view agreeing on both its centre and jaws' heading.
            agrees_with_overview = (np.linalg.norm(dt.xy - c) <= 0.012
                                    and abs(g.wrap_pi(2 * (dt.yaw - prior_yaw))) <= np.radians(30))
            agrees_with_closeup = (tentative is not None
                                   and _distinct_wrist_view(prior_view, (frame, Tbc),
                                                            lateral=dt.outline_source != "depth" or tentative.outline_source != "depth")
                                   and np.linalg.norm(dt.xy - tentative.xy) <= 0.006
                                   and abs(g.wrap_pi(2 * (dt.yaw - tentative.yaw))) <= np.radians(22))
            if (dt.outline_source == "depth" and agrees_with_overview) or agrees_with_closeup:
                break
            tentative = dt
            prior_view = (frame, Tbc)
        else:
            sb.failed += 1
            self.log(f"  close-up: could not confirm supply #{sb.idx} ({sb.kind} {sb.orient}) in two views")
            return False
        sb.refined, sb.stale = True, False

        def adopt(o: SupplyBlock, d: pc.Detection):
            o.T = d.T
            self.world.set_block(o.idx, o.T)

        shift = float(np.linalg.norm(dt.xy - c))
        adopt(sb, dt)
        for d in dets:                                   # neighbours seen in the same picture
            if d is dt or d.outline_source != "depth":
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

    def _upper_upright_gap(self, target, dims, supports):
        """Extra open-loop gap for a slender post with an entire footprint on one tall bearing."""
        orient, _, _ = g.classify_block_R(target[:3, :3])
        if orient != "upright" or len(supports) != 1 or dims[0] < 3 * min(dims[1:]):
            return 0.
        # On an upper storey, lowering a pinched post onto the bearing before opening can
        # transfer a twisting load through multiple courses. Only allow a short free release
        # if the bearing can catch the whole foot even at the configured XY error tolerance.
        floor = self.z_table(target[:2, 3])
        if target[2, 3] - floor < 1.5 * dims[0]:
            return 0.
        slot = supports[0]
        bearing = self.world.block_T[slot]
        lateral = np.argsort(np.abs(bearing[2, :3]))[:2]
        axes = bearing[:3, lateral]
        offset = np.abs((target[:3, 3] - bearing[:3, 3]) @ axes)
        extent = np.abs(axes.T @ target[:3, :3]) @ (dims / 2)
        margin = self.world.block_dims(slot)[lateral] / 2 - extent - offset
        if min(margin) < self.mo["check_tol"]:
            return 0.
        standoff = min(0.003, self.mo.get("upper_upright_drop", self.mo["place_drop"]))
        return max(0., standoff - self.mo["place_drop"])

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

    def _release_geometry(self, target, dims, supports, sliding, disp, guard, release_site=None):
        """Measured resting pose, nominal release displacement and release/probe trim in Z."""
        shift = disp.copy() if sliding else np.zeros(3)
        adjust = self._support_height_adjustment(supports)
        # Open loop: a camera height may raise the release, never press the block into its bearing.
        shift[2] += adjust if guard else max(adjust, 0.)
        resting = target.copy()
        resting[:3, 3] += shift
        gap = self._upper_upright_gap(resting, dims, supports) if not guard and not sliding else 0.
        if release_site is not None:
            surface = "stack" if supports else "table"
            trim = self.cfg.release_trim_mm[surface] * 0.001
            if not guard:
                trim = max(trim, -(self.mo["place_drop"] + gap))
            gap += trim
        # Guarded release happens at the sensed support. Apply its trim to the probe
        # window, leaving a geometrically reachable nominal pose for opening and retreat.
        if not guard:
            shift[2] += gap
        return resting, shift, gap

    def plan_cycle(self, q0, sb: SupplyBlock, grasp: G.Grasp, T_place: np.ndarray, T_target: np.ndarray,
                   supports: tuple, on_table: bool, slide: np.ndarray | None = None,
                   place_fc: float = 0.002, disp: np.ndarray | None = None,
                   pick_levels: tuple = (0.006, 0.003, 0.0015), release_site: int | None = None) -> tuple[list[Action], np.ndarray]:
        """Plan pick(sb, grasp) + place at T_place.  Mutates the belief world (caller snapshots).
        The fingers keep as much distance to the *other* supply blocks as the layout allows."""
        if not G.pick_ok(sb.T, grasp):
            raise P.PlanError("grasp does not fit the block's resting pose")
        err = None
        for fc in pick_levels:
            snap = self._snapshot()
            try:
                out = self._plan_cycle(q0, sb, grasp, T_place, T_target, supports, on_table, slide, fc, place_fc,
                                       np.zeros(3) if disp is None else disp, release_site)
                self._pick_fc = fc
                return out
            except P.PlanError as e:
                err = e
                self._restore(snap)
        raise err

    def _plan_cycle(self, q0, sb, grasp, T_place, T_target, supports, on_table, slide, pick_fc, place_fc, disp,
                    release_site):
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
        angled = grasp.kind in ("turn", "angled_upright")
        if grasp.kind == "side" or (angled and grasp.params["pick_tilt"] > np.radians(45)):
            T_pre[:3, 3] -= T_pick[:3, 2] * 0.09
        else:
            top = sb.T[2, 3] + (np.abs(sb.T[:3, :3]) @ (dims / 2))[2]
            T_pre[2, 3] = top + mo["pregrasp_up"]
        with _stage("pick"):
            q_grasp = self._ik_free(T_pick, q0, **kw_pick)
        with _stage("pre-grasp approach"):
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
            approach_speed = self._close_motion_speed(path, self.open_w, descending=True)
            acts.append(Action("traj", self._traj(path, tcp_v=approach_speed, label="approach")))
            # the last millimetres slowly; if the table is felt before the planned height: stop, lift 1 mm, grip there
            acts.append(Action("touch", self._traj(nominal, tcp_v=mo["touch_speed"], label="feel for the table"),
                               force=mo["place_force"], backoff=0.001))
            path = nominal
        else:
            with _stage("pick"):
                path = P.plan_cartesian(w, q_pre, T_pick, **kw_pick)
            approach_speed = self._close_motion_speed(path, self.open_w, descending=True)
            acts.append(Action("traj", self._traj(path, tcp_v=approach_speed, label="approach")))
        acts.append(Action("grip", closed=True, check=True, z_ref=float(T_pick[2, 3]),
                           empty_exit=(T_pre, dict(kw_pick, ignore=()))))
        q = path[-1]
        w.attach(i, grasp.T_tcp_block)
        w.block_T.pop(i, None)
        # --- lift: clear the neighbours in the supply area
        kw_hold = dict(opening=grasp.width, held_table=False, held_clearance=min(pick_fc, 0.002), ignore=(i,),
                       clearance=0.003, finger_clearance=pick_fc, soft=("table",) + source_supports,
                       held_ignore=source_supports, soft_clearance=0.0008)
        lo, _ = self._held_span(grasp.T_tcp_block, T_pick, sb.kind)
        dz = max(mo["lift"], (dims[0] + mo["carry_clearance"] + 0.012) - (lo - tz))
        if T_pick[2, 2] < -0.995:  # Near-vertical gripper. A low bed of flat stock needs less lift.
            clear_height = self._scene_top(exclude=i) + mo["carry_clearance"] + 0.012
            dz = min(dz, max(mo["pregrasp_up"], clear_height - (lo - tz)))
        T_lift = T_pick.copy()
        T_lift[:3, 3] += up * dz
        with _stage("lift"):
            path = P.plan_cartesian(w, q, T_lift, **kw_hold)
        lift_speed = self._close_motion_speed(path, grasp.width)
        acts.append(Action("traj", self._traj(path, tcp_v=lift_speed, label="lift"), tcp_v=lift_speed,
                           checks=kw_hold, world_state=self._snapshot() if guard and grasp.kind == "flat" else None))
        q = path[-1]
        # --- transfer above the slot (offset sideways if the block will touch a neighbour)
        sliding = slide is not None and np.linalg.norm(slide) > 0.5
        T_target, release_shift, release_gap = self._release_geometry(T_target, dims, supports, sliding, disp,
                                                                       guard, release_site)
        T_place = T_place.copy()
        T_place[:3, 3] += release_shift
        # blocks get a (learned) offset when the fingers let go, e.g. because one pad sticks: aim against it
        self._bias_used = np.zeros(2)
        if self._bias_on and not sliding and self.mo.get("learn_release", True):
            self._bias_used = self._release_offset(release_site, sb.kind, grasp, T_place[:3, :3])
            T_place[:2, 3] -= self._bias_used
        T_set = T_place.copy()
        if sliding:
            # come down beside the neighbour and a little high, slide in, then lower the last bit:
            # nothing is dragged along if the block is a millimetre or two off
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
        detail = ""
        if release_gap:
            detail = (f"  guarded contact search centre {1000 * release_gap:+.1f} mm from the measured bearing" if guard else
                      f"  open-loop release standoff {1000 * (mo['place_drop'] + release_gap):.1f} mm above the measured bearing")
        acts.append(Action("note", text="place", detail=detail))
        with _stage("place"):
            path = P.plan_cartesian(w, q_hover, T_near, **dict(kw_place, held_clearance=0.0015))
        acts.append(Action("traj", self._traj(path, carry=True, label="lower")))
        # With a wrist force signal the block is not released at a computed height: it is lowered slowly
        # until the support is felt (searching +-place_search around the expected height), then let go.
        T_pre = T_set.copy()
        if guard and not sliding:
            T_pre[:3, 3] += up * (mo["place_search"] + max(release_gap, 0.))
        with _stage("place"):
            path = P.plan_cartesian(w, path[-1], T_pre, **kw_place)
        tr = self._traj(path, fine=True, label="set down")
        contact_z = float(T_place[2, 3] - mo["place_drop"] + (release_gap if guard else 0.))
        acts.append(Action("touch", tr, force=mo["place_force_fast"], on_hit="hold", z_ref=contact_z)
                    if guard else Action("traj", tr))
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
            # Permit the held block to contact its designated support. Keep ordinary
            # arm, fingertip and neighbour clearance. A flat grasp near a tabletop may
            # leave less room for probing than the configured wrist search.
            search_limits = dict(kw_place, soft_clearance=0.,
                                 held_support_penetration=0.0015 + mo["place_search"] + max(0., -release_gap))
            # A negative user trim may put the search centre itself below a safe
            # fingertip pose. Shorten the search as far as the untrimmed support.
            shallowest = min(release_gap, 0.)
            samples = 1 + int(np.ceil((mo["place_search"] - shallowest) / 0.001))
            for depth in np.linspace(mo["place_search"], shallowest, samples):
                T_low = T_place.copy()
                T_low[2, 3] = contact_z - depth
                try:
                    search = P.plan_cartesian(w, q_above, T_low, step=0.001, **search_limits)
                    break
                except P.PlanError:
                    if depth == shallowest:
                        raise
            acts.append(Action("touch", self._traj(search, tcp_v=mo["touch_speed"], label="touch down"), force=mo["place_force"],
                               alt=lower, z_ref=contact_z, backoff=mo.get("place_backoff", 0.0007),
                               checks=search_limits, world_state=self._snapshot(), search_depth=float(depth),
                               miss=f"no confirmed support contact at the collision-checked search limit "
                                    f"({-depth * 1000:+.1f} mm from the search centre); release withheld; "
                                    "check touch-off and build surface"))
        elif lower is not None:
            acts.append(Action("traj", lower))
        q = path[-1]
        w.detach(T_target)
        # --- retreat along the tool axis with the jaws fully open
        # ... far enough that the next free-space move starts with its full clearance over the structure
        tip = T_place[2, 3] - self.z_table(T_target[:2, 3])
        minimum_rise = max(mo["lift"], 0.06)
        if T_place[2, 2] < -0.995:
            minimum_rise = min(minimum_rise, mo["pregrasp_up"])
        rise = max(minimum_rise, self._scene_top() + mo["clearance"] + 0.012 - tip)
        T_out = T_place.copy()
        axial_exit = rise / max(-T_place[2, 2], 0.5)
        # The open jaws are clear of the part after one fingertip length. For an
        # almost horizontal wrist, continuing axially can run out of workspace.
        T_out[:3, 3] -= T_place[:3, 2] * (min(axial_exit, 0.047) if angled else axial_exit)
        kw_out = dict(opening=self.open_w, ignore=(i,), soft=supports + (("table",) if on_table else ()),
                      soft_clearance=0.0008, finger_clearance=pfc, clearance=0.003)
        acts.append(Action("grip", closed=False, z_ref=float(T_place[2, 3]), grip_width=grasp.width, release_site=release_site,
                           checks=dict(kw_out)))
        with _stage("retreat"):
            for gap in np.arange(grasp.width, self.open_w, 0.004):
                collision = w.violation(q, **dict(kw_out, opening=gap))
                if collision:
                    raise P.PlanError(f"opening the fingers: {collision}")
            if angled:
                kw_out["ignore"] = ()  # protect the freshly released block on the angled exit
            path = P.plan_cartesian(w, q, T_out, **kw_out)
            if angled and T_out[2, 3] < T_place[2, 3] + rise:
                T_up = T_out.copy()
                T_up[2, 3] = T_place[2, 3] + rise
                path += P.plan_cartesian(w, path[-1], T_up, **kw_out)[1:]
        retreat_speed = self._close_motion_speed(path, self.open_w)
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

    def _reserved_top_stock(self, step: A.Step, source: str, candidates: list[SupplyBlock]) -> set[int]:
        """Prefer to turn other stock when a later upright placement may need the last top-down pick."""
        needed = self._future_orients[step.kind, "upright"]
        if source != "upright" or step.orient == "upright" or not needed or len(candidates) < 2:
            return set()
        top_grasps = G.grasps_for_target(self.cfg.for_kind(step.kind), "upright")
        reachable = set()
        for sb in candidates:
            if any(G.pick_ok(sb.T, gr) and self.world.ik(sb.T @ gr.T_block_tcp) for gr in top_grasps):
                reachable.add(sb.idx)
                if len(reachable) > needed:
                    return set()
        return reachable

    def _place_options(self, step: A.Step, supply_orient: str | None = None, *,
                       angled_upright: bool = False) -> list[tuple[G.Grasp, np.ndarray, float]]:
        """(grasp, place pose raised by the release height, finger clearance class) candidates."""
        out = []
        choices = step.options
        if angled_upright:
            choices = [(gr, T, 0.003) for gr in G.angled_upright_grasps(self.cfg.for_kind(step.kind))
                       for T in G.place_poses(step.T_target, gr)]
        elif step.orient == "side" and supply_orient == "side":
            # Re-grasp a side block from above (a side grasp of an upright block cannot lift it).
            choices = [(gr, T, 0.003) for gr in G.edge_grasps(self.cfg.for_kind(step.kind))
                       for T in G.place_poses(step.T_target, gr)]
        elif supply_orient is not None and supply_orient != step.orient and (supply_orient, step.orient) != ("upright", "side"):
            # On a stack the low pad corner must also clear the wrist's support
            # search. Keep the original contact options if a centred grip won't fit.
            pad_clearance = self.mo["place_search"] + 0.0008 if step.supports and self._guard() else 0.0027
            choices = [(gr, T, 0.003) for gr in G.turning_grasps(self.cfg.for_kind(step.kind), supply_orient,
                                                                  step.orient, flat_pad_clearance=pad_clearance)
                       for T in G.place_poses(step.T_target, gr)]
        # A low flat pinch can run the fingertips into a bearing before the held
        # beam builds enough wrist force. Move both rigid grasp transforms up
        # the same faces, keeping at least two thirds of their height engaged.
        lift = 0.003
        tip = self.mo["flat_tip_clearance"]
        higher = []
        try_higher = (step.orient == "flat" and step.supports and self._guard()
                      and tip + lift <= self.cfg.dims_for(step.kind)[2] / 3
                      and tip < self.mo["place_search"] - self.cfg.release_trim_mm["stack"] * 0.001)
        for gr, T, fc in choices:
            if supply_orient is not None and gr.kind == "turn" and gr.params["source"] != supply_orient:
                continue
            Tp = T.copy()
            Tp[2, 3] += self.mo["place_drop"]
            out.append((gr, Tp, fc))
            if try_higher and gr.kind == "flat":
                pick, place = gr.T_block_tcp.copy(), Tp.copy()
                pick[:3, 3] -= lift * pick[:3, 2]
                place[:3, 3] -= lift * place[:3, 2]
                higher.append((replace(gr, T_block_tcp=pick, params={**gr.params, "tip_lift": lift}), place, fc))
        out = higher + out  # Keep the original pinches if the raised ones cannot complete the whole cycle.
        # Turning grasps are generated here, after the design planner. Test their release
        # against the built structure once before searching every supply block and IK branch.
        slots = list(self.slot_of.values())
        uncertain = any(self.world.block_kinds[i] is None for i in slots)
        has_turn = any(gr.kind in ("turn", "angled_upright") for gr, _, _ in out)
        if slots and (uncertain or has_turn) and not any(key[0] == step.block for key in self.release_bias):
            self.gw.set_blocks([self.world.block_T[i] for i in slots],
                               dims=[self.world.block_dims(i) for i in slots])
            supports = tuple(self.slot_of[i] for i in step.supports)
            soft = tuple(slots.index(i) for i in supports)
            sliding = step.slide is not None and np.linalg.norm(step.slide) > 0.5
            _, shift, _ = self._release_geometry(step.T_target, self.cfg.dims_for(step.kind), supports, sliding,
                                                  self.touch_shift(step), self._guard(), step.block)
            def viable(option):
                gr, destination, _ = option
                if not uncertain and gr.kind not in ("turn", "angled_upright"):
                    return True
                release = destination.copy()
                release[:3, 3] += shift
                # Every successful cycle opens at release, then retreats at least 25 mm axially.
                for distance in (0.0, 0.012, 0.025):
                    at = release.copy()
                    at[:3, 3] -= distance * release[:3, 2]
                    if self.gw.violation(at, self.open_w, clearance=0, finger_clearance=0,
                                         table_clearance=0, soft=soft):
                        return False
                return True
            out = [option for option in out if viable(option)]
        return out

    def _turn_options(self, sb, opts, q0):
        """Among equivalent contacts, try the shortest wrist travel to the pick and on to placement."""
        def contact(option):
            gr, _, clearance = option
            return (clearance, gr.kind, gr.tilt, tuple(abs(gr.T_block_tcp[:3, 3])))

        for _, group in groupby(opts, key=contact):
            ranked = []
            for gr, dest, clearance in group:
                if not G.pick_ok(sb.T, gr):
                    continue
                picks = self.world.ik(sb.T @ gr.T_block_tcp, seed=q0)
                places = self.world.ik(dest, seed=picks[0]) if picks else []
                cost = (np.max(abs(picks[0] - q0) / self.vmax) + np.max(abs(places[0] - picks[0]) / self.vmax)
                        if places else np.inf)
                ranked.append((cost, (gr, dest, clearance)))
            yield from (option for _, option in sorted(ranked, key=lambda item: item[0]))

    def _supply_pick_ik(self, sb: SupplyBlock, gr: G.Grasp, q0, finger_clearance):
        return self._ik_free(sb.T @ gr.T_block_tcp, q0, opening=self.open_w, ignore=(sb.idx,),
                             clearance=0.003, finger_clearance=finger_clearance, soft=("table",))

    def _pick_cycle(self, step, sb, q0, supports, disp, levels, first, options, before):
        """Choose a complete cycle before moving. For a guarded turn on a bearing, prefer room to feel contact."""
        def plan(option):
            grasp, place, fc = option
            actions, _ = self.plan_cycle(q0, sb, grasp, place, step.T_target, supports, not supports,
                                         step.slide, fc, disp, levels, release_site=step.block)
            return actions

        actions = plan(first)
        if not supports or first[0].kind not in ("turn", "angled_upright"):
            return first[0], first[1], actions
        depth = next((a.search_depth for a in actions if a.search_depth is not None), None)
        if depth is None or depth >= .0005:
            return first[0], first[1], actions
        # Each trial uses the same stock, observed scene, joints and clearance levels.
        # Keep the original checked cycle and all of its post-planning state as a fallback.
        fallback_world = self._snapshot()
        fallback_fc, fallback_bias = self._pick_fc, self._bias_used.copy()
        deadline = time.monotonic() + 1.5
        for candidate in islice(options, 16):
            if time.monotonic() >= deadline:
                break
            self._restore(before)
            self.bk.check_stop()
            try:
                trial = plan(candidate)
            except P.PlanError:
                continue
            travel = next((a.search_depth for a in trial if a.search_depth is not None), None)
            if travel is not None and travel >= .0005:
                self.log(f"  block #{step.block}: alternate grasp allows {1000 * travel:.1f} mm "
                         "of guarded travel below the search centre")
                return candidate[0], candidate[1], trial
        self._restore(fallback_world)
        self._pick_fc, self._bias_used = fallback_fc, fallback_bias
        return first[0], first[1], actions

    def _run_stock_actions(self, actions, sb, before):
        """Restore the scene for re-observation after a failed pick and remember which stock missed."""
        already_handled = self._manipulated_this_attempt
        self.opening = self.open_w
        try:
            self.run_actions(actions)
        except (TaskError, P.PlanError) as exc:
            self._restore(before)
            if isinstance(exc, P.PlanError):
                raise RobotError(f"stock motion interrupted by a trajectory check: {exc}") from exc
            if isinstance(exc, LostOnCarry):
                exc.source = sb
            if isinstance(exc, EmptyPick) and exc.exit_pose is not None:
                self._check_recovery_hand()
                target, limits = exc.exit_pose
                try:
                    path = P.plan_cartesian(self.world, self.q(), target, step=.002, **limits)
                    retreat = self._traj(path, fine=True, label="retreat from empty pick")
                    self.run_actions([Action("traj", retreat)])
                except P.PlanError as e:
                    raise RobotError(f"could not retreat safely from the empty pick: {e}") from e
                if _inside(self.cfg.supply_polygon(), sb.T[:2, 3]):
                    sb.failed += 1
                    sb.refined = False
                    self.log(f"  empty pick at supply #{sb.idx}; preferring another measured {sb.kind} block")
                    if not already_handled:
                        exc.supply_slot = sb.idx
            raise

    def do_pick_place(self, step: A.Step, sb_filter: str, label: str, source_slot: int | None = None, *,
                      angled_upright: bool = False) -> SupplyBlock:
        """Find a feasible (supply block, grasp, place pose), take a close-up look at that block, plan
        again with the refined pose and execute the whole cycle."""
        fails = _Failures()
        try:
            return self._pick_place_search(step, sb_filter, label, source_slot, angled_upright, fails)
        except PlanBudget as e:
            raise _with_reasons(e, fails) from None

    def _pick_place_search(self, step, sb_filter, label, source_slot, angled_upright, fails: _Failures) -> SupplyBlock:
        supports = tuple(self.slot_of[s] for s in step.supports)
        opts = self._place_options(step, sb_filter, angled_upright=angled_upright)
        if not opts:
            raise NoPickPlan(f"no collision-free {sb_filter} release for block {step.block}")
        disp = self.touch_shift(step)
        last = f"no {sb_filter} grasp fits the observed resting pose"
        missed = set()
        for _ in range(len(self.supply) + 1):
            cands = [s for s in self.supply if not s.used and s.orient == sb_filter and s.kind == step.kind
                     and s.idx not in missed and (source_slot is None or s.idx == source_slot)]
            if not cands:
                if missed:
                    slots = ", ".join(f"#{i}" for i in sorted(missed))
                    raise NoPickPlan(f"close-up could not confirm {sb_filter} {step.kind} supply {slots}")
                raise NoPickPlan(f"no confirmed {step.kind} {sb_filter} block available for block {step.block}")
            bpoly = self.cfg.build_polygon(0.03)
            stray = {s.idx for s in cands if _inside(bpoly, s.T[:2, 3])}        # standing in the build area: use it first
            # Clear the more crowded upright stock first. This preserves open approaches for the
            # sideways wrist later; used/failed candidates and displaced blocks take priority.
            reserved_top = self._reserved_top_stock(step, sb_filter, cands)
            cands.sort(key=lambda s: (s.idx not in stray, s.failed, s.idx not in self._side_ok if step.orient == "side" else self._keep(s),
                                      s.idx in reserved_top, not s.refined, self._isolation(s)))
            q0 = self.q()
            t0 = time.time()
            look_at = None
            # first pass: only picks that keep the fingers well away from the neighbours in the supply area
            passes = [(True, (0.006,)), (True, (0.003, 0.0015))]
            if any(key[0] == step.block for key in self.release_bias):
                passes += [(False, (0.006, 0.003, 0.0015))]          # last resort: without the release compensation
            for self._bias_on, levels in passes:
                for sb in cands:
                    options = opts
                    if opts[0][0].kind in ("turn", "angled_upright") and not self._closeup_first(sb):
                        options = self._turn_options(sb, opts, q0)
                    options = iter(options)
                    for option in options:
                        self._plan_tick()
                        gr, T_place, fc = option
                        if self._closeup_first(sb):
                            # Only pre-screen the pick. The complete collision-checked cycle needs the fresh pose.
                            if not G.pick_ok(sb.T, gr):
                                continue
                            try:
                                self._supply_pick_ik(sb, gr, q0, min(levels))
                            except P.PlanError as e:
                                last = f"supply #{sb.idx} pick: {e}"
                                fails.add(sb.idx, f"pick: {e}")
                                continue
                            look_at = sb
                            break
                        snap = self._snapshot()
                        try:
                            gr, T_place, acts = self._pick_cycle(step, sb, q0, supports, disp, levels, option, options, snap)
                        except P.PlanError as e:
                            if "resting pose" not in str(e):
                                last = f"supply #{sb.idx}: {e}"
                                fails.add(sb.idx, e)
                            self._restore(snap)
                            continue
                        tight = self._pick_fc < 0.006
                        self.log(f"  plan: supply #{sb.idx} with grasp '{gr.kind}'"
                                 + (f" tilt {gr.params['tilt_deg']:.0f} deg" if gr.kind == "side" else "")
                                 + (f" (fingertips raised {1000 * gr.params['tip_lift']:.0f} mm for support search)"
                                    if "tip_lift" in gr.params else "")
                                 + (" (tight between its neighbours)" if tight else "")
                                 + f" ({(time.time() - t0) * 1000:.0f} ms)")
                        if np.linalg.norm(self._bias_used) > 0.0001:
                            self.log(f"  retry block #{step.block}: command XY correction "
                                     f"{np.round(-1000 * self._bias_used, 1).tolist()} mm in base coordinates")
                        self._run_stock_actions(acts, sb, snap)
                        self._last_place = {"source_pose": sb.T.copy(), "R": T_place[:3, :3].copy(),
                                            "bias": self._bias_used.copy(),
                                            "key": (step.block, sb.kind, gr.release_family),
                                            "learn": self.mo.get("learn_release", True) and not np.linalg.norm(step.slide) > 0.5}
                        sb.used = True
                        sb.orient = step.orient
                        sb.support_slots = ()
                        sb.T = step.T_target.copy()
                        sb.T[:3, 3] += disp
                        dz_support = self._support_height_adjustment(supports)
                        sb.T[2, 3] += dz_support
                        if abs(dz_support) > 0.0005:
                            self.log(f"  block #{step.block}: measured support group {step.supports}, "
                                     f"release height adjustment {dz_support * 1000:+.1f} mm")
                        self.slot_of[step.block] = sb.idx
                        self.shift[step.block] = sb.T[:3, 3] - step.T_target[:3, 3]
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
                fails.add(look_at.idx, "close-up could not confirm it")
        raise NoPickPlan(f"no feasible pick-and-place for block {step.block} ({label}): {fails.summary() or last}")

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
        # Sample individual destinations. A push needs one clear landing
        # direction, and a pure re-grasp only needs room around the block.
        inset = self.cfg.supply_polygon(-0.044)
        ex, ey = inset[1] - inset[0], inset[3] - inset[0]
        if ex @ u <= 0 or ey @ v <= 0:
            return
        sites = [inset[0] + a * ex + b * ey for a in np.linspace(0, 1, 7) for b in np.linspace(0, 1, 8)]
        # Prefer the nearer side of the tray for wrist turns close to the arm's reach limit.
        for pt in sorted(sites, key=np.linalg.norm):
            yield pt, u, v

    def _staging_cloud(self, xy):
        try:
            frame, Tbc = self.look(xy, self.cfg["workspace"]["observe_height"], None, "inspect staging area")
        except (TaskError, P.PlanError):
            return np.empty((0, 3))
        cloud, _ = pc.deproject(frame.depth, frame.K)
        return cloud @ Tbc[:3, :3].T + Tbc[:3, 3]

    def _staging_bounds(self, kind, knock):
        gr = self.cfg["gripper"]
        L, W, T = self.cfg.dims_for(kind)
        half = max(self.open_w / 2 + gr["finger_thickness"], W / 2, gr["finger_width"] / 2) + .010
        if not knock:
            # The block and open gripper may turn anywhere within this square.
            half = max(half, np.hypot(L, W) / 2 + .010)
            return half, half, half
        back = max(.052, T / 2 + self.mo["push_standoff"] + 2 * gr["finger_thickness"] + self.closed_w + .010)
        return half, back, max(.076, T / 2 + L + .018)

    def _staging_surface(self, xy, across, directions, *, cloud=None, bounds=None):
        """Confirm continuous, level table in each proposed working corridor using local RGB-D."""
        if cloud is None:
            cloud = self._staging_cloud(xy)
        # One fresh view can certify several nearby patches before any block moves.
        width, back, front = bounds or self._staging_bounds(self.cfg.default_kind, True)
        radius = np.hypot(width, max(back, front))
        points = cloud[(abs(cloud[:, 0] - xy[0]) <= radius) & (abs(cloud[:, 1] - xy[1]) <= radius)]
        plane = self.plane_at(xy)
        offset = points[:, :2] - xy
        lateral = offset @ across
        clear = []
        for d in directions:
            along = offset @ d
            region = (abs(lateral) < width) & (along > -back) & (along < front)
            heights = plane.height(points[region])
            # Reject raised objects and gaps in depth coverage, including table edges.
            if len(heights) < 100:
                continue
            args = dict(bins=(12, 18), range=((-width, width), (-back, front)))
            samples = np.histogram2d(lateral[region], along[region], **args)[0]
            near = abs(heights) < 0.006
            coverage = np.histogram2d(lateral[region][near], along[region][near], **args)[0]
            if np.all(coverage >= 3) and np.all(coverage >= 0.80 * samples):
                clear.append(d)
        return clear

    def _observed_staging_sites(self, kind, knock, *, allow_turn=False):
        """Certify turn clearance and push directions independently with up to three wrist views."""
        bounds = self._staging_bounds(kind, knock)
        turn_bounds = self._staging_bounds(kind, False) if allow_turn and knock else None
        supply = self.cfg.supply_polygon()
        build = self.cfg.build_polygon()  # the working rectangle already includes finger clearance
        build_axes = np.diff(build[:3], axis=0)

        def fits(xy, across, d, size, inside_supply):
            width, back, front = size
            rect = xy + np.array([width * across - back * d, -width * across - back * d,
                                  -width * across + front * d, width * across + front * d])
            if inside_supply and not all(_inside(supply, pt) for pt in rect):
                return False
            # Separating axes of the two rectangles. Reserve the entire footprint from the build area.
            axes = np.array([across, d, *build_axes]).T
            rp, bp = rect @ axes, build @ axes
            if not np.any((rp.max(0) < bp.min(0)) | (bp.max(0) < rp.min(0))):
                return False
            for slot, pose in self.world.block_T.items():
                delta = (pose[:2, 3] - xy) @ axes[:, :2]
                half = self.world.block_dims(slot) @ abs(pose[:2, :3].T @ axes[:, :2]) / 2
                if abs(delta[0]) <= width + half[0] and -back - half[1] <= delta[1] <= front + half[1]:
                    return False
            return True

        candidates = []
        for xy, u, v in self._staging_sites():
            inside_supply = _inside(supply, xy)
            for across, along in ((u, v), (v, -u)):
                dirs = [d for d in ((along, -along) if knock else (along,))
                        if fits(xy, across, d, bounds, inside_supply)]
                turn = turn_bounds and fits(xy, across, along, turn_bounds, inside_supply)
                if dirs or turn:
                    candidates.append((xy, across, dirs, along if turn else None))
        tried = set()
        origins = []
        plans = 0
        for _ in range(3):
            pending = [i for i in range(len(candidates)) if i not in tried]
            if not pending:
                return
            # After a failed view use a genuinely different position, including
            # patches that were outside the previous wrist field of view.
            if origins:
                distances = [min(np.linalg.norm(candidates[i][0] - p) for p in origins) for i in pending]
                index = int(np.argmax(distances))
                if distances[index] < .035:
                    return
                first = pending[index]
            else:
                first = pending[0]
            origin = candidates[first][0]
            origins.append(origin)
            cloud = self._staging_cloud(origin)
            for i in pending:
                xy, across, dirs, turn_axis = candidates[i]
                clear = self._staging_surface(xy, across, dirs, cloud=cloud, bounds=bounds) if dirs else []
                turn_clear = (bool(clear) if not knock else turn_axis is not None and bool(
                    self._staging_surface(xy, across, (turn_axis,), cloud=cloud, bounds=turn_bounds)))
                if clear or turn_clear:
                    tried.add(i)
                    yield xy, across, clear if knock else [], turn_clear
                    plans += 1
                    if plans >= 12:
                        return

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
        roi = np.array([c + v for v in ((-0.085, -0.085), (0.085, -0.085), (0.085, 0.085), (-0.085, 0.085))])
        known = [o.T[:2, 3] for o in self.supply if o is not sb and not o.used]
        known.extend(self.world.block_T[i][:2, 3] for i in self._unidentified)
        offset = T_pred[:2, 3] - origin_xy
        across = np.array([-offset[1], offset[0]]) / max(np.linalg.norm(offset), 1.e-9)
        prior = None
        first_view = None
        for look_xy, height in ((c, .32), (c + .035 * across, .35)):
            try:
                frame, Tbc = self.look(look_xy, height, None, "re-detect")
            except (TaskError, P.PlanError):
                continue
            if first_view is not None and not _distinct_wrist_view(first_view, (frame, Tbc), lateral=True):
                continue
            first_view = (frame, Tbc)
            dets, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=roi, colour_edges=True)
            self.bk.show_debug(dbg, 2.0)
            self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
            candidates = [d for d in dets if d.kind == sb.kind
                          and (np.linalg.norm(d.xy - T_pred[:2, 3]) < .060 or
                               (d.orient != "flat" and np.linalg.norm(d.xy - origin_xy) < .060))
                          and all(np.linalg.norm(d.xy - k) >= .012 for k in known)]
            if len(candidates) != 1:
                continue
            dt = candidates[0]
            if prior is None:
                if dt.outline_source != "depth":
                    prior = dt
                    continue
            else:
                if (prior.orient != dt.orient or np.linalg.norm(dt.xy - prior.xy) > .006
                        or abs(g.wrap_pi(2 * (dt.yaw - prior.yaw))) > np.radians(22)):
                    continue
            sb.orient, sb.T, sb.refined = dt.orient, dt.T, dt.orient == "flat"
            self.world.set_block(sb.idx, dt.T)
            if sb.refined:
                self.log(f"  block landed {np.linalg.norm(dt.xy - T_pred[:2, 3]) * 1000:.0f} mm from the prediction")
            return sb.refined
        raise TaskError("could not confirm the block after knock-down from two wrist positions")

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
            last = "no collision-free landing re-grasp and placement"
            for gr, T_place, fc in self._place_options(step):
                s2 = self._snapshot()
                try:
                    self.plan_cycle(acts[-2].traj.q[-1], ghost, gr, T_place, step.T_target, supports, on_table,
                                    step.slide, fc, self.touch_shift(step), release_site=step.block)
                    break
                except P.PlanError as e:
                    if "resting pose" not in str(e):
                        last = str(e)
                finally:
                    self._restore(s2)
            else:
                raise P.PlanError(f"re-grasp after landing: {last}")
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

    def _stage(self, step: A.Step, source: str = "upright",
               stage_orient: str = "upright") -> tuple[SupplyBlock, np.ndarray | None]:
        """Set a block onto a known, empty patch in a pose permitting the next pick or knock-down."""
        self._plan_tick()
        sources = [b for b in self.supply if not b.used and b.orient == source and b.kind == step.kind]
        if not sources:
            raise NoPickPlan(f"no {source} {step.kind} block left to stage")
        if stage_orient == step.orient and not self._place_options(step, stage_orient):
            raise NoPickPlan("the measured obstacles obstruct opening the staged block's gripper at the target")
        material = self.cfg.for_kind(step.kind)
        grasps = (G.grasps_for_target(material, stage_orient, source) if source == stage_orient or (source, stage_orient) == ("upright", "side")
                  else G.turning_grasps(material, source, stage_orient))
        if source == stage_orient == "upright" and "angled" in self._routes():
            grasps.extend(G.angled_upright_grasps(material))
        q = self.q()
        missed = {b.idx for b in sources if not any(G.pick_ok(b.T, gr) and self.world.ik(b.T @ gr.T_block_tcp, seed=q)
                                                    for gr in grasps)}
        if len(missed) == len(sources):
            reasons = {}
            for sb in sources:
                reason = ("pick pose out of reach" if any(G.pick_ok(sb.T, gr) for gr in grasps)
                          else "no staging grasp fits the observed resting pose")
                reasons.setdefault(reason, []).append(f"#{sb.idx} ({sb.T[0, 3]:.3f}, {sb.T[1, 3]:.3f})")
            details = " | ".join(f"{reason}: {', '.join(locations)}" for reason, locations in reasons.items())
            raise NoPickPlan(f"cannot pick confirmed {source} {step.kind} stock for staging "
                             f"(supply ID and base XY in metres). {details}")
        last = ("no observed patch with room for the gripper and block. Leave a visible empty patch "
                "in the supply area or in the strip between the supply and build areas.")
        examples = {}
        fails = _Failures()
        knock = stage_orient == "upright" and step.orient == "flat"
        try:
            for xy, heading, dirs, turn_clear in self._observed_staging_sites(step.kind, knock, allow_turn=source != "upright"):
                try:
                    return self._stage_at(step, xy, heading, dirs, turn_clear, sources, grasps, stage_orient, missed,
                                          examples, fails)
                except P.PlanError as e:
                    last = str(e)
                    if len(missed) == len(sources):
                        break
        except PlanBudget as e:
            raise _with_reasons(e, fails) from None
        per_candidate = fails.summary()
        raise NoPickPlan(_route_summary(examples, last) + (f" [last per candidate: {per_candidate}]" if per_candidate else ""))

    def _stage_at(self, step: A.Step, xy, u, dirs, turn_clear, sources, grasps, stage_orient, missed,
                  examples: dict[str, str], fails: _Failures | None = None) -> tuple[SupplyBlock, np.ndarray | None]:
        fails = _Failures() if fails is None else fails
        source = sources[0].orient
        plane = self.plane_at(xy)
        T_stage = g.block_pose_on(plane.frame(xy, float(np.arctan2(u[1], u[0]))), stage_orient, self.cfg.dims_for(step.kind))
        last = f"no feasible {source} pick to the staging area"
        for _ in range(len(sources) + 1):
            cands = [s for s in sources if s.idx not in missed]
            cands.sort(key=lambda s: (s.failed, self._keep(s), not s.refined, self._isolation(s)))
            q0 = self.q()
            look_at = None
            for sb in cands:
                for gr in grasps:
                    if not G.pick_ok(sb.T, gr):
                        continue
                    for T_place in G.place_poses(T_stage, gr):
                        self._plan_tick()
                        Tp = T_place.copy()
                        Tp[2, 3] += self.mo["place_drop"]
                        snap = self._snapshot()
                        leg = "supply to staging patch"
                        try:
                            acts, q_end = self.plan_cycle(q0, sb, gr, Tp, T_stage, (), True)
                            ghost = SupplyBlock(sb.idx, stage_orient, T_stage, kind=sb.kind)
                            leg = "staging patch to target"
                            ok_dir = self._staged_followup(step, ghost, q_end, dirs, turn_clear=turn_clear)
                        except P.PlanError as e:
                            if "resting pose" not in str(e):
                                last = str(e)
                                examples.setdefault(leg, f"supply #{sb.idx}, patch XY ({xy[0]:.3f}, {xy[1]:.3f}) m: {e}")
                                fails.add(sb.idx, f"{leg}: {e}")
                            self._restore(snap)
                            continue
                        if self._closeup_first(sb):
                            self._restore(snap)
                            look_at = sb
                            break
                        self.log(f"  staging supply #{sb.idx} {source} -> {stage_orient} for {step.orient} placement")
                        self._run_stock_actions(acts, sb, snap)
                        sb.orient, sb.T, sb.refined, sb.support_slots = stage_orient, T_stage, False, ()
                        if not self.refine(sb):
                            raise TaskError(f"could not confirm the staged {stage_orient} block with RGB-D")
                        if ok_dir is not None and step.orient == "flat" and stage_orient == "upright":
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
                last = f"could not confirm the {source} {step.kind} staging pick in a close view"
                examples.setdefault("staging close-up", f"supply #{look_at.idx}: {last}")
                fails.add(look_at.idx, "staging close-up: could not confirm it")
        raise P.PlanError(last)

    def _staged_followup(self, step, ghost, q_end, dirs, turn_clear):
        """Preflight the next operation. A direction is returned only for a required knock-down."""
        examples = {}
        can_knock = step.orient == "flat" and ghost.orient == "upright"
        if turn_clear:
            supports = tuple(self.slot_of[s] for s in step.supports)
            for gr, T_place, fc in self._place_options(step, ghost.orient):
                if not G.pick_ok(ghost.T, gr):
                    continue
                snap = self._snapshot()
                try:
                    self.plan_cycle(q_end, ghost, gr, T_place, step.T_target, supports, not supports,
                                    step.slide, fc, self.touch_shift(step), release_site=step.block)
                    return None
                except P.PlanError as e:
                    examples.setdefault("re-grasp at patch", str(e))
                finally:
                    self._restore(snap)
        if can_knock:
            for d in dirs:
                try:
                    self._knock(step, ghost, d, q0=q_end, execute=False)
                    return d
                except P.PlanError as e:
                    examples.setdefault("knock-down at patch", str(e))
        raise P.PlanError(_route_summary(examples, "no collision-free re-grasp from this heading"))

    def _plan_supply_knock(self, step, sb, mid):
        axis = sb.T[:2, 2] / max(np.linalg.norm(sb.T[:2, 2]), 1.e-9)
        last = "no free space around the supply blocks to knock one over"
        for d in sorted((axis, -axis), key=lambda d: -float(d @ (mid - sb.T[:2, 3]))):
            if self._corridor_clear(sb.T[:2, 3], d, skip=sb.idx, kind=sb.kind):
                try:
                    return d, self._knock(step, sb, d, execute=False)
                except P.PlanError as exc:
                    last = str(exc)
        raise P.PlanError(last)

    def do_flat(self, step: A.Step) -> SupplyBlock:
        """Flat target.  Preference: a block that already lies flat -> knock one over where it stands
        (only if there is generous room) -> carry one to the staging spot and knock it over there."""
        problems = {}
        tally = _Failures()
        try:
            return self._produce_flat(step, problems, tally)
        except PlanBudget as e:
            so_far = _route_summary(problems, "")
            raise PlanBudget(f"{_with_reasons(e, tally)}" + (f" | {_clip(so_far, 600)}" if so_far else "")) from None

    def _produce_flat(self, step: A.Step, problems: dict[str, str], tally: _Failures) -> SupplyBlock:
        mode = self.mo.get("knock_mode", "auto")
        per_route: dict[str, _Failures] = {}

        def reject(route, slot, reason):
            """Every candidate keeps its own reason; the route reports all of them."""
            per_route.setdefault(route, _Failures()).add(slot, reason)
            tally.add(slot, f"{route}: {reason}")
            problems[route] = per_route[route].summary()

        if any(s.orient == "flat" and s.kind == step.kind and not s.used for s in self.supply):
            try:
                return self.do_pick_place(step, "flat", "flat block")
            except NoPickPlan as e:
                problems.setdefault("pick flat stock", str(e))
                self.log(f"  the flat block on the table is not usable ({e})")
        moved_stock = False
        missed = set()
        for attempt in range(4):
            self._plan_tick()
            sb, d, planned = None, None, None
            if mode in ("auto", "inplace"):
                cands = [s for s in self.supply if not s.used and s.orient == "upright" and s.kind == step.kind
                         and s.idx not in missed]
                cands.sort(key=lambda s: (s.failed, self._keep(s), -self._isolation(s)))
                mid = np.array(self.cfg["workspace"]["supply"]["center"])
                for c in cands:
                    self._plan_tick()
                    try:
                        heading, trial = self._plan_supply_knock(step, c, mid)
                        if self._closeup_first(c):
                            if not self.refine(c):
                                missed.add(c.idx)
                                reject("in-place knock-down", c.idx, "could not confirm it in a close-up")
                                continue
                            # The closer observation can change both the push axis
                            # and robot joints. Recheck the corridor and entire plan.
                            heading, trial = self._plan_supply_knock(step, c, mid)
                    except P.PlanError as e:
                        reject("in-place knock-down", c.idx, e)
                        continue
                    sb, d, planned = c, heading, trial
                    break
            if sb is None and mode in ("auto", "staging"):
                try:
                    sb, d = self._stage(step)
                    moved_stock = True
                except NoPickPlan as e:
                    problems.setdefault("stage for knock-down", str(e))
            if sb is None:
                break
            self.log(f"  knocking supply #{sb.idx} over")
            try:
                if planned is None:
                    planned = self._knock(step, sb, d, execute=False)
                moved_stock = True
                landed_flat = self._execute_knock(sb, *planned)
            except P.PlanError as e:
                reject("knock-down", sb.idx, e)
                sb.failed += 1
                continue
            if not landed_flat:
                sb.failed += 1
                reject("landing", sb.idx, "did not fall flat")
                self.log("  the block did not fall flat - trying again")
                continue
            try:
                return self.do_pick_place(step, "flat", "after knock-down", source_slot=sb.idx)
            except NoPickPlan as e:
                reject("pick after knock-down", sb.idx, e)
                sb.failed += 1
                self.log(f"  could not pick the knocked-down block ({e}) - trying another one")
        error = TaskError if moved_stock else NoPickPlan
        raise error(f"cannot produce a flat block for block {step.block}: "
                    + _route_summary(problems, "no upright block left in the supply area"))

    def _fail(self, msg: str):
        raise TaskError(msg)

    # ------------------------------------------------------------------ checking a placement, putting things right
    def _free_slot(self) -> int | None:
        taken = {s_.idx for s_ in self.supply} | set(self.world.block_T)
        slot = next((k for k in range(self.world.n_blocks) if k not in taken), None)
        self._origin.pop(slot, None)                # an empty slot has no observation behind it
        return slot

    def _check_view(self, boxes, target, height):
        """Nearest close view that contains all placed footprints, with bare table around them."""
        ws = self.cfg["workspace"]
        if self._camera_half_fov is None or not self.mo.get("compact_build_views", True):
            return ws["build"]["center"], height
        lows, highs = np.array(boxes, dtype=float).transpose(1, 0, 2) / 1000
        low, high = lows[:, :2].min(axis=0) - 0.03, highs[:, :2].max(axis=0) + 0.03
        ref = ws.get("corner_marker")
        if ref:
            local_tag = g.inv_T(np.asarray(ref["T_base_build"])) @ np.asarray(ref["T_base_tag"])
            # Include the quiet zone around the marker in the normal release inspection image.
            radius = ref["size_mm"] * 0.001 / np.sqrt(2) + 0.008
            low = np.minimum(low, local_tag[:2, 3] - radius)
            high = np.maximum(high, local_tag[:2, 3] + radius)
        top = highs[:, 2].max()
        depth = max(0.28, float(np.max((high - low) / (2 * self._camera_half_fov))))
        if depth + top >= height and (not ref or depth + top > height + 0.04):
            return ws["build"]["center"], height
        half = depth * self._camera_half_fov
        local = g.inv_T(self.T_base_build) @ np.array([*target[:3, 3], 1.0])
        centre = np.clip(local[:2], high - half, low + half)
        xy = (self.T_base_build @ np.array([*centre, 0, 1]))[:2]
        return xy, depth + top

    def _observe_release(self, frame, Tbc, boxes, idx, step, sb):
        res = pc.measure_structure(frame, Tbc, self.cfg, self.T_base_build, boxes, self.table_build)
        r = res["blocks"][idx]
        measured, orient = None, step.orient
        state = "unknown"
        d = None
        # The stock detector measures objects resting on the table. For a supported
        # block it is only meaningful when depth says the block may have fallen off.
        if not step.supports or (r["status"] == "missing" and r.get("above_support_fraction", 1) < 0.15):
            dets, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=self.cfg.build_polygon(0.04))
            self.bk.show_debug(dbg, 1.2)
            self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
            known = [s.T[:2, 3] for s in self.supply if s is not sb]
            candidates = [d for d in dets if d.kind == sb.kind and np.linalg.norm(d.xy - sb.T[:2, 3]) < 0.085
                          and not any(np.linalg.norm(d.xy - xy) < 0.012 for xy in known)]
            candidates.sort(key=lambda d: np.linalg.norm(d.xy - sb.T[:2, 3]))
            d = candidates[0] if candidates else None
            if len(candidates) > 1 and (np.linalg.norm(candidates[1].xy - sb.T[:2, 3])
                                         - np.linalg.norm(d.xy - sb.T[:2, 3])) < 0.005:
                d = None
        else:
            lo, hi = boxes[idx]
            top = np.array([[x, y, hi[2]] for x, y in ((lo[0], lo[1]), (hi[0], lo[1]),
                                                       (hi[0], hi[1]), (lo[0], hi[1]))]) / 1000
            corners = top @ self.T_base_build[:3, :3].T + self.T_base_build[:3, 3]
            dbg = pc.draw_polygon(frame.color.copy(), corners[:, :2], corners[:, 2], Tbc, frame.K,
                                  (120, 255, 140), label=f"target #{step.block}: {r['status']}")
            self.bk.show_debug(dbg, 1.2)
            self.emit(type="detect", image=dbg, detections=[], warnings=[])
        stock_dz_mm = None
        if not step.supports and d is not None:
            measured, orient = d.T.copy(), d.orient
            if orient == step.orient:
                # The detector seats its pose on this frame's own table fit. Keep the planned
                # height; XY and yaw are what this view measures.
                measured[2, 3] = sb.T[2, 3]
            # d.T uses the nominal dimensions even if the measured return is low.
            # Only d.height can corroborate a table block's actual height.
            lo, hi = boxes[idx]
            stock_dz_mm = d.height * 1000 - (hi[2] - lo[2])
            if orient == step.orient and "offset_mm" in r:
                # detect_blocks removes a 5 mm skirt around every taller detection, so a lower
                # block that touches one loses that end and its centre reads about 3 mm off. The
                # outline at the expected height is complete: take the horizontal position from it.
                offset = self.T_base_build[:3, :3] @ (np.r_[r["offset_mm"], 0.0] / 1000)
                measured[:2, 3] = step.T_target[:2, 3] + offset[:2]
        elif "offset_mm" in r:
            measured = step.T_target.copy()
            Rbb = self.T_base_build[:3, :3]
            delta = np.r_[r["offset_mm"], r.get("top_dz_mm", 0.0)] / 1000
            measured[:3, 3] += Rbb @ delta
            turn = Rbb @ g.rot_z(np.radians(r["yaw_error_deg"])) @ Rbb.T
            measured[:3, :3] = turn @ measured[:3, :3]
        elif r["status"] == "ok":
            state = "ok"  # Expected surface matches but its full outline isn't exposed.
        elif r["status"] == "missing" and r.get("above_support_fraction", 1) < 0.15:
            if d is not None:
                measured, orient, state = d.T.copy(), d.orient, "fallen"
            elif r.get("near", 1.0) < 0.4:
                state = "absent"
        if measured is not None and state != "fallen":
            if orient != step.orient:
                state = "fallen"
            elif r["status"] == "height" or (stock_dz_mm is not None and abs(stock_dz_mm) >= 5):
                # Use the same 5 mm acceptance band as measure_structure. Even a
                # partial upright face here is occupied and may have to carry a beam.
                state = "height"
                if stock_dz_mm is not None:
                    r.setdefault("top_dz_mm", float(stock_dz_mm))
            elif (r["status"] in ("ok", "shifted") or
                  (r["status"] in ("unknown", "missing") and not step.supports and d is not None
                   and d.outline_source == "depth")):
                # A scene-colour vote for a thickness can guide a supply close-up.
                # On an unverified build surface it needs another wrist view.
                exy = np.linalg.norm(measured[:2, 3] - step.T_target[:2, 3])
                da = self._release_yaw_difference(measured, step.T_target)
                state = "ok" if exy <= self.mo["check_tol"] and da <= self.mo["check_tol_deg"] else "shifted"
        return res, {"state": state, "camera": Tbc[:2, 3].copy(), "pose": measured, "orient": orient,
                     "surface": r, "frame": frame, "Tbc": Tbc}

    @staticmethod
    def _release_yaw_difference(T1, T2):
        _, a, _ = g.classify_block_R(T1[:3, :3])
        _, b, _ = g.classify_block_R(T2[:3, :3])
        return float(np.degrees(abs(g.wrap_pi(2 * (a - b))) / 2))

    def _agree_release(self, a, b):
        if a["state"] != b["state"] or a["state"] == "unknown" or np.linalg.norm(a["camera"] - b["camera"]) < 0.030:
            return False
        if a["state"] in ("ok", "absent"):
            return True
        Apose, Bpose = a["pose"], b["pose"]
        return (a["orient"] == b["orient"] and Apose is not None and Bpose is not None
                and np.linalg.norm(Apose[:3, 3] - Bpose[:3, 3]) <= 0.0035
                and self._release_yaw_difference(Apose, Bpose) <= 4)

    def _corroborate_release(self, first, boxes, idx, step, sb, height, yaw, confirm_height, require_still=False):
        """Up to two more camera positions. A single faulty or repeated view cannot initiate a repair."""
        views = [first]
        chosen = first if first["state"] == "ok" and not (confirm_height or require_still) else None
        if chosen is None:
            # Translate the wrist along the board; changing only optical-axis height gives almost
            # the same depth edge. Both alternatives keep the inspected face well inside the FOV.
            target = step.T_target[:2, 3]
            axis = self.T_base_build[:2, 0]
            alternatives = sorted((target + 0.055 * axis, target - 0.055 * axis),
                                  key=lambda p: -np.linalg.norm(p - first["camera"]))
            if np.linalg.norm(alternatives[1] - first["camera"]) < 0.035:
                alternatives[1] = target + 0.055 * self.T_base_build[:2, 1]
            for xy in alternatives:
                try:
                    frame, Tbc = self.look(xy, height, yaw, "check from the other side")
                except (TaskError, P.PlanError) as e:
                    self.log(f"  release inspection: alternate wrist pose unavailable ({e})")
                    continue
                _, view = self._observe_release(frame, Tbc, boxes, idx, step, sb)
                matches = [prev for prev in views if self._agree_release(prev, view)]
                if require_still and view["state"] in ("ok", "shifted"):
                    # A narrow upper post has to stop turning before its cap hides it.
                    # Both inspections must localise the post, not just see a patch at its height.
                    matches = [v for v in matches if v["pose"] is not None and view["pose"] is not None
                               and self._release_yaw_difference(v["pose"], view["pose"]) <= 1.5
                               and np.linalg.norm(v["pose"][:2, 3] - view["pose"][:2, 3]) <= 0.0025]
                views.append(view)
                if all(v["state"] == "unknown" and not v["surface"]["visible"] for v in views):
                    break  # no usable depth in either view; a third blind frame cannot authorise a pick
                if matches or (not require_still and view["state"] == "ok"
                               and all(v["state"] == "unknown" for v in views[:-1])):
                    chosen = view
                    break
        return views, chosen

    def _release_volume(self, views, kind, orient):
        """Bounds shared by the release check and resume when an occupied target cannot be certified."""
        if not any(np.linalg.norm(v["camera"] - views[0]["camera"]) >= 0.030 for v in views[1:]):
            return None
        if any(v["pose"] is None or v["orient"] != orient or v["state"] not in ("height", "ok", "shifted")
               for v in views):
            return None
        half = self.cfg.dims_for(kind) / 2
        centres = np.array([v["pose"][:3, 3] for v in views])
        extents = np.array([np.abs(v["pose"][:3, :3]) @ half for v in views])
        margin = 0.005 + max(v["surface"].get("top_rise_mm", 0) for v in views) / 1000
        lo = np.min(centres - extents, axis=0) - margin
        hi = np.max(centres + extents, axis=0) + margin
        return g.make_T(p=(lo + hi) / 2), hi - lo

    def _operator_confirms(self, structure: Structure, step: A.Step, state: str, views: list[dict], model=None) -> bool:
        """The wrist camera cannot decide and there is no safe automatic repair: ask the person at the robot.
        True when they confirm the block stands correctly; the run then treats it as released on target."""
        if self.ask is None or not self.mo.get("ask_operator", True):
            return False
        on = [i for i, _ in structure.supporters(step.block, self.cfg)]
        where = f"on block{'s' if len(on) > 1 else ''} {', '.join(f'#{i}' for i in on)}" if on else "on the table"
        doubt = ("its top reads at a different height than planned" if state == "height"
                 else f"it looks like a {model['kind']} block" if state == "kind"
                 else "the views do not agree on where it is")
        seen = " / ".join(v["state"] for v in views)
        self.log(f"  block #{step.block}: the wrist camera cannot decide ({doubt}; views: {seen}) - "
                 "waiting for the operator")
        self.emit(type="phase", phase=f"waiting for the operator: block #{step.block}")
        choice = self.ask({
            "title": f"Please check block #{step.block}",
            "text": (f"Block #{step.block} ({step.kind} {step.orient}, {where}) was released, but the wrist camera "
                     f"could not confirm it after {len(views)} view{'s' if len(views) > 1 else ''} ({doubt}). "
                     "Look at it on the table: is it at its place, square to the others, not leaning or turned? "
                     "The robot holds still until you answer. If you straighten the block by hand, keep clear "
                     "of the arm and answer afterwards."),
            "options": [{"value": "continue", "label": "It stands correctly - continue"},
                        {"value": "stop", "label": "Stop the build"}]})
        if choice == "continue":
            self.log(f"  operator: block #{step.block} stands correctly - continuing")
            return True
        self.bk.check_stop()
        self.log(f"  operator: stop at block #{step.block}")
        return False

    def _model_check(self, structure: Structure, step: A.Step, placed_ids: list[int], views: list[dict]):
        """Render-and-compare of the released block over every view taken (see placement_model)."""
        if not self.mo.get("placement_model", True) or not hasattr(PM, "assess"):
            return None
        frames = [v for v in views if v.get("frame") is not None]
        if not frames:
            return None
        try:
            pm_views = [PM.View(v["frame"].color, v["frame"].depth, v["frame"].K, v["Tbc"]) for v in frames]
            others = []
            for j in placed_ids:
                if j == step.block or j not in self.slot_of:
                    continue
                sbj = next((s for s in self.supply if s.idx == self.slot_of[j]), None)
                if sbj is not None:
                    others.append(PM.Box(sbj.T, self.cfg.dims_for(sbj.kind) / 2))
            half = self.cfg.dims_for(step.kind) / 2
            corners = (PM._CORNERS * half) @ step.T_target[:3, :3].T + step.T_target[:3, 3]
            dims = {k: self.cfg.dims_for(k) for k in self.cfg.block_kinds}
            table = self.table_build or self.table
            return PM.assess(pm_views, table, others, step.T_target, step.kind, dims, float(corners[:, 2].min()))
        except Exception as e:  # noqa: BLE001 - the model only adds evidence; never let it break a check
            self.log(f"  placement model skipped ({e.__class__.__name__}: {e})")
            return None

    def check_placed(self, structure: Structure, step: A.Step, placed_ids: list[int]) -> str:
        """One view on a normal release. Require parallax and agreeing evidence before moving a block again."""
        ws = self.cfg["workspace"]
        boxes = [(structure.blocks[i].lo(self.cfg), structure.blocks[i].hi(self.cfg)) for i in placed_ids]
        top = max(b[1][2] for b in boxes) / 1000.0
        height = max(ws["observe_height"], top + 0.33)
        yaw = np.radians(ws["build"]["yaw_deg"])
        self.bk.annotate(self._label, "checking the placement")
        idx = placed_ids.index(step.block)
        sb = next(s for s in self.supply if s.idx == self.slot_of[step.block])
        centre, h = self._check_view(boxes, step.T_target, height)
        frame, Tbc = self.look(centre, h, yaw, "check")
        # Validate the shared image while it is fresh, before processing the structure.
        marker = self._check_build_marker("placement", frame, Tbc, block=step.block)
        res, first = self._observe_release(frame, Tbc, boxes, idx, step, sb)
        if marker is not None:
            res["corner_marker"] = marker
        self.support_height_error.pop(step.block, None)
        carries_later = any(any(i == step.block for i, _ in structure.supporters(j, self.cfg))
                            for j in range(len(structure.blocks)) if j not in placed_ids)
        confirm_height = carries_later and abs(first["surface"].get("top_dz_mm", 0)) >= 1.5
        require_still = (carries_later and bool(step.supports) and step.orient == "upright" and step.kind == "thin"
                         and (abs(first["surface"].get("yaw_error_deg", 0)) >= 2.0
                              or first["surface"].get("top_tilt_deg", 0) >= 2.0))
        views, chosen = self._corroborate_release(first, boxes, idx, step, sb, height, yaw, confirm_height, require_still)
        evidence = []
        for v in views:
            r = v["surface"]
            entry = {k: r[k] for k in ("offset_mm", "yaw_error_deg", "top_dz_mm", "top_rise_mm", "top_tilt_deg") if k in r}
            if v["pose"] is not None:
                # Log the pose actually used for the decision, also for a table block localised
                # by its stock footprint instead of the structure's expected-height outline.
                delta = self.T_base_build[:3, :3].T @ (v["pose"][:3, 3] - step.T_target[:3, 3])
                entry["offset_mm"] = (delta[:2] * 1000).tolist()
                entry["yaw_error_deg"] = self._release_yaw_difference(v["pose"], step.T_target)
            entry.update(state=v["state"], camera_xy=v["camera"].tolist())
            evidence.append(entry)
        state = chosen["state"] if chosen is not None else "unconfirmed"
        if len(views) > 1:
            self.log(f"  block #{step.block} wrist depth: {' / '.join(v['state'] for v in views)} -> {state}")
        model = self._model_check(structure, step, placed_ids, views)
        model_log = None
        if model is not None:
            model_log = (json.loads(json.dumps(
                {k: model.get(k) for k in ("present", "kind", "offset_mm", "yaw_error_deg", "tilt_deg", "confident",
                                           "spread_mm", "spread_deg", "costs", "views")}, default=lambda o: o.tolist()
                if hasattr(o, "tolist") else float(o))))
            # assess() names a stock type only with a clear cost margin over every other type.
            # Its hypotheses all stand in the planned orientation, so it cannot name the stock of a fallen block.
            if state not in ("fallen", "absent") and model["present"] and model["kind"] not in (None, step.kind):
                if not self._operator_confirms(structure, step, "kind", views, model):
                    raise UncertainPlacement(f"block #{step.block} looks like a {model['kind']} block, not the planned "
                                             f"{step.kind} one; kept in place")
            elif (state in ("unconfirmed", "height") and model["present"] and model["confident"]
                  and model["kind"] == step.kind and model["tilt_deg"] <= self.mo.get("model_tilt_deg", 4.0)):
                # Depth outlines could not decide; depth, RGB edges and appearance over all views can.
                off = self.T_base_build[:3, :3].T @ np.r_[np.asarray(model["offset_mm"], float) / 1000, 0.0]
                near = (np.linalg.norm(off[:2]) <= self.mo["check_tol"]
                        and model["yaw_error_deg"] <= self.mo["check_tol_deg"])
                # The model may only confirm a block as placed. It never authorises a regrasp on its own:
                # repeated or stale frames count as one view, and its pose is not yet validated for repairs.
                if near:
                    state = "ok"
                    chosen = dict(first, state=state, pose=np.asarray(model["T"], float), orient=step.orient)
                self.log(f"  block #{step.block}: depth + RGB edges + appearance over {model['views']} view(s) -> "
                         + ("ok" if near else f"{np.linalg.norm(off[:2]) * 1000:.1f} mm / "
                                              f"{model['yaw_error_deg']:.1f} deg off; left to the depth checks"))
        result = dict((chosen or first)["surface"])
        result["views"] = evidence
        if chosen is not None:
            # A table block can be localised from its stock footprint even when its
            # height-map outline is incomplete. Record the view used for the decision.
            result["decision_view"] = next((i for i, view in enumerate(views) if view is chosen), "model")
        if model_log is not None:
            result["model"] = model_log
            if result.get("decision_view") == "model":
                off = self.T_base_build[:3, :3].T @ np.r_[np.asarray(model["offset_mm"], float) / 1000, 0.0]
                result.update(offset_mm=(off[:2] * 1000).tolist(), yaw_error_deg=float(model["yaw_error_deg"]))
        result["status"] = {"unconfirmed": "unknown", "absent": "missing", "fallen": "missing"}.get(state, state)
        res["blocks"][idx] = result
        for entry, bi in zip(res["blocks"], placed_ids):
            entry["block"] = bi
        res["ok"] = all(entry["status"] in ("ok", "occluded") for entry in res["blocks"]) and state == "ok"
        self._latest_verification = res
        self.emit(type="placement_check", block=step.block, decision=state, views=evidence, model=model_log)

        # A bounded height discrepancy or disagreeing contours at this site can be protected as a
        # collision volume. Its dependants must wait, but independent structures can still be built.
        # Keep the protective handling below when any view gives positive evidence against the release pose:
        # a top 2 mm high or tilted (the next block would be pressed into it), the site bare at the expected
        # height or the block lying beside it, or every view that found the outline putting it in the same
        # wrong place (a neighbour placed next would hit it); also a thin upper post that turned between views.
        # Views that only lose depth, contradict each other or read a top low are mostly depth noise.
        surfaces = [v["surface"] for v in views]
        # A plane fitted to a narrow top (a thin post: 10 x 25 mm, 6 mm wide inside the rim) has no
        # usable slope: lab views of posts confirmed upright read 8-15 deg and up to 6 mm rise. Only its
        # height is evidence there.
        lo, hi = boxes[idx]
        narrow_top = min(hi[0] - lo[0], hi[1] - lo[1]) < 15.0
        raised = any(s.get("top_dz_mm", 0.0) >= 2.0 or not narrow_top and (
                     s.get("top_tilt_deg", 0.0) >= 4.0 or s.get("top_rise_mm", 0.0) >= 5.0) for s in surfaces)
        seen = [v for v in views if v["state"] != "unknown"]
        contradicted = state == "unconfirmed" and (
            any(v["state"] in ("fallen", "absent") or (v["surface"].get("visible")
                and v["surface"].get("status") == "missing" and v["surface"].get("match", 1.0) < 0.3) for v in views)
            or bool(seen) and all(v["state"] == "shifted" for v in seen)
            and all(np.linalg.norm(a["pose"][:3, 3] - b["pose"][:3, 3]) <= 0.0035
                    for k, a in enumerate(seen) for b in seen[:k]))
        if (state in ("height", "unconfirmed") and not self.mo.get("strict_checks", False) and not raised
                and not contradicted and not (state == "unconfirmed" and require_still)):
            self.log(f"  block #{step.block}: the wrist camera could not confirm it ({state}); "
                     "assuming it stands where it was released and continuing")
            return "ok"
        if state in ("height", "unconfirmed") and self._operator_confirms(structure, step, state, views):
            return "ok"
        if state in ("height", "unconfirmed"):
            volume = self._release_volume(views, sb.kind, step.orient)
            if volume is not None:
                self.world.set_observed_obstacle(sb.idx, *volume)
                raise BoundedPlacement(f"block #{step.block} {state} in independent depth views; kept in place as an obstacle")
            viewed = "two" if len(views) == 2 else str(len(views))
            raise UncertainPlacement(f"cannot localise block #{step.block} safely after {viewed} depth views; kept in place")
        measured = chosen["pose"]
        if measured is not None and step.supports and state in ("ok", "shifted"):
            measured = self._seated_on_supports(step, measured, sb.kind)
        if state == "ok":
            if measured is not None:
                self.world.set_block(sb.idx, measured)
                self.shift[step.block] = measured[:3, 3] - step.T_target[:3, 3]
                sb.T = measured
            dz = result.get("top_dz_mm")
            height_views = [v for v in views if v["state"] == "ok"
                            and v["surface"].get("height_referenced") and "top_dz_mm" in v["surface"]]
            heights = [v["surface"]["top_dz_mm"] for v in height_views]
            independent = any(np.linalg.norm(a["camera"] - b["camera"]) >= 0.030
                              for i, a in enumerate(height_views) for b in height_views[:i])
            if dz is not None and result.get("height_referenced") and (
                    len(heights) == 1 and abs(dz) < 1.5 or independent and np.ptp(heights) <= 2.0):
                self.support_height_error[step.block] = float(np.median(heights) * self.T_base_build[2, 2] / 1000)
            self.log(f"  check: block #{step.block} matches its target"
                     + (f", top {dz:+.1f} mm from design height" if dz is not None else ""))
            return "ok"
        if any(any(i == step.block for i, _ in structure.supporters(j, self.cfg)) for j in placed_ids if j != step.block):
            if state == "shifted" and not self.mo.get("strict_checks", False):
                self.log(f"  block #{step.block} is a little off but already carries another block; leaving it as it is")
                return "ok"
            raise UncertainPlacement(f"block #{step.block} carries another placed block; kept in place")
        if state == "shifted":
            self._learn_release(step, sb, measured)
        del self.slot_of[step.block]
        self.shift.pop(step.block, None)
        self.world.set_block(sb.idx, measured)
        if state == "absent":
            self.supply.remove(sb)
            return "is missing (both views show the slot empty)"
        sb.used, sb.orient, sb.T, sb.refined = False, chosen["orient"], measured, True
        if state == "fallen":
            sb.support_slots = ()
            return f"fell from its target (it lies {sb.orient} on the table)"
        sb.support_slots = tuple(self.slot_of[k] for k in step.supports)
        exy = np.linalg.norm(measured[:2, 3] - step.T_target[:2, 3])
        eyaw = self._release_yaw_difference(measured, step.T_target)
        return f"ended up {exy * 1000:.1f} mm / {eyaw:.0f} deg from its target in two views"

    def _scan_between(self):
        """Look at the strip of table between the two areas: a block dropped on the way lies there."""
        spot = self.staging_spot()
        if spot is None:
            return []
        xy = spot[0]
        try:
            frame, Tbc = self.look(xy, self.cfg["workspace"]["observe_height"], None, "look between the areas")
        except (TaskError, P.PlanError):
            return []
        r = 0.10
        roi = np.array([xy + v for v in ((-r, -r), (r, -r), (r, r), (-r, r))])
        dets, dbg, _, info = pc.detect_blocks(frame, Tbc, self.cfg, roi=roi)
        self.bk.show_debug(dbg, 1.2)
        self.emit(type="detect", image=dbg, detections=[d.to_json() for d in dets], warnings=info["warnings"])
        sup, bld = self.cfg.supply_polygon(0.02), self.cfg.build_polygon(0.03)
        found = []
        for d in dets:
            if _inside(sup, d.xy) or _inside(bld, d.xy) or any(np.linalg.norm(d.xy - o.T[:2, 3]) < 0.02 for o in self.supply):
                continue
            slot = self._free_slot()
            if slot is None:
                break
            self.supply.append(SupplyBlock(slot, d.orient, d.T, refined=True, kind=d.kind))
            self.world.set_block(slot, d.T, d.kind)
            found.append(d)
            self.log(f"  found a block lying {d.orient} between the areas - it can be used")
        return found

    def _check_recovery_hand(self):
        self.bk.check_stop()
        self.bk.check_release_hold()
        if self.bk.gripper_closed is not False or self.world.held is not None:
            self.bk.release_hold = ("Cannot recover while the gripper may hold a block. "
                                    "Support or remove it and confirm the fingers are open before resuming.")
            raise RobotError(self.bk.release_hold)

    def _recover(self, remaining, *, blocked_pose=None):
        """Reconcile a motion failure, or look for a different source after a planning-only failure."""
        self._check_recovery_hand()
        if blocked_pose is None:
            self.bk.set_gripper(False)
            self.opening = self.open_w
            self.world.held = None
        tried_slots = {sb.idx for sb in self.supply if not sb.used and (sb.kind, sb.orient) == blocked_pose}
        dets = self.refresh_supply()
        between = self._scan_between() if blocked_pose is None else []
        need = Counter(st.kind for st in remaining if st.block not in self.slot_of)
        self._search_stock(need, dets, alternative=blocked_pose, tried_slots=tried_slots)
        self._report_inventory(need)
        return dets + between

    def _locate_failed_pick(self, step, remaining, source, *, source_slot=None):
        """Account for a missing piece before moving any more stock. Keep all other known volumes."""
        supply = self.cfg.supply_polygon(.02)
        occupied = [T[:2, 3].copy() for slot, T in self.world.block_T.items() if slot != source_slot]
        other_stock = [sb.T[:2, 3].copy() for sb in self.supply if not sb.used and sb.idx != source_slot
                       and sb.kind == step.kind and _inside(supply, sb.T[:2, 3])]
        # Stock kept from earlier views was not measured again: it cannot account for anything here.
        observed = [d for d in self._recover(remaining) if d.outline_source != "kept"]

        def unaccounted(why):
            # The stock was re-measured just above. One block that cannot be found again must not end the build.
            self.log(f"  lost block {step.block}: {why} - continuing with the re-measured stock")
            return f"lost block not found again ({why})"

        if source is None:
            return unaccounted("source pose unavailable")
        build = self.cfg.build_polygon(.03)
        orient, _, _ = g.classify_block_R(source[:3, :3])

        candidates = []
        for sb in self.supply:
            xy = sb.T[:2, 3]
            if sb.used or sb.kind != step.kind or any(np.linalg.norm(xy - pos) < .025 for pos in occupied):
                continue
            # A missed pick can nudge its source. A drop during transfer can land in the empty strip.
            if np.linalg.norm(xy - source[:2, 3]) > .050 and (_inside(supply, xy) or _inside(build, xy)):
                continue
            if any(d.kind == sb.kind and d.orient == sb.orient and np.linalg.norm(d.xy - xy) <= .008 for d in observed):
                candidates.append(sb)
        if len(candidates) != 1 or not self.refine(candidates[0]):
            near_obstacle = any(np.linalg.norm(self.world.block_T[i][:2, 3] - source[:2, 3]) <= .065
                                for i in self._unidentified)
            obstacle = "; unidentified stock near the pick remains a collision obstacle" if near_obstacle else ""
            return unaccounted(f"could not uniquely confirm it at the pick or between the areas{obstacle}")
        sb = candidates[0]
        if (sb.orient == orient and np.linalg.norm(sb.T[:3, 3] - source[:3, 3]) <= .008
                and self._release_yaw_difference(sb.T, source) <= 12.):
            sb.failed += 1
            self.log(f"  {step.kind} stock remains at the previous pick; deferring supply #{sb.idx}")
            return "stock confirmed at its previous pick"
        # A newly seen part is ambiguous if another tracked source also disappeared.
        # Account for each same-material neighbour with its own fresh measurement.
        matched = set()
        for xy in other_stock:
            near = [i for i, d in enumerate(observed) if d.kind == step.kind and np.linalg.norm(d.xy - xy) <= .012]
            if len(near) != 1 or near[0] in matched:
                return unaccounted(f"another {step.kind} source is unaccounted for")
            matched.add(near[0])
        self.log(f"  recovered {step.kind} stock at measured XY ({sb.T[0,3]:.3f}, {sb.T[1,3]:.3f})")
        return "displaced stock found and confirmed in a close view"

    def _free_supply_spots(self) -> list[np.ndarray]:
        poly = self.cfg.supply_polygon(-0.045)
        ex, ey = poly[1] - poly[0], poly[3] - poly[0]
        pts = [poly[0] + ex * a + ey * b for a in np.linspace(0, 1, 6) for b in np.linspace(0, 1, 7)]
        known = [T[:2, 3] for T in self.world.block_T.values()]
        free = [p_ for p_ in pts if all(np.linalg.norm(p_ - k) > 0.075 for k in known)]
        goal = np.array(self.cfg["workspace"]["build"]["center"], float)
        free.sort(key=lambda p_: float(np.linalg.norm(p_ - goal)))
        return free

    def _evict(self, sb: SupplyBlock, *, observed_only: bool = False) -> bool:
        """Remove a misplaced block without changing its orientation. Keep it available for reuse."""
        block_cfg = self.cfg.for_kind(sb.kind)
        fam = {"flat": G.flat_grasps(block_cfg), "side": G.edge_grasps(block_cfg),
               "upright": G.grasps_for_target(block_cfg, "upright")}[sb.orient]
        _, yaw, _ = g.classify_block_R(sb.T[:3, :3])

        def destinations():
            if not observed_only:
                for xy in self._free_supply_spots()[:8]:
                    yield xy, yaw, "supply area"
            for xy, heading, _, _ in self._observed_staging_sites(sb.kind, knock=False):
                yield xy, float(np.arctan2(heading[1], heading[0])), "depth-checked staging area"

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
                    self._run_stock_actions(acts, sb, snap)
                    sb.T, sb.refined, sb.support_slots = T_to, False, ()
                    if not self.refine(sb):
                        raise UncertainPlacement("could not confirm the relocated block at its new position")
                    return True
        return False

    def _clear_build(self, step: A.Step, fallen_slot: int | None = None) -> bool:
        """Blocks lying in the build area that the next step cannot use where they are get carried away."""
        poly = self.cfg.build_polygon(0.03)
        top_down_repair = fallen_slot is not None
        for sb in [s for s in self.supply if not s.used and (_inside(poly, s.T[:2, 3]) or s.idx == fallen_slot)]:
            # Cover a resumed run as well as a fall witnessed by the placement check.
            fallen_post = step.orient == "upright" and sb.kind == step.kind and sb.orient in ("side", "flat")
            if sb.kind == step.kind and not fallen_post and self._stock_route(sb.orient, step.orient) is not None:
                continue                 # this step can use it where it is
            if fallen_post:
                top_down_repair = True
                self._fallen_post = sb
                if not self._evict(sb, observed_only=True):
                    sb.used = True   # retain the measured obstacle for later steps
                    raise FallenPost(f"could not clear fallen {sb.kind} block from above to a depth-checked "
                                     "patch; leaving it in place", sb)
            elif not self._evict(sb):
                raise TaskError(f"a block lies {sb.orient} in the build area and the arm cannot move it away - "
                                f"take it out by hand and press Execute again (the build continues where it stopped)")
        return top_down_repair

    def _stand_up_fallen(self, step: A.Step, fallen_slot: int | None = None) -> bool:
        """A post of this step lies where it fell (seen lying by the placement check in two agreeing views, or by
        the scan of a resumed run). With the `turn` route permitted, pick it as it lies and turn it upright in the
        hand onto its target. False when the routes do not permit it or no such cycle can be planned."""
        if step.orient != "upright" or "turn" not in self._routes():
            return False
        poly = self.cfg.build_polygon(0.03)
        lying = [s for s in self.supply if not s.used and s.kind == step.kind and s.orient in ("side", "flat")
                 and s.idx not in self._stand_failed and (s.idx == fallen_slot or _inside(poly, s.T[:2, 3]))]
        lying.sort(key=lambda s: s.idx != fallen_slot)
        for sb in lying:
            self._fallen_post = sb
            self.log(f"  standing the fallen {sb.kind} block #{step.block} back up: "
                     f"picking it {POSE_TEXT[sb.orient]} and turning it upright in the hand")
            try:
                self.do_pick_place(step, sb.orient, "standing a fallen block back up", source_slot=sb.idx)
                return True
            except NoPickPlan as e:
                self._stand_failed.add(sb.idx)
                self.log(f"  cannot turn the fallen block upright in the hand ({e}); "
                         "clearing it away and using an upright spare instead")
        return False

    def _operator_stands_up(self, step: A.Step, error: FallenPost) -> bool:
        """No permitted route puts an upright block back at a fallen post's target: ask the person at the robot.
        True when they stood it upright at its target by hand; the placement check then looks at it as usual."""
        if self.ask is None or not self.mo.get("ask_operator", True):
            return False
        sb = error.block
        self.log(f"  block #{step.block} fell over and cannot be stood back up with the permitted pick routes "
                 f"({', '.join(self._routes())}): {error} - waiting for the operator")
        self.emit(type="phase", phase=f"waiting for the operator: block #{step.block} fell over")
        where = ""
        if sb is not None and sb.T is not None:
            where = f" It now lies {POSE_TEXT.get(sb.orient, sb.orient)} at ({sb.T[0, 3]:.3f}, {sb.T[1, 3]:.3f}) m."
        choice = self.ask({
            "title": f"Block #{step.block} fell over",
            "text": (f"Block #{step.block} ({step.kind}, standing) fell over after release and the robot cannot "
                     f"stand it back up with the permitted pick routes ({', '.join(self._routes())}); there is no "
                     f"usable standing {step.kind} spare either.{where} Keep clear of the arm: it holds still until "
                     "you answer. You can stand the block upright at its place by hand (square to the others) and "
                     "continue - the wrist camera then checks it as usual."),
            "options": [{"value": "continue", "label": "I stood it upright at its place - continue"},
                        {"value": "skip", "label": "Leave it and build only what does not depend on it"},
                        {"value": "stop", "label": "Stop the build"}]})
        if choice == "skip":
            self.log(f"  operator: leave block #{step.block} and continue with independent steps")
            self._operator_skipped = step.block
            return False
        if choice != "continue":
            self.bk.check_stop()
            self.log(f"  operator: stop at block #{step.block}")
            raise UncertainPlacement(f"stopped by the operator: block #{step.block} fell over") from error
        self.log(f"  operator: block #{step.block} stood back up by hand - checking it")
        self._adopt_by_hand(step, sb)
        return True

    def _adopt_by_hand(self, step: A.Step, sb: "SupplyBlock | None" = None):
        """The operator put block #step.block at its target: track it there (the placement check then looks)."""
        if sb is None and step.block in self.slot_of:
            sb = next((s for s in self.supply if s.idx == self.slot_of[step.block]), None)
        if sb is None or sb not in self.supply:
            slot = self._free_slot()
            if slot is None:
                raise UncertainPlacement(f"no planning slot left for block #{step.block}")
            sb = SupplyBlock(slot, step.orient, step.T_target.copy(), kind=step.kind)
            self.supply.append(sb)
        sb.used, sb.orient, sb.refined, sb.kind = True, step.orient, True, step.kind
        sb.support_slots = tuple(self.slot_of[k] for k in step.supports if k in self.slot_of)
        self.slot_of[step.block] = sb.idx
        sb.T = self._seated_on_supports(step, step.T_target, sb.kind)
        self.shift[step.block] = np.zeros(3)
        self.world.set_block(sb.idx, sb.T, kind=sb.kind)
        return sb

    def _operator_lays_out_stock(self, shortfall: str) -> bool:
        """The stock on the table cannot make the design: before any motion, ask for it instead of stopping."""
        if self.ask is None or not self.mo.get("ask_operator", True):
            return False
        self.log(f"{shortfall} - waiting for the operator")
        self.emit(type="phase", phase="waiting for the operator: stock")
        choice = self.ask({
            "title": "More stock is needed",
            "text": (f"{shortfall}. The robot has not moved yet. Lay out the missing blocks in the supply area "
                     "(2 cm apart, as the design needs them) and scan again."),
            "options": [{"value": "retry", "label": "I laid out the blocks - scan again"},
                        {"value": "stop", "label": "Stop"}]})
        if choice != "retry":
            self.bk.check_stop()
            return False
        self.log("  operator: stock laid out - scanning the supply area again")
        return True

    def _operator_resolves(self, step: A.Step, reason: str, *, retry: bool = True, skip: bool = True):
        """A step cannot be finished automatically: ask the person at the robot instead of stopping.
        Returns "placed", "retry", "skip" or "stop"; None without an operator (simulation keeps its behaviour)."""
        if self.ask is None or not self.mo.get("ask_operator", True):
            return None
        if getattr(self, "_operator_skipped", None) == step.block:
            return "skip"          # already answered for this block
        self.log(f"  block #{step.block}: {reason} - waiting for the operator")
        self.emit(type="phase", phase=f"waiting for the operator: block #{step.block}")
        pose = POSE_TEXT.get(step.orient, step.orient)
        options = [{"value": "placed", "label": f"I put block #{step.block} at its place by hand - check it and continue"}]
        if retry:
            options.append({"value": "retry", "label": f"I laid out a {step.kind} block {pose} in the supply area - "
                                                       "scan again and retry"})
        if skip:
            options.append({"value": "skip", "label": "Skip it and build only what does not depend on it"})
        options.append({"value": "stop", "label": "Stop the build"})
        choice = self.ask({
            "title": f"Block #{step.block} needs your help",
            "text": (f"The robot could not finish block #{step.block} ({step.kind}, {pose}) by itself: {reason}. "
                     "It holds still until you answer; keep clear of the arm while you work at the table. "
                     "You can put the block at its place by hand, or lay out a suitable block in the supply "
                     "area, and continue."),
            "options": options})
        if choice not in [o["value"] for o in options]:
            self.bk.check_stop()
            choice = "stop"
        self.log(f"  operator: {dict((o['value'], o['label']) for o in options)[choice]}")
        return choice

    def _seated_on_supports(self, step, T, kind):
        """A measured pose for a block resting on other blocks, at its design height.

        Its height is known from the block sizes stacked on the build plate (the design target);
        the camera only adds its own bias (correctly placed blocks read 1-2 mm low, views of one
        block spread 1.3 mm). Only the offset along the plate and the heading come from the
        measurement. A top that stands clearly high is judged before this, as the "height" state."""
        T = np.array(T, float)
        n = self.T_base_build[:3, 2]
        T[:3, 3] -= n * float(n @ (T[:3, 3] - step.T_target[:3, 3]))
        return T

    def _check_existing_layers(self, structure, boxes, supports, targets, res, frame, Tbc):
        """An unbuilt crown must not hide an occupied beam in the resume depth comparison."""
        ws = self.cfg["workspace"]
        layers, reserved = {}, {}
        present = {i for i, r in enumerate(res) if r["status"] == "ok" and r["match"] >= 0.6}
        for i, (lo, hi) in enumerate(boxes):
            if any(i in supports[j] for j in present):
                continue
            r = res[i]
            if not supports[i] and r.get("expected_visible_fraction", 1) > 0.95:
                continue
            if r.get("expected_visible_fraction", 1) > 0.95 and r.get("above_support_fraction", 0) < 0.35:
                continue
            # Evaluate just this floor and its supports when a planned upper storey covers part of it.
            if hi[2] not in layers:
                ids = [j for j, (_, other_hi) in enumerate(boxes) if other_hi[2] <= hi[2]]
                layer = [boxes[j] for j in ids]
                data = pc.measure_structure(frame, Tbc, self.cfg, self.T_base_build, layer, self.table_build)
                layers[hi[2]] = (ids, layer, data["blocks"])
            ids, layer, results = layers[hi[2]]
            idx = ids.index(i)
            r = results[idx]
            if "offset_mm" in r:
                xy = targets[i][:2, 3] + self.T_base_build[:2, :2] @ np.asarray(r["offset_mm"]) / 1000
                if not _inside(self.cfg.build_polygon(), xy):
                    continue
            if "offset_mm" not in r or r["status"] not in ("shifted", "height"):
                if "offset_mm" in r and r["status"] == "ok":
                    res[i] = r
                continue
            if not supports[i]:
                continue    # table-level strays are localised by the stock classifier below
            b = structure.blocks[i]
            kind = b.kind or self.cfg.default_kind
            sb = SupplyBlock(-1, b.orient, targets[i], kind=kind)
            step = A.Step(i, b.orient, targets[i], supports=supports[i], kind=kind)
            _, first = self._observe_release(frame, Tbc, layer, idx, step, sb)
            # Nobody owns the existing physical blocks yet. Keep the entire observed plate in the
            # collision world for the alternate camera motion, including tall unrelated objects.
            slot = self._free_slot()
            if slot is None:
                raise UncertainPlacement(f"cannot protect occupied build plate while checking existing block #{i}")
            cloud, _ = pc.deproject(frame.depth, frame.K)
            T = g.inv_T(self.T_base_build) @ Tbc
            pts = cloud @ T[:3, :3].T + T[:3, 3]
            size = np.asarray(ws["build"]["size"]) + 0.030
            pts = pts[np.all(abs(pts[:, :2]) <= size / 2, axis=1)]
            high = max(0.060, hi[2] / 1000, float(pts[:, 2].max()) if len(pts) else 0) + 0.015
            self.world.set_observed_obstacle(slot, self.T_base_build @ g.make_T(p=[0, 0, high / 2]),
                                             [*size, high])
            try:
                views, chosen = self._corroborate_release(
                    first, layer, idx, step, sb, max(ws["observe_height"], high + 0.33),
                    np.radians(ws["build"]["yaw_deg"]), False)
            finally:
                self.world.set_block(slot, None)
            state = chosen["state"] if chosen is not None else "unconfirmed"
            self.log(f"  existing block #{i} on the build plate: {' / '.join(v['state'] for v in views)} -> {state}")
            if state in ("ok", "absent"):
                res[i] = {**chosen["surface"], "status": "ok" if state == "ok" else "missing"}
                if state == "ok" and self._raised_build_points is not None:
                    # The scan image showed this block displaced and the closer views overruled it.
                    # Its depth in that image is the block itself, not an unidentified object.
                    seen = (self._raised_build_points - self.T_base_build[:3, 3]) @ self.T_base_build[:3, :3] * 1000
                    seen -= np.r_[r["offset_mm"], r.get("top_dz_mm", 0)]
                    known = np.all((seen > np.asarray(lo) - 7) & (seen < np.asarray(hi) + 7), axis=1)
                    self._raised_build_points = self._raised_build_points[~known]
                continue
            volume = self._release_volume(views, kind, b.orient)
            if volume is None:
                raise UncertainPlacement(f"cannot establish bounds of occupied layer at existing block #{i}; kept in place")
            # We do not know how the occupied beam is supported when resuming. Protect
            # the column beneath its observed footprint as well as the measured top.
            pose, dims = volume
            top_z = pose[2, 3] + dims[2] / 2
            floor_z = self.z_table(pose[:2, 3]) - 0.005
            pose[2, 3] = (top_z + floor_z) / 2
            dims[2] = top_z - floor_z
            reserved[i] = (pose, dims)
            res[i] = {**r, "status": state}
            self.unconfirmed_existing[i] = f"existing occupied block #{i} is {state}; kept in place"
        return reserved

    def _adopt_existing(self, structure: Structure) -> set[int]:
        """Resume: which blocks of the structure already stand in the build area?  They enter the belief as
        placed.  Any other block seen there becomes a supply block (it can be used or carried away)."""
        self.unconfirmed_existing.clear()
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
        reserved = self._check_existing_layers(structure, boxes, sup, T_tgt, res, frame, Tbc)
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
        # A visible mismatch underneath an already located upper block is an occupied
        # work area even if part of that support is actually missing. Never insert a
        # replacement through the overlying structure on a resumed run.
        for parent in sorted(present):
            for i in sup[parent]:
                if i in present or i in reserved:
                    continue
                lo = np.minimum(boxes[i][0], boxes[parent][0]) / 1000 - 0.006
                hi = np.maximum(boxes[i][1], boxes[parent][1]) / 1000 + 0.006
                reserved[i] = (self.T_base_build @ g.make_T(p=(lo + hi) / 2), hi - lo)
                self.unconfirmed_existing[i] = f"support #{i} under occupied block #{parent} could not be verified"
        # Unseen direct or indirect supports under an occupied, unconfirmed beam cannot be filled.
        waiting, visited = list(reserved), set()
        while waiting:
            j = waiting.pop()
            if j in visited:
                continue
            visited.add(j)
            present.add(j)
            for i in sup[j]:
                if i not in present and i not in self.unconfirmed_existing:
                    self.unconfirmed_existing[i] = f"support under unconfirmed existing block #{j}"
                waiting.append(i)
        placed: set[int] = set()
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if i in present and i not in placed and all(k in placed for k in sup[i]):
                    placed.add(i)
                    changed = True
        for i in sorted(placed, key=lambda j: boxes[j][0][2]):
            doubtful = set(sup[i]) & self.unconfirmed_existing.keys()
            if doubtful and i not in self.unconfirmed_existing:
                self.unconfirmed_existing[i] = f"existing block #{i} depends on unconfirmed supports {sorted(doubtful)}"
        for i in sorted(placed):
            slot = self._free_slot()
            if slot is None:
                raise TaskError("too many detections to track the existing build")
            kind = structure.blocks[i].kind or self.cfg.default_kind
            pose = T_tgt[i].copy()
            r = res[i]
            if i in reserved:
                self.world.set_observed_obstacle(slot, *reserved[i])
            else:
                if r["status"] == "ok" and "offset_mm" in r:
                    Rbb = self.T_base_build[:3, :3]
                    dz = r.get("top_dz_mm", 0) if r.get("height_referenced") else 0
                    pose[:3, 3] += Rbb @ np.r_[r["offset_mm"], dz] / 1000
                    pose[:3, :3] = Rbb @ g.rot_z(np.radians(r["yaw_error_deg"])) @ Rbb.T @ pose[:3, :3]
                self.world.set_block(slot, pose, kind)
            self.slot_of[i] = slot
            self.shift[i] = pose[:3, 3] - T_tgt[i][:3, 3]
            self.supply.append(SupplyBlock(slot, structure.blocks[i].orient, pose, used=True, refined=True, kind=kind))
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
        stock = [s for s in self.supply if s.kind == step.kind and not s.used]
        counts = Counter(s.orient for s in stock)
        stray = {s.orient for s in stock if _inside(self.cfg.build_polygon(0.03), s.T[:2, 3])}
        if not stock:
            raise NoPickPlan(f"no confirmed {step.kind} stock for block {step.block}")
        # Prefer a measured part already in the build area or in the requested resting
        # pose. Before converting another part, leave matching stock for later steps.
        # For equal stock priorities prefer a direct grip over two trips through staging.
        allowed = self._routes()
        choices = []
        for source in counts:
            reserved = source != step.orient and counts[source] <= self._future_orients[step.kind, source]
            direct = {source, step.orient} != {"side", "flat"}
            if source == "upright" and step.orient == "flat" and self.mo.get("knock_mode", "auto") != "auto":
                direct = False
            fewest_failures = min(s.failed for s in stock if s.orient == source)
            for staged in ((False, True) if direct else (True,)):
                if self._route(source, step.orient, staged) not in allowed:
                    continue
                priority = (source not in stray, fewest_failures, reserved, staged, source != step.orient,
                            source != "upright", source)
                choices.append((priority, source, staged))
        if not choices:
            seen = ", ".join(f"{n} {POSE_TEXT[pose]}" for pose, n in sorted(counts.items()))
            raise NoPickPlan(f"no {step.kind} block {POSE_TEXT[step.orient]} is left for block #{step.block} "
                             f"(seen: {seen}; permitted pick routes: {', '.join(allowed)})")
        problems = {}

        def record(route, error):
            problems[route] = str(error)
            self.log(f"  block #{step.block}, {route}: {error}")

        for _, source, staged_move in sorted(choices):
            route = f"{'stage' if staged_move else 'direct'} {source} to {step.orient}"
            try:
                self._plan_tick()
                if not staged_move:
                    try:
                        return self.do_pick_place(step, source, f"{source} to {step.orient}")
                    except NoPickPlan as e:
                        if source != "upright" or step.orient != "upright" or "angled" not in allowed:
                            raise
                        record(route, e)
                        route = "angled upright pick"
                    # All ordinary top picks failed. Keep the block standing with
                    # a side contact if both the approach and the release are reachable.
                    return self.do_pick_place(step, source, "angled upright pick", angled_upright=True)
                if source == "upright" and step.orient == "flat":
                    route = "produce flat stock"
                    return self.do_flat(step)
                # Flat and side cannot be rotated into each other within the jaw stroke.
                # High or obstructed structures can also require a top-down final placement.
                stage_orient = "upright" if {source, step.orient} == {"side", "flat"} else step.orient
                if source == "upright" and step.orient == "side":
                    stage_orient = "upright"
                staged, direction = self._stage(step, source, stage_orient)
                if direction is not None:
                    if not self._knock(step, staged, direction):
                        raise TaskError("could not confirm the staged block after knock-down")
                route = f"re-grasp after staging {source} stock for {step.orient}"
                return self.do_pick_place(step, staged.orient, "after staging", source_slot=staged.idx)
            except NoPickPlan as e:
                record(route, e)
        raise NoPickPlan(f"no feasible route for block #{step.block} ({step.kind} {step.orient}). "
                         + _route_summary(problems, "no matching stock pose"))

    # ------------------------------------------------------------------ verification
    def verify(self, structure: Structure, upto: list[int] | None = None, height_offset: float = 0.0) -> dict:
        ws = self.cfg["workspace"]
        ids = list(range(len(structure.blocks))) if upto is None else upto
        boxes = [(structure.blocks[i].lo(self.cfg), structure.blocks[i].hi(self.cfg)) for i in ids]
        top = max((b[1][2] for b in boxes), default=0.0) / 1000.0
        frame, Tbc = self.look(ws["build"]["center"], max(ws["observe_height"], top + 0.33) + height_offset,
                               np.radians(ws["build"]["yaw_deg"]), "verify")
        marker = self._check_build_marker("verification", frame, Tbc)
        res = pc.measure_structure(frame, Tbc, self.cfg, self.T_base_build, boxes, self.table)
        if marker is not None:
            res["corner_marker"] = marker
        for r, i in zip(res["blocks"], ids):
            r["block"] = i
        return res

    def _confirm_loaded_outlines(self, structure, result):
        """A visible change in a supporting face needs parallax. Never extract the loaded part."""
        ids = [r["block"] for r in result["blocks"]]
        loaded = {i for j in ids for i, _ in structure.supporters(j, self.cfg)}
        doubtful = [(j, r) for j, r in enumerate(result["blocks"])
                    if r["block"] in loaded and r["status"] == "shifted" and "offset_mm" in r]
        if not doubtful:
            return
        boxes = [(structure.blocks[i].lo(self.cfg), structure.blocks[i].hi(self.cfg)) for i in ids]
        height = max(self.cfg["workspace"]["observe_height"], max(hi[2] for _, hi in boxes) / 1000 + 0.34)
        yaw = np.radians(self.cfg["workspace"]["build"]["yaw_deg"])
        targets = A.target_poses(structure, self.cfg, self.T_base_build)
        blocked = []
        for idx, first in doubtful:
            bi = first["block"]
            first_xy = np.asarray(result["camera_xy"])
            xy, axis = targets[bi][:2, 3], self.T_base_build[:2, 0]
            looks = sorted((xy + 0.055 * axis, xy - 0.055 * axis), key=lambda p: -np.linalg.norm(p - first_xy))
            if np.linalg.norm(looks[1] - first_xy) < 0.03:
                looks[1] = xy + 0.055 * self.T_base_build[:2, 1]
            evidence, chosen = [(first_xy, first)], None
            for spot in looks:
                try:
                    f, Tbc = self.look(spot, height, yaw, "inspect loaded support")
                except (TaskError, P.PlanError):
                    continue
                r = pc.measure_structure(f, Tbc, self.cfg, self.T_base_build, boxes, self.table_build)["blocks"][idx]
                camera = Tbc[:2, 3]
                if "offset_mm" in r and r["status"] in ("ok", "shifted"):
                    for other_cam, other in evidence:
                        if (np.linalg.norm(camera - other_cam) >= 0.030 and other["status"] == r["status"]
                                and "offset_mm" in other
                                and np.linalg.norm(np.subtract(other["offset_mm"], r["offset_mm"])) <= 3.5
                                and abs(g.wrap_pi(2 * np.radians(other["yaw_error_deg"] - r["yaw_error_deg"]))) <= np.radians(8)):
                            chosen = r
                            break
                evidence.append((camera, r))
                if chosen is not None:
                    break
            first_pose = {**(chosen or first), "block": bi, "status": chosen["status"] if chosen else "unknown"}
            first_pose["outline_checks"] = [{"camera_xy": cam.tolist(), "status": r["status"],
                                             "yaw_error_deg": r.get("yaw_error_deg"), "offset_mm": r.get("offset_mm")}
                                            for cam, r in evidence]
            result["blocks"][idx] = first_pose
            if first_pose["status"] != "ok":
                blocked.append(bi)
        result["ok"] = all(r["status"] in ("ok", "occluded") for r in result["blocks"])
        if blocked:
            raise UncertainPlacement(f"loaded block(s) {blocked} shifted or could not be confirmed from independent "
                                     "depth outlines; left the supports in place")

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
        status = self.check_placed(structure, step, ids)
        if status.startswith("ended up") and slot in self.world.block_T:
            self.log(f"  final repair: re-grasping the measured {step.kind} block #{i} once")
            self.do_pick_place(step, step.orient, "final correction", source_slot=slot)
            status = self.check_placed(structure, step, ids)
            if status == "ok":
                report.final_repairs.append(i)
        report.verify = self._latest_verification

    # ------------------------------------------------------------------ the task
    def run(self, structure: Structure, final_verify: bool = True) -> Report:
        rep = Report()
        self.marker_checks = rep.marker_checks
        self._latest_verification = None
        self._last_place = None
        self.release_bias.clear()
        self.inventory = None
        self.contacts.clear()
        self.robot_time = 0.0
        t_start = time.monotonic()
        n = len(structure.blocks)
        active_step = None
        try:
            if self._guard():
                self.log("wrist contact feedback enabled: release when the support is felt")
            else:
                why = "contact feedback disabled" if not self.mo.get("guarded_place", True) else "no wrist force signal"
                self.log(f"{why}: release {self.mo['place_drop'] * 1000:.1f} mm above the expected support")
            self.bk.set_gripper(False)
            self.opening = self.open_w
            self.emit(type="stage", stage="scan")
            dets = self.scan(need=0)
            placed = self._adopt_existing(structure)
            self._check_build_occupancy()
            needed = self.complete_supply_scan(structure, placed, dets)
            self._report_inventory(needed)
            for kind in self.cfg.block_kinds:
                have = sum(not s_.used and s_.kind == kind for s_ in self.supply)
                need = needed[kind]
                if have < need:
                    raise TaskError(f"only {have} usable {kind} block(s) seen but {need} are needed. "
                                    f"Separate the blocks so the camera can see each top face inside the supply area.")
            self.emit(type="stage", stage="plan")
            occupied = {i: (self.world.block_T[self.slot_of[i]], self.world.block_dims(self.slot_of[i]))
                        for i in placed} if self.unconfirmed_existing else None
            steps = A.plan_assembly(structure, self.cfg, self.gw, self.T_base_build, placed=placed,
                                    occupied=occupied, skipped=self._blocked_by_existing(structure),
                                    stock_orients={k: {s.orient for s in self.supply if s.kind == k and not s.used}
                                                   for k in self.cfg.block_kinds} if occupied else None)
            self.emit(type="plan", steps=[s_.to_json() for s_ in steps])
            if len(self._routes()) < len(ROUTES):
                self.log(f"pick routes permitted: {', '.join(self._routes())}")
            shortfall = self.stock_shortfall(Counter((s_.kind, s_.orient) for s_ in steps))
            while shortfall and self._operator_lays_out_stock(shortfall):
                self.refresh_supply(steps)
                shortfall = self.stock_shortfall(Counter((s_.kind, s_.orient) for s_ in steps))
            if shortfall:
                raise TaskError(shortfall)
            if placed:
                self.log(f"resuming: block(s) {sorted(placed)} of the structure already stand in the build area")
            self.log("build order: " + ", ".join(f"#{s_.block}({s_.orient})" for s_ in steps))
            self._side_left = Counter(st.kind for st in steps if st.orient == "side")
            if self._side_left:
                self._side_ok = {sb.idx for sb in self.supply if sb.orient == "upright" and self._side_left[sb.kind]
                                 and not sb.used and self._side_capable(sb, steps)}
                self.log(f"  {len(self._side_ok)} supply block(s) can be taken from the side - kept for the "
                         f"{sum(self._side_left.values())} 'side' step(s)")
            unavailable = dict(self.unconfirmed_existing)
            done = sorted(placed - unavailable.keys())
            for i, reason in unavailable.items():
                rep.steps.append({"block": i, "kind": structure.blocks[i].kind or self.cfg.default_kind,
                                  "state": "unconfirmed", "attempts": 0, "reason": reason})
            tries = max(1, 1 + int(self.mo.get("step_retries", 2)))
            for k, step in enumerate(steps):
                self._future_orients = Counter((st.kind, st.orient) for st in steps[k + 1:])
                self.bk.check_stop()
                t0 = time.monotonic()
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
                fallen_slot = None
                top_down_repair = False
                searched_for_route = False
                self._fallen_post = None
                self._stand_failed = set()
                def by_hand(sb=None):
                    # The operator put the block at its target: check it like any release.
                    self._adopt_by_hand(step, sb)
                    if not (self.verify_each or self.cfg["workspace"].get("corner_marker")):
                        return True
                    occupied = done + [i for i in unavailable if i in self.slot_of] + [step.block]
                    try:
                        result = self.check_placed(structure, step, occupied)
                    except (BoundedPlacement, UncertainPlacement) as check:
                        result = str(check)
                    if result != "ok":
                        self.log(f"  block #{step.block} placed by hand: {result}")
                    return result == "ok"
                hand_placed = False
                self._operator_skipped = None
                for attempt in count():
                    if attempt >= tries:
                        break
                    active_step = (k, step, attempt)
                    final = attempt == tries - 1
                    self._manipulated_this_attempt = False
                    self._plan_t0 = None
                    try:
                        if self.supply_dirty:
                            self.refresh_supply(steps[k:])
                        if step.block not in self.slot_of:   # a failed camera move can leave a real block in the slot
                            try:
                                if repair_slot is None and self._stand_up_fallen(step, fallen_slot):
                                    fallen_slot = None   # the fallen post itself, turned upright in the hand
                                else:
                                    if self._clear_build(step, fallen_slot):
                                        top_down_repair = True
                                    fallen_slot = None
                                    if repair_slot is not None:
                                        self.do_pick_place(step, step.orient, "correcting a shifted block",
                                                           source_slot=repair_slot)
                                    elif top_down_repair:
                                        try:
                                            self.do_pick_place(step, "upright", "top-down replacement after a fall")
                                        except NoPickPlan as e:
                                            if searched_for_route or final:
                                                msg = f"no verified top-down replacement for upright block #{step.block}: {e}"
                                                if self._fallen_post is not None:
                                                    raise FallenPost(msg, self._fallen_post) from e
                                                raise BoundedPlacement(msg) from e
                                            self._recover(steps[k:], blocked_pose=(step.kind, "upright"))
                                            searched_for_route = True
                                            continue
                                    else:
                                        self._do_step(step)
                            except FallenPost as e:
                                if not self._operator_stands_up(step, e):
                                    raise
                        slot = self.slot_of[step.block]
                        verify_release = self.verify_each or self.cfg["workspace"].get("corner_marker")
                        occupied = done + [i for i in unavailable if i in self.slot_of] + [step.block]
                        status = self.check_placed(structure, step, occupied) if verify_release else "ok"
                    except BoundedPlacement as e:
                        choice = self._operator_resolves(step, str(e), retry=False)
                        if choice == "stop":
                            raise UncertainPlacement(f"stopped by the operator: {e}") from e
                        if choice == "placed" and by_hand():
                            hand_placed = True
                            break
                        unavailable[step.block] = str(e)
                        rep.steps.append({"block": step.block, "kind": step.kind, "state": "unconfirmed",
                                          "attempts": attempt + 1, "reason": str(e)})
                        self.emit(type="step", index=k, total=len(steps), block=step.block,
                                  state="unconfirmed", info={"reason": str(e)})
                        self.log(f"  {e}; continuing independent steps")
                        break
                    except UncertainPlacement as e:
                        if str(e).startswith("stopped by the operator"):
                            raise
                        if self._operator_resolves(step, str(e), retry=False, skip=False) == "placed" and by_hand():
                            hand_placed = True
                            break
                        raise
                    except (TaskError, P.PlanError) as e:
                        self._check_recovery_hand()
                        empty_site = step.block not in self.slot_of and repair_slot is None and not top_down_repair
                        plan_only = empty_site and isinstance(e, NoPickPlan) and not self._manipulated_this_attempt
                        if isinstance(e, NoPickPlan) and not self._manipulated_this_attempt:
                            try:
                                self._log_occupants(step)
                            except Exception as diag:    # diagnostics never change the outcome
                                self.log(f"  (planning-world listing unavailable: {diag})")
                        empty_pick = empty_site and isinstance(e, EmptyPick) and e.supply_slot is not None
                        if isinstance(e, LostOnCarry):
                            if e.source is None:
                                raise UncertainPlacement(f"lost block {step.block}: unknown source") from e
                            recovered = self._locate_failed_pick(step, steps[k:], e.source.T.copy(), source_slot=e.source.idx)
                            if not final:
                                continue
                            if not empty_site:
                                raise
                        else:
                            recovered = None
                        if empty_pick:
                            # Nothing was lifted or carried. Reconcile the stock at the failed grasp.
                            self.refresh_supply(steps[k:])
                            if not final:
                                continue
                        if recovered or empty_pick or (plan_only and (searched_for_route or final)):
                            reason = f"{e}; {recovered}" if recovered else str(e)
                            choice = self._operator_resolves(step, reason)
                            if choice == "stop":
                                raise UncertainPlacement(f"stopped by the operator: {reason}") from e
                            if choice == "placed" and by_hand():
                                hand_placed = True
                                break
                            if choice == "retry":
                                self.refresh_supply(steps[k:])
                                searched_for_route = False
                                tries = max(tries, attempt + 2)
                                continue
                            unavailable[step.block] = reason
                            rep.steps.append({"block": step.block, "kind": step.kind, "state": "failed", "placed": False,
                                              "attempts": attempt + 1, "reason": reason})
                            self.emit(type="step", index=k, total=len(steps), block=step.block,
                                      state="failed", info={"reason": reason})
                            self.log(f"  block #{step.block}: {reason}; leaving its site empty "
                                     "and continuing independent steps")
                            break
                        item = next((s for s in self.supply if s.idx == repair_slot), None)
                        if (final and isinstance(e, NoPickPlan) and not self._manipulated_this_attempt
                                and item is not None and self.world.block_T.get(repair_slot) is not None):
                            # The shifted block was measured and has not been touched since: as after a
                            # repeated shift, keep it as an obstacle and build what does not depend on it.
                            reason = f"left at its measured pose, {e}"
                            choice = self._operator_resolves(step, reason, retry=False)
                            if choice == "stop":
                                raise UncertainPlacement(f"stopped by the operator: {reason}") from e
                            if choice == "placed" and by_hand(item):
                                hand_placed = True
                                break
                            item.used = True
                            unavailable[step.block] = reason
                            rep.steps.append({"block": step.block, "kind": step.kind, "state": "failed",
                                              "attempts": attempt + 1, "reason": reason})
                            self.emit(type="step", index=k, total=len(steps), block=step.block,
                                      state="failed", info={"reason": reason})
                            self.log(f"  block #{step.block} {reason}; continuing independent steps")
                            break
                        if final:
                            raise
                        if plan_only:
                            self.log(f"  {e} - checking for an alternative {step.kind} {step.orient} supply block")
                            self._recover(steps[k:], blocked_pose=(step.kind, step.orient))
                            searched_for_route = True
                            continue
                        self.log(f"  {e} - looking at the table again and trying this step once more")
                        self._recover(steps[k:])
                        continue
                    if status == "ok":
                        break
                    missing = status.startswith("is missing")
                    if missing:
                        last = self._last_place
                        source = last.get("source_pose") if last and last["key"][0] == step.block else None
                        recovered = self._locate_failed_pick(step, steps[k:], source)
                    if final:
                        choice = self._operator_resolves(step, status, retry=missing)
                        if choice == "stop":
                            raise UncertainPlacement(f"stopped by the operator: block #{step.block} {status}")
                        if choice == "placed" and by_hand(next((s for s in self.supply if s.idx == slot), None)):
                            hand_placed = True
                            break
                        if choice == "retry":
                            self.refresh_supply(steps[k:])
                            tries = max(tries, attempt + 2)
                            repair_slot = fallen_slot = None
                            top_down_repair = False
                            continue
                        if missing:
                            status = f"target empty in two views; {recovered}"
                        else:
                            item = next((s for s in self.supply if s.idx == slot), None)
                            if item is None or self.world.block_T.get(slot) is None:
                                raise TaskError(f"lost block {step.block} after {tries} attempts: {status}")
                            item.used = True    # preserve the measured occupied volume in the planning scene
                        unavailable[step.block] = status
                        rep.steps.append({"block": step.block, "kind": step.kind, "state": "failed",
                                          "attempts": tries, "reason": status, **({"placed": False} if missing else {})})
                        self.emit(type="step", index=k, total=len(steps), block=step.block, state="failed", info={"reason": status})
                        self.log(f"  block #{step.block} after {tries} attempts: {status}; continuing independent steps")
                        break
                    self.log(f"  block #{step.block} {status} - doing this step again")
                    repair_slot = slot if status.startswith("ended up") else None
                    fallen_slot = slot if step.orient == "upright" and status.startswith("fell from") else None
                    if step.orient == "upright":
                        top_down_repair = True
                active_step = None
                self.release_bias.clear()  # a later disturbance needs a new measurement at that site
                if step.block in unavailable:
                    continue
                if step.orient == "side":
                    self._side_left[step.kind] -= 1
                done.append(step.block)
                info = {"block": step.block, "kind": step.kind, "orient": step.orient, "attempts": attempt + 1,
                        "plan_s": round(time.monotonic() - t0, 2),
                        "robot_s": round(self.robot_time - rt0, 1)}
                rep.steps.append(info)
                self.emit(type="step", index=k, total=len(steps), block=step.block, orient=step.orient, state="done", info=info)
            if unavailable:
                rep.verify = self.verify(structure) if final_verify else None
                self.go_home()
                unplaced = [f"#{s['block']}: {s['reason']}" for s in rep.steps if s.get("placed") is False]
                detail = ("; " + "; ".join(unplaced)) if unplaced else ""
                raise TaskError(f"partial build: {len(done)}/{n} blocks completed; unconfirmed blocks {sorted(unavailable)}{detail}")
            if final_verify:
                self.note("Verifying the structure", "wrist depth vs. expected height map")
                rep.verify = self._latest_verification or self.verify(structure)
                if not rep.verify.get("ok") and not self.mo.get("strict_checks", False):
                    # Every block was checked when it was released. Look once more and correct a single
                    # unloaded block that moved afterwards; anything else is reported, never a failure.
                    try:
                        rep.verify = self.verify(structure, height_offset=0.035)
                        if not rep.verify.get("ok"):
                            self._repair_final_shift(structure, rep)
                    except (TaskError, P.PlanError, A.AssemblyError) as e:
                        self.log(f"final correction skipped ({e})")
                    notes = [f"#{r['block']} {r['status']}" for r in (rep.verify or {}).get("blocks", [])
                             if r["status"] not in ("ok", "occluded")]
                    if notes:
                        self.log("final look: " + ", ".join(notes) + " (reported only; the structure is left as it stands)")
                elif not rep.verify.get("ok"):
                    self._confirm_loaded_outlines(structure, rep.verify)
                if not rep.verify.get("ok") and self.mo.get("strict_checks", False):
                    # A second, slightly higher view distinguishes temporary dropout from a real miss.
                    rep.verify = self.verify(structure, height_offset=0.035)
                    if not rep.verify.get("ok"):
                        self._confirm_loaded_outlines(structure, rep.verify)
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
            if isinstance(e, UncertainPlacement) and active_step is not None:
                index, step, attempt = active_step
                rep.steps.append({"block": step.block, "kind": step.kind, "state": "unconfirmed",
                                  "attempts": attempt + 1, "reason": rep.error})
                self.emit(type="step", index=index, total=len(steps), block=step.block,
                          state="unconfirmed", info={"reason": rep.error})
            self.log(f"FAILED: {e}")
            self.bk.annotate("FAILED", str(e)[:90])
        rep.duration = time.monotonic() - t_start
        rep.robot_time = self.robot_time
        rep.inventory = self.inventory
        self.emit(type="done", report=rep.to_json())
        return rep
