"""Classical motion planning on top of :class:`PlanningWorld`.

  * joint-space planning: straight line if free, otherwise RRT-Connect + shortcut smoothing
  * Cartesian straight-line moves with closed-form IK continuity
  * time parameterisation under joint velocity / acceleration (and optional TCP speed) limits
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import geometry as g
from .world import PlanningWorld

W_JOINT = np.array([1.0, 1.0, 1.0, 0.6, 0.6, 0.35])     # distance metric weights


class PlanError(Exception):
    pass


@dataclass
class Trajectory:
    t: np.ndarray        # (N,)
    q: np.ndarray        # (N, 6)
    qd: np.ndarray       # (N, 6)
    label: str = ""

    @property
    def duration(self) -> float:
        return float(self.t[-1])

    def sample(self, t: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = np.clip(t, 0.0, self.t[-1])
        i = np.clip(np.searchsorted(self.t, t, side="right") - 1, 0, len(self.t) - 2)
        h = (self.t[i + 1] - self.t[i])[..., None]
        s = np.divide((t - self.t[i])[..., None], h, out=np.zeros_like(h, dtype=float), where=h > 0.)
        # cubic Hermite between samples
        q0, q1, v0, v1 = self.q[i], self.q[i + 1], self.qd[i], self.qd[i + 1]
        h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
        h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
        q = h00 * q0 + h10 * h * v0 + h01 * q1 + h11 * h * v1
        qd = (1 - s) * v0 + s * v1
        return q, qd

    def controller_waypoints(self):
        """Position and velocity knots sent to the ROS trajectory controller, including the planned start."""
        dt = 0.04
        times = np.minimum(np.arange(int(np.ceil(self.duration / dt)) + 1) * dt, self.duration)
        if len(times) > 2 and times[-1] - times[-2] < 0.012:
            times = np.delete(times, -2)
        q, qd = self.sample(times)
        qd[-1] = 0.
        return Trajectory(times, q, qd, self.label)


# ----------------------------------------------------------------------------- joint space
def _steps(qa, qb, res):
    n = int(np.ceil(np.abs(qb - qa).max() / res))
    return max(n, 1)


def edge_free(world: PlanningWorld, qa, qb, res: float = 0.010, **kw) -> bool:
    n = _steps(qa, qb, res)
    # check the far end first, then bisect-ish order to fail fast
    order = sorted(range(1, n + 1), key=lambda i: -abs(i - n / 2))
    for i in order:
        if not world.free(qa + (qb - qa) * (i / n), **kw):
            return False
    return True


def _rrt_connect(world: PlanningWorld, q0, q1, rng, max_iter=4000, step=0.25, **kw):
    ta, tb = [(q0, -1)], [(q1, -1)]

    def nearest(tree, q):
        d = [np.linalg.norm((n[0] - q) * W_JOINT) for n in tree]
        return int(np.argmin(d))

    def extend(tree, q):
        i = nearest(tree, q)
        qn = tree[i][0]
        v = q - qn
        dist = np.linalg.norm(v * W_JOINT)
        qnew = q if dist <= step else qn + v * (step / dist)
        if edge_free(world, qn, qnew, **kw):
            tree.append((qnew, i))
            return len(tree) - 1, dist <= step
        return None, False

    def path_to_root(tree, i):
        out = []
        while i != -1:
            out.append(tree[i][0])
            i = tree[i][1]
        return out

    lo, hi = world.lo, world.hi
    # bias sampling towards the box spanned by start/goal (inflated)
    blo = np.maximum(lo, np.minimum(q0, q1) - 0.8)
    bhi = np.minimum(hi, np.maximum(q0, q1) + 0.8)
    for it in range(max_iter):
        qs = rng.uniform(blo, bhi) if rng.random() < 0.7 else rng.uniform(lo, hi)
        ia, _ = extend(ta, qs)
        if ia is not None:
            # greedy connect from the other tree
            target = ta[ia][0]
            while True:
                ib, reached = extend(tb, target)
                if ib is None:
                    break
                if reached:
                    pa = path_to_root(ta, ia)[::-1]
                    pb = path_to_root(tb, ib)
                    path = pa + pb[1:]
                    if not np.allclose(path[0], q0):
                        path = path[::-1]
                    return path
        ta, tb = tb, ta
    return None


def _shortcut(world: PlanningWorld, path, rng, iters=150, **kw):
    path = [np.array(p) for p in path]
    for _ in range(iters):
        if len(path) <= 2:
            break
        # pick two points anywhere along the polyline
        L = np.cumsum([0] + [np.linalg.norm((path[i + 1] - path[i]) * W_JOINT) for i in range(len(path) - 1)])
        if L[-1] < 1e-9:
            break
        s0, s1 = sorted(rng.uniform(0, L[-1], 2))
        if s1 - s0 < 0.05:
            continue
        i0 = int(np.searchsorted(L, s0, side="right") - 1)
        i1 = int(np.searchsorted(L, s1, side="right") - 1)
        i0, i1 = min(i0, len(path) - 2), min(i1, len(path) - 2)
        if i0 == i1:
            continue
        pa = path[i0] + (path[i0 + 1] - path[i0]) * ((s0 - L[i0]) / max(L[i0 + 1] - L[i0], 1e-12))
        pb = path[i1] + (path[i1 + 1] - path[i1]) * ((s1 - L[i1]) / max(L[i1 + 1] - L[i1], 1e-12))
        if world.free(pa, **kw) and edge_free(world, pa, pb, **kw):
            path = path[:i0 + 1] + [pa, pb] + path[i1 + 1:]
    # drop duplicates
    out = [path[0]]
    for p in path[1:]:
        if np.abs(p - out[-1]).max() > 1e-6:
            out.append(p)
    return out


class JointPath(list):
    """Waypoints of a collision-checked joint path plus the check they passed (``free(q) -> bool``),
    so that later corner rounding can be verified against the same obstacles."""
    free = None
    round_corners = True


def plan_joint(world: PlanningWorld, q0, q1, seed: int = 0, **kw) -> list[np.ndarray]:
    """Collision-free joint path q0 -> q1 (list of waypoints).  Raises PlanError."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    v = world.violation(q0, **kw)
    if v:
        raise PlanError(f"start state in collision ({v})")
    v = world.violation(q1, **kw)
    if v:
        raise PlanError(f"goal state in collision ({v})")
    if edge_free(world, q0, q1, **kw):
        out = JointPath([q0, q1])
        out.free = lambda q: world.free(q, **kw)
        return out
    rng = np.random.default_rng(seed)
    # Leave a small interpolation margin around obstacles when shortening the RRT path.
    # For a path starting close to a surface, fall back to the caller's original clearance.
    guarded = dict(kw)
    clearance = kw.get("clearance")
    clearance = world.cfg["motion"]["clearance"] if clearance is None else clearance
    finger_clearance = kw.get("finger_clearance")
    guarded["clearance"] = clearance + 0.002
    guarded["finger_clearance"] = (clearance if finger_clearance is None else finger_clearance) + 0.002
    for attempt in range(3):
        limits = guarded if attempt == 0 and world.free(q0, **guarded) and world.free(q1, **guarded) else kw
        path = _rrt_connect(world, q0, q1, rng, **limits)
        if path is not None:
            out = JointPath(_shortcut(world, path, rng, **limits))
            if not all(edge_free(world, a, b, res=0.003, **kw) for a, b in zip(out, out[1:])):
                continue
            # The extra 2 mm only steered the search; the trajectory must still keep the caller's clearance.
            out.free = lambda q: world.free(q, **kw)
            return out
    raise PlanError("RRT-Connect found no path")


# ----------------------------------------------------------------------------- cartesian
def plan_cartesian(world: PlanningWorld, q0, T_goal: np.ndarray, step: float = 0.004, rot_step: float = 0.05,
                   max_jump: float = 0.35, **kw) -> list[np.ndarray]:
    """Straight TCP line from fk(q0) to T_goal, tracked with closed-form IK.  Raises PlanError."""
    q0 = np.asarray(q0, float)
    T0 = world.fk(q0)
    dist = np.linalg.norm(T_goal[:3, 3] - T0[:3, 3])
    ang = g.rot_angle(T0[:3, :3], T_goal[:3, :3])
    n = int(max(np.ceil(dist / step), np.ceil(ang / rot_step), 1))
    path = JointPath([q0])
    path.free = lambda q: world.free(q, **kw)
    path.round_corners = False
    v = world.violation(q0, **kw)
    if v:
        raise PlanError(f"Cartesian start blocked: {v}")
    q = q0
    for i in range(1, n + 1):
        T = g.interp_T(T0, T_goal, i / n)
        sols = world.ik(T, seed=q)
        if not sols:
            raise PlanError("no IK along the Cartesian segment")
        qn = sols[0]
        if np.abs(qn - q).max() > max_jump * max(1.0, 3.0 / n):
            raise PlanError("IK branch jump along the Cartesian segment")
        # Even a short TCP move can sweep the wrist a long way near an IK singularity.
        parts = _steps(q, qn, 0.010)
        for part in range(1, parts + 1):
            v = world.violation(q + (qn - q) * (part / parts), **kw)
            if v:
                raise PlanError(f"Cartesian segment blocked: {v}")
        path.append(qn)
        q = qn
    return path


# ----------------------------------------------------------------------------- time parameterisation
def _densify(path, res=0.02, min_segments=16):
    """Subdivide a waypoint path; short moves get a finer step so that the velocity profile
    (which is zero at both end nodes) always has enough interior nodes."""
    pts = [np.asarray(p, float) for p in path]
    total = sum(float(np.abs(b - a).max()) for a, b in zip(pts[:-1], pts[1:]))
    if total > 0:
        res = min(res, total / min_segments)
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = _steps(a, b, res)
        for i in range(1, n + 1):
            out.append(a + (b - a) * (i / n))
    return np.array(out)


def _smooth_corners(P: np.ndarray, window: int = 9, passes: int = 2) -> np.ndarray:
    """Moving-average smoothing with fixed end points (rounds off polyline corners)."""
    if len(P) < window + 2:
        return P
    Q = P.copy()
    k = window // 2
    for _ in range(passes):
        pad = np.vstack([np.repeat(Q[:1], k, 0), Q, np.repeat(Q[-1:], k, 0)])
        c = np.cumsum(np.vstack([np.zeros((1, Q.shape[1])), pad]), 0)
        Q = (c[window:] - c[:-window]) / window
        Q[0], Q[-1] = P[0], P[-1]
    return Q


def retime(path, vmax, amax, tcp_vmax=None, fk=None, dt: float = 0.01,
           smooth: bool = True, label: str = "") -> Trajectory:
    """Time-parameterise a joint path: numerical forward/backward pass along the arc length
    (velocity, acceleration and optional TCP speed limits; zero velocity at both ends)."""
    vmax, amax = np.asarray(vmax, float), np.asarray(amax, float)
    P = _densify(path)
    if len(P) < 2 or np.abs(P[-1] - P[0]).max() < 1e-9 and len(P) <= 2:
        q = np.asarray(path[0], float)
        return Trajectory(np.array([0.0, dt]), np.array([q, q]), np.zeros((2, 6)), label)
    free = getattr(path, "free", None)
    if smooth and free is not None and path.round_corners and len(path) > 2:
        Ps = _smooth_corners(P)
        # rounding a corner of a planned polyline cuts towards the obstacle it went around: keep it only if still free
        if all(free(q) for q in Ps):
            P = Ps
    dP = np.diff(P, axis=0)
    ds = np.linalg.norm(dP, axis=1)
    keep = ds > 1e-10
    if not np.all(keep):
        P = np.vstack([P[:1], P[1:][keep]])
        dP = np.diff(P, axis=0)
        ds = np.linalg.norm(dP, axis=1)
    if len(P) < 2:
        q = np.asarray(path[0], float)
        return Trajectory(np.array([0.0, dt]), np.array([q, q]), np.zeros((2, 6)), label)
    n = len(P)
    s = np.concatenate([[0], np.cumsum(ds)])
    tang = dP / ds[:, None]                                   # per segment
    # per-node tangent & curvature
    t_node = np.vstack([tang[:1], (tang[:-1] + tang[1:]) / 2, tang[-1:]])
    curv = np.zeros_like(P)
    if n > 2:
        curv[1:-1] = (tang[1:] - tang[:-1]) / ((ds[1:] + ds[:-1]) / 2)[:, None]
    eps = 1e-9
    v_lim = np.min(vmax / (np.abs(t_node) + eps), axis=1)
    with np.errstate(divide="ignore"):
        v_curv = np.sqrt(np.min(0.5 * amax / (np.abs(curv) + eps), axis=1))
    v_lim = np.minimum(v_lim, v_curv)
    if tcp_vmax is not None and fk is not None:
        X = np.array([fk(q)[:3, 3] for q in P])
        dx = np.linalg.norm(np.diff(X, axis=0), axis=1)
        ratio = dx / ds                                       # metres per rad of arc length
        r_node = np.concatenate([ratio[:1], np.maximum(ratio[:-1], ratio[1:]), ratio[-1:]])
        cap = tcp_vmax(X) if callable(tcp_vmax) else tcp_vmax
        v_lim = np.minimum(v_lim, cap / (r_node + 1e-6))
    a_lim = np.min(0.5 * amax / (np.abs(t_node) + eps), axis=1)
    v = v_lim.copy()
    v[0] = v[-1] = 0.0
    for i in range(n - 1):                                    # forward: acceleration
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2 * min(a_lim[i], a_lim[i + 1]) * ds[i]))
    for i in range(n - 2, -1, -1):                            # backward: deceleration
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * min(a_lim[i], a_lim[i + 1]) * ds[i]))
    seg_t = 2 * ds / np.maximum(v[:-1] + v[1:], 1e-6)
    t = np.concatenate([[0], np.cumsum(seg_t)])
    T = max(float(t[-1]), dt)
    m = int(np.ceil(T / dt))
    tt = np.linspace(0, T, m + 1)
    ss = np.interp(tt, t, s)
    q = np.column_stack([np.interp(ss, s, P[:, j]) for j in range(P.shape[1])])
    qd = np.gradient(q, tt, axis=0) if len(tt) > 2 else np.zeros_like(q)
    qd[0] = qd[-1] = 0.0
    tr = Trajectory(tt, q, qd, label)
    if free is not None and len(path) > 2:
        controller = tr.controller_waypoints()
        h = np.diff(controller.t)[:, None]
        # Bound each Hermite cubic's joint speed by its three derivative control points.
        start, end = controller.qd[:-1] * h, controller.qd[1:] * h
        middle = 3 * np.diff(controller.q, axis=0) - start - end
        extent = np.maximum.reduce([abs(start), abs(middle), abs(end)]).max(axis=1)
        parts = np.maximum(2, np.ceil(extent / 0.010).astype(int))
        times = np.concatenate([np.linspace(a, b, n + 1)[1:]
                                for a, b, n in zip(controller.t, controller.t[1:], parts)])
        points, _ = controller.sample(times)
        if not all(free(point) for point in points):
            raise PlanError(f"controller interpolation blocked during {label or 'motion'}")
    return tr


def concat(trajs: list[Trajectory], label: str = "") -> Trajectory:
    t, q, qd, off = [], [], [], 0.0
    for k, tr in enumerate(trajs):
        sl = slice(0 if k == 0 else 1, None)
        t.append(tr.t[sl] + off)
        q.append(tr.q[sl])
        qd.append(tr.qd[sl])
        off += tr.duration
    return Trajectory(np.concatenate(t), np.vstack(q), np.vstack(qd), label)
