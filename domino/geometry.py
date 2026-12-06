"""Small SE(3) toolbox (pure numpy) + the domino block frame conventions.

Block local frame:  x = L (longest, 50 mm),  y = W (25 mm),  z = T (thickness, 10 mm).

Resting orientations (``orient``) and what ``yaw`` means for each of them:

    flat     rests on the L x W face   (height T).  yaw = heading of the L axis.
    side     rests on the L x T face   (height W).  yaw = heading of the L axis.
    upright  rests on the W x T face   (height L).  yaw = heading of the W axis.

i.e. yaw is always the heading (about world +z) of the longest horizontal edge, so at yaw = 0 the
axis-aligned extents are  flat (L, W, T),  side (L, T, W),  upright (W, T, L).
"""
from __future__ import annotations

import numpy as np

ORIENTS = ("upright", "side", "flat")


# ----------------------------------------------------------------------------- rotations
def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def make_T(R=None, p=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    R, p = T[:3, :3], T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ p
    return Ti


def rpy_to_R(rpy) -> np.ndarray:
    """Fixed-axis roll/pitch/yaw (URDF convention): R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    return rot_z(y) @ rot_y(p) @ rot_x(r)


def R_to_rpy(R: np.ndarray) -> np.ndarray:
    sy = -R[2, 0]
    p = np.arcsin(np.clip(sy, -1, 1))
    if abs(sy) < 1 - 1e-9:
        r = np.arctan2(R[2, 1], R[2, 2])
        y = np.arctan2(R[1, 0], R[0, 0])
    else:
        r = 0.0
        y = np.arctan2(-R[0, 1], R[1, 1])
    return np.array([r, p, y])


def rotvec_to_R(w) -> np.ndarray:
    w = np.asarray(w, float)
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def R_to_rotvec(R: np.ndarray) -> np.ndarray:
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    th = np.arccos(c)
    if th < 1e-9:
        return np.zeros(3)
    if np.pi - th < 1e-6:  # near pi: use the symmetric part
        A = (R + np.eye(3)) / 2
        k = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(k))
        k = A[:, i] / max(k[i], 1e-12)
        return th * k / np.linalg.norm(k)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(th))
    return th * w


def quat_from_R(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> unit quaternion (w, x, y, z)."""
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def R_from_quat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def interp_T(T0: np.ndarray, T1: np.ndarray, s: float) -> np.ndarray:
    """Geodesic interpolation between two poses (slerp on rotation, lerp on translation)."""
    w = R_to_rotvec(T0[:3, :3].T @ T1[:3, :3])
    return make_T(T0[:3, :3] @ rotvec_to_R(w * s), (1 - s) * T0[:3, 3] + s * T1[:3, 3])


def rot_angle(Ra: np.ndarray, Rb: np.ndarray) -> float:
    return float(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def wrap_pi(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------- block conventions
# columns = images of the block axes (L, W, T) in the world at yaw = 0
_R0 = {
    "flat": np.eye(3),                                             # L->x  W->y  T->z
    "side": np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float),   # L->x  W->z  T->-y
    "upright": np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float), # L->z  W->x  T->y
}
# which block axis (0=L, 1=W, 2=T) ends up along world (x, y, z) at yaw = 0
_AXES = {"flat": (0, 1, 2), "side": (0, 2, 1), "upright": (1, 2, 0)}


def block_R(orient: str, yaw: float) -> np.ndarray:
    """World rotation of a block resting in ``orient`` with heading ``yaw`` [rad]."""
    return rot_z(yaw) @ _R0[orient]


def block_height(orient: str, dims) -> float:
    return float(dims[_AXES[orient][2]])


def block_footprint(orient: str, dims) -> tuple[float, float]:
    """(long edge, short edge) of the resting footprint; the long edge is along ``yaw``."""
    ax = _AXES[orient]
    return float(dims[ax[0]]), float(dims[ax[1]])


def block_extents(orient: str, yaw_deg: int, dims) -> np.ndarray:
    """Axis-aligned extents (ex, ey, ez) for yaw in {0, 90} degrees."""
    ax = _AXES[orient]
    e = np.array([dims[ax[0]], dims[ax[1]], dims[ax[2]]], float)
    if int(round(yaw_deg)) % 180 == 90:
        e = e[[1, 0, 2]]
    return e


def block_pose(orient: str, yaw: float, xy, z_base: float, dims) -> np.ndarray:
    """4x4 pose of a block resting on a horizontal surface at height ``z_base``."""
    return make_T(block_R(orient, yaw), [xy[0], xy[1], z_base + block_height(orient, dims) / 2])


def block_pose_on(F: np.ndarray, orient: str, dims) -> np.ndarray:
    """Pose of a block resting on the support frame ``F`` (origin on the surface, z = surface normal,
    x = heading of the block's long footprint edge)."""
    return F @ make_T(_R0[orient], [0, 0, block_height(orient, dims) / 2])


def classify_block_R(R: np.ndarray) -> tuple[str, float, float]:
    """Inverse of :func:`block_R`:  (orient, yaw, tilt_from_resting[rad]) of an arbitrary rotation."""
    up = np.abs(R[2, :])                    # |z-component| of block axes L, W, T
    k = int(np.argmax(up))
    orient = {0: "upright", 1: "side", 2: "flat"}[k]
    long_axis = {0: 1, 1: 0, 2: 0}[k]       # block axis that defines yaw
    v = R[:, long_axis]
    yaw = float(np.arctan2(v[1], v[0]))
    tilt = float(np.arccos(np.clip(up[k], 0, 1)))
    return orient, yaw, tilt


def block_symmetries() -> list[np.ndarray]:
    """The 4 proper rotations that map the (L, W, T) box onto itself."""
    return [np.eye(3), np.diag([1.0, -1, -1]), np.diag([-1.0, 1, -1]), np.diag([-1.0, -1, 1])]
