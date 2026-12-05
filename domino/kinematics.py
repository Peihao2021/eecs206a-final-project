"""Closed-form kinematics of the UR7e (same DH table as the UR5e).

Frames
------
``base_link``  ROS frame (what ``tf2_echo base_link wrist_3_link`` reports).  It is the UR
               controller "base" frame rotated by 180 deg about z.
``flange``     == ROS ``tool0`` == ``wrist_3_link``: z points out of the tool flange.

All functions here work in ``base_link`` and return/accept flange poses; the gripper TCP offset
is applied by the caller (see :class:`UR`).
"""
from __future__ import annotations

import numpy as np

from . import geometry as g

_RZ_PI = g.make_T(g.rot_z(np.pi))


class UR:
    def __init__(self, d, a, alpha_deg, T_flange_tcp=None):
        self.d = np.asarray(d, float)
        self.a = np.asarray(a, float)
        self.alpha = np.radians(alpha_deg)
        self.T_flange_tcp = np.eye(4) if T_flange_tcp is None else np.asarray(T_flange_tcp, float)
        self.T_tcp_flange = g.inv_T(self.T_flange_tcp)

    @classmethod
    def from_config(cls, cfg) -> "UR":
        dh = cfg["robot"]["dh"]
        return cls(dh["d"], dh["a"], dh["alpha"], cfg.T_flange_tcp)

    # ------------------------------------------------------------------ forward kinematics
    def _A(self, i: int, th: float) -> np.ndarray:
        ct, st = np.cos(th), np.sin(th)
        ca, sa = np.cos(self.alpha[i]), np.sin(self.alpha[i])
        return np.array([[ct, -st * ca, st * sa, self.a[i] * ct],
                         [st, ct * ca, -ct * sa, self.a[i] * st],
                         [0, sa, ca, self.d[i]],
                         [0, 0, 0, 1.0]])

    def fk_flange(self, q) -> np.ndarray:
        T = _RZ_PI.copy()
        for i in range(6):
            T = T @ self._A(i, q[i])
        return T

    def fk(self, q) -> np.ndarray:
        """base_link -> TCP."""
        return self.fk_flange(q) @ self.T_flange_tcp

    def link_frames(self, q) -> list[np.ndarray]:
        out, T = [], _RZ_PI.copy()
        for i in range(6):
            T = T @ self._A(i, q[i])
            out.append(T.copy())
        return out

    def jacobian(self, q) -> np.ndarray:
        """Geometric Jacobian of the TCP (6x6, [v; w]) in base_link."""
        frames = [_RZ_PI] + self.link_frames(q)
        p_e = (frames[-1] @ self.T_flange_tcp)[:3, 3]
        J = np.zeros((6, 6))
        for i in range(6):
            z = frames[i][:3, 2]
            J[:3, i] = np.cross(z, p_e - frames[i][:3, 3])
            J[3:, i] = z
        return J

    # ------------------------------------------------------------------ inverse kinematics
    def ik_flange(self, T: np.ndarray, q6_hint: float = 0.0) -> list[np.ndarray]:
        """All closed-form solutions (up to 8), each joint in (-pi, pi]."""
        d1, d4, d5, d6 = self.d[0], self.d[3], self.d[4], self.d[5]
        a2, a3 = self.a[1], self.a[2]
        T06 = _RZ_PI.T @ T      # into the controller base frame used by the DH table
        sols = []
        p05 = T06 @ np.array([0, 0, -d6, 1.0])
        r = np.hypot(p05[0], p05[1])
        if r < abs(d4) - 1e-9:
            return []
        phi = np.arctan2(p05[1], p05[0])
        acos1 = np.arccos(np.clip(d4 / r, -1, 1))
        for th1 in (phi + acos1 + np.pi / 2, phi - acos1 + np.pi / 2):
            s1, c1 = np.sin(th1), np.cos(th1)
            c5 = (T06[0, 3] * s1 - T06[1, 3] * c1 - d4) / d6
            if abs(c5) > 1 + 1e-9:
                continue
            a5 = np.arccos(np.clip(c5, -1, 1))
            for th5 in (a5, -a5):
                s5 = np.sin(th5)
                T60 = g.inv_T(T06)
                if abs(s5) < 1e-8:
                    th6 = q6_hint
                else:
                    th6 = np.arctan2((-T60[1, 0] * s1 + T60[1, 1] * c1) / s5,
                                     (T60[0, 0] * s1 - T60[0, 1] * c1) / s5)
                T01 = self._A(0, th1)
                T45 = self._A(4, th5)
                T56 = self._A(5, th6)
                T14 = g.inv_T(T01) @ T06 @ g.inv_T(T45 @ T56)
                p13 = T14 @ np.array([0, -d4, 0, 1.0])
                p13n2 = p13[0] ** 2 + p13[1] ** 2
                c3 = (p13n2 - a2 * a2 - a3 * a3) / (2 * a2 * a3)
                if abs(c3) > 1 + 1e-9:
                    continue
                a3ang = np.arccos(np.clip(c3, -1, 1))
                for th3 in (a3ang, -a3ang):
                    th2 = -np.arctan2(p13[1], -p13[0]) + np.arcsin(np.clip(a3 * np.sin(th3) / np.sqrt(p13n2), -1, 1))
                    T12 = self._A(1, th2)
                    T23 = self._A(2, th3)
                    T34 = g.inv_T(T12 @ T23) @ T14
                    th4 = np.arctan2(T34[1, 0], T34[0, 0])
                    q = g.wrap_pi(np.array([th1, th2, th3, th4, th5, th6]))
                    E = self.fk_flange(q) - T
                    if np.abs(E[:3, 3]).max() < 1e-6 and np.abs(E[:3, :3]).max() < 1e-6:
                        sols.append(q)
        return sols

    def ik(self, T_tcp: np.ndarray, seed=None, limits=None, window=None) -> list[np.ndarray]:
        """IK for a TCP pose.  Solutions are unwrapped to be as close as possible to ``seed``
        and sorted by distance to it.  ``limits`` = (lo, hi) arrays, ``window`` = max |q - seed|."""
        seed = np.zeros(6) if seed is None else np.asarray(seed, float)
        out = []
        for q in self.ik_flange(T_tcp @ self.T_tcp_flange, q6_hint=seed[5]):
            q = seed + g.wrap_pi(q - seed)          # nearest 2*pi image of every joint
            if limits is not None and (np.any(q < limits[0] - 1e-9) or np.any(q > limits[1] + 1e-9)):
                # try the other 2*pi image for joints that left the limits
                for j in range(6):
                    if q[j] < limits[0][j]:
                        q[j] += 2 * np.pi
                    elif q[j] > limits[1][j]:
                        q[j] -= 2 * np.pi
                if np.any(q < limits[0] - 1e-9) or np.any(q > limits[1] + 1e-9):
                    continue
            if window is not None and np.any(np.abs(q - seed) > np.asarray(window) + 1e-9):
                continue
            out.append(q)
        out.sort(key=lambda q: float(np.abs(q - seed).max() + 0.2 * np.abs(q - seed).sum()))
        return out
