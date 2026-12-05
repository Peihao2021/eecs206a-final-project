"""Helpers to set up simulated scenes (random supply layouts, evaluation against ground truth)."""
from __future__ import annotations

import numpy as np

from . import geometry as g
from .config import Config


def random_supply(cfg: Config, n: int, seed: int = 0, orients: list[str] | None = None,
                  min_gap: float = 0.058) -> list[np.ndarray]:
    """n upright blocks scattered in the supply area with random yaw (like a person would drop them)."""
    rng = np.random.default_rng(seed)
    sup = cfg["workspace"]["supply"]
    c = np.array(sup["center"], float)
    hx, hy = sup["size"][0] / 2 - 0.035, sup["size"][1] / 2 - 0.035
    R = g.rot_z(np.radians(sup.get("yaw_deg", 0.0)))[:2, :2]
    pts: list[np.ndarray] = []
    tries = 0
    while len(pts) < n and tries < 20000:
        tries += 1
        p = np.array([rng.uniform(-hx, hx), rng.uniform(-hy, hy)])
        if all(np.linalg.norm(p - o) >= min_gap for o in pts):
            pts.append(p)
    if len(pts) < n:
        raise RuntimeError("supply area too small for that many blocks")
    out = []
    for k, p in enumerate(pts):
        orient = orients[k] if orients else "upright"
        out.append(g.block_pose(orient, rng.uniform(-np.pi, np.pi), c + R @ p, cfg.table_z, cfg.dims))
    return out


def placement_errors(targets: list[np.ndarray], actual: list[np.ndarray]) -> list[dict]:
    """Match every target pose with the closest physical block (ground truth) and report the error."""
    out = []
    free = list(range(len(actual)))
    for k, Tt in enumerate(targets):
        if not free:
            out.append({"block": k, "pos_mm": None, "ang_deg": None, "ok": False})
            continue
        j = min(free, key=lambda j: np.linalg.norm(actual[j][:3, 3] - Tt[:3, 3]))
        free.remove(j)
        Ta = actual[j]
        pos = float(np.linalg.norm(Ta[:3, 3] - Tt[:3, 3]))
        ang = min(g.rot_angle(Tt[:3, :3] @ S, Ta[:3, :3]) for S in g.block_symmetries())
        out.append({"block": k, "pos_mm": pos * 1000, "ang_deg": float(np.degrees(ang)),
                    "ok": bool(pos < 0.006 and ang < np.radians(8))})
    return out
