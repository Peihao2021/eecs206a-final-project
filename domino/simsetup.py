"""Helpers to set up simulated scenes (random supply layouts, evaluation against ground truth)."""
from __future__ import annotations

import numpy as np

from . import geometry as g
from .config import Config


def supply_orients(count: int, seed: int, layout: str) -> list[str]:
    if layout in g.ORIENTS:
        return [layout] * count
    if layout != "mixed":
        raise ValueError("starting poses must be mixed, upright, side or flat")
    rng = np.random.default_rng(seed)
    choices = list(rng.permutation(g.ORIENTS))
    poses = [choices[i % len(choices)] for i in range(count)]
    rng.shuffle(poses)
    return poses


def random_supply(cfg: Config, n: int, seed: int = 0, orients: list[str] | None = None,
                  min_gap: float = 0.058, plane=None, kinds: list[str] | None = None) -> list[np.ndarray]:
    """Scatter separated blocks at random headings with the requested resting poses."""
    rng = np.random.default_rng(seed)
    if kinds is not None and len(kinds) != n:
        raise ValueError("supply poses and kinds must have the same length")
    if orients is not None and (len(orients) != n or any(p not in g.ORIENTS for p in orients)):
        raise ValueError("each supply block needs a valid resting pose")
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
        yaw = rng.uniform(-np.pi, np.pi)
        dims = cfg.dims_for(kinds[k] if kinds is not None else cfg.default_kind)
        if plane is None:
            out.append(g.block_pose(orient, yaw, c + R @ p, cfg.table_z, dims))
        else:
            out.append(g.block_pose_on(plane.frame(c + R @ p, yaw), orient, dims))
    return out


def tilted_table(cfg: Config, tilt_deg: float, direction: float):
    """A table plane tilted by ``tilt_deg`` (down-slope heading ``direction``) through the middle of the workspace."""
    from .perception import Plane
    ws = cfg["workspace"]
    mid = (np.array(ws["build"]["center"]) + np.array(ws["supply"]["center"])) / 2
    axis = np.array([-np.sin(direction), np.cos(direction), 0.0])
    n = g.rotvec_to_R(axis * np.radians(tilt_deg)) @ np.array([0, 0, 1.0])
    return Plane(n, -float(n @ np.array([mid[0], mid[1], cfg.table_z])))


def true_build_frame(cfg: Config, plane=None) -> np.ndarray:
    if plane is None:
        return cfg.T_base_build
    b = cfg["workspace"]["build"]
    return plane.frame(b["center"], np.radians(b["yaw_deg"]))


def placement_errors(targets: list[np.ndarray], actual: list[np.ndarray],
                     target_kinds=None, actual_kinds=None, *, placed_targets=None) -> list[dict]:
    """Measure occupied targets. An unfinished target must not consume another target's block."""
    if (target_kinds is None) != (actual_kinds is None):
        raise ValueError("supply and target material lists must be provided together")
    if target_kinds is not None and (len(target_kinds) != len(targets) or len(actual_kinds) != len(actual)):
        raise ValueError("each physical and target pose needs a material")
    out = []
    free = list(range(len(actual)))
    for k, Tt in enumerate(targets):
        if placed_targets is not None and k not in placed_targets:
            out.append({"block": k, "pos_mm": None, "ang_deg": None, "ok": False, "status": "no_confirmed_placement"})
            continue
        candidates = free if target_kinds is None else [i for i in free if actual_kinds[i] == target_kinds[k]]
        if not candidates:
            out.append({"block": k, "pos_mm": None, "ang_deg": None, "ok": False})
            continue
        j = min(candidates, key=lambda j: np.linalg.norm(actual[j][:3, 3] - Tt[:3, 3]))
        free.remove(j)
        Ta = actual[j]
        pos = float(np.linalg.norm(Ta[:3, 3] - Tt[:3, 3]))
        ang = min(g.rot_angle(Tt[:3, :3] @ S, Ta[:3, :3]) for S in g.block_symmetries())
        out.append({"block": k, "pos_mm": pos * 1000, "ang_deg": float(np.degrees(ang)),
                    "ok": bool(pos < 0.006 and ang < np.radians(8))})
    return out


def supply_kinds(cfg: Config, count: int, seed: int, required=()) -> list[str]:
    """Fill a simulated tray from the available stock, reserving each requested target material first."""
    required = [kind or cfg.default_kind for kind in required]
    if len(required) > count:
        raise ValueError(f"structure needs {len(required)} blocks but the supply has {count}")
    remaining = dict(cfg.inventory)
    for kind in required:
        if remaining.get(kind, 0) <= 0:
            raise ValueError(f"not enough {kind} blocks in the inventory")
        remaining[kind] -= 1
    stock = [kind for kind, n in remaining.items() for _ in range(n)]
    extra = count - len(required)
    if extra > len(stock) or count < 0:
        raise ValueError(f"supply count must be between 0 and {sum(cfg.inventory.values())}")
    rng = np.random.default_rng(seed)
    rng.shuffle(stock)
    kinds = required + stock[:extra]
    rng.shuffle(kinds)
    return kinds
