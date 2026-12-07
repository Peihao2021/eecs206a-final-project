"""Grasp definitions for the Hand-E, expressed in the *block* frame (x = L, y = W, z = T).

Because a grasp is rigid in the block frame, the same object gives both
    the pick pose    T_tcp = T_supply_block @ grasp.T_block_tcp
    the place poses  T_tcp = T_target_block @ S @ grasp.T_block_tcp   for the box symmetries S

TCP frame: origin at the fingertip end between the fingers, z = approach, y = closing axis.

kinds
  top_T   upright block, from above, fingers on the two big faces          -> upright target
  top_W   upright block, from above, fingers on the narrow edges           -> upright target
  side    upright block, from the side (tilted), fingers on the big faces  -> "side" target
          (the wrist then pitches ~90 deg so the block's long axis becomes horizontal)
  flat    flat block (after a knock-down), from above, fingers across W    -> flat target
  edge    block already lying on its side, from above                      -> "side" target
  turn    pinch a shared horizontal dimension, rotate the held block       -> another resting face
  angled_upright  pinch a standing block with a pitched wrist             -> upright target
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import geometry as g
from .config import Config


@dataclass
class Grasp:
    kind: str
    T_block_tcp: np.ndarray
    width: float                      # block size between the fingers
    tilt: float = 0.0                 # approach tilt from the vertical at placement [rad]
    params: dict = field(default_factory=dict)

    @property
    def T_tcp_block(self) -> np.ndarray:
        return g.inv_T(self.T_block_tcp)

    @property
    def release_family(self) -> str:
        if self.kind == "turn":
            return f"{self.params['source']}_to_{self.params['target']}"
        if self.kind == "flat" and self.params.get("tip_lift", 0.) > 0.:
            return "raised_flat"
        return self.kind


def _frame(z_t, y_t, p) -> np.ndarray:
    z_t = np.asarray(z_t, float) / np.linalg.norm(z_t)
    y_t = np.asarray(y_t, float)
    y_t = y_t - z_t * (y_t @ z_t)
    y_t /= np.linalg.norm(y_t)
    return g.make_T(np.column_stack([np.cross(y_t, z_t), y_t, z_t]), p)


EX, EY, EZ = np.eye(3)


def top_grasps(cfg: Config, closing: str) -> list[Grasp]:
    """Top-down grasps of an upright block (L vertical).  closing: 'T' or 'W'."""
    L, W, T = cfg.dims
    depth = cfg["motion"]["upright_grasp_depth"]
    out = []
    # edge grasps may be shifted sideways so that the 22 mm wide pads do not overhang a neighbour
    shift = max(cfg["gripper"]["finger_width"] / 2 - T / 2 + 0.003, 0.0)
    offsets = (0.0,) if closing == "T" else (0.0, shift, -shift)
    for off in offsets:
        for sx in (1.0, -1.0):                 # which end of the block is up
            for sy in (1.0, -1.0):             # 180 deg about the approach axis
                y_t = sy * (EZ if closing == "T" else EY)
                out.append(Grasp("top_" + closing, _frame(-sx * EX, y_t, sx * (L / 2 - depth) * EX + off * EZ),
                                 width=T if closing == "T" else W, params={"offset": off}))
    return out


def flat_grasps(cfg: Config) -> list[Grasp]:
    """Top-down pinch of a flat block across its 25 mm width; fingertips just above the surface."""
    L, W, T = cfg.dims
    tip = cfg["motion"]["flat_tip_clearance"]
    out = []
    for sz in (1.0, -1.0):
        for sy in (1.0, -1.0):
            out.append(Grasp("flat", _frame(-sz * EZ, sy * EY, -sz * (T / 2 - tip) * EZ), width=W))
    return out


def edge_grasps(cfg: Config) -> list[Grasp]:
    """Top-down grasp of a block lying on its long edge (W vertical), fingers on the big faces."""
    L, W, T = cfg.dims
    depth = 0.017
    out = []
    for sw in (1.0, -1.0):
        for sy in (1.0, -1.0):
            out.append(Grasp("edge", _frame(-sw * EY, sy * EZ, sw * (W / 2 - depth) * EY), width=T))
    return out


def turning_grasps(cfg: Config, source: str, target: str, *, flat_pad_clearance: float | None = None) -> list[Grasp]:
    """Pitch a held block through 90 degrees about a horizontal closing axis.

    Both supported faces must clear the low corner of the angled fingertip.
    Turning between flat and side directly would require opening past 50 mm.
    """
    axes = {"upright": 0, "side": 1, "flat": 2}
    s, t = axes[source], axes[target]
    if s == t:
        return []
    close = 3 - s - t
    dims = cfg.dims
    if dims[close] + 0.004 > cfg["gripper"]["open_width"]:
        return []
    pad_half = cfg["gripper"]["finger_width"] / 2
    centred, out = [], []
    basis = np.eye(3)
    for low_tilt in (18, 28, 10, 38):
        beta = np.radians(90 - low_tilt if source == "upright" else low_tilt)
        contacts = [(h if source == "upright" else pad_half * np.sin(beta) + 0.0027,
                     h if target == "upright" else pad_half * np.cos(beta) + 0.0027, out)
                    for h in (0.027, 0.034)]
        if (source, target) == ("upright", "flat") and flat_pad_clearance is not None:
            ht = pad_half * np.cos(beta) + flat_pad_clearance
            # The fingers extend BEHIND the tip. Centre the portion of parallel
            # pad inside the post over its mass to limit pitch slip during the turn.
            engaged = min(cfg["gripper"]["finger_flat"], (dims[t] - ht) / np.sin(beta))
            if engaged >= cfg["gripper"]["finger_thickness"]:
                hs = dims[s] / 2 - engaged * np.cos(beta) / 2
                contacts.append((hs, ht, centred))
        for hs, ht, options in contacts:
            for sign_s in (1, -1):
                for sign_t in (1, -1):
                    up_s, up_t = sign_s * basis[s], sign_t * basis[t]
                    tip = (hs - dims[s] / 2) * up_s + (ht - dims[t] / 2) * up_t
                    approach = -np.cos(beta) * up_s - np.sin(beta) * up_t
                    for sign in (1, -1):
                        options.append(Grasp("turn", _frame(approach, sign * basis[close], tip),
                                             width=dims[close], tilt=np.pi / 2 - beta,
                                             params={"source": source, "target": target, "pick_tilt": beta}))
    return centred + out


def angled_upright_grasps(cfg: Config) -> list[Grasp]:
    """Pinch the sides of a standing block with a pitched wrist and deliver it still standing.

    Use the same fingertip heights, jaw axes and contact points as the two
    upright turning grasps. Retain the pick pitch when placing on the short end.
    """
    return [replace(gr, kind="angled_upright", tilt=gr.params["pick_tilt"],
                    params={**gr.params, "target": "upright"})
            for face in ("flat", "side") for gr in turning_grasps(cfg, "upright", face)]


def side_grasps(cfg: Config, tilt_deg: float, height: float, insert: float | None = None) -> list[Grasp]:
    """Side grasp of an upright block: approach along +-W tilted ``tilt_deg`` below the horizontal,
    fingers on the big faces, axis through the block centre line at ``height`` above its base."""
    L, W, T = cfg.dims
    ins = cfg["motion"]["side_insert"] if insert is None else insert
    al = np.radians(tilt_deg)
    out = []
    for sl in (1.0, -1.0):                 # which end is up when picking
        for sw in (1.0, -1.0):             # approach along +W or -W
            for sy in (1.0, -1.0):
                up, h = sl * EX, sw * EY
                z_t = np.cos(al) * h - np.sin(al) * up
                G = up * (height - L / 2)
                p = G + z_t * ((ins - W / 2) / np.cos(al))
                out.append(Grasp("side", _frame(z_t, sy * EZ, p), width=T, tilt=float(al),
                                 params={"tilt_deg": tilt_deg, "height": height, "insert": ins}))
    return out


def grasps_for_target(cfg: Config, orient: str, supply_orient: str = "upright") -> list[Grasp]:
    """All grasp candidates (in preference order) that can deliver a block into ``orient``."""
    mo = cfg["motion"]
    if orient == "upright":
        # Across the 25 mm width first: a standing block is 2.5x harder to tip in that direction, so it
        # survives being caught a few mm off-centre and the jaws opening next to it.  Gripping across
        # the 10 mm thickness tilts the block in the fingers as soon as the pick is a little off.
        w = top_grasps(cfg, "W")
        centred = [gr for gr in w if gr.params["offset"] == 0.0]
        return centred + top_grasps(cfg, "T") + [gr for gr in w if gr.params["offset"] != 0.0]
    if orient == "flat":
        return flat_grasps(cfg)
    if orient == "side":
        if supply_orient == "side":
            return edge_grasps(cfg)
        out = []
        for ins in (mo["side_insert"], mo["side_insert"] - 0.005):
            for tilt in mo["side_tilts_deg"]:
                for hgt in mo["side_heights"]:
                    out += side_grasps(cfg, tilt, hgt, ins)
        return out
    raise ValueError(orient)


def symmetries4() -> list[np.ndarray]:
    return [g.make_T(S) for S in g.block_symmetries()]


def place_poses(T_target: np.ndarray, grasp: Grasp, max_tilt: float | None = None) -> list[np.ndarray]:
    """TCP poses that put the held block onto ``T_target`` (any box symmetry) approaching from above."""
    lim = (grasp.tilt if max_tilt is None else max_tilt) + np.radians(4.0)
    out = []
    for S in symmetries4():
        T = T_target @ S @ grasp.T_block_tcp
        if -T[2, 2] >= np.cos(lim):            # approach axis points (mostly) down
            out.append(T)
    out.sort(key=lambda T: T[2, 2])
    # symmetric duplicates (same TCP pose) are possible - keep unique ones
    uniq = []
    for T in out:
        if not any(np.abs(T - U).max() < 1e-9 for U in uniq):
            uniq.append(T)
    return uniq


def pick_ok(T_block: np.ndarray, grasp: Grasp) -> bool:
    """Is this grasp geometrically meaningful for a block resting at T_block (world z up)?"""
    T = T_block @ grasp.T_block_tcp
    tol = 0.06                              # the table (hence the block) may be tilted by a degree or two
    if grasp.kind == "side":
        return abs(-T[2, 2] - np.sin(grasp.tilt)) < tol and abs(T[2, 1]) < tol     # tilted approach, level jaws
    if grasp.kind in ("turn", "angled_upright"):
        return abs(-T[2, 2] - np.cos(grasp.params["pick_tilt"])) < tol and abs(T[2, 1]) < tol
    return -T[2, 2] > 1 - tol ** 2 / 2
