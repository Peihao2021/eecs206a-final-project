"""Configuration: defaults from config/default.yaml + per-robot calibration overlay."""
from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

from . import geometry as g

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
CALIB_DIR = ROOT / "calibration"
RUNS_DIR = ROOT / "runs"
ASSETS_DIR = ROOT / "assets"
WEB_DIR = ROOT / "web"


# Version of the calibration procedure / gripper model.  A calibration file written by an older
# release keeps its observe pose and work areas, everything else has to be redone: v2 changed the
# nominal gripper length (the stored touch-off trim would be off by 9 mm) and added the depth
# correction and the finger-direction question.
CALIB_VERSION = 2


def _deep_update(base: dict, over: dict) -> dict:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def robot_name() -> str:
    """Lab workstations export EE106_UR_ROBOT_NAME; calibration files are keyed by it."""
    name = os.environ.get("DOMINO_ROBOT") or os.environ.get("EE106_UR_ROBOT_NAME") or "default"
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip()) or "default"


class Config:
    """Thin wrapper around the nested config dict with the derived quantities everybody needs."""

    def __init__(self, data: dict, calib_name: str | None = None):
        self.d = data
        self.calib_name = calib_name

    # ------------------------------------------------------------------ loading / saving
    @classmethod
    def load(cls, calib: str | None = "auto", overrides: dict | None = None) -> "Config":
        data = yaml.safe_load((CONFIG_DIR / "default.yaml").read_text())
        local = CONFIG_DIR / "local.yaml"
        if local.exists():
            _deep_update(data, yaml.safe_load(local.read_text()) or {})
        if os.environ.get("DOMINO_BLOCKS"):
            data["block_set"] = os.environ["DOMINO_BLOCKS"].strip()
        name = None
        if calib:
            name = robot_name() if calib == "auto" else calib
            _deep_update(data, cls.read_calibration(name).get("config", {}))
            data["_calibration"] = cls.calibration_status(name)
        if overrides:
            _deep_update(data, copy.deepcopy(overrides))
        # the block set in use (thin / thick) fills in `block`
        sets = data.get("block_sets") or {}
        if data.get("block_set") not in sets:
            raise ValueError(f"unknown block_set '{data.get('block_set')}' (available: {', '.join(sets)})")
        data["block"] = {**sets[data["block_set"]], **(data.get("block") or {})}
        return cls(data, name)

    @staticmethod
    def calibration_file(name: str) -> Path:
        return CALIB_DIR / f"{name}.json"

    @staticmethod
    def read_calibration(name: str) -> dict:
        f = CALIB_DIR / f"{name}.json"
        if not f.exists():
            return {"robot": name, "version": CALIB_VERSION, "config": {}, "done": {}, "info": {}}
        c = json.loads(f.read_text())
        if c.get("version", 1) < CALIB_VERSION:
            c["done"] = {k: v for k, v in c.get("done", {}).items() if k in ("observe", "workspace")}
            c.get("config", {}).pop("gripper", None)
            c["info"] = {"migrated_from_version": c.get("version", 1)}
            c["version"] = CALIB_VERSION
        return c

    @staticmethod
    def calibration_status(name: str) -> dict:
        c = Config.read_calibration(name)
        return {"robot": name, "done": c.get("done", {}), "info": c.get("info", {}),
                "exists": Config.calibration_file(name).exists()}

    @staticmethod
    def write_calibration(name: str, config_patch: dict, step: str | None = None, info: dict | None = None):
        """Merge ``config_patch`` into calibration/<name>.json (creates it if needed)."""
        CALIB_DIR.mkdir(exist_ok=True)
        c = Config.read_calibration(name)
        c["version"] = CALIB_VERSION
        _deep_update(c.setdefault("config", {}), config_patch)
        if step:
            c.setdefault("done", {})[step] = time.strftime("%Y-%m-%d %H:%M:%S")
        if info:
            _deep_update(c.setdefault("info", {}), info)
        Config.calibration_file(name).write_text(json.dumps(c, indent=2))
        return c

    @staticmethod
    def unset_done(name: str, steps: list[str]):
        """Mark calibration steps as not done any more (their result depended on something that changed)."""
        f = Config.calibration_file(name)
        if not f.exists():
            return
        c = Config.read_calibration(name)
        if any(st in c.get("done", {}) for st in steps):
            for st in steps:
                c.get("done", {}).pop(st, None)
            f.write_text(json.dumps(c, indent=2))

    def copy(self, overrides: dict | None = None) -> "Config":
        d = copy.deepcopy(self.d)
        if overrides:
            _deep_update(d, overrides)
        return Config(d, self.calib_name)

    def __getitem__(self, k):
        return self.d[k]

    # ------------------------------------------------------------------ derived quantities
    @property
    def dims(self) -> np.ndarray:
        b = self.d["block"]
        return np.array([b["L"], b["W"], b["T"]], float)

    @property
    def table_z(self) -> float:
        return float(self.d["workspace"]["table_z"])

    @property
    def tcp_length(self) -> float:
        """Flange -> fingertip end distance along the tool axis."""
        gr = self.d["gripper"]
        return float(gr["body_length"] + gr["finger_length"] + gr.get("tcp_z_trim", 0.0))

    @property
    def T_flange_tcp(self) -> np.ndarray:
        """TCP frame: origin at the fingertip end between the fingers, z = approach, y = closing axis."""
        return g.make_T(g.rot_z(np.radians(self.d["gripper"]["closing_axis_deg"])), [0, 0, self.tcp_length])

    @property
    def T_flange_cam(self) -> np.ndarray:
        m = self.d["camera"]["mount"]
        if "matrix" in m:
            return np.array(m["matrix"], float)
        return g.make_T(g.rpy_to_R(m["rpy"]), m["xyz"])

    @property
    def depth_fit(self) -> tuple | None:
        """(k1, k2) of the depth correction z_true = k1 z + k2 z^2, or None."""
        k = self.d["camera"].get("depth_fit")
        return None if not k else (float(k[0]), float(k[1]))

    @property
    def K(self) -> np.ndarray:
        c = self.d["camera"]
        return np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]], float)

    @property
    def seed_q(self) -> np.ndarray:
        return np.radians(self.d["robot"]["seed_q"])

    @property
    def T_base_build(self) -> np.ndarray:
        """Design frame (origin = centre of the build plate on the table, z up) in base_link."""
        b = self.d["workspace"]["build"]
        return g.make_T(g.rot_z(np.radians(b["yaw_deg"])), [b["center"][0], b["center"][1], self.table_z])

    def supply_polygon(self, margin: float = 0.0) -> np.ndarray:
        """Corners (4, 2) of the supply rectangle in base_link xy."""
        s = self.d["workspace"]["supply"]
        c = np.array(s["center"], float)
        hx, hy = s["size"][0] / 2 + margin, s["size"][1] / 2 + margin
        yaw = np.radians(s.get("yaw_deg", 0.0))
        R = g.rot_z(yaw)[:2, :2]
        return np.array([c + R @ np.array(v) for v in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))])

    def build_polygon(self, margin: float = 0.0) -> np.ndarray:
        b = self.d["workspace"]["build"]
        c = np.array(b["center"], float)
        hx, hy = b["size"][0] / 2 + margin, b["size"][1] / 2 + margin
        R = g.rot_z(np.radians(b["yaw_deg"]))[:2, :2]
        return np.array([c + R @ np.array(v) for v in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))])

    def public(self) -> dict:
        """What the web UI needs to know."""
        d = self.d
        return {
            "block_mm": [round(v * 1000, 3) for v in self.dims],
            "block_set": d.get("block_set"),
            "block_sets": {k: {"mm": [round(v[x] * 1000, 1) for x in ("L", "W", "T")], "max": v["max_count"]}
                           for k, v in (d.get("block_sets") or {}).items()},
            "block_color": d["block"].get("color"),
            "max_blocks": d["block"]["max_count"],
            "build_size_mm": [round(v * 1000) for v in d["workspace"]["build"]["size"]],
            "gripper": d["gripper"],
            "workspace": d["workspace"],
            "motion": {"speed": d["motion"]["speed"]},
            "real": {"max_speed": d["real"]["max_speed"]},
            "calibration": d.get("_calibration", {}),
            "robot": self.calib_name,
        }
