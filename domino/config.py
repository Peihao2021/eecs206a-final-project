"""Configuration: defaults from config/default.yaml + per-robot calibration overlay."""
from __future__ import annotations

import copy
import json
import os
import time
from tempfile import NamedTemporaryFile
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
RELEASE_TRIM_LIMIT_MM = {"table": 3.0, "stack": 2.0}


def checked_release_trim_mm(surface: str, value: float) -> float:
    limit = RELEASE_TRIM_LIMIT_MM[surface]
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not -limit <= value <= limit:
        raise ValueError(f"{surface} release adjustment must be a finite number between {-limit:g} and {limit:g} mm")
    return float(value)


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


def _save_json(path: Path, data: dict):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temp_path = Path(handle.name)
        try:
            json.dump(data, handle, indent=2)
            handle.flush()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)


def _select_block_set(data: dict):
    mode = data["block_set"]
    sets = data["block_sets"]
    if mode not in (*sets, "mixed"):
        raise ValueError(f"unknown block_set '{mode}' (available: {', '.join((*sets, 'mixed'))})")
    data["block"] = dict(sets["thick" if mode == "mixed" else mode])
    if mode == "mixed":
        data["block"]["max_count"] = sum(spec["max_count"] for spec in sets.values())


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
        name = robot_name() if calib == "auto" else calib
        mount_prior = data["camera"].get("mount_priors", {}).get(name)
        if mount_prior:
            _deep_update(data["camera"]["mount"], mount_prior)
        local = CONFIG_DIR / "local.yaml"
        if local.exists():
            _deep_update(data, yaml.safe_load(local.read_text()) or {})
        if os.environ.get("DOMINO_BLOCKS"):
            data["block_set"] = os.environ["DOMINO_BLOCKS"].strip()
        if name:
            _deep_update(data, cls.read_calibration(name).get("config", {}))
            data["_calibration"] = cls.calibration_status(name)
        if overrides:
            _deep_update(data, copy.deepcopy(overrides))
        # Keep the dimensions of each physical kind, including common material overrides.
        sets = data.get("block_sets") or {}
        data["block_sets"] = {k: {**spec, **(data.get("block") or {})} for k, spec in sets.items()}
        _select_block_set(data)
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
    def write_calibration(name: str, config_patch: dict, step: str | tuple[str, ...] | None = None, info: dict | None = None):
        """Merge ``config_patch`` into calibration/<name>.json (creates it if needed)."""
        CALIB_DIR.mkdir(exist_ok=True)
        c = Config.read_calibration(name)
        c["version"] = CALIB_VERSION
        _deep_update(c.setdefault("config", {}), config_patch)
        if step:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            for key in (step,) if isinstance(step, str) else step:
                c.setdefault("done", {})[key] = stamp
        if info:
            _deep_update(c.setdefault("info", {}), info)
        _save_json(Config.calibration_file(name), c)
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
            _save_json(f, c)

    def copy(self, overrides: dict | None = None) -> "Config":
        d = copy.deepcopy(self.d)
        if overrides:
            _deep_update(d, overrides)
            for spec in d["block_sets"].values():
                _deep_update(spec, overrides.get("block", {}))
            if {"block_set", "block_sets", "block"}.intersection(overrides):
                _select_block_set(d)
        return Config(d, self.calib_name)

    def __getitem__(self, k):
        return self.d[k]

    # ------------------------------------------------------------------ derived quantities
    @property
    def default_kind(self) -> str:
        return "thick" if self.d["block_set"] == "mixed" else self.d["block_set"]

    @property
    def block_kinds(self) -> tuple[str, ...]:
        return tuple(self.d["block_sets"]) if self.d["block_set"] == "mixed" else (self.default_kind,)

    @property
    def inventory(self) -> dict[str, int]:
        return {kind: self.block_spec(kind)["max_count"] for kind in self.block_kinds}

    def block_spec(self, kind: str | None = None) -> dict:
        kind = self.default_kind if kind is None else kind
        if kind == self.d["block_set"] and kind != "mixed":
            return self.d["block"]
        if kind not in self.d["block_sets"]:
            raise ValueError(f"unknown block kind '{kind}'")
        return self.d["block_sets"][kind]

    def dims_for(self, kind: str | None = None) -> np.ndarray:
        spec = self.block_spec(kind)
        return np.array([spec["L"], spec["W"], spec["T"]], float)

    def for_kind(self, kind: str | None = None) -> "Config":
        """A per-block view for geometry and grasp routines, sharing robot and workspace settings."""
        kind = self.default_kind if kind is None else kind
        if kind == self.d["block_set"] and kind != "mixed":
            return self
        return Config({**self.d, "block_set": kind, "block": self.block_spec(kind)}, self.calib_name)

    @property
    def dims(self) -> np.ndarray:
        return self.dims_for()

    @property
    def supply_observe_height(self) -> float:
        """Cover the entire supply rectangle at the top of an upright block (wide image axis first)."""
        short, long = sorted(self.d["workspace"]["supply"]["size"])
        cam = self.d["camera"]
        depth = max((long + 0.020) * cam["fx"] / cam["width"], (short + 0.020) * cam["fy"] / cam["height"])
        tallest = max(self.block_spec(k)["L"] for k in self.block_kinds)
        return max(self.d["workspace"]["observe_height"], depth + tallest)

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

    @property
    def release_trim_mm(self) -> dict:
        return {site: checked_release_trim_mm(site, self.d["motion"].get(f"release_trim_{site}", 0.0) * 1000)
                for site in RELEASE_TRIM_LIMIT_MM}

    def public(self) -> dict:
        """What the web UI needs to know."""
        d = self.d
        return {
            "block_mm": [round(v * 1000, 3) for v in self.dims],
            "block_set": d.get("block_set"),
            "block_modes": [*d["block_sets"], "mixed"],
            "default_kind": self.default_kind,
            "inventory": self.inventory,
            "block_sets": {k: {"mm": [round(v[x] * 1000, 1) for x in ("L", "W", "T")], "max": v["max_count"],
                               "color": v["color"]}
                           for k, v in (d.get("block_sets") or {}).items()},
            "block_color": d["block"].get("color"),
            "max_blocks": d["block"]["max_count"],
            "build_size_mm": [round(v * 1000) for v in d["workspace"]["build"]["size"]],
            "gripper": d["gripper"],
            "workspace": d["workspace"],
            "motion": {"speed": d["motion"]["speed"], "guarded_place": d["motion"]["guarded_place"],
                       "routes": d["motion"].get("routes"),
                       "release_trim_mm": self.release_trim_mm, "release_trim_limit_mm": RELEASE_TRIM_LIMIT_MM},
            "real": {"max_speed": d["real"]["max_speed"]},
            "calibration": d.get("_calibration", {}),
            "robot": self.calib_name,
        }
