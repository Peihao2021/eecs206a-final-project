"""Render-and-compare placement check on synthetic RGB-D views of boxes.

Each view ray-casts the table and every block (top and side faces, shaded per face so RGB edges
exist), adds mild depth noise, and mimics stereo in narrow slots: the floor of a slot narrower
than 13 mm between two tall blocks reads a few mm below their tops and looks dark.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from domino import geometry as g
from domino import placement_model as pm
from domino.config import Config
from domino.perception import Plane

TABLE_RGB = np.array([45, 105, 190], float)       # blue tape
COLOURS = {"thin": np.array([150, 90, 55], float), "thick": np.array([105, 108, 112], float)}
LIGHT = np.array([0.3, -0.2, 0.93]) / np.linalg.norm([0.3, -0.2, 0.93])


def cast(o, D, plane, boxes):
    """Depth, surface normal and owner (-1 table, k box) for rays with unit optical-axis component."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -(o @ plane.n + plane.d) / (D @ plane.n)
    t = np.where(t > 0, t, np.inf)
    owner = np.full(len(D), -1)
    normal = np.tile(plane.n, (len(D), 1))
    for k, (box, _) in enumerate(boxes):
        R, p = box.T[:3, :3], box.T[:3, 3]
        ol = R.T @ (o - p)
        Dl = D @ R
        with np.errstate(divide="ignore", invalid="ignore"):
            inv = 1.0 / np.where(np.abs(Dl) < 1e-12, 1e-12, Dl)
            t1 = (-box.half - ol) * inv
            t2 = (box.half - ol) * inv
        near = np.minimum(t1, t2)
        tmin, axis = near.max(axis=1), near.argmax(axis=1)
        tmax = np.maximum(t1, t2).min(axis=1)
        hit = (tmax >= tmin) & (tmin > 0) & (tmin < t)
        t[hit] = tmin[hit]
        owner[hit] = k
        sign = -np.sign(Dl[np.arange(len(D)), axis])
        nl = np.zeros((len(D), 3))
        nl[np.arange(len(D)), axis] = sign
        normal[hit] = (nl @ R.T)[hit]
    return t, normal, owner


def view(cfg, camera, plane, boxes, rng, fill_slots=True):
    """``boxes``: [(Box, kind)]. Returns a placement_model.View."""
    K = cfg.K
    w, h = cfg["camera"]["width"], cfg["camera"]["height"]
    y, x = np.indices((h, w))
    Dc = np.stack([(x - K[0, 2]) / K[0, 0], (y - K[1, 2]) / K[1, 1], np.ones((h, w))], axis=-1).reshape(-1, 3)
    D = Dc @ camera[:3, :3].T
    t, normal, owner = cast(camera[:3, 3], D, plane, boxes)
    depth = t.reshape(h, w)
    shade = 0.55 + 0.45 * np.clip(normal @ LIGHT, 0, 1)
    base = np.array([TABLE_RGB] + [COLOURS[kind] for _, kind in boxes])
    rgb = (base[owner + 1] * shade[:, None]).reshape(h, w, 3)
    if fill_slots:
        # A slot floor narrower than 13 mm between two tall blocks: stereo fills it 6-10 mm below the
        # tops on one side and misses it on the other; the light does not reach it.
        width = int(np.ceil(0.013 * K[0, 0] / float(np.median(depth)))) | 1
        opened = cv2.morphologyEx(depth.astype(np.float32), cv2.MORPH_OPEN, np.ones((width, width), np.uint8))
        slot = depth - opened > 0.010
        filled = opened + rng.uniform(0.006, 0.010, depth.shape)
        depth = np.where(slot, filled, depth)
        if slot.any():
            depth[slot & (x > np.median(x[slot]))] = 0
        rgb[slot] *= 0.25
    depth = np.where(depth > 0, depth + rng.normal(0, 0.0006, depth.shape), 0)
    rgb = np.clip(rgb + rng.normal(0, 3, rgb.shape), 0, 255).astype(np.uint8)
    return pm.View(rgb, depth.astype(np.float32), K, camera)


def assess(cfg, views, plane, others, T_target, kind, support_z):
    """placement_model.assess, or the same contract built from Scene/localise while it is missing."""
    dims = cfg.dims_for(kind)
    if hasattr(pm, "assess"):
        return pm.assess(views, plane, others, T_target, kind, {k: cfg.dims_for(k) for k in cfg.block_kinds}, support_z)
    half = dims / 2
    corners = (pm._CORNERS * half) @ T_target[:3, :3].T + T_target[:3, 3]
    region = np.concatenate([corners + [dx, dy, 0] for dx in (-.03, .03) for dy in (-.03, .03)]
                            + [corners + [0, 0, .02]])
    scene = pm.Scene(views, plane, others, region)
    found = {}
    for k in cfg.block_kinds:
        best, samples = pm.localise(scene, T_target, cfg.dims_for(k) / 2, support_z, k)
        found[k] = (best, samples)
    absent = scene.cost(None)
    winner = min(found, key=lambda k: found[k][0].cost)
    best, samples = found[winner]
    others_cost = [found[k][0].cost for k in found if k != winner]
    margin = min(others_cost) - best.cost if others_cost else np.inf
    sx, sy = pm.spread(samples, best, 0.5 * len(views))
    d = best.T[:3, 3] - T_target[:3, 3]
    _, _, tilt = g.classify_block_R(best.T[:3, :3])
    present = absent - best.cost > 2.0
    return {"present": present, "kind": winner if present and margin > 1.0 else None, "T": best.T,
            "offset_mm": (d[:2] * 1000).tolist(), "yaw_error_deg": best.params["dyaw"],
            "tilt_deg": float(np.degrees(tilt)), "confident": present and margin > 1.0 and sx < 2.5 and sy < 6,
            "spread_mm": sx, "spread_deg": sy, "costs": {**{k: v[0].cost for k, v in found.items()}, "absent": absent},
            "views": len(views)}


class PlacementModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config.load(calib=None, overrides={"block_set": "mixed", "workspace": {
            "build": {"center": [0.50, 0.0], "yaw_deg": 0}}})
        cls.plane = Plane.level(cls.cfg.table_z)
        cls.results = {}

    def setUp(self):
        self.rng = np.random.default_rng(7)

    def resting(self, kind, orient, xy, yaw_deg=0.0, support_z=None):
        dims = self.cfg.dims_for(kind)
        F = self.plane.frame(np.asarray(xy, float), np.radians(yaw_deg))
        if support_z is not None:
            F[2, 3] = support_z
        return g.block_pose_on(F, orient, dims)

    def cameras(self, xy, top_z):
        h = top_z + 0.33
        return [g.make_T(np.diag([1.0, -1, -1]), [xy[0] + dx, xy[1], h]) for dx in (0.0, 0.055, -0.055)]

    def run_case(self, name, scene_boxes, others, T_target, kind="thin", support_z=None, fill_slots=True):
        """``scene_boxes``: what is really there [(Box, kind)], including the block under test (or not)."""
        support_z = self.cfg.table_z if support_z is None else support_z
        top = max([T_target[2, 3] + 0.03] + [b.T[2, 3] + 0.03 for b, _ in scene_boxes])
        views = [view(self.cfg, cam, self.plane, scene_boxes, self.rng, fill_slots)
                 for cam in self.cameras(T_target[:2, 3], top)]
        res = assess(self.cfg, views, self.plane, others, T_target, kind, support_z)
        summary = {k: res[k] for k in ("present", "kind", "offset_mm", "yaw_error_deg", "tilt_deg", "confident",
                                        "spread_mm", "spread_deg")}
        summary["costs"] = {k: round(float(v), 2) for k, v in res["costs"].items()}
        print(f"\n[{name}] " + ", ".join(f"{k}={np.round(v, 2) if isinstance(v, (float, list)) else v}"
                                         for k, v in summary.items()), flush=True)
        return res

    def box(self, T, kind):
        return pm.Box(T, self.cfg.dims_for(kind) / 2)

    def test_1_at_target(self):
        T = self.resting("thin", "upright", (0.5, 0.0), 90)
        r = self.run_case("at target", [(self.box(T, "thin"), "thin")], [], T)
        self.assertTrue(r["present"])
        self.assertEqual(r["kind"], "thin")
        self.assertLess(np.linalg.norm(r["offset_mm"]), 1.5)
        self.assertLess(abs(r["yaw_error_deg"]), 3)
        self.assertTrue(r["confident"])

    def test_2_shifted(self):
        T = self.resting("thin", "upright", (0.5, 0.0), 90)
        real = self.resting("thin", "upright", (0.506, 0.0), 90)
        r = self.run_case("shifted 6 mm", [(self.box(real, "thin"), "thin")], [], T)
        self.assertTrue(r["present"])
        self.assertLess(np.linalg.norm(np.subtract(r["offset_mm"], [6, 0])), 1.5)

    def test_3_turned(self):
        T = self.resting("thin", "upright", (0.5, 0.0), 90)
        real = self.resting("thin", "upright", (0.5, 0.0), 102)
        r = self.run_case("turned 12 deg", [(self.box(real, "thin"), "thin")], [], T)
        self.assertTrue(r["present"])
        self.assertLess(abs(abs(r["yaw_error_deg"]) - 12), 3)

    def test_4_wrong_stock(self):
        T = self.resting("thin", "upright", (0.5, 0.0), 90)
        real = self.resting("thick", "upright", (0.5, 0.0), 90)
        r = self.run_case("thick where thin planned", [(self.box(real, "thick"), "thick")], [], T)
        self.assertTrue(r["present"])
        self.assertIn(r["kind"], ("thick", None))
        self.assertFalse(r["kind"] == "thin" and r["confident"])

    def test_5_absent(self):
        T = self.resting("thin", "upright", (0.5, 0.0), 90)
        r = self.run_case("absent", [], [], T)
        self.assertFalse(r["present"])

    def test_6_leaning(self):
        # Neighbour 30 mm away along x; the block under test tips 15 deg towards it.
        T = self.resting("thin", "upright", (0.5, 0.0), 90)
        Tn = self.resting("thin", "upright", (0.53, 0.0), 90)
        half = self.cfg.dims_for("thin") / 2
        real = pm.pose(T, half, lean=15.0, lean_dir=0.0, support_z=self.cfg.table_z)
        r = self.run_case("leaning 15 deg", [(self.box(real, "thin"), "thin"), (self.box(Tn, "thin"), "thin")],
                          [self.box(Tn, "thin")], T)
        self.assertTrue(r["tilt_deg"] > 8 or not r["confident"])

    def test_7_close_pair(self):
        # Two thin posts 20 mm apart centre to centre: a 10 mm slot between them.
        T = self.resting("thin", "upright", (0.5, 0.0), 90)
        Tn = self.resting("thin", "upright", (0.52, 0.0), 90)
        r = self.run_case("two posts 10 mm apart", [(self.box(T, "thin"), "thin"), (self.box(Tn, "thin"), "thin")],
                          [self.box(Tn, "thin")], T)
        self.assertTrue(r["present"])
        self.assertEqual(r["kind"], "thin")

    def test_8_upper_post_on_lintel(self):
        lintel = self.resting("thick", "flat", (0.5, 0.0), 0)
        lintel_top = lintel[2, 3] + self.cfg.dims_for("thick")[2] / 2
        T = self.resting("thin", "upright", (0.495, 0.0), 90, support_z=lintel_top)
        r = self.run_case("upper post on lintel",
                          [(self.box(lintel, "thick"), "thick"), (self.box(T, "thin"), "thin")],
                          [self.box(lintel, "thick")], T, support_z=lintel_top)
        self.assertTrue(r["present"])
        self.assertEqual(r["kind"], "thin")
        self.assertTrue(r["confident"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
