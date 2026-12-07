"""Design, inventory, grasp and assembly regressions for mixed and legacy block sets.

    .venv/bin/python scripts/test_mixed_design.py
"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from domino import assembly, generator, grasps, structure
from domino.config import Config
from domino.world import GripperWorld


class MixedDesignTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
        cls.world = GripperWorld(cls.cfg, sum(cls.cfg.inventory.values()))

    def test_stack_heights_and_legacy_json(self):
        blocks = [("flat", 0, 0, 0)] * 3
        s = structure.make(blocks, self.cfg, kinds=["thin", "thick", "thin"])
        self.assertEqual([b.z for b in s.blocks], [5, 20, 35])
        self.assertEqual(s.to_json(), structure.Structure.from_json(s.to_json()).to_json())
        self.assertTrue(generator.check(s, self.cfg, self.world)["ok"])
        for mode, centre in [("mixed", 10), ("thin", 5), ("thick", 10)]:
            cfg = self.cfg.copy({"block_set": mode})
            old = structure.Structure.from_json({"blocks": [{"orient": "flat", "x": 0, "y": 0, "z": centre}]})
            verdict = generator.check(old, cfg, self.world)
            self.assertTrue(verdict["ok"], verdict["errors"])
            self.assertEqual(verdict["plan"][0]["kind"], cfg.default_kind)

    def test_inventory_and_invalid_kind(self):
        slots = [("flat", 0, x, y) for x in (-50, 0, 50) for y in (-25, 25)]
        s = structure.make(slots, self.cfg, kinds=["thick"] * 6)
        self.assertIn("inventory", [e["code"] for e in generator.check(s, self.cfg)["errors"]])
        s = structure.make(slots, self.cfg, kinds=["thin"] + ["thick"] * 5)
        self.assertTrue(s.validate(self.cfg, 15)["ok"])
        self.assertIn("kind", [e["code"] for e in s.validate(self.cfg.for_kind("thick"), 5)["errors"]])
        s.blocks[0].kind = "mixed"
        self.assertIn("kind", [e["code"] for e in generator.check(s, self.cfg)["errors"]])

    def test_grasp_depth_and_carried_mass(self):
        for kind, width in (("thin", 0.010), ("thick", 0.020)):
            cfg = self.cfg.for_kind(kind)
            self.assertAlmostEqual(grasps.top_grasps(cfg, "T")[0].width, width)
            self.assertAlmostEqual(abs(grasps.flat_grasps(cfg)[0].T_block_tcp[2, 3]),
                                   width / 2 - cfg["motion"]["flat_tip_clearance"])
        # On one support the transmitted weight must act at the upper block's COM, y=10 mm.
        spec = [("flat", 0, 0, 0), ("flat", 0, 0, 10)]
        thin_mass = self.cfg.block_spec("thin")["mass"]
        for upper in ("thin", "thick"):
            upper_mass = self.cfg.block_spec(upper)["mass"]
            fraction = upper_mass / (thin_mass + upper_mass)
            s = structure.make(spec, self.cfg, kinds=["thin", upper])
            self.assertAlmostEqual(s.validate(self.cfg, 15)["margins"][0], 12.5 - fraction * 10)

    def test_offset_load_with_heavier_reprint(self):
        kinds = ["thin", "thick", "thin"]
        stack = structure.make([("upright", 90, 0, 0), ("flat", 0, 0, 0), ("flat", 0, 10, 0)],
                               self.cfg, kinds=kinds)
        for thin_g, thick_g, stable in ((11, 22, True), (22, 27.5, False)):
            cfg = self.cfg.copy({"block_sets": {"thin": {"mass": thin_g / 1000},
                                                "thick": {"mass": thick_g / 1000}}})
            verdict = stack.validate(cfg)
            self.assertAlmostEqual(verdict["margins"][1], 5 - 10 * thin_g / (thin_g + thick_g))
            self.assertEqual(verdict["ok"], stable, verdict)
            physical = assembly.physics_check(cfg, assembly.target_poses(stack, cfg), kinds=kinds, settle=1.5)
            self.assertEqual(physical["ok"], stable, physical)

    def test_bridge_reactions_balance_offset_load(self):
        rects = np.array([[-20., -10, -10, 10], [10., -10, 20, 10], [-5., -5, 5, 5]])
        corners = [[x, y] for x0, y0, x1, y1 in rects for x in (x0, x1) for y in (y0, y1)]
        hull = structure._hull(np.array(corners))
        for com in ([0, 0], [7, -5], [-15, 9], [20, 10]):
            weights, moments = structure._contact_loads(rects, hull, np.array(com))
            self.assertAlmostEqual(weights.sum(), 1.0)
            np.testing.assert_allclose(moments.sum(axis=0), com, atol=1e-10)
            self.assertTrue(np.all(weights >= 0))
            loaded = weights > 0
            reaction_points = moments[loaded] / weights[loaded, None]
            self.assertTrue(np.all(reaction_points >= rects[loaded, :2] - 1e-10))
            self.assertTrue(np.all(reaction_points <= rects[loaded, 2:] + 1e-10))

    def test_full_inventory(self):
        slots = [("upright", 90, x, y) for x in (-70, 0, 70) for y in (-80, -40, 0, 40, 80)]
        kinds = ["thin", "thin", "thick"] * 5
        s = structure.make(slots, self.cfg, kinds=kinds)
        verdict = generator.check(s, self.cfg, self.world)
        self.assertTrue(verdict["ok"], verdict["errors"])
        self.assertEqual(verdict["rules"]["counts"], self.cfg.inventory)
        self.assertEqual(len(verdict["plan"]), 15)

    def test_preset_designs(self):
        for mode in ("mixed", "thin", "thick"):
            cfg = self.cfg.copy({"block_set": mode})
            for key in generator.presets(cfg):
                with self.subTest(mode=mode, preset=key):
                    s = generator.preset(key, cfg)
                    verdict = generator.check(s, cfg, self.world)
                    self.assertTrue(verdict["ok"], verdict["errors"])
                    for step in verdict["plan"]:
                        self.assertEqual(step["kind"], s.blocks[step["block"]].kind)
                    if mode == "mixed":
                        self.assertEqual({b.kind for b in s.blocks}, {"thin", "thick"})
                        order = [step["block"] for step in verdict["plan"]]
                        stress = assembly.robust_check(s, order, cfg, tol_mm=5)
                        self.assertTrue(stress["ok"], stress)

    def test_random_mixed(self):
        for n, seed in [(2, 19), (4, 2), (7, 73)]:
            with self.subTest(n=n, seed=seed):
                s = generator.random_structure(self.cfg, n, seed, self.world)
                self.assertEqual(len(s.blocks), n)
                verdict = generator.check(s, self.cfg, self.world)
                self.assertTrue(verdict["ok"], verdict["errors"])
                self.assertEqual(set(verdict["rules"]["counts"]), {"thin", "thick"})

    def test_agent_kind_repair(self):
        bad = {"name": "Example", "blocks": [{"kind": "other", "orient": "flat", "x": 0, "y": 0}]}
        good = {"name": "Bridge", "blocks": [
            {"kind": "thick", "orient": "upright", "yaw": 90, "x": -20, "y": 0},
            {"kind": "thick", "orient": "upright", "yaw": 90, "x": 20, "y": 0},
            {"kind": "thin", "orient": "flat", "yaw": 0, "x": 0, "y": 0}]}
        with patch.object(generator, "_chat", side_effect=[json.dumps(bad), json.dumps(good)]):
            s, info = generator.llm_structure(self.cfg, "mixed bridge", api_key="mock", gw=self.world,
                                              log=lambda msg: None)
        self.assertEqual(info["rounds"], 2)
        self.assertEqual([b.kind for b in s.blocks], ["thick", "thick", "thin"])
        self.assertEqual(s.blocks[2].z, 55)


if __name__ == "__main__":
    unittest.main()
