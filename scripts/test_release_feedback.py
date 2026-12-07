"""Local release corrections, support heights and the inventory reported to the operator."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from domino import geometry as g, grasps
from domino.config import Config
from domino.executor import Executor, SupplyBlock
from domino.backends.base import RobotBackend


class ReleaseFeedback(unittest.TestCase):
    def setUp(self):
        cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
        self.ex = Executor(cfg, RobotBackend(), log=lambda _: None)
        self.grasp = SimpleNamespace(release_family="flat")
        self.sb = SupplyBlock(7, "flat", np.eye(4), kind="thick")
        self.step = SimpleNamespace(block=2, supports=[0, 1])
        self.R = g.rot_z(0.5) @ g.rot_x(0.8)

    def measure(self, xyz, used=(0, 0)):
        self.ex._last_place = {"key": (2, "thick", "flat"), "R": self.R, "bias": np.array(used), "learn": True}
        self.ex._learn_release(self.step, self.sb, g.make_T(p=xyz))

    def test_left_lintel_correction_never_moves_right_lintel_or_another_grasp(self):
        self.measure([0.008, 0, 0.002])
        offset = self.ex._release_offset(2, "thick", self.grasp, self.R)
        np.testing.assert_allclose(offset, [0.003, 0], atol=1e-12)
        for block, kind, family in [(5, "thick", "flat"), (2, "thin", "flat"), (2, "thick", "side")]:
            np.testing.assert_array_equal(self.ex._release_offset(block, kind, SimpleNamespace(release_family=family), self.R), [0, 0])

    def test_retry_with_standard_pinch_does_not_inherit_raised_pinch_drag(self):
        kind = self.sb.kind
        gr = grasps.flat_grasps(self.ex.cfg.for_kind(kind))[0]
        self.step.kind = kind
        self.step.orient = "flat"
        self.step.options = [(gr, gr.T_block_tcp, .003)]
        self.ex._guard_on = True
        options = self.ex._place_options(self.step, "flat")
        raised, standard = (o[0] for o in options)
        self.ex._last_place = {"key": (self.step.block, kind, raised.release_family),
                               "R": self.R, "bias": np.zeros(2), "learn": True}
        self.ex._learn_release(self.step, self.sb, g.make_T(p=[.008, 0, 0]))
        np.testing.assert_allclose(self.ex._release_offset(self.step.block, kind, raised, self.R),
                                   [.003, 0], atol=1e-12)
        np.testing.assert_array_equal(self.ex._release_offset(self.step.block, kind, standard, self.R), [0, 0])

    def test_z_error_and_outliers_cannot_train_horizontal_compensation(self):
        for xyz in ([0, 0, 0.025], [0.004, 0, -0.008], [0.020, 0, 0]):
            self.measure(xyz)
            self.assertFalse(self.ex.release_bias)
        self.step.supports = []
        self.measure([0.007, 0, 0.01], used=(0.002, 0))
        np.testing.assert_allclose(self.ex._release_offset(2, "thick", self.grasp, self.R), [0.006, 0], atol=1e-12)

    def test_height_depends_only_on_this_layers_verified_bearings(self):
        self.ex.slot_of = {0: 5, 1: 9, 4: 3}
        self.ex.support_height_error = {0: .001, 4: -.003}
        self.assertEqual(self.ex._support_height_adjustment((5, 9)), 0)
        self.assertEqual(self.ex._support_height_adjustment((5,)), 0)
        self.ex.support_height_error[1] = .0024
        self.assertEqual(self.ex._support_height_adjustment((5, 9)), .002)
        self.ex.support_height_error[1] = -.002
        self.assertEqual(self.ex._support_height_adjustment((5, 9)), 0)
        self.assertEqual(self.ex._support_height_adjustment(()), 0)

    def test_execution_inventory_excludes_placed_and_unidentified_slots(self):
        self.ex.supply = [self.sb, SupplyBlock(1, "flat", np.eye(4), kind="thin"),
                          SupplyBlock(2, "upright", np.eye(4), used=True, kind="thin")]
        self.ex.slot_of[4] = 2
        self.ex.slot_of[8] = 9
        self.ex.unconfirmed_existing[8] = "height unconfirmed"
        self.ex._unidentified.add(5)
        events = []
        self.ex.on_event = events.append
        self.ex._report_inventory({"thin": 2, "thick": 1})
        self.assertEqual(events[0]["inventory"]["by_kind"]["thin"], {"poses": {"flat": 1}, "available": 1, "needed": 2})
        self.assertEqual(events[0]["inventory"]["already_placed"], 1)
        self.assertEqual(events[0]["inventory"]["unconfirmed_targets"], [8])
        self.assertEqual(events[0]["inventory"]["unidentified_supply_regions"], 1)

    def test_upper_post_standoff_requires_a_complete_bearing(self):
        thin = self.ex.cfg.dims_for("thin")
        thick = self.ex.cfg.dims_for("thick")
        xy = np.array([0.5, 0.18])
        bearing = g.block_pose("flat", 0.37, xy, .070, thin)
        self.ex.world.set_block(3, bearing, "thin")
        post = g.block_pose("upright", 0.37, xy, .080, thin)
        self.assertAlmostEqual(self.ex._upper_upright_gap(post, thin, (3,)), .002)
        self.assertEqual(self.ex._upper_upright_gap(post, thin, ()), 0.)
        self.assertEqual(self.ex._upper_upright_gap(post, thick, (3,)), 0.)
        ledge = post.copy()
        ledge[:2, 3] += .008 * bearing[:2, 1]
        self.assertEqual(self.ex._upper_upright_gap(ledge, thin, (3,)), 0.)
        low = g.block_pose("upright", 0.37, xy, .010, thin)
        self.assertEqual(self.ex._upper_upright_gap(low, thin, (3,)), 0.)


if __name__ == "__main__":
    unittest.main()
