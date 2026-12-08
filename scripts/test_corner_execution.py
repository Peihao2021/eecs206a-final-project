"""Run the shared executor against a rendered 50 mm build-corner marker and physical dominoes."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from domino import assembly, calibration, corner_marker, geometry, perception, server, simsetup, structure
from domino.backends.sim import SimRobot
from domino.config import Config
from domino.executor import Executor


class CornerExecutionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
        cls.tag = corner_marker.tag_spec(cfg.T_base_build, cfg["workspace"]["build"]["size"], "+x+y")
        cls.tag["xy"][0] += 0.024
        cls.tag["yaw"] += np.radians(34)
        cls.kinds = ["thick", "thin"]
        cls.stock = simsetup.random_supply(cfg, 2, 3, kinds=cls.kinds)
        sim = SimRobot(cfg, cls.stock, tag=cls.tag, block_kinds=cls.kinds)
        try:
            cls.reference = corner_marker.register(Executor(cfg, sim, log=lambda _: None), "+x+y", mode="saved_area")
        finally:
            sim.close()
        cls.cfg = cfg.copy({"workspace": {"build": cls.reference["build"], "corner_marker": cls.reference}})
        cls.design = structure.make([("upright", 0, -40, 0), ("upright", 90, 40, 0)],
                                    cls.cfg, "corner reference check", kinds=cls.kinds)
        cls.first = assembly.plan_assembly(cls.design, cls.cfg)[0].block

    def build(self, *, shift=0, resumed=False, hidden=False, move_after_release=None, unknown=False,
              slow_inspection=False):
        tag = {**self.tag, "xy": [self.tag["xy"][0] + shift, self.tag["xy"][1]]}
        if hidden:
            tag = None
        nominal_targets = assembly.target_poses(self.design, self.cfg)
        supply, kinds = list(self.stock), list(self.kinds)
        if resumed:
            supply[self.first] = nominal_targets[self.first]
        if unknown:
            # A tall stack exposes a surface much higher than a single domino. It still occupies the plate.
            for layer in range(4):
                supply.append(geometry.block_pose("flat", 0, self.cfg["workspace"]["build"]["center"],
                                                  self.cfg.table_z + 0.020 * layer, self.cfg.dims_for("thick")))
                kinds.append("thick")
        sim = SimRobot(self.cfg, supply, tag=tag, block_kinds=kinds)
        try:
            events = []
            # Registering a reference requests release inspections even if ordinary optional checks are off.
            ex = Executor(self.cfg, sim, verify=False, log=lambda _: None, on_event=events.append)
            if slow_inspection:
                observe_release, look = ex._observe_release, ex.look

                def process_frame(*args):
                    sim.wait(3.2)  # Simulate a busy processor after a fresh wrist capture.
                    return observe_release(*args)

                def count_view(xy, height, yaw=None, label="look"):
                    self.assertNotEqual(label, "look at the build corner marker",
                                        "processing a valid placement frame caused a redundant marker move")
                    return look(xy, height, yaw, label)

                ex._observe_release, ex.look = process_frame, count_view
            if move_after_release:
                execute = sim.execute
                moved = False

                def shift_once(traj):
                    nonlocal moved
                    execute(traj)
                    if not moved and traj.label == "retreat":
                        xy = sim.sc.tcp_pose(sim.d)[:2, 3]
                        if np.linalg.norm(xy - nominal_targets[self.first][:2, 3]) < 0.030:
                            if move_after_release == "tag":
                                sim.m.geom_pos[sim.m.geom("tag").id, 0] += 0.015
                            else:
                                pose = sim.block_pose(self.first).copy()
                                pose[0, 3] += 0.012
                                sim.sc.set_block(sim.d, self.first, pose)
                            sim.mj.mj_forward(sim.m, sim.d)
                            sim.wait(0.25)
                            moved = True

                sim.execute = shift_once
            report = ex.run(self.design)
            events = [e["check"] for e in events if e.get("type") == "build_marker"]
            self.assertEqual(events, report.to_json()["marker_checks"])
            targets = assembly.target_poses(self.design, self.cfg, ex.T_base_build)
            # Only the two intended stock bodies count. An unrelated stack must not be matched to a target.
            error = simsetup.placement_errors(targets, sim.block_poses()[:len(self.kinds)], self.kinds, self.kinds)
            return report, error, ex.T_base_build
        finally:
            sim.close()

    def test_checked_after_every_release(self):
        report, error, _ = self.build()
        self.assertTrue(report.ok, report.error)
        self.assertTrue(all(e["ok"] for e in error), error)
        self.assertEqual([c["phase"] for c in report.marker_checks], ["preflight", "placement", "placement"])
        self.assertEqual({c["block"] for c in report.marker_checks[1:]}, {0, 1})
        self.assertTrue(all(c["status"] == "aligned" and c["views"] == 1 for c in report.marker_checks))

    def test_scanned_twin_uses_its_rendered_table_for_marker_and_targets(self):
        support = perception.Plane.level(self.cfg.table_z - .0043)
        measured = self.cfg.T_base_build.copy()
        measured[0, 3] += .0034  # a bounded real planar correction must appear in the twin
        measured[2, 3] -= .009   # independently fitted build surface, different from the supply scan
        design = structure.make([("upright", 0, 0, 0)], self.cfg, kinds=["thick"])
        stock = simsetup.random_supply(self.cfg, 1, 3, kinds=["thick"], plane=support)
        state = server.AppState()
        state.cfg = self.cfg
        state.gw = server.GripperWorld(self.cfg, 12)
        state.scan = {"poses": [stock[0].tolist()], "kinds": ["thick"], "plane": support,
                      "build_frame": measured.tolist(), "marker_visible": True}
        with TemporaryDirectory() as output, patch.object(server, "ST", state), patch.object(server, "RUNS_DIR", Path(output)):
            server.api_sim_start({"structure": design.to_json(), "source": "scan", "record_video": False})
            job = state.jobs.current
            job.thread.join(90)
            self.assertFalse(job.thread.is_alive())
            self.assertTrue(job.result and job.result["ok"], job.error)
            checks = job.result["report"]["marker_checks"]
            self.assertEqual([c["status"] for c in checks], ["corrected", "aligned"])
            self.assertAlmostEqual(checks[0]["dx_mm"], 3.4, delta=1.)
            self.assertLess(job.result["placement"][0]["pos_mm"], 2.)
            self.assertEqual(state.cfg["workspace"]["corner_marker"], self.reference)

    def test_slow_image_processing_keeps_shared_marker_frame(self):
        report, error, _ = self.build(slow_inspection=True)
        self.assertTrue(report.ok, report.error)
        self.assertTrue(all(e["ok"] for e in error), error)
        self.assertTrue(all(c["status"] == "aligned" and c["views"] == 1 for c in report.marker_checks))

    def test_small_empty_plate_correction(self):
        report, error, frame = self.build(shift=0.0033)
        self.assertTrue(report.ok, report.error)
        self.assertTrue(all(e["ok"] for e in error), error)
        first = report.marker_checks[0]
        self.assertEqual(first["status"], "corrected", first)
        self.assertEqual(first["views"], 2)
        self.assertAlmostEqual(frame[0, 3] - self.cfg.T_base_build[0, 3], 0.0033, delta=0.001)
        self.assertTrue(all(c["status"] == "aligned" for c in report.marker_checks[1:]))

    def test_drift_after_first_release(self):
        report, error, frame = self.build(move_after_release="tag")
        self.assertFalse(report.ok)
        self.assertEqual(report.marker_checks[-1]["phase"], "placement")
        self.assertEqual(report.marker_checks[-1]["status"], "unsafe")
        self.assertIn("registration", report.error)
        self.assertTrue(error[self.first]["ok"])
        self.assertGreater(error[1 - self.first]["pos_mm"], 150)
        self.assertLess(np.linalg.norm(frame[:2, 3] - self.cfg.T_base_build[:2, 3]), 0.001)

    def test_large_preflight_drift_stops_before_any_pick(self):
        report, error, _ = self.build(shift=0.015)
        self.assertFalse(report.ok)
        self.assertEqual(report.steps, [])
        self.assertEqual([(c["phase"], c["status"]) for c in report.marker_checks], [("preflight", "unsafe")])
        self.assertTrue(all(e["pos_mm"] > 150 for e in error))

    def test_aligned_marker_still_repairs_a_shifted_domino(self):
        report, error, _ = self.build(move_after_release="block")
        self.assertTrue(report.ok, report.error)
        attempts = next(s["attempts"] for s in report.steps if s["block"] == self.first)
        self.assertIn(attempts, range(2, 2 + self.cfg["motion"]["step_retries"]))
        self.assertTrue(all(c["status"] == "aligned" for c in report.marker_checks))
        self.assertTrue(all(e["ok"] for e in error))

    def test_resumed_or_unrecognised_occupied_plate_stays_frozen(self):
        for situation in ({"resumed": True}, {"unknown": True}):
            with self.subTest(**situation):
                report, error, frame = self.build(shift=0.0033, **situation)
                self.assertFalse(report.ok)
                self.assertEqual([(c["phase"], c["status"]) for c in report.marker_checks], [("preflight", "unsafe")])
                self.assertEqual(report.steps, [])
                self.assertGreater(error[1 - self.first]["pos_mm"], 150)
                self.assertLess(np.linalg.norm(frame[:2, 3] - self.cfg.T_base_build[:2, 3]), 0.001)

    def test_occupied_plate_checks_identity_before_motion(self):
        report, error, _ = self.build(resumed=True)
        self.assertTrue(report.ok, report.error)
        self.assertEqual([s["block"] for s in report.steps], [1 - self.first])
        self.assertTrue(all(e["ok"] for e in error))
        report, error, _ = self.build(unknown=True)
        self.assertFalse(report.ok)
        self.assertIn("unidentified raised surface", report.error)
        self.assertEqual(report.steps, [])
        self.assertTrue(all(e["pos_mm"] > 150 for e in error))

    def test_hidden_marker_keeps_depth_checks(self):
        report, error, _ = self.build(hidden=True)
        self.assertTrue(report.ok, report.error)
        self.assertTrue(all(e["ok"] for e in error))
        self.assertEqual(len(report.marker_checks), 3)
        self.assertTrue(all(c["status"] == "unavailable" and c["fallback"] == "block depth verification"
                            for c in report.marker_checks))
        self.assertTrue(report.verify["ok"])
        self.assertEqual(report.verify["corner_marker"]["status"], "unavailable")

    def test_marker_hidden_at_scan_reappears_after_release(self):
        look = Executor.look
        covered = []

        def capture(ex, xy, height, yaw=None, label="look"):
            frame, Tbc = look(ex, xy, height, yaw, label)
            if label in ("scan supply", "scan build area", "look at the build corner marker"):
                tags = calibration.find_tags(frame.color, [corner_marker.DICTIONARY])
                matching = [t for t in tags if t["id"] == self.reference["marker_id"]]
                if label == "scan supply":
                    self.assertFalse(matching, "fixture should leave the build marker outside the supply view")
                else:
                    self.assertEqual(len(matching), 1)
                    # Cover only the ink. The table and RGB-D block observations are still available.
                    cv2.fillConvexPoly(frame.color, np.rint(matching[0]["corners"]).astype(np.int32), (255, 255, 255))
                    covered.append(label)
            return frame, Tbc

        with patch.object(Executor, "look", capture):
            report, error, _ = self.build()
        self.assertTrue(report.ok, report.error)
        self.assertTrue(all(e["ok"] for e in error), error)
        self.assertEqual(covered, ["scan build area", "look at the build corner marker"])
        self.assertEqual([(c["phase"], c["status"]) for c in report.marker_checks],
                         [("preflight", "unavailable"), ("placement", "aligned"), ("placement", "aligned")])
        self.assertEqual(report.marker_checks[0]["fallback"], "block depth verification")
        self.assertTrue(report.verify["ok"])


if __name__ == "__main__":
    unittest.main()
