"""Release adjustments across the station profile, twin and real execution API."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi import HTTPException

from domino import config, generator, server


class ReleaseSettingsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        for p in (patch.object(config, "CALIB_DIR", Path(temp.name)),
                  patch.dict(os.environ, {"DOMINO_ROBOT": "release_test"})):
            p.start()
            self.addCleanup(p.stop)
        self.st = server.AppState()
        p = patch.object(server, "ST", self.st)
        p.start()
        self.addCleanup(p.stop)

    def test_save_reload_and_existing_scan(self):
        scan = self.st.scan = {"poses": []}
        self.st.last_sim_ok = "previous twin"
        values = {"table": -1.5, "stack": 0.5}
        self.assertTrue(server.api_release_trim(values)["changed"])
        self.assertIs(self.st.scan, scan)
        self.assertIsNone(self.st.last_sim_ok)
        saved = config.Config.load().public()["motion"]
        self.assertEqual(saved["release_trim_mm"], values)
        self.assertEqual(saved["release_trim_limit_mm"], {"table": 3.0, "stack": 2.0})
        self.assertEqual(config.Config.load(calib="other_station").release_trim_mm, {"table": 0, "stack": 0})
        self.st.last_sim_ok = "new twin"
        self.assertFalse(server.api_release_trim(values)["changed"])
        self.assertEqual(self.st.last_sim_ok, "new twin")
        self.st.touch_ref = {"xy": [0.4, 0], "z_surf": 0}
        server._save_touch(None, {"trim": 0, "length": 0.146, "nominal": 0.146}, "manual")
        self.assertEqual(config.Config.load().release_trim_mm, {"table": 0, "stack": 0})

    def test_reject_bad_trim_without_partial_write(self):
        for body in ({"table": 0}, {"table": 0, "stack": -2.1}, {"table": 3.1, "stack": 0},
                     {"table": True, "stack": 0}, {"table": float("nan"), "stack": 0}):
            with self.subTest(body=body), self.assertRaises(HTTPException) as e:
                server.api_release_trim(body)
            self.assertEqual(e.exception.status_code, 400)
        self.assertFalse(config.Config.calibration_file("release_test").exists())
        with patch.object(self.st.jobs, "current", Mock(state="running", title="simulation")), self.assertRaises(HTTPException) as e:
            server.api_release_trim({"table": -1, "stack": 0})
        self.assertEqual(e.exception.status_code, 409)

    def test_twin_settings_and_wrist_force_required_before_motion(self):
        cfg = self.st.cfg
        structure = generator.preset("bridge", cfg)
        self.st.robot = Mock(release_hold=None)
        self.st.robot.has_force.return_value = True
        routes = server._routes({}, cfg)
        self.st.last_sim_ok = server._fingerprint(structure, cfg, False, routes)
        config.Config.write_calibration("release_test", {}, step=("handeye", "gripper_axis", "touch"))
        req = {"structure": structure.to_json(), "guard": True}
        with patch.object(server.Gn, "check", return_value={"ok": True}), patch.object(self.st.jobs, "start") as start:
            with self.assertRaisesRegex(HTTPException, "simulate this structure"):
                server.api_real_execute(req)
            self.st.last_sim_ok = server._fingerprint(structure, cfg, True, routes)
            # the simulation that unlocks a build must have used the same pick routes
            with self.assertRaisesRegex(HTTPException, "simulate this structure"):
                server.api_real_execute({**req, "routes": "same"})
            with self.assertRaisesRegex(HTTPException, "pick routes must be chosen"):
                server.api_real_execute({**req, "routes": "same,sideways"})
            self.st.robot.has_force.return_value = False
            with self.assertRaisesRegex(HTTPException, "fresh wrist force"):
                server.api_real_execute(req)
            start.assert_not_called()

    def test_held_block_survives_restart_until_operator_observes_open_fingers(self):
        hold = "release withheld; gripper may still hold the block"
        config.Config.write_calibration("release_test", {}, info={"release_hold": hold})
        from domino.backends.ros import RosRobot
        with patch.object(self.st.bridge, "ensure"), patch("domino.server.Recorder"), \
             patch("domino.server._preview_loop"), patch.object(RosRobot, "status", return_value={}), \
             patch.object(RosRobot, "fk_check", return_value=None), patch.object(RosRobot, "holding", return_value=None), \
             patch.object(RosRobot, "req", return_value={}):
            server.api_real_connect()
            self.assertEqual(self.st.robot.release_hold, hold)
            self.assertIsNone(self.st.robot.gripper_closed)
            with self.assertRaisesRegex(HTTPException, "release withheld"):
                server.api_real_scan({})
            server.api_real_gripper({"action": "set", "closed": True})
            self.assertEqual(self.st.robot.release_hold, hold)
            server.api_real_gripper({"action": "set", "closed": False})
            self.assertIsNone(self.st.robot.release_hold)
            self.assertIsNone(config.Config.read_calibration("release_test")["info"]["release_hold"])

    def test_change_in_physical_finger_length_requires_new_touch_off(self):
        self.st.robot = Mock(release_hold=None)
        self.st.robot.status.return_value = {}
        config.Config.write_calibration("release_test", {}, step="touch")
        server.api_release_trim({"table": -1.5, "stack": -1})
        length_mm = self.st.cfg["gripper"]["finger_length"] * 1000
        server.api_real_gripper({"action": "geometry", "finger_length_mm": length_mm})
        self.assertIn("touch", config.Config.calibration_status("release_test")["done"])
        server.api_real_gripper({"action": "geometry", "finger_length_mm": length_mm + 2})
        self.assertNotIn("touch", config.Config.calibration_status("release_test")["done"])
        self.assertEqual(self.st.cfg.release_trim_mm, {"table": 0, "stack": 0})


if __name__ == "__main__":
    unittest.main()
