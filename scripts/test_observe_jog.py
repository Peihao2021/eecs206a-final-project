"""Jog the arm to an observe pose from the web UI, against a simulated robot.

Each step follows the live image, keeps the camera orientation (or turns it about its own vertical
axis), refuses to approach the unscanned table, and one press at a time reaches the arm.
"""
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from fastapi import HTTPException  # noqa: E402

from domino import config, geometry as g, server  # noqa: E402
from domino.backends.sim import SimRobot  # noqa: E402
from domino.config import Config  # noqa: E402
from domino.executor import Executor  # noqa: E402

tc = TestCase()


def camera(app):
    return Executor(app.cfg, app.robot).T_base_cam(app.robot.get_q())


def place(sim, q):
    sim.sc.set_arm(sim.d, q)
    sim.d.ctrl[sim.sc.act_pos] = q
    sim.wait(0.3)


def jog(**step):
    return server.api_real_observe({"action": "jog", **step})


def main():
    with TemporaryDirectory() as tmp, patch.object(config, "CALIB_DIR", Path(tmp)), \
            patch.dict(os.environ, {"DOMINO_ROBOT": "jogbench"}):
        app = server.AppState()
        sim = app.robot = SimRobot(app.cfg, [])
        try:
            start, _ = Executor(app.cfg, sim).look_q([0.45, 0.05], 0.36)
            place(sim, start)
            with patch.object(server, "ST", app):
                # W: the camera moves towards the top of its image, at constant height and orientation.
                before = camera(app)
                out = jog(forward_mm=20)
                after = camera(app)
                up = np.r_[-before[:2, 1], 0.0] / np.linalg.norm(before[:2, 1])
                moved = after[:3, 3] - before[:3, 3]
                assert abs(moved @ up - 0.020) < 0.002 and np.linalg.norm(moved - (moved @ up) * up) < 0.002, moved
                assert g.rot_angle(before[:3, :3], after[:3, :3]) < np.radians(0.5)
                assert abs(out["view"]["camera_height_mm"] - 360) < 3 and out["view"]["camera_tilt_deg"] < 1, out["view"]
                print(f"PASS: W moved the camera {moved @ up * 1000:.1f} mm towards the top of the image")

                # D and R: right in the image, then straight up.
                before = camera(app)
                jog(right_mm=20)
                moved = camera(app)[:3, 3] - before[:3, 3]
                assert abs(moved @ before[:3, 0] - 0.020) < 0.002 and abs(moved[2]) < 0.002, moved
                before = camera(app)
                jog(up_mm=50)
                moved = camera(app)[:3, 3] - before[:3, 3]
                assert abs(moved[2] - 0.050) < 0.002 and np.linalg.norm(moved[:2]) < 0.002, moved
                print("PASS: D moves right in the image and R raises the camera")

                # Q: the view turns in place about the camera's vertical axis.
                before = camera(app)
                jog(yaw_deg=10)
                after = camera(app)
                assert np.linalg.norm(after[:3, 3] - before[:3, 3]) < 0.002, after[:3, 3] - before[:3, 3]
                turned = np.degrees(np.arctan2(after[1, 0], after[0, 0]) - np.arctan2(before[1, 0], before[0, 0]))
                assert abs((turned + 180) % 360 - 180 - 10) < 0.5, turned
                print(f"PASS: Q turned the view {turned:.1f} deg without moving the camera")

                # Oversized requests are clipped to one safe step.
                before = camera(app)
                jog(forward_mm=500)
                assert np.linalg.norm(camera(app)[:3, 3] - before[:3, 3]) < 0.052
                with tc.assertRaises(HTTPException):
                    jog()
                with tc.assertRaises(HTTPException):
                    jog(forward_mm=float("nan"))

                # F: lowering stops before the fingertips come within 12 cm of the unscanned table.
                ex = Executor(app.cfg, sim)
                refused = None
                for _ in range(20):
                    try:
                        jog(up_mm=-50)
                    except HTTPException as e:
                        refused = e
                        break
                tip = ex.world.fk(sim.get_q())[2, 3] - ex.z_table(ex.world.fk(sim.get_q())[:2, 3])
                assert refused is not None and refused.status_code == 400 and "12 cm" in refused.detail, refused
                assert tip >= server.JOG_FLOOR - 0.001, tip
                jog(up_mm=20)
                print(f"PASS: lowering stopped with the fingertips {tip * 100:.1f} cm above the table; raising still works")

                # A held key repeats faster than the arm moves: presses during a step are dropped.
                app.jog_lock.acquire()
                try:
                    with tc.assertRaises(HTTPException) as busy:
                        jog(forward_mm=5)
                    assert busy.exception.status_code == 409
                finally:
                    app.jog_lock.release()
                print("PASS: a press during a running step is refused instead of queued")

                # After `tuck` the camera may face a wall: one button turns it straight down in place.
                q = sim.get_q().copy()
                q[4] += 0.9
                place(sim, q)
                tilted = camera(app)
                assert np.degrees(np.arccos(-tilted[2, 2])) > 30
                out = server.api_real_observe({"action": "point_down"})
                down = camera(app)
                assert out["view"]["camera_tilt_deg"] < 1 and np.degrees(np.arccos(-down[2, 2])) < 1
                assert np.linalg.norm(down[:2, 3] - tilted[:2, 3]) < 0.005
                print(f"PASS: point down turned a {np.degrees(np.arccos(-tilted[2, 2])):.0f} deg tilted camera straight down in place")

                # The jogged pose is saved as the observe pose.
                server.api_real_observe({"action": "save"})
                saved = Config.read_calibration("jogbench")["config"]["workspace"]["observe_q"]
                assert np.allclose(saved, sim.get_q(), atol=1e-6)
                print("PASS: the jogged pose is saved as the observe pose")
        finally:
            sim.close()


if __name__ == "__main__":
    main()
