"""ROS-Python regression tests with in-process futures and loopback sockets only."""
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
import socket
import struct
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bridge.ros2_bridge import Bridge, pair_rgbd
from domino import wire
from domino.backends.base import RobotError
from domino.backends.ros import BridgeError, BridgeProcess, RosRobot
from domino.config import Config


class Goal:
    def __init__(self, cancel_status=5):
        self.accepted = True
        self.response = Future()
        self.cancel_status = cancel_status
        self.cancels = 0

    def get_result_async(self):
        return self.response

    def finish(self, status, code=0):
        self.response.set_result(SimpleNamespace(status=status, result=SimpleNamespace(error_code=code, error_string="")))

    def cancel_goal_async(self):
        self.cancels += 1
        if self.cancel_status is not None:
            self.finish(self.cancel_status)


class Action:
    def __init__(self):
        self.future = Future()
        self.sent = threading.Event()
        self.submissions = 0

    def wait_for_server(self, timeout_sec):
        return True

    def send_goal_async(self, goal):
        self.submissions += 1
        self.sent.set()
        return self.future


def bridge_fixture():
    node = Bridge.__new__(Bridge)
    node.args = SimpleNamespace(action="fixture_action", wrench="fixture_force", gripper="fixture_gripper")
    node.motion_lock = threading.Lock()
    node.motion = None
    node.lock = threading.Lock()
    node.stopped_ids = deque(maxlen=32)
    node.joint = (time.time(), [0.] * 6, [0.] * 6)
    node.wrench = None
    node.traj = Action()
    node.toggle_lock = threading.Lock()
    node.toggle_pending = None
    node.toggle_uncertain = False
    node.toggle_id = None
    return node


def command(**changes):
    positions = [[i * .01] * 6 for i in range(10)]
    return {"motion_id": "test_goal", "t": [(i + 1) * .1 for i in range(10)], "q": positions,
            "qd": [[0.] * 6 for _ in positions], "timeout_s": .48, "max_timeout_s": 1.8, **changes}


class TestTimeouts(unittest.TestCase):
    def test_old_running_bridge_blocks_motion_and_duplicate_launch(self):
        cfg = Config.load(calib=None)
        bridge, robot = BridgeProcess(cfg), RosRobot(cfg)
        with patch("domino.backends.ros.wire.request", return_value=({"ok": True}, [])) as req, \
                patch("domino.backends.ros.subprocess.Popen") as spawn:
            with self.assertRaisesRegex(RobotError, "incompatible running ROS bridge"):
                bridge.ensure()
            for op in ("execute", "toggle"):
                with self.assertRaisesRegex(RobotError, "restart the bridge"):
                    robot.req(op)
            self.assertEqual([call.args[2] for call in req.call_args_list], ["status"] * 3)
            spawn.assert_not_called()
        with patch("domino.backends.ros.wire.request", return_value=({"ok": True, "bridge_protocol": wire.BRIDGE_PROTOCOL}, [])), \
                patch("domino.backends.ros.subprocess.Popen") as spawn:
            bridge.ensure()
            spawn.assert_not_called()

    def test_progress_past_normal_deadline_without_resending(self):
        node, handle = bridge_fixture(), Goal()
        node.traj.future.set_result(handle)
        with ThreadPoolExecutor() as workers:
            run = workers.submit(node.op_execute, command())
            self.assertTrue(node.traj.sent.wait(1))
            for i in range(1, 9):
                time.sleep(.12)
                with node.lock:
                    node.joint = (time.time(), [.01 * i] * 6, [0.] * 6)
            handle.finish(4)
            self.assertTrue(run.result(1)[0]["ok"])
        self.assertEqual(node.traj.submissions, 1)
        self.assertEqual(handle.cancels, 0)

    def test_stalled_stale_and_failed_result(self):
        for mode in ("no progress", "stale", "aborted"):
            with self.subTest(mode=mode):
                node, handle = bridge_fixture(), Goal()
                node.traj.future.set_result(handle)
                with ThreadPoolExecutor() as workers:
                    run = workers.submit(node.op_execute, command())
                    node.traj.sent.wait(1)
                    if mode == "stale":
                        for i in range(3):
                            time.sleep(.1)
                            with node.lock:
                                node.joint = (time.time() - 5, [.01 * (i + 1)] * 6, [0.] * 6)
                    if mode == "aborted":
                        handle.finish(6, -4)
                    hdr = run.result(2)[0]
                    self.assertFalse(hdr["ok"])
                    self.assertIn("code -4" if mode == "aborted" else "controller result timed out", hdr["error"])
                self.assertEqual(node.traj.submissions, 1)
                self.assertIsNone(node.motion)

    def test_extra_time_has_a_hard_limit_even_with_progress(self):
        node, handle = bridge_fixture(), Goal()
        node.traj.future.set_result(handle)
        with ThreadPoolExecutor() as workers:
            run = workers.submit(node.op_execute, command(timeout_s=.35, max_timeout_s=.65))
            self.assertTrue(node.traj.sent.wait(1))
            for i in range(1, 9):
                time.sleep(.1)
                with node.lock:
                    node.joint = (time.time(), [.01 * i] * 6, [0.] * 6)
            hdr = run.result(1)[0]
            self.assertFalse(hdr["ok"])
            self.assertIn("controller result timed out", hdr["error"])
        self.assertEqual(handle.cancels, 1)
        self.assertEqual(node.traj.submissions, 1)

    def test_stop_before_dispatch_and_acknowledgement(self):
        node, handle = bridge_fixture(), Goal()
        node.op_stop({"motion_id": "test_goal"})
        self.assertTrue(node.op_execute(command())[0]["canceled"])
        self.assertEqual(node.traj.submissions, 0)
        with ThreadPoolExecutor() as workers:
            run = workers.submit(node.op_execute, command(motion_id="next_goal"))
            self.assertTrue(node.traj.sent.wait(1))
            self.assertTrue(node.op_stop({})[0]["had_goal"])
            node.traj.future.set_result(handle)
            hdr = run.result(1)[0]
            self.assertTrue(hdr["canceled"])
        self.assertEqual(handle.cancels, 1)
        self.assertEqual(node.traj.submissions, 1)

    def test_late_ack_retains_ownership_until_confirmed_cancellation(self):
        node, handle = bridge_fixture(), Goal(cancel_status=None)
        hdr = node.op_execute(command())[0]
        self.assertTrue(hdr["uncertain"])
        self.assertIn("did not acknowledge", hdr["error"])
        self.assertFalse(node.op_execute(command(motion_id="second"))[0]["ok"])
        node.traj.future.set_result(handle)
        self.assertEqual(handle.cancels, 1)
        self.assertFalse(node.op_execute(command(motion_id="third"))[0]["ok"])
        handle.finish(5)
        self.assertIsNone(node.motion)
        self.assertEqual(node.traj.submissions, 1)

    def test_guard_contact_requires_terminal_cancellation(self):
        for terminal_status in (5, 6, None):
            node, handle = bridge_fixture(), Goal(cancel_status=terminal_status)
            node.traj.future.set_result(handle)
            node._force_baseline = lambda: ([0., 0., 0.], 0.)
            with node.lock:
                node.wrench = (time.time(), [12., 0., 0., 0., 0., 0.], 1)
            hdr = node.op_execute(command(guard_force=8, guard_count=1))[0]
            self.assertEqual(hdr["ok"], terminal_status == 5)
            self.assertEqual(handle.cancels, 1)
            if terminal_status is None:
                self.assertTrue(hdr["uncertain"])
                self.assertIsNotNone(node.motion)
                handle.finish(5)
            self.assertIsNone(node.motion)
        node, handle = bridge_fixture(), Goal()
        node.traj.future.set_result(handle)
        node._force_baseline = lambda: ([0., 0., 0.], 0.)
        hdr = node.op_execute(command(guard_force=8))[0]
        self.assertFalse(hdr["ok"])
        self.assertIn("wrist force feedback stale", hdr["error"])

    def test_guard_feedback_age_after_acquiring_the_sensor_lock(self):
        for wrench_age, joint_age, error in (
                (0., 0., None),
                (.251, 0., "fixture_force: sample age 251 ms, limit 250 ms"),
                (0., .121, "joint feedback stale")):
            with self.subTest(wrench_age=wrench_age, joint_age=joint_age):
                node, handle = bridge_fixture(), Goal()
                node.traj.future.set_result(handle)
                node._force_baseline = lambda: ([0., 0., 0.], 0.)
                with patch("bridge.ros2_bridge.time.time", return_value=100.) as clock:
                    def publish_before_lock_acquisition():
                        # The callbacks win the lock and deliver samples while the guard waits.
                        clock.return_value = 100.01
                        node.wrench = (100.01 - wrench_age, [12., 0., 0., 0., 0., 0.], 1)
                        node.joint = (100.01 - joint_age, [.01] * 6, [0.] * 6)

                    node.lock = MagicMock()
                    node.lock.__enter__.side_effect = publish_before_lock_acquisition
                    hdr = node.op_execute(command(guard_force=8, guard_count=1))[0]
                self.assertEqual(handle.cancels, 1)
                if error is None:
                    self.assertTrue(hdr["ok"] and hdr["contact"], hdr)
                    self.assertEqual(hdr["q_contact"], [.01] * 6)
                else:
                    self.assertFalse(hdr["ok"], hdr)
                    self.assertIn(error, hdr["error"])

    def test_camera_pair_regression_and_genuine_skew(self):
        def exposure(receipt, stamp):
            t = SimpleNamespace(sec=0, nanosec=int(stamp * 1e9))
            return receipt, SimpleNamespace(header=SimpleNamespace(stamp=t))
        colors = [exposure(20.05, .2), exposure(20.17, .320)]
        depths = [exposure(20.16, .2), exposure(20.18, .385)]
        joints = [(20.054, None), (20.2, None)]
        match, _ = pair_rgbd(colors, depths, joints, 20.02, 20.2)
        self.assertEqual(match, (colors[0], depths[0], joints[0]))
        match, reason = pair_rgbd(colors, depths, joints, 20.11, 20.2)
        self.assertIsNone(match)
        self.assertIn("65ms", reason)
        self.assertIn("joint feedback", pair_rgbd(colors, depths, [(19.5, None)], 20.0, 20.2)[1])
        self.assertIn("no fresh", pair_rgbd(colors, depths, joints, 0, 21.)[1])

    def test_gripper_unconfirmed_reply_blocks_another_toggle(self):
        node, pending = bridge_fixture(), Future()
        calls = []
        def toggle(msg):
            calls.append(msg)
            return pending
        node.grip = SimpleNamespace(wait_for_service=lambda timeout_sec: True, call_async=toggle)
        node._wait = lambda future, timeout: None
        robot = RosRobot(Config.load(calib=None))
        def req(op, **kwargs):
            hdr = getattr(node, "op_" + op)(kwargs)[0]
            if not hdr["ok"]:
                raise BridgeError(hdr["error"], uncertain=hdr["uncertain"])
            return hdr, []
        robot.req = req
        with self.assertRaisesRegex(RobotError, "no service reply"):
            robot.toggle_gripper()
        self.assertIsNone(robot.gripper_closed)
        for closed in (True, False):
            with self.assertRaisesRegex(RobotError, "position unknown"):
                robot.set_gripper(closed)
        self.assertIn("previous gripper toggle", node.op_toggle({})[0]["error"])
        with self.assertRaisesRegex(RobotError, "still pending"):
            robot.confirm_gripper_state(False)
        pending.set_result(SimpleNamespace(success=True, message="closed"))
        self.assertIn("manual state confirmation", node.op_toggle({})[0]["error"])
        robot.confirm_gripper_state(True)
        self.assertTrue(robot.gripper_closed)
        self.assertEqual(len(calls), 1)

    def test_successful_gripper_toggle_with_lost_tcp_reply(self):
        node = bridge_fixture()
        pending = Future()
        pending.set_result(SimpleNamespace(success=True, message="closed"))
        calls = []
        def toggle(msg):
            calls.append(msg)
            return pending
        node.grip = SimpleNamespace(wait_for_service=lambda timeout_sec: True, call_async=toggle)
        first = node.op_toggle({"toggle_id": "first"})[0]
        self.assertTrue(first["ok"] and first["needs_receipt"])
        self.assertTrue(node.op_toggle({"toggle_id": "second"})[0]["uncertain"])
        self.assertTrue(node.op_gripper_state({"toggle_id": "wrong"})[0]["uncertain"])
        self.assertTrue(node.op_gripper_state({"toggle_id": "first"})[0]["ok"])
        self.assertFalse(node.toggle_uncertain)
        self.assertEqual(len(calls), 1)

    def test_wire_drip_reply_obeys_total_deadline(self):
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen(1)
            def drip():
                conn, _ = server.accept()
                with conn:
                    wire.recv_msg(conn)
                    for byte in struct.pack("<II", 2, 0) + b"{}":
                        try:
                            conn.sendall(bytes([byte]))
                        except OSError:
                            return
                        time.sleep(.035)
            thread = threading.Thread(target=drip)
            thread.start()
            start = time.monotonic()
            with self.assertRaises(wire.RequestError) as raised:
                wire.request("127.0.0.1", server.getsockname()[1], "joints", timeout=.14)
            self.assertTrue(raised.exception.timed_out)
            self.assertEqual(raised.exception.phase, "waiting for reply")
            self.assertLess(time.monotonic() - start, .27)
            thread.join(1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
