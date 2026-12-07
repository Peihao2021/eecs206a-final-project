#!/usr/bin/env python3
"""A fake EECS-106A lab bench: the MuJoCo twin exposed through the SAME ROS 2 interface as the real
UR7e station, so the whole real-robot code path (bridge -> calibration -> scan -> execution) can be
tested without hardware.

    /joint_states                                                 (in the driver's scrambled joint order)
    /scaled_joint_trajectory_controller/follow_joint_trajectory  (FollowJointTrajectory action)
    /toggle_gripper                                               (std_srvs/Trigger)
    /camera/camera/color/image_raw, /aligned_depth_to_color/image_raw, /color/camera_info
    /io_and_status_controller/robot_program_running, TF base_link -> wrist_3_link

The "truth" deliberately differs from what the app assumes: the camera mount is perturbed, the
gripper is a few mm longer and the table is not at z = 0, so the calibration steps are really needed.
Ground truth (block poses, fingertip gap) is written to /tmp/fake_lab_state.json for the test script.

Run with a Python that has rclpy + mujoco + opencv (e.g. the RoboStack env):
    python scripts/fake_lab.py --rate 4
For a freely mounted smaller print near +x+y, also pass:
    --corner-marker +x+y --corner-size-mm 47 --corner-offset-mm 18 -23 --corner-yaw-offset-deg 47
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from domino import geometry as g, simsetup  # noqa: E402
from domino.backends.sim import SimRobot  # noqa: E402
from domino.config import Config  # noqa: E402
from domino.executor import Executor  # noqa: E402
from domino.planner import Trajectory  # noqa: E402

import rclpy  # noqa: E402
from control_msgs.action import FollowJointTrajectory  # noqa: E402
from geometry_msgs.msg import TransformStamped, WrenchStamped  # noqa: E402
from rclpy.action import ActionServer, CancelResponse, GoalResponse  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, JointState  # noqa: E402
from std_msgs.msg import Bool  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
DRIVER_ORDER = [2, 1, 0, 3, 4, 5]          # ur_robot_driver publishes elbow first


class FakeLab(Node):
    def __init__(self, args):
        super().__init__("fake_lab")
        self.rate = args.rate
        self.state_file = Path(os.environ.get("FAKE_LAB_STATE", "/tmp/fake_lab_state.json"))
        # --- the truth
        cfg = Config.load(calib=None, overrides={
            "workspace": {"table_z": args.table_z},
            "gripper": {"tcp_z_trim": args.gripper_extra, "closing_axis_deg": args.closing_axis},
        })
        self.cfg = cfg
        rng = np.random.default_rng(args.seed)
        if args.lab_mount:
            # what our lab station reported: camera 14 cm off the tool axis on the flange +y side
            T_cam = g.make_T(g.rot_z(np.pi) @ g.rotvec_to_R(np.radians([1.5, -2.0, 3.0])), [-0.024, 0.1415, 0.042])
        else:
            T_cam = cfg.T_flange_cam.copy()
            T_cam[:3, :3] = T_cam[:3, :3] @ g.rotvec_to_R(np.radians(rng.uniform(-3, 3, 3)))
            T_cam[:3, 3] += rng.uniform(-0.008, 0.008, 3)
        self.T_cam = T_cam
        plane = simsetup.tilted_table(cfg, args.tilt, 1.1) if args.tilt > 0 else None
        self.plane = plane
        self.block_kinds = simsetup.supply_kinds(cfg, args.blocks or sum(cfg.inventory.values()), args.seed)
        orients = simsetup.supply_orients(len(self.block_kinds), args.seed, args.stock_pose)
        supply = simsetup.random_supply(cfg, len(self.block_kinds), args.seed, plane=plane, kinds=self.block_kinds,
                                        orients=orients)
        tag = {"id": 0, "size": args.tag_size, "xy": [0.50, 0.0], "yaw": 0.3, "dictionary": "DICT_4X4_250"}
        from domino import corner_marker as M
        corner_tag = M.tag_spec(simsetup.true_build_frame(cfg, plane), cfg["workspace"]["build"]["size"],
                                args.corner_marker, size_mm=args.corner_size_mm) if args.corner_marker else None
        if corner_tag:
            corner_tag["xy"] = (np.asarray(corner_tag["xy"]) + np.asarray(args.corner_offset_mm) / 1000).tolist()
            corner_tag["yaw"] += np.radians(args.corner_yaw_offset_deg)
        self.sim = SimRobot(cfg, supply, T_flange_cam=T_cam, tag=tag, table_plane=plane, block_kinds=self.block_kinds,
                            corner_tag=corner_tag)
        if args.depth_scale != 1.0:
            self.sim.depth_err = (args.depth_scale, 0.0)
        # start like after `tuck`: camera looking down between the two areas
        ex = Executor(cfg.copy({"camera": {"mount": {"matrix": T_cam.tolist()}}}), self.sim, log=lambda m: None)
        q0, _ = ex.look_q([0.50, 0.0], 0.45)
        self.sim.sc.set_arm(self.sim.d, q0)
        self.sim.d.ctrl[self.sim.sc.act_pos] = q0
        self.sim.wait(0.3)
        if args.joint_offset > 0:
            self.sim.set_joint_offset(np.radians(rng.uniform(-1, 1, 6) * args.joint_offset))
        self.ur = ex.ur
        self.force = 0.0
        self.q_off = self.sim.q_offset.copy()
        self.lock = threading.Lock()
        self.traj: Trajectory | None = None
        self.traj_t0 = 0.0
        self.traj_done = threading.Event()
        self.cancel = False
        self.grip_closed = False
        self.frame = None
        self.q = q0.copy()
        self.qd = np.zeros(6)
        # --- ROS interface
        cb = ReentrantCallbackGroup()
        self.pub_js = self.create_publisher(JointState, "/joint_states", 10)
        self.pub_color = self.create_publisher(Image, "/camera/camera/color/image_raw", 5)
        self.pub_depth = self.create_publisher(Image, "/camera/camera/aligned_depth_to_color/image_raw", 5)
        self.pub_info = self.create_publisher(CameraInfo, "/camera/camera/color/camera_info", 5)
        self.pub_prog = self.create_publisher(Bool, "/io_and_status_controller/robot_program_running", 5)
        self.pub_wrench = self.create_publisher(WrenchStamped, "/force_torque_sensor_broadcaster/wrench", 10) \
            if not args.no_wrench else None
        self.tf = TransformBroadcaster(self)
        self.create_service(Trigger, "/toggle_gripper", self.on_toggle, callback_group=cb)
        self.server = ActionServer(self, FollowJointTrajectory, "/scaled_joint_trajectory_controller/follow_joint_trajectory",
                                   execute_callback=self.on_execute, goal_callback=lambda g_: GoalResponse.ACCEPT,
                                   cancel_callback=lambda g_: CancelResponse.ACCEPT, callback_group=cb)
        self.create_timer(0.01, self.pub_joints, callback_group=cb)
        if self.pub_wrench is not None:
            self.create_timer(0.008, self.pub_force, callback_group=cb)
        self.create_timer(0.5, lambda: self.pub_prog.publish(Bool(data=True)), callback_group=cb)
        self.create_timer(0.1, self.pub_camera, callback_group=cb)
        self.get_logger().info(f"fake lab up: {len(supply)} blocks, table z {args.table_z * 1000:.1f} mm, "
                               f"gripper +{args.gripper_extra * 1000:.1f} mm, time x{self.rate}")

    # ------------------------------------------------------------------ sim thread (owns MuJoCo + GL)
    def sim_loop(self):
        sim = self.sim
        dt = sim.dt
        wall0, sim0 = time.time(), sim.d.time
        last_frame = last_dump = 0.0
        while rclpy.ok():
            target = sim0 + (time.time() - wall0) * self.rate
            n = int((target - sim.d.time) / dt)
            if n <= 0:
                time.sleep(0.001)
                continue
            for _ in range(min(n, 400)):
                with self.lock:
                    tr = self.traj
                    if tr is not None:
                        t = sim.d.time - self.traj_t0
                        if self.cancel:
                            sim.d.ctrl[sim.sc.act_pos] = sim.get_q() + self.q_off
                            sim.d.ctrl[sim.sc.act_vel] = 0
                            self.traj = None
                            self.traj_done.set()
                        else:
                            q, qd = tr.sample(t)
                            sim.d.ctrl[sim.sc.act_pos] = q + self.q_off
                            sim.d.ctrl[sim.sc.act_vel] = qd
                            if t >= tr.duration + 0.05:
                                sim.d.ctrl[sim.sc.act_vel] = 0
                                self.traj = None
                                self.traj_done.set()
                    sim.d.ctrl[sim.sc.act_grip] = sim.sc.stroke if self.grip_closed else 0.0
                sim.mj.mj_step(sim.m, sim.d)
            f_now = sim.tool_force()
            with self.lock:
                self.q = sim.get_q()
                self.qd = sim.d.qvel[sim.sc.arm_dadr].copy()
                self.force = f_now
            now = time.time()
            if now - last_frame > 0.09:
                last_frame = now
                f = sim.capture()
                with self.lock:
                    self.frame = f
            if now - last_dump > 0.25:
                last_dump = now
                self.dump_state()

    def dump_state(self):
        sim = self.sim
        tip = sim.sc.tcp_pose(sim.d)[2, 3]
        tcp = sim.sc.tcp_pose(sim.d)
        zt = self.plane.z_at(tcp[:2, 3]) if self.plane is not None else self.cfg.table_z
        state = {"t": sim.d.time, "block_kinds": self.block_kinds, "blocks": [T.tolist() for T in sim.block_poses()],
                 "fingertip_gap": float(tip - zt), "T_flange_cam": self.T_cam.tolist(),
                 "closing_axis_deg": float(self.cfg["gripper"]["closing_axis_deg"]),
                 "plane": None if self.plane is None else {"n": self.plane.n.tolist(), "d": float(self.plane.d)},
                 "table_z": self.cfg.table_z, "gripper_length": self.cfg.tcp_length,
                 "tcp": sim.sc.tcp_pose(sim.d).tolist(), "gripper_closed": self.grip_closed}
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(self.state_file)

    # ------------------------------------------------------------------ ROS callbacks
    def pub_joints(self):
        with self.lock:
            q, qd = self.q.copy(), self.qd.copy()
        m = JointState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.name = [JOINTS[i] for i in DRIVER_ORDER]
        m.position = [float(q[i]) for i in DRIVER_ORDER]
        m.velocity = [float(qd[i]) for i in DRIVER_ORDER]
        m.effort = [0.0] * 6
        self.pub_js.publish(m)
        T = self.ur.fk_flange(q)
        t = TransformStamped()
        t.header.stamp = m.header.stamp
        t.header.frame_id, t.child_frame_id = "base_link", "wrist_3_link"
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = (float(v) for v in T[:3, 3])
        qw, qx, qy, qz = g.quat_from_R(T[:3, :3])
        t.transform.rotation.w, t.transform.rotation.x = float(qw), float(qx)
        t.transform.rotation.y, t.transform.rotation.z = float(qy), float(qz)
        self.tf.sendTransform(t)

    def pub_force(self):
        """What the UR wrist F/T sensor reports: a constant bias (tool weight) + contact force + noise."""
        with self.lock:
            f = self.force
        m = WrenchStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "tool0"
        n = np.random.normal(0, 0.4, 3)
        m.wrench.force.x, m.wrench.force.y, m.wrench.force.z = float(1.5 + n[0]), float(-0.8 + n[1]), float(-9.0 - f + n[2])
        self.pub_wrench.publish(m)

    def pub_camera(self):
        with self.lock:
            f, self.frame = self.frame, None
        if f is None:
            return
        stamp = self.get_clock().now().to_msg()
        h, w = f.color.shape[:2]
        c = Image()
        c.header.stamp, c.header.frame_id = stamp, "camera_color_optical_frame"
        c.height, c.width, c.encoding, c.step = h, w, "rgb8", w * 3
        c.data = f.color.tobytes()
        d = Image()
        d.header = c.header
        d.height, d.width, d.encoding, d.step = h, w, "16UC1", w * 2
        d.data = np.round(f.depth * 1000.0).astype("<u2").tobytes()
        info = CameraInfo()
        info.header = c.header
        info.height, info.width = h, w
        info.distortion_model = "plumb_bob"
        info.d = [0.0] * 5
        info.k = [float(v) for v in f.K.ravel()]
        info.p = [f.K[0, 0], 0.0, f.K[0, 2], 0.0, 0.0, f.K[1, 1], f.K[1, 2], 0.0, 0.0, 0.0, 1.0, 0.0]
        self.pub_color.publish(c)
        self.pub_depth.publish(d)
        self.pub_info.publish(info)

    def on_toggle(self, req, res):
        with self.lock:
            self.grip_closed = not self.grip_closed
        res.success = True
        res.message = "closed" if self.grip_closed else "open"
        return res

    def on_execute(self, goal_handle):
        tr = goal_handle.request.trajectory
        idx = [tr.joint_names.index(j) for j in JOINTS]
        with self.lock:
            q_now = self.q.copy()
        t = [0.0] + [p.time_from_start.sec + p.time_from_start.nanosec * 1e-9 for p in tr.points]
        q = [q_now] + [np.array([p.positions[i] for i in idx]) for p in tr.points]
        qd = [np.zeros(6)] + [np.array([p.velocities[i] for i in idx]) if len(p.velocities) else np.zeros(6) for p in tr.points]
        res = FollowJointTrajectory.Result()
        if np.abs(q[1] - q_now).max() > 0.2:
            goal_handle.abort()
            res.error_code = FollowJointTrajectory.Result.PATH_TOLERANCE_VIOLATED
            res.error_string = "first point too far from the current state"
            return res
        with self.lock:
            self.cancel = False
            self.traj_done.clear()
            self.traj = Trajectory(np.array(t), np.array(q), np.array(qd))
            self.traj_t0 = self.sim.d.time
        while not self.traj_done.wait(0.01):
            if goal_handle.is_cancel_requested:
                with self.lock:
                    self.cancel = True
        if goal_handle.is_cancel_requested:
            goal_handle.canceled()
            return res
        goal_handle.succeed()
        res.error_code = FollowJointTrajectory.Result.SUCCESSFUL
        return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=4.0, help="simulated seconds per wall-clock second")
    ap.add_argument("--blocks", type=int, default=None, help="blocks on the table (default: all of the block set)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--table-z", type=float, default=-0.007)
    ap.add_argument("--gripper-extra", type=float, default=0.004)
    ap.add_argument("--closing-axis", type=float, default=90.0, help="true finger closing axis in the flange frame [deg]")
    ap.add_argument("--tag-size", type=float, default=0.15)
    ap.add_argument("--stock-pose", choices=("mixed", "upright", "side", "flat"), default="upright")
    ap.add_argument("--corner-marker", choices=("+x+y", "+x-y", "-x+y", "-x-y"))
    ap.add_argument("--corner-size-mm", type=float, default=50, help="physical black square side")
    ap.add_argument("--corner-offset-mm", type=float, nargs=2, default=(0, 0), metavar=("DX", "DY"),
                    help="shift the print from the aligned fixture in robot-base X and Y")
    ap.add_argument("--corner-yaw-offset-deg", type=float, default=0, help="turn the print relative to the plate")
    ap.add_argument("--depth-scale", type=float, default=0.962, help="the depth camera reads this fraction of the truth")
    ap.add_argument("--joint-offset", type=float, default=0.06, help="max encoder zero offset per joint [deg]")
    ap.add_argument("--tilt", type=float, default=0.5, help="table tilt w.r.t. the robot base [deg]")
    ap.add_argument("--lab-mount", action="store_true", default=True, help="camera mounted like on our lab station")
    ap.add_argument("--default-mount", dest="lab_mount", action="store_false")
    ap.add_argument("--no-wrench", action="store_true", help="do not publish the wrist force topic")
    args = ap.parse_args()
    rclpy.init()
    node = FakeLab(args)
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        node.sim_loop()
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
