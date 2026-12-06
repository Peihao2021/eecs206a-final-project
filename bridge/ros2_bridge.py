#!/usr/bin/env python3
"""ROS 2 <-> TCP bridge for the domino app.  Run it with the Python that owns rclpy:

    source /opt/ros/humble/setup.bash && python3 bridge/ros2_bridge.py --port 5760

It talks to exactly what the EECS 106A lab already provides after `ros2 run ur7e_utils enable_comms`:

    /joint_states                                                  sensor_msgs/JointState
    /scaled_joint_trajectory_controller/follow_joint_trajectory   control_msgs/action/FollowJointTrajectory
    /toggle_gripper                                                std_srvs/srv/Trigger
    /camera/camera/color/image_raw (+ depth, camera_info)          RealSense on the wrist

and exposes a few blocking requests (status / joints / frame / execute / stop / toggle / tf / wrench)
over a localhost socket, so the planning app needs no ROS at all.
"""
import argparse
import os
import socket
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from domino.wire import recv_msg, send_msg  # noqa: E402  (stdlib only)

import rclpy  # noqa: E402
from builtin_interfaces.msg import Duration  # noqa: E402
from control_msgs.action import FollowJointTrajectory  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,  # noqa: E402
                       qos_profile_sensor_data)
from sensor_msgs.msg import CameraInfo, Image, JointState  # noqa: E402
from std_msgs.msg import Bool  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint  # noqa: E402

try:
    from geometry_msgs.msg import WrenchStamped
except Exception:  # pragma: no cover
    WrenchStamped = None
try:
    import tf2_ros
except Exception:  # pragma: no cover
    tf2_ros = None

JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


def stamp_s(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class Bridge(Node):
    def __init__(self, args):
        super().__init__("domino_bridge")
        self.args = args
        self.cb = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.joint = None            # (recv_time, pos[6], vel[6])
        self.color = None            # (recv_time, msg)
        self.depth = None
        self.info = None             # color CameraInfo
        self.dinfo = None            # depth CameraInfo (when depth is not aligned)
        self.wrench = None           # (recv_time, [fx, fy, fz, tx, ty, tz], counter)
        self.wrench_n = 0
        self.program_running = None
        self.topics = {"color": None, "depth": None, "info": None, "dinfo": None}
        self.depth_aligned = True
        self.goal_handle = None
        self.subs = {}
        self.create_subscription(JointState, args.joint_states, self.on_joint, qos_profile_sensor_data,
                                 callback_group=self.cb)
        self.create_subscription(Bool, "/io_and_status_controller/robot_program_running", self.on_prog, 10,
                                 callback_group=self.cb)
        if WrenchStamped is not None:
            self.create_subscription(WrenchStamped, args.wrench, self.on_wrench, qos_profile_sensor_data,
                                     callback_group=self.cb)
        self.traj = ActionClient(self, FollowJointTrajectory, args.action, callback_group=self.cb)
        self.traj_pub = self.create_publisher(JointTrajectory, args.action.rsplit("/", 1)[0] + "/joint_trajectory", 1)
        self.grip = self.create_client(Trigger, args.gripper, callback_group=self.cb)
        self.tf_buf = None
        if tf2_ros is not None:
            self.tf_buf = tf2_ros.Buffer()
            self.tf_listener = tf2_ros.TransformListener(self.tf_buf, self)
        self.create_timer(1.0, self.find_camera, callback_group=self.cb)
        self.get_logger().info("domino bridge up")

    # ------------------------------------------------------------------ subscriptions
    def on_joint(self, msg):
        try:
            idx = [msg.name.index(j) for j in JOINTS]
        except ValueError:
            return
        pos = [float(msg.position[i]) for i in idx]
        vel = [float(msg.velocity[i]) if len(msg.velocity) > i else 0.0 for i in idx]
        with self.lock:
            self.joint = (time.time(), pos, vel)

    def on_prog(self, msg):
        self.program_running = bool(msg.data)

    def on_wrench(self, msg):
        f, t = msg.wrench.force, msg.wrench.torque
        with self.lock:
            self.wrench_n += 1
            self.wrench = (time.time(), [f.x, f.y, f.z, t.x, t.y, t.z], self.wrench_n)

    def _store(self, key):
        def cb(msg):
            with self.lock:
                setattr(self, key, (time.time(), msg))
        return cb

    def _match_qos(self, topic):
        """Images are big: if the publisher is RELIABLE, subscribe RELIABLE too so that lost UDP
        fragments are re-sent instead of silently dropping whole frames (best effort otherwise)."""
        try:
            infos = self.get_publishers_info_by_topic(topic)
            reliable = bool(infos) and all(i.qos_profile.reliability == ReliabilityPolicy.RELIABLE for i in infos)
        except Exception:
            reliable = False
        return QoSProfile(depth=2, history=HistoryPolicy.KEEP_LAST, durability=DurabilityPolicy.VOLATILE,
                          reliability=ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT)

    def find_camera(self):
        """(Re)discover the RealSense topics; prefer depth aligned to colour."""
        names = dict(self.get_topic_names_and_types())
        imgs = [n for n, t in names.items() if "sensor_msgs/msg/Image" in t]
        infos = [n for n, t in names.items() if "sensor_msgs/msg/CameraInfo" in t]

        def pick(cands, forced, suffixes):
            if forced and forced != "auto":
                return forced if forced in names else None
            for suf in suffixes:
                hit = sorted(n for n in cands if n.endswith(suf))
                if hit:
                    return hit[0]
            return None

        a = self.args
        color = pick(imgs, a.color, ["/color/image_raw", "/color/image_rect_raw", "/rgb/image_raw"])
        depth = pick(imgs, a.depth, ["/aligned_depth_to_color/image_raw", "/depth/image_rect_raw", "/depth/image_raw"])
        aligned = depth is not None and "/aligned_depth_to_color/" in depth
        info = pick(infos, a.info, ["/color/camera_info", "/rgb/camera_info"])
        dinfo = None if aligned else pick(infos, "auto", ["/depth/camera_info"])
        want = {"color": (color, Image), "depth": (depth, Image), "info": (info, CameraInfo), "dinfo": (dinfo, CameraInfo)}
        for key, (topic, typ) in want.items():
            if topic == self.topics[key]:
                continue
            if key in self.subs:
                self.destroy_subscription(self.subs.pop(key))
                with self.lock:
                    setattr(self, key, None)
            self.topics[key] = topic
            if topic:
                qos = self._match_qos(topic)
                self.subs[key] = self.create_subscription(typ, topic, self._store(key), qos, callback_group=self.cb)
                rel = "reliable" if qos.reliability == ReliabilityPolicy.RELIABLE else "best effort"
                self.get_logger().info(f"camera {key}: {topic} ({rel})")
        self.depth_aligned = aligned

    # ------------------------------------------------------------------ requests
    def op_status(self, p):
        now = time.time()
        with self.lock:
            j, c, dpt, info, w = self.joint, self.color, self.depth, self.info, self.wrench
        age = lambda x: None if x is None else round(now - x[0], 3)  # noqa: E731
        return {
            "ok": True, "joint_age": age(j), "color_age": age(c), "depth_age": age(dpt), "have_info": info is not None,
            "wrench_age": age(w), "wrench_topic": self.args.wrench,
            "depth_size": None if dpt is None else [dpt[1].width, dpt[1].height],
            "controller": bool(self.traj.server_is_ready()), "gripper": bool(self.grip.service_is_ready()),
            "program_running": self.program_running, "topics": self.topics, "depth_aligned": self.depth_aligned,
            "color_size": None if c is None else [c[1].width, c[1].height],
            "ros_distro": os.environ.get("ROS_DISTRO", "?"), "domain": os.environ.get("ROS_DOMAIN_ID", "0"),
            "robot": os.environ.get("EE106_UR_ROBOT_NAME", ""),
        }, []

    def op_joints(self, p):
        with self.lock:
            j = self.joint
        if j is None:
            return {"ok": False, "error": "no /joint_states received yet"}, []
        return {"ok": True, "age": time.time() - j[0], "received_at": j[0], "q": j[1], "qd": j[2]}, []

    def op_frame(self, p):
        """Latest colour (+ depth) frame received after ``after`` (bridge wall-clock seconds)."""
        after = float(p.get("after", 0.0))
        want_depth = bool(p.get("depth", True))
        deadline = time.time() + float(p.get("wait", 3.0))
        while True:
            with self.lock:
                c, dpt, info, dinfo, j = self.color, self.depth, self.info, self.dinfo, self.joint
            fresh = c is not None and c[0] >= after and (not want_depth or (dpt is not None and dpt[0] >= after))
            if fresh and want_depth:
                # Use exposure stamps for the two imagers (same camera clock).
                # For cameras without stamps, fall back to receipt time. Joint
                # freshness uses receipt time because the UR has a separate clock.
                tc, td = stamp_s(c[1]), stamp_s(dpt[1])
                skew = abs(tc - td) if tc > 0 and td > 0 else abs(c[0] - dpt[0])
                fresh = skew <= 0.04 and j is not None and abs(j[0] - c[0]) <= 0.12
            if fresh and info is not None:
                break
            if time.time() > deadline:
                miss = "colour image" if c is None else "depth image" if (want_depth and dpt is None) else \
                    "camera_info" if info is None else "a fresh RGB-D frame synchronized with joint feedback"
                return {"ok": False, "error": f"camera: no {miss} (topics: {self.topics})"}, []
            time.sleep(0.01)
        cm = c[1]
        hdr = {"ok": True, "t": c[0], "now": time.time(), "width": cm.width, "height": cm.height,
               "encoding": cm.encoding, "step": cm.step, "K": [float(v) for v in info[1].k],
               "D": [float(v) for v in info[1].d], "distortion_model": info[1].distortion_model,
               "frame": cm.header.frame_id,
               "q": None if j is None else j[1], "depth": None}
        blobs = [bytes(cm.data)]
        if want_depth:
            dm = dpt[1]
            hdr["t"] = max(c[0], dpt[0])   # next capture must advance both streams
            aligned = self.depth_aligned or (bool(dm.header.frame_id) and dm.header.frame_id == cm.header.frame_id
                                              and (dm.width, dm.height) == (cm.width, cm.height))
            hdr["depth"] = {"width": dm.width, "height": dm.height, "encoding": dm.encoding, "step": dm.step,
                            "bigendian": bool(dm.is_bigendian), "aligned": aligned,
                            "frame": dm.header.frame_id, "K": None, "T_color_depth": None}
            if not aligned:
                if dinfo is not None:
                    hdr["depth"]["K"] = [float(v) for v in dinfo[1].k]
                    hdr["depth"]["D"] = [float(v) for v in dinfo[1].d]
                    hdr["depth"]["distortion_model"] = dinfo[1].distortion_model
                hdr["depth"]["T_color_depth"] = self._tf(cm.header.frame_id, dm.header.frame_id)
            blobs.append(bytes(dm.data))
        return hdr, blobs

    def _tf(self, parent, child):
        if self.tf_buf is None:
            return None
        try:
            t = self.tf_buf.lookup_transform(parent, child, rclpy.time.Time())
        except Exception:
            return None
        tr, r = t.transform.translation, t.transform.rotation
        return [tr.x, tr.y, tr.z, r.w, r.x, r.y, r.z]

    def op_tf(self, p):
        v = self._tf(p.get("parent", self.args.base_frame), p.get("child", self.args.tool_frame))
        return ({"ok": True, "tf": v} if v else {"ok": False, "error": "transform not available"}), []

    def op_wrench(self, p):
        with self.lock:
            w = self.wrench
        if w is None:
            return {"ok": False, "error": "no wrench messages"}, []
        return {"ok": True, "age": time.time() - w[0], "wrench": w[1]}, []

    def _wait(self, fut, timeout):
        ev = threading.Event()
        fut.add_done_callback(lambda f: ev.set())
        if not ev.wait(timeout):
            return None
        return fut.result()

    def _force_baseline(self, seconds=0.3):
        """Mean force vector over a short window (the arm must be at rest), or None if there is no signal."""
        acc, last = [], -1
        t_end = time.time() + seconds
        while time.time() < t_end:
            with self.lock:
                w = self.wrench
            if w is None or time.time() - w[0] > 0.25:
                return None
            if w[2] != last:
                last = w[2]
                acc.append(w[1][:3])
            time.sleep(0.004)
        if len(acc) < 3:
            return None
        mean = [sum(a[i] for a in acc) / len(acc) for i in range(3)]
        dev = max((sum((a[i] - mean[i]) ** 2 for i in range(3)) ** 0.5) for a in acc)
        return mean, dev

    def op_execute(self, p):
        """Follow a joint trajectory; blocks until the controller reports the result.

        With ``guard_force`` [N] the wrist force is watched during the motion: as soon as it differs
        from its value at the start by more than that (``guard_count`` samples in a row), the goal is cancelled
        and the joint positions at that instant are returned (``contact``)."""
        if not self.traj.wait_for_server(timeout_sec=2.0):
            return {"ok": False, "error": f"trajectory controller action '{self.args.action}' is not available "
                                          f"(is enable_comms running?)"}, []
        guard = p.get("guard_force")
        base = None
        if guard is not None:
            got = self._force_baseline()
            if got is None:
                return {"ok": False, "error": f"no wrist force messages on {self.args.wrench} - a guarded move is not possible"}, []
            base, noise = got
            guard = max(float(guard), 3.0 * noise + 1.0)       # never trigger on the sensor's own noise
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = JOINTS
        for t, q, qd in zip(p["t"], p["q"], p["qd"]):
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            pt.velocities = [float(v) for v in qd]
            pt.time_from_start = Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
            goal.trajectory.points.append(pt)
        gh = self._wait(self.traj.send_goal_async(goal), 5.0)
        if gh is None or not gh.accepted:
            return {"ok": False, "error": "the controller rejected the trajectory"}, []
        self.goal_handle = gh
        fut = gh.get_result_async()
        contact = None
        if guard is None:
            res = self._wait(fut, float(p.get("timeout_s", 60.0)))
        else:
            ev = threading.Event()
            fut.add_done_callback(lambda f: ev.set())
            deadline = time.time() + float(p.get("timeout_s", 60.0))
            over, last, stale = 0, -1, False
            while not ev.wait(0.003):
                with self.lock:
                    w, j = self.wrench, self.joint
                if w is None or time.time() - w[0] > 0.25 or time.time() > deadline:
                    stale = True
                    break
                if w[2] == last:
                    continue
                last = w[2]
                df = sum((w[1][i] - base[i]) ** 2 for i in range(3)) ** 0.5
                over = over + 1 if df > float(guard) else 0
                if over >= int(p.get("guard_count", 3)):
                    contact = {"q": list(j[1]), "force": df}
                    break
            if contact is not None or stale:
                gh.cancel_goal_async()
                ev.wait(3.0)
                self.goal_handle = None
                if stale:
                    return {"ok": False, "error": "the wrist force signal stopped during a guarded move - motion cancelled"}, []
                return {"ok": True, "contact": True, "q_contact": contact["q"], "force": contact["force"]}, []
            res = fut.result()
        self.goal_handle = None
        if res is None:
            gh.cancel_goal_async()
            return {"ok": False, "error": "trajectory timed out (is the speed slider on the pendant very low?)"}, []
        code = res.result.error_code
        status = res.status               # 4 = SUCCEEDED, 5 = CANCELED, 6 = ABORTED
        if status == 4 and code == 0:
            return {"ok": True, "contact": False}, []
        if status == 5:
            return {"ok": False, "canceled": True, "error": "trajectory canceled"}, []
        return {"ok": False, "error": f"trajectory failed (status {status}, code {code}) {res.result.error_string}"}, []

    def op_stop(self, p):
        gh = self.goal_handle
        if gh is not None:
            gh.cancel_goal_async()
        return {"ok": True, "had_goal": gh is not None}, []

    def op_toggle(self, p):
        if not self.grip.wait_for_service(timeout_sec=2.0):
            return {"ok": False, "error": f"gripper service '{self.args.gripper}' is not available"}, []
        res = self._wait(self.grip.call_async(Trigger.Request()), 8.0)
        if res is None:
            return {"ok": False, "error": "gripper service timed out"}, []
        return {"ok": bool(res.success), "message": res.message, "error": "" if res.success else res.message}, []


def serve(node: Bridge, port: int):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(16)
    print(f"[bridge] listening on 127.0.0.1:{port}", flush=True)

    def handle(conn):
        with conn:
            try:
                req, _ = recv_msg(conn)
                fn = getattr(node, "op_" + str(req.get("op")), None)
                if fn is None:
                    hdr, blobs = {"ok": False, "error": f"unknown op {req.get('op')}"}, []
                else:
                    hdr, blobs = fn(req)
            except Exception as e:  # noqa: BLE001
                hdr, blobs = {"ok": False, "error": f"bridge exception: {e!r}"}, []
            try:
                send_msg(conn, hdr, blobs)
            except Exception:
                pass

    srv.settimeout(0.5)                      # so that Ctrl-C / SIGTERM (rclpy shutdown) ends the loop
    while rclpy.ok():
        try:
            conn, _ = srv.accept()
        except socket.timeout:
            continue
        except OSError:
            break
        conn.settimeout(None)
        threading.Thread(target=handle, args=(conn,), daemon=True).start()
    srv.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5760)
    ap.add_argument("--joint-states", default="/joint_states")
    ap.add_argument("--action", default="/scaled_joint_trajectory_controller/follow_joint_trajectory")
    ap.add_argument("--gripper", default="/toggle_gripper")
    ap.add_argument("--color", default="auto")
    ap.add_argument("--depth", default="auto")
    ap.add_argument("--info", default="auto")
    ap.add_argument("--wrench", default="/force_torque_sensor_broadcaster/wrench")
    ap.add_argument("--base-frame", default="base_link")
    ap.add_argument("--tool-frame", default="wrist_3_link")
    args = ap.parse_args()
    rclpy.init()
    node = Bridge(args)
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(node)
    threading.Thread(target=ex.spin, daemon=True).start()
    try:
        serve(node, args.port)
    except KeyboardInterrupt:
        pass
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
