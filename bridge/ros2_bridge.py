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
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from domino.wire import BRIDGE_PROTOCOL, recv_msg, send_msg  # noqa: E402  (stdlib only)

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


def pair_rgbd(colors, depths, joints, after, now):
    """Pick the newest valid colour exposure and the closest depth and robot samples."""
    cutoff = max(after, now - .5)
    colors = [c for c in reversed(colors) if c[0] >= cutoff]
    depths = [d for d in depths if d[0] >= cutoff]
    if not colors or not depths:
        return None, "no fresh " + " / ".join(s for s, data in (("colour", colors), ("depth", depths)) if not data)
    if not joints:
        return None, "no joint feedback"
    best_skew, best_joint = float("inf"), float("inf")
    for c in colors:
        tc = stamp_s(c[1])
        # Both imagers share an exposure clock. The robot has its own clock.
        def depth_skew(d):
            td = stamp_s(d[1])
            return abs(tc - td) if tc > 0 and td > 0 else abs(c[0] - d[0])
        d = min(depths, key=depth_skew)
        skew = depth_skew(d)
        best_skew = min(best_skew, skew)
        if skew > .040:
            continue
        j = min(joints, key=lambda sample: abs(sample[0] - c[0]))
        joint_skew = abs(j[0] - c[0])
        best_joint = min(best_joint, joint_skew)
        if joint_skew <= .120:
            return (c, d, j), ""
    if best_skew > .040:
        return None, f"closest RGB-D exposure skew {best_skew * 1000:.0f}ms exceeds 40ms"
    return None, f"closest joint feedback to the exposure is {best_joint * 1000:.0f}ms away (limit 120ms)"


class Motion:
    def __init__(self, request_id):
        self.request_id = request_id
        self.phase = "preparing controller goal"
        self.goal = self.result = None
        self.rejected = False
        self.cancel_reason = None
        self.ack = threading.Event()
        self.terminal = threading.Event()
        self.error = None


class PathProgress:
    """Track measured advancement along the requested joint path for bounded extra time."""
    def __init__(self, positions):
        self.positions = positions
        self.cursor = -1
        self.last_q = None
        self.last_progress = float("-inf")

    def observe(self, joint, wall, now):
        if joint is None or not 0 <= wall - joint[0] <= .25:
            return
        q = joint[1]
        if self.last_q is not None and max(abs(a - b) for a, b in zip(self.last_q, q)) < .002:
            return
        # Compare to the path, including the current knot. Following a loop must
        # advance through it, rather than counting a distant, coincident knot.
        start = max(self.cursor, 0)
        best = start
        distance = max(abs(a - b) for a, b in zip(q, self.positions[start]))
        for i in range(start + 1, len(self.positions)):
            d = max(abs(a - b) for a, b in zip(q, self.positions[i]))
            if d > distance + .005:
                break
            if d < distance:
                best, distance = i, d
        if distance <= .025 and best > self.cursor:
            if self.cursor >= 0:
                self.last_progress = now
            self.cursor, self.last_q = best, list(q)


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
        self.history = {"color": deque(maxlen=5), "depth": deque(maxlen=5), "joint": deque(maxlen=128)}
        self.wrench = None           # (recv_time, [fx, fy, fz, tx, ty, tz], counter)
        self.wrench_n = 0
        self.program_running = None
        self.topics = {"color": None, "depth": None, "info": None, "dinfo": None}
        self.depth_aligned = True
        self.motion = None
        self.motion_lock = threading.Lock()
        self.stopped_ids = deque(maxlen=32)
        self.toggle_lock = threading.Lock()
        self.toggle_pending = None
        self.toggle_uncertain = False
        self.toggle_id = None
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
            self.history["joint"].append(self.joint)

    def on_prog(self, msg):
        self.program_running = bool(msg.data)

    def on_wrench(self, msg):
        f, t = msg.wrench.force, msg.wrench.torque
        with self.lock:
            self.wrench_n += 1
            self.wrench = (time.time(), [f.x, f.y, f.z, t.x, t.y, t.z], self.wrench_n)

    def _store(self, key, topic):
        def cb(msg):
            with self.lock:
                if self.topics[key] != topic:
                    return
                sample = (time.time(), msg)
                setattr(self, key, sample)
                if key in self.history:
                    self.history[key].append(sample)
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
                self.topics[key] = topic
                setattr(self, key, None)
                if key in self.history:
                    self.history[key].clear()
            if topic:
                qos = self._match_qos(topic)
                self.subs[key] = self.create_subscription(typ, topic, self._store(key, topic), qos, callback_group=self.cb)
                rel = "reliable" if qos.reliability == ReliabilityPolicy.RELIABLE else "best effort"
                self.get_logger().info(f"camera {key}: {topic} ({rel})")
        self.depth_aligned = aligned

    # ------------------------------------------------------------------ requests
    def op_status(self, p):
        now = time.time()
        with self.lock:
            j, c, dpt, info, w = self.joint, self.color, self.depth, self.info, self.wrench
        with self.motion_lock:
            motion_phase = self.motion.phase if self.motion else "idle"
        with self.toggle_lock:
            gripper_uncertain = self.toggle_uncertain
        age = lambda x: None if x is None else round(now - x[0], 3)  # noqa: E731
        return {
            "ok": True, "bridge_protocol": BRIDGE_PROTOCOL,
            "joint_age": age(j), "color_age": age(c), "depth_age": age(dpt), "have_info": info is not None,
            "wrench_age": age(w), "wrench_topic": self.args.wrench,
            "depth_size": None if dpt is None else [dpt[1].width, dpt[1].height],
            "controller": bool(self.traj.server_is_ready()), "gripper": bool(self.grip.service_is_ready()),
            "program_running": self.program_running, "topics": self.topics, "depth_aligned": self.depth_aligned,
            "motion_phase": motion_phase,
            "gripper_uncertain": gripper_uncertain,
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
        wait = float(p.get("wait", 3.0))
        deadline = time.monotonic() + wait
        while True:
            with self.lock:
                c, dpt, info, dinfo, j = self.color, self.depth, self.info, self.dinfo, self.joint
                histories = [tuple(self.history[k]) for k in ("color", "depth", "joint")] if want_depth else None
            now = time.time()
            if want_depth:
                matched, reason = pair_rgbd(*histories, after, now)
                if matched:
                    c, dpt, j = matched
            else:
                matched = c is not None and c[0] >= max(after, now - .5)
                reason = "no fresh colour image"
            if matched and info is not None:
                break
            if time.monotonic() >= deadline:
                if info is None:
                    reason = "; ".join(s for s in (reason, "no colour camera_info") if s)
                ages = ", ".join(f"{k}={'never' if v is None else f'{now - v[0]:.3f}s'}"
                                 for k, v in (("colour", c), ("depth", dpt), ("joints", j)))
                return {"ok": False, "timed_out": True, "error": f"camera capture timed out after {wait:g}s: {reason}. "
                                              f"Last message ages: {ages}. Topics: {self.topics}"}, []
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
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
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

    def _release_motion(self, motion):
        with self.motion_lock:
            if self.motion is motion:
                self.motion = None

    def _cancel_motion(self, motion, reason):
        with self.motion_lock:
            if self.motion is not motion:
                return
            if motion.cancel_reason is None or reason == "STOP":
                motion.cancel_reason = reason
            gh = motion.goal
            if gh is None or motion.phase == "awaiting cancellation result":
                return
            motion.phase = "awaiting cancellation result"
        try:
            gh.cancel_goal_async()
        except Exception as e:
            with self.motion_lock:
                motion.phase = f"cancellation could not be sent: {e}"

    def _goal_reply(self, motion, future):
        """Stay subscribed to a late acknowledgement/result even if the TCP worker has returned."""
        try:
            gh = future.result()
            if not gh.accepted:
                motion.rejected = True
                motion.error = "controller rejected the trajectory before execution"
                self._release_motion(motion)
                return
            with self.motion_lock:
                motion.goal = gh
                motion.phase = "awaiting controller result"
                cancel = motion.cancel_reason
            # A STOP received before acknowledgement applies to this same goal.
            if cancel is not None:
                self._cancel_motion(motion, cancel)
            def finished(fut):
                try:
                    res = fut.result()
                    if res is None or res.status not in (4, 5, 6):
                        raise RuntimeError("controller did not report a terminal goal status")
                    motion.result = res
                    self._release_motion(motion)
                except Exception as e:
                    motion.error = f"controller result unavailable: {e}"
                finally:
                    motion.terminal.set()
            gh.get_result_async().add_done_callback(finished)
        except Exception as e:
            motion.error = f"controller acknowledgement or result subscription failed: {e}"
            self._cancel_motion(motion, "unknown goal state")
        finally:
            motion.ack.set()

    @staticmethod
    def _uncertain(error):
        return {"ok": False, "uncertain": True, "error": error + "; motion state unconfirmed. Check the pendant/controller before continuing."}, []

    def op_execute(self, p):
        """Submit exactly one trajectory and retain its handle until a terminal ROS result."""
        motion = Motion(p.get("motion_id"))
        with self.motion_lock:
            if motion.request_id and motion.request_id in self.stopped_ids:
                return {"ok": False, "canceled": True, "error": "STOP received before dispatch"}, []
            if self.motion is not None:
                return {"ok": False, "error": f"previous trajectory still {self.motion.phase}"}, []
            self.motion = motion
        try:
            if not self.traj.wait_for_server(timeout_sec=2.0):
                return {"ok": False, "error": f"controller discovery: action '{self.args.action}' unavailable after 2s"}, []
            guard = p.get("guard_force")
            if guard is not None:
                got = self._force_baseline()
                if got is None:
                    return {"ok": False, "error": f"guard baseline: insufficient fresh wrist force on {self.args.wrench}"}, []
                base, noise = got
                guard = max(float(guard), 3.0 * noise + 1.0)
            goal = FollowJointTrajectory.Goal()
            goal.trajectory.joint_names = JOINTS
            for t, q, qd in zip(p["t"], p["q"], p["qd"]):
                pt = JointTrajectoryPoint()
                pt.positions = [float(v) for v in q]
                pt.velocities = [float(v) for v in qd]
                pt.time_from_start = Duration(sec=int(t), nanosec=int((t - int(t)) * 1e9))
                goal.trajectory.points.append(pt)
            with self.motion_lock:
                if motion.cancel_reason:
                    return {"ok": False, "canceled": True, "error": "STOP received before dispatch"}, []
                motion.phase = "awaiting controller acknowledgement"
                ack = self.traj.send_goal_async(goal)
            ack.add_done_callback(lambda fut: self._goal_reply(motion, fut))
        except Exception as e:
            if motion.phase != "preparing controller goal":
                self._cancel_motion(motion, "goal dispatch error")
                return self._uncertain(f"controller goal dispatch: {e}")
            raise
        finally:
            if motion.phase == "preparing controller goal":
                self._release_motion(motion)

        if not motion.ack.wait(5.0):
            self._cancel_motion(motion, "goal acknowledgement timeout")
            return self._uncertain("controller did not acknowledge the goal in 5s; a late acceptance will be cancelled")
        if motion.rejected:
            return {"ok": False, "error": motion.error}, []
        if motion.error:
            return self._uncertain(motion.error)

        budget = float(p.get("timeout_s", 60.0))
        hard_budget = min(max(float(p.get("max_timeout_s", budget)), budget), budget + 180.)
        start = time.monotonic()
        progress = PathProgress(p["q"])
        next_check = start
        contact = None
        over, last_force = 0, -1
        while not motion.terminal.wait(.003 if guard is not None else .05):
            if motion.cancel_reason:
                break
            with self.lock:
                w, j = self.wrench, self.joint
                # Callbacks stamp under this lock; sample the clock after their timestamps.
                wall = time.time()
            now = time.monotonic()
            if now >= next_check:
                progress.observe(j, wall, now)
                next_check = now + .1
            if now >= start + hard_budget or (now >= start + budget and now - progress.last_progress > 3.0):
                self._cancel_motion(motion, f"controller result timed out after {now-start:.1f}s "
                                    f"(path feedback {max(progress.cursor + 1, 0)}/{len(p['q'])}, "
                                    f"joint age {'unknown' if j is None else f'{wall-j[0]:.2f}s'})")
                break
            if guard is not None:
                if w is None or not 0 <= wall - w[0] <= .25:
                    detail = "no sample" if w is None else f"sample age {(wall - w[0]) * 1000:.0f} ms"
                    self._cancel_motion(motion, f"wrist force feedback stale during guarded motion "
                                        f"({self.args.wrench}: {detail}, limit 250 ms)")
                    break
                if w[2] != last_force:
                    last_force = w[2]
                    df = sum((w[1][i] - base[i]) ** 2 for i in range(3)) ** .5
                    over = over + 1 if df > guard else 0
                    if over >= int(p.get("guard_count", 3)):
                        if j is None or not 0 <= wall - j[0] <= .12:
                            self._cancel_motion(motion, "joint feedback stale at force contact")
                        else:
                            contact = {"q": list(j[1]), "force": df}
                            self._cancel_motion(motion, "force contact")
                        break
        if motion.cancel_reason:
            if not motion.terminal.wait(3.0) or motion.result is None:
                return self._uncertain(f"{motion.cancel_reason}; no terminal result after requesting cancellation")
            if motion.cancel_reason == "force contact" and contact and motion.result.status == 5:
                return {"ok": True, "contact": True, "q_contact": contact["q"], "force": contact["force"]}, []
            return {"ok": False, "canceled": motion.cancel_reason == "STOP",
                    "error": f"{motion.cancel_reason}; final controller status {motion.result.status}"}, []
        if motion.result is None:
            self._cancel_motion(motion, "result unavailable")
            return self._uncertain(motion.error or "missing controller result")
        res = motion.result
        code = res.result.error_code
        status = res.status
        if status == 4 and code == 0:
            return {"ok": True, "contact": False}, []
        if status == 5:
            return {"ok": False, "canceled": True, "error": "trajectory canceled"}, []
        return {"ok": False, "error": f"trajectory failed (status {status}, code {code}) {res.result.error_string}"}, []

    def op_stop(self, p):
        request_id = p.get("motion_id")
        with self.motion_lock:
            if request_id:
                self.stopped_ids.append(request_id)
            motion = self.motion
        if motion is not None and (request_id is None or request_id == motion.request_id):
            self._cancel_motion(motion, "STOP")
            return {"ok": True, "had_goal": True, "phase": motion.phase}, []
        return {"ok": True, "had_goal": False}, []

    def op_toggle(self, p):
        if not self.grip.wait_for_service(timeout_sec=2.0):
            return {"ok": False, "error": f"gripper discovery: service '{self.args.gripper}' unavailable after 2s"}, []
        with self.toggle_lock:
            if self.toggle_pending is not None and not self.toggle_pending.done():
                return {"ok": False, "uncertain": True, "error": "previous gripper toggle still awaiting a reply"}, []
            if self.toggle_uncertain:
                return {"ok": False, "uncertain": True, "error": "previous gripper toggle needs a manual state confirmation"}, []
            self.toggle_uncertain = True
            self.toggle_id = p.get("toggle_id")
            try:
                self.toggle_pending = self.grip.call_async(Trigger.Request())
                future = self.toggle_pending
            except Exception as e:
                return {"ok": False, "uncertain": True, "error": f"gripper toggle dispatch failed: {e}"}, []
        try:
            res = self._wait(future, 8.0)
        except Exception as e:
            return {"ok": False, "uncertain": True, "error": f"gripper toggle reply unavailable: {e}"}, []
        if res is None:
            return {"ok": False, "uncertain": True, "error": "gripper toggle sent; no service reply within 8s"}, []
        if res.success and not p.get("toggle_id"):
            with self.toggle_lock:
                if self.toggle_pending is future:
                    self.toggle_pending = None
                    self.toggle_uncertain = False
        return {"ok": bool(res.success), "uncertain": not res.success, "needs_receipt": bool(p.get("toggle_id")),
                "message": res.message,
                "error": "" if res.success else f"gripper service reported failure: {res.message}"}, []

    def op_gripper_state(self, p):
        """App received the service result or the operator observed the mechanism. No ROS command."""
        with self.toggle_lock:
            if p.get("toggle_id") is not None and p["toggle_id"] != self.toggle_id:
                return {"ok": False, "uncertain": True, "error": "gripper confirmation does not match the last toggle"}, []
            if self.toggle_pending is not None and not self.toggle_pending.done():
                return {"ok": False, "uncertain": True, "error": "gripper toggle still pending; check the fingers after the service finishes"}, []
            self.toggle_pending = None
            self.toggle_uncertain = False
            self.toggle_id = None
        return {"ok": True}, []


def serve(node: Bridge, port: int):
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
    srv.listen(16)
    print(f"[bridge] listening on 127.0.0.1:{port}", flush=True)

    def handle(conn):
        with conn:
            try:
                req, _ = recv_msg(conn, time.monotonic() + 5.0)
                fn = getattr(node, "op_" + str(req.get("op")), None)
                if fn is None:
                    hdr, blobs = {"ok": False, "error": f"unknown op {req.get('op')}"}, []
                else:
                    hdr, blobs = fn(req)
            except Exception as e:  # noqa: BLE001
                hdr, blobs = {"ok": False, "error": f"bridge exception: {e!r}"}, []
            try:
                conn.settimeout(5.0)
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
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
