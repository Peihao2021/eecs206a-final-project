"""Real UR7e backend: talks to bridge/ros2_bridge.py (which talks ROS 2) over a localhost socket."""
from __future__ import annotations

import glob
import os
import subprocess
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np

from .. import wire
from ..config import ROOT, RUNS_DIR, Config
from .base import Frame, RobotBackend, RobotError, Stopped


class BridgeError(RobotError):
    def __init__(self, message, *, uncertain=False, timed_out=False):
        super().__init__(message)
        self.uncertain = uncertain
        self.timed_out = timed_out


def _check_bridge_status(header):
    if not isinstance(header, dict) or not header.get("ok"):
        raise RobotError(f"the existing ROS bridge returned an invalid status reply: {header}")
    version = header.get("bridge_protocol", "unversioned")
    if version != wire.BRIDGE_PROTOCOL:
        raise RobotError(f"incompatible running ROS bridge (protocol {version}, app requires {wire.BRIDGE_PROTOCOL}). "
                         "Once the arm is stationary, restart the bridge from this checkout and reconnect.")


# ----------------------------------------------------------------------------- bridge process
def _ros_setup() -> str | None:
    cands = []
    if os.environ.get("ROS_DISTRO"):
        cands.append(f"/opt/ros/{os.environ['ROS_DISTRO']}/setup.bash")
    cands += sorted(glob.glob("/opt/ros/*/setup.bash"), reverse=True)
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def ros_available() -> bool:
    return _ros_setup() is not None or bool(os.environ.get("AMENT_PREFIX_PATH")) or bool(os.environ.get("DOMINO_BRIDGE_PYTHON"))


class BridgeProcess:
    """Starts bridge/ros2_bridge.py with the system Python that owns rclpy (if it is not running yet)."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.port = int(os.environ.get("DOMINO_BRIDGE_PORT", cfg["real"]["bridge_port"]))
        self.proc: subprocess.Popen | None = None
        self.log_path = RUNS_DIR / "bridge.log"

    def alive(self) -> bool:
        try:
            hdr, _ = wire.request("127.0.0.1", self.port, "status", timeout=1.5)
        except wire.RequestError as e:
            if e.phase == "connecting" and isinstance(e.__cause__, ConnectionRefusedError):
                return False
            raise RobotError(f"cannot verify the existing bridge on port {self.port}: {e}") from e
        _check_bridge_status(hdr)
        return True

    def ensure(self, log=print, timeout: float = 20.0) -> None:
        if self.alive():
            return
        r = self.cfg["real"]
        setup = _ros_setup()
        py = os.environ.get("DOMINO_BRIDGE_PYTHON") or ("/usr/bin/python3" if setup and os.path.exists("/usr/bin/python3") else "python3")
        args = [py, "-u", str(ROOT / "bridge" / "ros2_bridge.py"), "--port", str(self.port),
                "--joint-states", r["joint_states"], "--action", r["controller_action"],
                "--gripper", r["gripper_service"], "--color", r["color_topic"], "--depth", r["depth_topic"],
                "--info", r["info_topic"], "--wrench", r["wrench_topic"],
                "--base-frame", r["base_frame"], "--tool-frame", r["tool_frame"]]
        cmd = " ".join(f"'{a}'" for a in args)
        if setup:
            cmd = f"source '{setup}' && exec {cmd}"
        else:
            cmd = f"exec {cmd}"
        env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONHOME", "MUJOCO_GL", "PYOPENGL_PLATFORM")}
        RUNS_DIR.mkdir(exist_ok=True)
        log(f"starting the ROS 2 bridge ({'ROS setup: ' + setup if setup else 'ROS from the current environment'})")
        self.proc = subprocess.Popen(["bash", "-c", cmd], env=env, cwd=str(ROOT), stdout=open(self.log_path, "w"),
                                     stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.alive():
                return
            if self.proc.poll() is not None:
                tail = self.log_path.read_text()[-600:] if self.log_path.exists() else ""
                raise RobotError("the ROS 2 bridge exited immediately - is ROS 2 sourced in this terminal?\n" + tail)
            time.sleep(0.3)
        raise RobotError("the ROS 2 bridge did not come up (see runs/bridge.log)")

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, 15)
            except Exception:
                pass
        self.proc = None


# ----------------------------------------------------------------------------- image decoding
def decode_color(hdr: dict, blob: bytes) -> np.ndarray:
    h, w, enc, step = hdr["height"], hdr["width"], hdr["encoding"].lower(), hdr["step"]
    a = np.frombuffer(blob, np.uint8).reshape(h, step)
    if enc in ("rgb8", "bgr8"):
        img = a[:, :w * 3].reshape(h, w, 3)
        return img[:, :, ::-1].copy() if enc == "bgr8" else img.copy()
    if enc in ("rgba8", "bgra8"):
        img = a[:, :w * 4].reshape(h, w, 4)[:, :, :3]
        return img[:, :, ::-1].copy() if enc == "bgra8" else img.copy()
    if enc in ("mono8", "8uc1"):
        return np.repeat(a[:, :w, None], 3, axis=2).copy()
    if enc in ("yuv422_yuy2", "yuyv", "yuv422"):
        import cv2
        return cv2.cvtColor(a[:, :w * 2].reshape(h, w, 2), cv2.COLOR_YUV2RGB_YUY2)
    raise RobotError(f"unsupported colour encoding '{hdr['encoding']}'")


def decode_depth(d: dict, blob: bytes) -> np.ndarray:
    h, w, enc = d["height"], d["width"], d["encoding"].lower()
    if enc in ("16uc1", "mono16"):
        a = np.frombuffer(blob, ">u2" if d.get("bigendian") else "<u2").reshape(h, d["step"] // 2)[:, :w]
        return a.astype(np.float32) * 0.001
    if enc == "32fc1":
        a = np.frombuffer(blob, ">f4" if d.get("bigendian") else "<f4").reshape(h, d["step"] // 4)[:, :w].astype(np.float32)
        a[~np.isfinite(a)] = 0.0
        return a
    raise RobotError(f"unsupported depth encoding '{d['encoding']}'")


@lru_cache(maxsize=8)
def _rectification(K, D, model, width, height):
    """Map rectified pixels to source samples, keeping the output intrinsics K."""
    import cv2
    K = np.asarray(K).reshape(3, 3)
    D = np.asarray(D)
    if model == "equidistant" and len(D) == 4:
        return cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), K, (width, height), cv2.CV_32FC1)
    if model in ("", "plumb_bob", "rational_polynomial"):
        return cv2.initUndistortRectifyMap(K, D, None, K, (width, height), cv2.CV_32FC1)
    raise RobotError(f"unsupported image distortion model '{model}'")


def rectify(image, info, is_depth):
    """Depth and tag corners must use the same rectified pinhole projection."""
    D = tuple(info.get("D") or ())
    if not D or max(map(abs, D)) < 1e-6:
        return image
    import cv2
    h, w = image.shape[:2]
    maps = _rectification(tuple(info["K"]), D, info.get("distortion_model") or "", w, h)
    return cv2.remap(image, *maps, cv2.INTER_NEAREST if is_depth else cv2.INTER_LINEAR)


def register_depth(depth: np.ndarray, K_d: np.ndarray, K_c: np.ndarray, T_color_depth: np.ndarray, shape_c) -> np.ndarray:
    """Re-project an un-aligned depth image into the colour camera (z-buffered forward warp)."""
    import cv2
    v, u = np.nonzero(depth > 0)
    z = depth[v, u].astype(np.float64)
    P = np.column_stack([(u - K_d[0, 2]) / K_d[0, 0] * z, (v - K_d[1, 2]) / K_d[1, 1] * z, z])
    P = P @ T_color_depth[:3, :3].T + T_color_depth[:3, 3]
    ok = P[:, 2] > 0.05
    P = P[ok]
    uc = np.round(K_c[0, 0] * P[:, 0] / P[:, 2] + K_c[0, 2]).astype(int)
    vc = np.round(K_c[1, 1] * P[:, 1] / P[:, 2] + K_c[1, 2]).astype(int)
    H, W = shape_c
    ok = (uc >= 0) & (uc < W) & (vc >= 0) & (vc < H)
    out = np.full((H, W), np.inf, np.float32)
    np.minimum.at(out, (vc[ok], uc[ok]), P[ok, 2].astype(np.float32))
    out[~np.isfinite(out)] = 0.0
    # fill the pin holes left by up-sampling
    holes = out == 0
    if holes.any():
        big = np.where(out > 0, out, np.float32(1e6))
        filled = cv2.erode(big, np.ones((3, 3), np.uint8))
        out = np.where(holes & (filled < 1e5), filled, out)
    return out


def median_depth(frames: list[np.ndarray]) -> np.ndarray:
    """Median of positive returns, requiring at least half of the stationary depth frames."""
    samples = np.stack(frames, axis=-1)
    samples[~(samples > 0)] = 0
    samples.sort(axis=-1)
    count = np.count_nonzero(samples, axis=-1)
    n = len(frames)
    # Invalid returns sort to the left. Locate the two middle valid samples from the right.
    lower = n - 1 - count // 2
    upper = n - 1 - np.maximum(count - 1, 0) // 2
    middle = np.take_along_axis(samples, np.stack((lower, upper), axis=-1), axis=-1)
    return np.where(count >= (n + 1) // 2, middle.mean(axis=-1), 0).astype(np.float32, copy=False)


def _quat_T(v) -> np.ndarray:
    from .. import geometry as g
    return g.make_T(g.R_from_quat(v[3:7]), v[:3])


# ----------------------------------------------------------------------------- backend
class RosRobot(RobotBackend):
    name = "real"

    def __init__(self, cfg: Config, port: int | None = None):
        super().__init__()
        self.cfg = cfg
        self.port = int(port or os.environ.get("DOMINO_BRIDGE_PORT", cfg["real"]["bridge_port"]))
        self.label = ""
        self.sub = ""
        self.debug_image: np.ndarray | None = None
        self.debug_until = 0.0
        self.vmax = np.array(cfg["robot"]["vmax"]) * cfg["real"]["max_speed"] * 1.15
        self._exec_lock = threading.Lock()
        self._grip_lock = threading.Lock()
        self.rec = None                    # recorder.Recorder: saves every captured frame of the session
        self._grip_sock = None             # the gripper's own socket interface on the robot controller (if reachable)
        self._grip_fb: bool | None = None  # None = not probed yet

    # ------------------------------------------------------------------ plumbing
    def req(self, op: str, timeout: float = 5.0, **params) -> tuple[dict, list]:
        if op in ("execute", "toggle"):
            # The process at this port can change after Connect. Check it before
            # submitting each actuator command. STOP remains available at all times.
            self.status()
        try:
            hdr, blobs = wire.request("127.0.0.1", self.port, op, timeout=timeout, **params)
        except wire.RequestError as e:
            uncertain = op in ("execute", "toggle") and e.phase != "connecting"
            detail = f"{e} (request budget {timeout:.2f}s)"
            if uncertain:
                detail += "; command may already have reached the controller"
            raise BridgeError(detail, uncertain=uncertain, timed_out=e.timed_out) from None
        if not hdr.get("ok"):
            if hdr.get("canceled"):
                raise Stopped()
            raise BridgeError(hdr.get("error") or f"bridge request '{op}' failed",
                              uncertain=bool(hdr.get("uncertain")), timed_out=bool(hdr.get("timed_out")))
        return hdr, blobs

    def status(self) -> dict:
        header = self.req("status")[0]
        _check_bridge_status(header)
        return header

    # ------------------------------------------------------------------ arm
    def get_q(self) -> np.ndarray:
        hdr, _ = self.req("joints")
        if hdr["age"] > 1.0:
            raise RobotError("joint states are stale - is the robot driver (enable_comms) still running?")
        return np.array(hdr["q"], float)

    def execute(self, traj) -> None:
        self._execute(traj, None)

    def has_force(self) -> bool:
        try:
            age = self.status().get("wrench_age")
        except (RobotError, Stopped):
            return False
        return age is not None and age < 0.5

    def execute_guarded(self, traj, force: float = 8.0) -> np.ndarray | None:
        hdr = self._execute(traj, float(force))
        return np.array(hdr["q_contact"], float) if hdr.get("contact") else None

    def _execute(self, traj, guard: float | None) -> dict:
        with self._exec_lock:
            try:
                return self._execute_locked(traj, guard)
            except RobotError as e:
                if getattr(traj, "label", ""):
                    e.args = (f"trajectory '{traj.label}': {e}",)
                raise

    def _execute_locked(self, traj, guard):
        self.check_release_hold()
        self.check_stop()
        q_now = self.get_q()
        err = float(np.abs(q_now - traj.q[0]).max())
        if err > 0.035:
            raise RobotError(f"the robot is not where the plan starts ({np.degrees(err):.1f} deg off) - it was moved "
                             f"or the last motion did not finish")
        if (np.abs(traj.qd).max(axis=0) > self.vmax).any():
            raise RobotError("planned joint speed exceeds the safety cap - refusing to execute")
        dt = 0.04
        n = max(int(np.ceil(traj.duration / dt)), 1)
        ts = [min((k + 1) * dt, traj.duration) for k in range(n)]
        if traj.duration - (ts[-2] if n > 1 else 0.0) < 0.012 and n > 1:
            ts.pop(-2)
        qs, qds = [], []
        for t in ts:
            q, qd = traj.sample(t)
            qs.append([float(v) for v in q])
            qds.append([float(v) for v in qd])
        qds[-1] = [0.0] * 6
        done = threading.Event()
        motion_id = uuid.uuid4().hex

        def stop_goal():
            try:
                response, _ = wire.request("127.0.0.1", self.port, "stop", timeout=2.0, motion_id=motion_id)
                return bool(response.get("ok"))
            except wire.RequestError:
                return False

        def watch():
            while not done.wait(0.05):
                if self.stop_event.is_set():
                    stop_goal()
                    return

        extra = {} if guard is None else {"guard_force": guard}
        budget = traj.duration * 6 + 20.0
        # Beyond the normal deadline the bridge requires fresh measured progress.
        # Reserve time on TCP for goal discovery, acknowledgement and cancellation.
        hard_budget = budget + min(traj.duration * 6 + 10.0, 180.0)
        try:
            self.check_stop()
            threading.Thread(target=watch, daemon=True).start()
            hdr, _ = self.req("execute", timeout=hard_budget + 14.0, t=ts, q=qs, qd=qds,
                              timeout_s=budget, max_timeout_s=hard_budget, motion_id=motion_id, **extra)
        except BridgeError as e:
            if e.uncertain:
                message = ("The bridge received STOP for this goal." if stop_goal()
                           else "The bridge did not acknowledge STOP for this goal.")
                raise BridgeError(f"{e}. {message} Verify the arm state on the pendant.", uncertain=True) from e
            if self.stop_event.is_set():
                raise Stopped() from None
            raise
        except RobotError:
            if self.stop_event.is_set():
                raise Stopped() from None
            raise
        finally:
            done.set()
        self.check_stop()
        if hdr.get("contact"):
            self.wait(0.30)                                # let the arm come to rest where it touched
            return hdr
        self._confirm_endpoint(traj.q[-1])
        return hdr

    def _confirm_endpoint(self, target):
        # Action results and /joint_states arrive separately. Only accept feedback
        # received since controller success. Never resend or continue an unfinished move.
        start = time.monotonic()
        start_wall = time.time()
        deadline = start + 1.25
        error = None
        last_observation = "no joint sample"
        while time.monotonic() < deadline:
            self.check_stop()
            try:
                requested = time.monotonic()
                sample, _ = self.req("joints", timeout=max(.005, min(.20, deadline - time.monotonic())))
                q = np.asarray(sample["q"], dtype=float)
                last_observation = f"joint sample age {sample['age']:.3f}s"
                stamp = sample.get("received_at")
                if stamp is not None:
                    fresh = stamp >= start_wall and 0 <= time.time() - stamp <= .1
                else:
                    fresh = (0 <= sample["age"] <= requested - start and
                             sample["age"] + time.monotonic() - requested <= .1)
                if fresh and q.shape == (6,) and np.isfinite(q).all():
                    error = float(np.abs(q - target).max())
                    if error <= .02:
                        return
            except BridgeError as e:
                if not e.timed_out:
                    raise RobotError(f"endpoint confirmation after controller success: {e}") from e
                last_observation = str(e)
            self.wait(min(.02, max(0.0, deadline - time.monotonic())))
        if error is None:
            raise RobotError(f"endpoint confirmation: controller reported success, but no fresh joint feedback "
                             f"within 1.25s ({last_observation})")
        raise RobotError(f"endpoint confirmation: last measured joint error {np.degrees(error):.1f} deg "
                         f"after controller success ({last_observation})")

    # ------------------------------------------------------------------ gripper
    def toggle_gripper(self) -> None:
        self.check_stop()
        with self._grip_lock:
            self._toggle()
            if self.gripper_closed is False:
                self.release_hold = None
        self.wait(self.cfg["gripper"]["toggle_time"])

    def _toggle(self):
        self.check_stop()
        if self.gripper_closed is None:
            raise RobotError("gripper position unknown; observe the fingers and set their open/closed state first")
        toggle_id = uuid.uuid4().hex
        try:
            self.req("toggle", timeout=12.0, toggle_id=toggle_id)
        except BridgeError as e:
            if e.uncertain:
                self.gripper_closed = None
                raise RobotError(f"{e}. Observe the fingers and set their open/closed state before another toggle.") from e
            raise
        try:
            self.req("gripper_state", toggle_id=toggle_id)
        except BridgeError as e:
            self.gripper_closed = None
            raise RobotError(f"gripper service succeeded but the bridge did not record receipt: {e}. "
                             "Observe the fingers and confirm their open/closed state.") from e
        self.gripper_closed = not self.gripper_closed

    def confirm_gripper_state(self, closed: bool) -> None:
        with self._grip_lock:
            self.req("gripper_state")
            self.gripper_closed = closed
            if not closed:
                self.release_hold = None

    def set_gripper(self, closed: bool) -> None:
        with self._grip_lock:
            self.check_release_hold()
            if closed == self.gripper_closed:
                return
            self._toggle()
        self.wait(self.cfg["gripper"]["toggle_time"])

    def _gripper_get(self, var: str) -> int | None:
        """Read one variable (POS, OBJ, ...) from the Hand-E's socket interface on the UR controller
        (port 63352, plain text 'GET POS' -> 'POS 153').  Read-only; None if it cannot be reached."""
        import socket
        host = os.environ.get("EE106_UR_ROBOT_IP") or self.cfg["real"].get("robot_ip")
        if not host:
            return None
        try:
            if self._grip_sock is None:
                self._grip_sock = socket.create_connection((host, int(self.cfg["real"].get("gripper_port", 63352))), timeout=0.6)
                self._grip_sock.settimeout(0.6)
            self._grip_sock.sendall(f"GET {var}\n".encode())
            ans = self._grip_sock.recv(64).decode(errors="ignore").split()
            return int(ans[1]) if len(ans) >= 2 and ans[0] == var else None
        except (OSError, ValueError):
            try:
                if self._grip_sock is not None:
                    self._grip_sock.close()
            except OSError:
                pass
            self._grip_sock = None
            return None

    def holding(self) -> bool | None:
        """Is there an object between the closed fingers?  Uses the gripper's finger position
        (255 = fully closed on nothing).  None if the gripper cannot be asked."""
        if self.gripper_closed is None:
            return None
        if self._grip_fb is None:
            self._grip_fb = self._gripper_get("POS") is not None
        if not self._grip_fb:
            return None
        time.sleep(0.15)
        pos = self._gripper_get("POS")
        if pos is None:
            return None
        return bool(self.gripper_closed and pos < int(self.cfg["real"].get("gripper_empty_pos", 240)))

    # ------------------------------------------------------------------ camera
    def _frame(self, after: float, depth: bool, wait: float) -> Frame:
        hdr, blobs = self.req("frame", timeout=wait + 3.0, after=after, depth=depth, wait=wait)
        color = rectify(decode_color(hdr, blobs[0]), hdr, False)
        K = np.array(hdr["K"], float).reshape(3, 3)
        dimg = np.zeros(color.shape[:2], np.float32)
        if depth and hdr.get("depth"):
            dh = hdr["depth"]
            dimg = decode_depth(dh, blobs[1])
            if not dh.get("aligned", True):
                if dh.get("K") is None or dh.get("T_color_depth") is None:
                    raise RobotError("depth is not aligned to colour and the bridge has no depth->colour transform. "
                                     "Restart the camera with align_depth.enable:=true")
                dimg = register_depth(rectify(dimg, dh, True), np.array(dh["K"], float).reshape(3, 3), K, _quat_T(dh["T_color_depth"]),
                                      color.shape[:2])
            elif dimg.shape != color.shape[:2]:
                raise RobotError("aligned depth and colour images have different sizes")
            else:
                dimg = rectify(dimg, hdr, True)
            c = self.cfg["camera"]
            dimg[(dimg < c["depth_min"]) | (dimg > c["depth_max"])] = 0.0
        q = np.array(hdr["q"], float) if hdr.get("q") else self.get_q()
        return Frame(color=color, depth=dimg, K=K, q=q, stamp=float(hdr["t"]))

    def capture(self) -> Frame:
        """A frame taken after the robot has come to rest: per-pixel median of several depth frames
        (stereo depth flickers, above all at the edges of small objects), then the depth-scale
        correction from the calibration.  Every frame is saved by the session recorder."""
        self.check_stop()
        t0 = time.time()
        try:
            f = self._frame(t0, True, 4.0)
        except RobotError as e:
            e.args = (f"RGB-D capture ({self.label} / {self.sub}): {e}",)
            raise
        stack = [f.depth]
        q0 = f.q.copy()
        n_avg = max(int(self.cfg["real"].get("depth_frames", 5)), 1)
        moving = False
        for _ in range(n_avg + 2):
            self.check_stop()
            if len(stack) >= n_avg:
                break
            try:
                g2 = self._frame(f.stamp + 1e-3, True, 1.0)
            except BridgeError as e:
                if not e.timed_out:
                    raise
                break
            if np.abs(g2.q - q0).max() > 0.002:
                # Reset the stack once the arm settles; a median across two wrist
                # poses smears thin edges and biases the subsequent grasp centre.
                stack = [g2.depth]
                f, q0 = g2, g2.q.copy()
                moving = True
                continue
            stack.append(g2.depth)
            f.stamp = g2.stamp
            f.color = g2.color
            f.q = g2.q
        if moving and len(stack) < max(2, (n_avg + 1) // 2):
            raise RobotError("the arm did not settle during RGB-D capture")
        if len(stack) > 1:
            f.depth = median_depth(stack)
        raw = f.depth
        self.depth_fit = self.cfg.depth_fit
        f.depth = self.fix_depth(raw)
        if self.rec is not None:
            self.rec.frame(f, self.label + (" " + self.sub if self.sub else ""), depth_raw=raw,
                           extra={"depth_fit": None if self.raw_depth else self.depth_fit, "frames_averaged": len(stack)})
        return f

    def preview(self) -> Frame:
        return self._frame(0.0, False, 1.0)

    # ------------------------------------------------------------------ misc
    def wait(self, seconds: float) -> None:
        t_end = time.time() + seconds
        while time.time() < t_end:
            self.check_stop()
            time.sleep(min(0.05, max(t_end - time.time(), 0.0)))

    def settle_for_camera(self, seconds: float) -> None:
        """Return early only on distinct feedback samples showing the wrist at rest."""
        deadline = time.monotonic() + seconds
        first_q, first_stamp, last_stamp = None, None, None
        stable_count = 0
        while time.monotonic() < deadline:
            self.check_stop()
            try:
                hdr, _ = self.req("joints", timeout=max(0.005, min(0.08, deadline - time.monotonic())))
            except RobotError:
                break
            stamp = hdr.get("received_at")
            if stamp is None or not 0 <= hdr["age"] <= 0.08:
                break
            if stamp != last_stamp:
                q, qd = np.asarray(hdr["q"]), np.asarray(hdr["qd"])
                if not np.isfinite(q).all() or not np.isfinite(qd).all() or (last_stamp is not None and stamp < last_stamp):
                    break
                if np.abs(qd).max() >= 0.005:
                    first_q, first_stamp, stable_count = None, None, 0
                elif first_q is None or np.abs(q - first_q).max() > 0.0008:
                    first_q, first_stamp, stable_count = q, stamp, 1
                else:
                    stable_count += 1
                    if stable_count >= 3 and stamp - first_stamp >= 0.08:
                        return
                last_stamp = stamp
            self.wait(min(0.02, max(0.0, deadline - time.monotonic())))
        self.wait(max(0.0, deadline - time.monotonic()))

    def annotate(self, text: str, sub: str | None = None) -> None:
        self.label = text
        if sub is not None:
            self.sub = sub

    def show_debug(self, image: np.ndarray, seconds: float = 2.0) -> None:
        self.debug_image = image
        self.debug_until = time.time() + max(seconds, 3.0)
        if self.rec is not None:
            self.rec.image(image, "overlay " + self.label)

    def fk_check(self, ur) -> float | None:
        """|FK(model) - TF(base_link -> wrist_3_link)| in metres, or None if TF is unavailable."""
        try:
            hdr, _ = self.req("tf", timeout=2.0)
        except (RobotError, Stopped):
            return None
        T = _quat_T(hdr["tf"])
        return float(np.linalg.norm(ur.fk_flange(self.get_q())[:3, 3] - T[:3, 3]))
