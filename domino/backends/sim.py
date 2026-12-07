"""MuJoCo physics backend: the simulated twin of the lab setup (UR7e + Hand-E + wrist RealSense)."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .. import geometry as g
from .. import scene as S
from ..config import Config
from ..video import VideoSink, put_label
from .base import Frame, RobotBackend, RobotError


def perturbed_mount(cfg: Config, seed: int = 3) -> np.ndarray:
    """A 'true' camera mount that differs from the configured guess (so sim also needs calibration)."""
    rng = np.random.default_rng(seed)
    T = cfg.T_flange_cam.copy()
    T[:3, :3] = T[:3, :3] @ g.rotvec_to_R(np.radians(rng.uniform(-2.5, 2.5, 3)))
    T[:3, 3] += rng.uniform(-0.006, 0.006, 3)
    return T


class SimRobot(RobotBackend):
    name = "sim"

    def __init__(self, cfg: Config, block_poses: list[np.ndarray], T_flange_cam: np.ndarray | None = None,
                 tag: dict | None = None, video: VideoSink | None = None, q0=None, targets: list | None = None,
                 table_plane=None, block_kinds: list[str] | None = None, corner_tag: dict | None = None):
        """``table_plane`` (perception.Plane): make the physical table slightly tilted w.r.t. base_link
        (gravity stays perpendicular to it), as on a real bench where robot and desk are separate."""
        super().__init__()
        self.cfg = cfg
        self.T_flange_cam = cfg.T_flange_cam if T_flange_cam is None else np.array(T_flange_cam, float)
        self.block_kinds = [cfg.default_kind] * len(block_poses) if block_kinds is None else list(block_kinds)
        if len(self.block_kinds) != len(block_poses):
            raise ValueError("supply poses and kinds must have the same length")
        self.sc = S.build(cfg, len(block_poses), "sim", T_flange_cam=self.T_flange_cam, tag=tag,
                          block_kinds=self.block_kinds, corner_tag=corner_tag)
        self.mj = self.sc.mj
        self.m = self.sc.model
        if table_plane is not None:
            self._tilt_table(table_plane)
        self.d = self.sc.new_data()
        self.dt = float(self.m.opt.timestep)
        self.q_cmd = cfg.seed_q.copy() if q0 is None else np.asarray(q0, float).copy()
        self.sc.set_arm(self.d, self.q_cmd)
        self.n = len(block_poses)
        for i, T in enumerate(block_poses):
            self.sc.set_block(self.d, i, T)
        self.d.ctrl[self.sc.act_pos] = self.q_cmd
        self.d.ctrl[self.sc.act_vel] = 0
        self.d.ctrl[self.sc.act_grip] = 0
        self.mj.mj_forward(self.m, self.d)
        self.K, _ = S.sim_intrinsics(cfg)
        self.cam_wh = (cfg["camera"]["width"], cfg["camera"]["height"])
        self.video = video
        self.video_dt = cfg["sim"].get("video_speedup", 3.0) / cfg["sim"]["video_fps"]
        self._next_frame = 0.0
        self._r_cam = None
        self._r_vid = None
        self._label = ""
        self._sub = ""
        self._debug = None
        self._debug_until = -1.0
        self.targets = targets or []         # list of 4x4 target poses drawn as outlines in the video
        self.placed: set[int] = set()
        # --- imperfections of a real setup (all off by default; used by the calibration tests / fake lab)
        self.depth_err: tuple | None = None  # (a1, a2): the camera reports a1 z + a2 z^2 instead of z
        self.q_offset = np.zeros(6)          # joint zero offsets: the arm really is at reported q + offset
        self.rng = np.random.default_rng(cfg["sim"].get("supply_seed", 0) + 101)
        self.wait(0.25)

    def _tilt_table(self, plane):
        m, n = self.m, plane.n
        x = np.array([1.0, 0, 0]) - n * n[0]
        x /= np.linalg.norm(x)
        R = np.column_stack([x, np.cross(n, x), n])
        for gi in range(m.ngeom):
            name = m.geom(gi).name
            if m.geom_bodyid[gi] != 0 or name in ("floor", "pedestal") or name.startswith("block_"):
                continue
            p = m.geom_pos[gi].copy()
            off = p[2] - self.cfg.table_z                      # how far above/below the level table top it was
            m.geom_pos[gi] = np.array([p[0], p[1], plane.z_at(p[:2])]) + n * off
            m.geom_quat[gi] = g.quat_from_R(R @ g.R_from_quat(m.geom_quat[gi]))
            m.geom_sameframe[gi] = 0
        m.opt.gravity[:] = -9.81 * n

    # ------------------------------------------------------------------ stepping
    def _step(self):
        self.mj.mj_step(self.m, self.d)
        if self.video is not None and self.d.time >= self._next_frame:
            self._next_frame += self.video_dt
            self.video.add(self._render_video())

    def get_q(self) -> np.ndarray:
        return self.sc.get_arm(self.d) - self.q_offset

    def execute(self, traj) -> None:
        self.check_release_hold()
        n = int(np.ceil(traj.duration / self.dt))
        for k in range(n + 1):
            if (k & 31) == 0:
                self.check_stop()
            q, qd = traj.sample(k * self.dt)
            self.d.ctrl[self.sc.act_pos] = q + self.q_offset
            self.d.ctrl[self.sc.act_vel] = qd
            self._step()
        self.q_cmd = traj.q[-1].copy()
        self.d.ctrl[self.sc.act_pos] = self.q_cmd + self.q_offset
        self.d.ctrl[self.sc.act_vel] = 0
        self.wait(0.12)
        err = np.abs(self.get_q() - self.q_cmd).max()
        if err > 0.03:
            raise RobotError(f"arm could not reach the commanded pose (error {np.degrees(err):.1f} deg) - blocked?")

    def set_joint_offset(self, off) -> None:
        """Pretend the joint encoders have zero offsets: reported q = true q - off (the arm does not move)."""
        self.q_offset = np.asarray(off, float).copy()
        self.q_cmd = self.sc.get_arm(self.d) - self.q_offset

    # ------------------------------------------------------------------ wrist force (guarded moves)
    def has_force(self) -> bool:
        return True

    def tool_force_vec(self) -> np.ndarray:
        """Net contact force [N] on the gripper (what the UR wrist F/T sensor would feel, minus the tool weight).
        The two finger forces on a held block cancel; what remains is what the block / fingers push against."""
        m, d, mj = self.m, self.d, self.mj
        tot = np.zeros(3)
        f6 = np.zeros(6)
        for ci in range(d.ncon):
            c = d.contact[ci]
            k1, k2 = self.sc.geom_kind[c.geom1], self.sc.geom_kind[c.geom2]
            on1, on2 = k1 in (S.K_GRIPPER, S.K_FINGER), k2 in (S.K_GRIPPER, S.K_FINGER)
            if on1 == on2:
                continue
            mj.mj_contactForce(m, d, ci, f6)                    # force of geom1 on geom2, contact frame
            tot += (-1.0 if on1 else 1.0) * (c.frame.reshape(3, 3).T @ f6[:3])
        return tot

    def tool_force(self) -> float:
        return float(np.linalg.norm(self.tool_force_vec()))

    def execute_guarded(self, traj, force: float = 8.0) -> np.ndarray | None:
        self.check_release_hold()
        n = int(np.ceil(traj.duration / self.dt))
        f0 = self.tool_force_vec()
        hit, over = None, 0
        for k in range(n + 1):
            if (k & 31) == 0:
                self.check_stop()
            q, qd = traj.sample(k * self.dt)
            self.d.ctrl[self.sc.act_pos] = q + self.q_offset
            self.d.ctrl[self.sc.act_vel] = qd
            self._step()
            over = over + 1 if np.linalg.norm(self.tool_force_vec() - f0) > force else 0
            if over >= 2:
                hit = self.get_q()
                break
        self.q_cmd = self.get_q() if hit is not None else traj.q[-1].copy()
        self.d.ctrl[self.sc.act_pos] = self.q_cmd + self.q_offset
        self.d.ctrl[self.sc.act_vel] = 0
        self.wait(0.15)
        return hit

    def holding(self) -> bool | None:
        """Like the Hand-E's object detection: the fingers stopped before they were fully closed."""
        if not self.cfg["sim"].get("gripper_feedback", True):
            return None
        return bool(self.gripper_closed and self.opening() > 0.003)

    def set_gripper(self, closed: bool) -> None:
        self.check_release_hold()
        self.d.ctrl[self.sc.act_grip] = self.sc.stroke if closed else 0.0
        self.gripper_closed = closed
        self.wait(0.45)

    def wait(self, seconds: float) -> None:
        for k in range(int(round(seconds / self.dt))):
            if (k & 63) == 0:
                self.check_stop()
            self._step()

    def settle_for_camera(self, seconds: float) -> None:
        still = 0
        needed = int(np.ceil(0.08 / self.dt))
        for i in range(int(np.ceil(seconds / self.dt))):
            if i % 16 == 0:
                self.check_stop()
            self._step()
            still = still + 1 if np.abs(self.d.qvel[self.sc.arm_dadr]).max() < 0.003 else 0
            if still >= needed:
                break

    # ------------------------------------------------------------------ camera
    def _renderer(self, which: str):
        if which == "cam":
            if self._r_cam is None:
                self._r_cam = self.mj.Renderer(self.m, self.cam_wh[1], self.cam_wh[0])
            return self._r_cam
        if self._r_vid is None:
            w, h = self.cfg["sim"]["video_size"]
            self._r_vid = self.mj.Renderer(self.m, h, w)
        return self._r_vid

    def gl_renderer_name(self) -> str | None:
        """Read the driver name on the simulation thread that owns the wrist GL context."""
        try:
            self._renderer("cam")
            from OpenGL import GL
            name = GL.glGetString(GL.GL_RENDERER)
            return name.decode(errors="replace") if name else None
        except Exception:  # renderer identification is optional telemetry
            return None

    def capture(self) -> Frame:
        if not S.gl_available():
            raise RobotError("no OpenGL backend available for the simulated camera")
        r = self._renderer("cam")
        r.update_scene(self.d, camera=self.sc.cam_id)
        color = r.render().copy()
        r.enable_depth_rendering()
        depth = r.render().astype(np.float32).copy()
        r.disable_depth_rendering()
        if self.depth_err is not None:                       # a mis-calibrated stereo head
            depth = (self.depth_err[0] * depth + self.depth_err[1] * depth * depth).astype(np.float32)
        depth = self.fix_depth(self._degrade_depth(depth))
        return Frame(color=color, depth=depth, K=self.K.copy(), q=self.get_q(), stamp=float(self.d.time))

    def _degrade_depth(self, depth: np.ndarray) -> np.ndarray:
        """Make the rendered depth look like an active-stereo camera (RealSense D4xx):
          * foreground "fattening": object edges are smeared outwards by a few pixels (matching window)
          * occlusion shadow: a band next to every foreground object that only one imager sees -> no depth
          * ragged edges, speckle holes, noise growing with z^2, 1 mm quantisation, range limits"""
        pc = self.cfg["perception"]
        cc = self.cfg["camera"]
        rng = self.rng
        model = self.cfg["sim"].get("depth_model", "realsense")
        valid = (depth > cc["depth_min"]) & (depth < cc["depth_max"])
        if model == "realsense":
            f = float(self.K[0, 0])
            # --- fattening: near pixels win inside the matching window, with a ragged outline
            r = int(self.cfg["sim"].get("depth_fatten_px", 2))
            if r > 0:
                near = cv2.erode(depth, np.ones((2 * r + 1, 2 * r + 1), np.uint8))          # min filter
                near1 = cv2.erode(depth, np.ones((3, 3), np.uint8))
                pick = rng.random(depth.shape)
                depth = np.where(pick < 0.45, near, np.where(pick < 0.8, near1, depth)).astype(np.float32)
                depth = cv2.medianBlur(depth, 3)
            # --- occlusion: the second imager sits `baseline` to the right (image +x); a pixel is lost when
            #     something nearer further right projects onto the same spot of the other image
            B = float(self.cfg["sim"].get("stereo_baseline", 0.05))
            disp = f * B / np.maximum(depth, 1e-3)
            u = np.arange(depth.shape[1], dtype=np.float32)[None, :]
            xr = u - disp
            run_min = np.minimum.accumulate(xr[:, ::-1], axis=1)[:, ::-1]
            occl = np.zeros_like(valid)
            occl[:, :-1] = xr[:, :-1] > run_min[:, 1:] + 0.5
            valid &= ~occl
            # --- band of unreliable pixels around depth steps + speckle holes
            ker = np.ones((3, 3), np.uint8)
            jump = (cv2.dilate(depth, ker) - cv2.erode(depth, ker)) > 0.006
            valid &= ~(jump & (rng.random(depth.shape) < 0.6))
            valid &= rng.random(depth.shape) > 0.004
        else:
            k = int(pc.get("edge_dropout", 0))
            if k > 0:
                ker = np.ones((3, 3), np.uint8)
                jump = (cv2.dilate(depth, ker) - cv2.erode(depth, ker)) > 0.008
                jump = cv2.dilate(jump.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
                valid &= ~jump
        sig = pc.get("depth_noise", 0.0)
        if sig > 0:
            depth = depth + rng.normal(0, 1, depth.shape).astype(np.float32) * sig * (depth / 0.4) ** 2
        depth = np.round(depth * 1000.0) / 1000.0
        depth[~valid] = 0.0
        return depth.astype(np.float32)

    # ------------------------------------------------------------------ video
    def annotate(self, text: str, sub: str | None = None) -> None:
        self._label = text
        if sub is not None:
            self._sub = sub

    def show_debug(self, image: np.ndarray, seconds: float = 2.0) -> None:
        self._debug = image
        self._debug_until = self.d.time + seconds

    def render_build(self) -> np.ndarray:
        """Photograph the simulated build plate using the existing camera renderer."""
        r = self._renderer("cam")
        r.update_scene(self.d, camera="build")
        return r.render().copy()

    def _render_video(self) -> np.ndarray:
        r = self._renderer("vid")
        w, h = self.cfg["sim"]["video_size"]
        r.update_scene(self.d, camera="overview")
        img = r.render().copy()
        iw, ih = int(w * 0.30), int(h * 0.30)
        # inset 1: build close-up
        r.update_scene(self.d, camera="build")
        ins = cv2.resize(r.render(), (iw, ih), interpolation=cv2.INTER_AREA)
        self._inset(img, ins, w - iw - 10, h - ih - 10, "build area")
        # inset 2: wrist camera (or the latest perception overlay)
        if self._debug is not None and self.d.time < self._debug_until:
            wr, name = self._debug, "wrist camera: detection"
        else:
            r.update_scene(self.d, camera=self.sc.cam_id)
            wr, name = r.render(), "wrist camera"
        ch = ih
        cw = int(ch * wr.shape[1] / wr.shape[0])
        self._inset(img, cv2.resize(wr, (cw, ch), interpolation=cv2.INTER_AREA), w - cw - 10, 10, name)
        put_label(img, self._label or "", (14, 30), 0.72)
        if self._sub:
            put_label(img, self._sub, (14, 56), 0.5, (225, 232, 240))
        put_label(img, f"sim t = {self.d.time:5.1f} s", (14, h - 14), 0.5, (225, 232, 240))
        return img

    @staticmethod
    def _inset(img, ins, x, y, name):
        h, w = ins.shape[:2]
        img[y:y + h, x:x + w] = ins
        cv2.rectangle(img, (x - 1, y - 1), (x + w, y + h), (255, 255, 255), 1)
        put_label(img, name, (x + 6, y + 16), 0.42)

    # ------------------------------------------------------------------ ground truth (evaluation only)
    def block_pose(self, i: int) -> np.ndarray:
        return self.sc.get_block(self.d, i)

    def block_poses(self) -> list[np.ndarray]:
        return [self.sc.get_block(self.d, i) for i in range(self.n)]

    def opening(self) -> float:
        return self.sc.get_opening(self.d)

    def close(self) -> None:
        for r in (self._r_cam, self._r_vid):
            if r is not None:
                try:
                    r.close()
                except Exception:
                    pass
        self._r_cam = self._r_vid = None
        if self.video is not None:
            self.video.close()
