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
                 tag: dict | None = None, video: VideoSink | None = None, q0=None, targets: list | None = None):
        super().__init__()
        self.cfg = cfg
        self.T_flange_cam = cfg.T_flange_cam if T_flange_cam is None else np.array(T_flange_cam, float)
        self.sc = S.build(cfg, max(len(block_poses), 1), "sim", T_flange_cam=self.T_flange_cam, tag=tag)
        self.mj = self.sc.mj
        self.m = self.sc.model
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
        self.rng = np.random.default_rng(cfg["sim"].get("supply_seed", 0) + 101)
        self.wait(0.25)

    # ------------------------------------------------------------------ stepping
    def _step(self):
        self.mj.mj_step(self.m, self.d)
        if self.video is not None and self.d.time >= self._next_frame:
            self._next_frame += self.video_dt
            self.video.add(self._render_video())

    def get_q(self) -> np.ndarray:
        return self.sc.get_arm(self.d)

    def execute(self, traj) -> None:
        n = int(np.ceil(traj.duration / self.dt))
        for k in range(n + 1):
            if (k & 31) == 0:
                self.check_stop()
            q, qd = traj.sample(k * self.dt)
            self.d.ctrl[self.sc.act_pos] = q
            self.d.ctrl[self.sc.act_vel] = qd
            self._step()
        self.q_cmd = traj.q[-1].copy()
        self.d.ctrl[self.sc.act_pos] = self.q_cmd
        self.d.ctrl[self.sc.act_vel] = 0
        self.wait(0.12)
        err = np.abs(self.get_q() - self.q_cmd).max()
        if err > 0.03:
            raise RobotError(f"arm could not reach the commanded pose (error {np.degrees(err):.1f} deg) - blocked?")

    def set_gripper(self, closed: bool) -> None:
        self.d.ctrl[self.sc.act_grip] = self.sc.stroke if closed else 0.0
        self.gripper_closed = closed
        self.wait(0.45)

    def wait(self, seconds: float) -> None:
        for k in range(int(round(seconds / self.dt))):
            if (k & 63) == 0:
                self.check_stop()
            self._step()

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

    def capture(self) -> Frame:
        if not S.gl_available():
            raise RobotError("no OpenGL backend available for the simulated camera")
        r = self._renderer("cam")
        r.update_scene(self.d, camera=self.sc.cam_id)
        color = r.render().copy()
        r.enable_depth_rendering()
        depth = r.render().astype(np.float32).copy()
        r.disable_depth_rendering()
        pc = self.cfg["perception"]
        cc = self.cfg["camera"]
        # RealSense-like artefacts: range limits, noise growing with z^2, dropouts at depth edges, 1 mm units
        valid = (depth > cc["depth_min"]) & (depth < cc["depth_max"])
        k = int(pc.get("edge_dropout", 0))
        if k > 0:
            ker = np.ones((3, 3), np.uint8)
            jump = (cv2.dilate(depth, ker) - cv2.erode(depth, ker)) > 0.008
            jump = cv2.dilate(jump.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
            valid &= ~jump
        sig = pc.get("depth_noise", 0.0)
        if sig > 0:
            depth = depth + self.rng.normal(0, 1, depth.shape).astype(np.float32) * sig * (depth / 0.4) ** 2
        depth = np.round(depth * 1000.0) / 1000.0
        depth[~valid] = 0.0
        return Frame(color=color, depth=depth, K=self.K.copy(), q=self.get_q(), stamp=float(self.d.time))

    # ------------------------------------------------------------------ video
    def annotate(self, text: str, sub: str | None = None) -> None:
        self._label = text
        if sub is not None:
            self._sub = sub

    def show_debug(self, image: np.ndarray, seconds: float = 2.0) -> None:
        self._debug = image
        self._debug_until = self.d.time + seconds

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
