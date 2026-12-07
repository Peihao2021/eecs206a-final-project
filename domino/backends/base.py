"""Robot backend interface shared by the simulator and the real UR7e."""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import numpy as np


class Stopped(Exception):
    """Raised inside the executor when the user pressed Stop."""


class RobotError(Exception):
    pass


@dataclass
class Frame:
    color: np.ndarray            # (H, W, 3) uint8 RGB
    depth: np.ndarray            # (H, W) float32 metres along the optical axis, 0 = invalid
    K: np.ndarray                # 3x3 intrinsics of both images (depth is aligned to colour)
    q: np.ndarray                # arm joints when the frame was taken
    stamp: float = 0.0
    dist: np.ndarray | None = None   # distortion coefficients (None = rectified)


class RobotBackend:
    """Minimal blocking API the executor needs."""

    name = "base"

    def __init__(self):
        self.stop_event = threading.Event()
        self.gripper_closed = False
        self.release_hold: str | None = None    # a failed placement still has a block in the jaws
        self.speed_scale = 1.0
        self.depth_fit: tuple | None = None    # (k1, k2): true z = k1 z + k2 z^2 (found by the calibration)
        self.raw_depth = False                 # True while calibrating: hand out the uncorrected depth

    def fix_depth(self, depth: np.ndarray) -> np.ndarray:
        """Apply the depth-scale correction found by the camera calibration (see calibration.fit_depth)."""
        k = self.depth_fit
        if k is None or self.raw_depth or (abs(k[0] - 1.0) < 1e-6 and abs(k[1]) < 1e-9):
            return depth
        d = depth.astype(np.float32)
        return np.where(d > 0, np.float32(k[0]) * d + np.float32(k[1]) * d * d, 0.0).astype(np.float32)

    # --- arm
    def get_q(self) -> np.ndarray:
        raise NotImplementedError

    def execute(self, traj) -> None:
        """Follow a joint trajectory (blocking).  Raises Stopped / RobotError."""
        raise NotImplementedError

    def has_force(self) -> bool:
        """Is a wrist force signal available for guarded moves?"""
        return False

    def execute_guarded(self, traj, force: float = 8.0) -> np.ndarray | None:
        """Follow ``traj`` but stop as soon as the wrist force changes by ``force`` newton.
        Returns the joint positions at the moment of contact, or None if the motion finished freely."""
        raise RobotError("this robot has no force signal - use the manual jog instead")

    def holding(self) -> bool | None:
        """Is there an object between the closed fingers?  None = the gripper gives no feedback."""
        return None

    # --- gripper (open / close only, like the lab's /toggle_gripper)
    def set_gripper(self, closed: bool) -> None:
        raise NotImplementedError

    # --- camera
    def capture(self) -> Frame:
        raise NotImplementedError

    # --- misc
    def wait(self, seconds: float) -> None:
        raise NotImplementedError

    def settle_for_camera(self, seconds: float) -> None:
        """Prefer measured stillness where joint feedback supports it; otherwise use the fixed delay."""
        self.wait(seconds)

    def check_stop(self):
        if self.stop_event.is_set():
            raise Stopped()

    def check_release_hold(self):
        if self.release_hold:
            raise RobotError(self.release_hold)

    def annotate(self, text: str, sub: str | None = None) -> None:
        """Status text for the video / UI."""

    def show_debug(self, image: np.ndarray, seconds: float = 1.5) -> None:
        """Perception debug image for the video / UI."""

    def close(self) -> None:
        pass
