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
        self.speed_scale = 1.0

    # --- arm
    def get_q(self) -> np.ndarray:
        raise NotImplementedError

    def execute(self, traj) -> None:
        """Follow a joint trajectory (blocking).  Raises Stopped / RobotError."""
        raise NotImplementedError

    # --- gripper (open / close only, like the lab's /toggle_gripper)
    def set_gripper(self, closed: bool) -> None:
        raise NotImplementedError

    # --- camera
    def capture(self) -> Frame:
        raise NotImplementedError

    # --- misc
    def wait(self, seconds: float) -> None:
        raise NotImplementedError

    def check_stop(self):
        if self.stop_event.is_set():
            raise Stopped()

    def annotate(self, text: str, sub: str | None = None) -> None:
        """Status text for the video / UI."""

    def show_debug(self, image: np.ndarray, seconds: float = 1.5) -> None:
        """Perception debug image for the video / UI."""

    def close(self) -> None:
        pass
