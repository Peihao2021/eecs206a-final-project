"""MP4 recording (bundled ffmpeg via imageio-ffmpeg) + a tiny thread-safe MJPEG live feed."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import cv2
import numpy as np


class LiveFeed:
    """Holds the most recent JPEG; HTTP handlers stream it as multipart/x-mixed-replace."""

    def __init__(self):
        self._cv = threading.Condition()
        self._jpeg: bytes | None = None
        self._n = 0

    def push_rgb(self, rgb: np.ndarray, quality: int = 80):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if ok:
            self.push_jpeg(buf.tobytes())

    def push_jpeg(self, jpeg: bytes):
        with self._cv:
            self._jpeg = jpeg
            self._n += 1
            self._cv.notify_all()

    def latest(self) -> bytes | None:
        with self._cv:
            return self._jpeg

    def wait_next(self, last_n: int, timeout: float = 1.0) -> tuple[int, bytes | None]:
        with self._cv:
            if self._n == last_n or self._jpeg is None:
                self._cv.wait(timeout)
            return self._n, self._jpeg

    def clear(self):
        with self._cv:
            self._jpeg = None
            self._n += 1
            self._cv.notify_all()


class VideoSink:
    """Append RGB frames to an H.264 mp4 that browsers can play."""

    def __init__(self, path: Path, fps: int = 30, feed: LiveFeed | None = None):
        self.path = Path(path)
        self.fps = fps
        self.feed = feed
        self._w = None
        self._size = None
        self.frames = 0
        self._last_push = 0.0

    def add(self, rgb: np.ndarray):
        h, w = rgb.shape[:2]
        if self._w is None:
            import imageio_ffmpeg
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._size = (w - w % 2, h - h % 2)
            self._w = imageio_ffmpeg.write_frames(
                str(self.path), self._size, fps=self.fps, codec="libx264", pix_fmt_in="rgb24",
                output_params=["-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "24", "-movflags", "+faststart"],
                ffmpeg_log_level="error", macro_block_size=1)
            self._w.send(None)
        frame = np.ascontiguousarray(rgb[: self._size[1], : self._size[0]])
        self._w.send(frame.tobytes())
        self.frames += 1
        if self.feed is not None:
            now = time.time()
            if now - self._last_push > 0.03:          # don't JPEG-encode faster than a browser can show
                self._last_push = now
                self.feed.push_rgb(frame)

    def close(self):
        if self._w is not None:
            try:
                self._w.close()
            finally:
                self._w = None


def put_label(img: np.ndarray, text: str, org=(14, 30), scale: float = 0.7, color=(255, 255, 255)):
    """Readable text with a dark outline (in place, RGB image)."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
