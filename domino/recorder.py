"""Session recorder for the real robot: every RGB-D frame the software looked at, every overlay it
drew and every log line, so that a lab session can be analysed afterwards (and packed into one zip
with `pack_bundle`).

    runs/real_<date>_<time>/
        log.txt                     all job logs of the session
        index.jsonl                 one line per frame: file names, joints, intrinsics, label, ...
        frames/0007_scan_supply.jpg         colour image (JPEG)
        frames/0007_scan_supply_d.png       depth, 16-bit PNG in 0.1 mm, exactly as received (uncorrected)
        frames/0008_dbg.jpg                 detection overlay shown in the UI
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .config import CONFIG_DIR, ROOT, RUNS_DIR, Config


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "frame").lower()).strip("_")[:40] or "frame"


class Recorder:
    def __init__(self, root: Path | None = None):
        if root is None:
            RUNS_DIR.mkdir(parents=True, exist_ok=True)
            root = Path(tempfile.mkdtemp(prefix=f"real_{time.strftime('%Y%m%d_%H%M%S')}_", dir=RUNS_DIR))
        self.root = root
        (self.root / "frames").mkdir(parents=True, exist_ok=True)
        self.n = 0
        self._lock = threading.Lock()
        self._logs = (self.root / "index.jsonl", self.root / "log.txt", RUNS_DIR / "bridge.log", RUNS_DIR / "server.log")
        self._session_start = self._positions()
        self._latest_job = None
        self._job_start = None
        self._job_end = None
        self.note("session_start", software=SOFTWARE_REVISION)

    def _positions(self):
        positions = {}
        for path in self._logs:
            try:
                st = path.stat()
            except FileNotFoundError:
                continue
            positions[path] = (st.st_dev, st.st_ino, st.st_size)
        return positions

    def start_job(self, job):
        with self._lock:
            self._latest_job = job
            self._job_start = self._positions()
            self._job_end = None
        self.note("job_start", job=job, operation=job.rsplit("_", 1)[-1])

    def finish_job(self, job):
        with self._lock:
            if job == self._latest_job:
                self._job_end = self._positions()

    def snapshot(self, scope):
        # Writers publish the index entry only after closing its image files.
        # Capture byte offsets under their lock; compression can take place
        # independently of recording, even during a live job.
        with self._lock:
            if scope == "latest_job":
                if self._job_start is None:
                    raise ValueError("No job has been recorded in this session. Choose Current session instead.")
                return self._latest_job, self._job_start, self._job_end or self._positions()
            if scope == "session":
                return None, self._session_start, self._positions()
            raise ValueError("Choose session or latest_job.")

    # ------------------------------------------------------------------ writers (never raise)
    def _index(self, rec: dict):
        try:
            with self._lock, open(self.root / "index.jsonl", "a") as f:
                f.write(json.dumps(rec, default=float) + "\n")
        except Exception:  # noqa: BLE001
            pass

    def frame(self, frame, label: str = "", depth_raw: np.ndarray | None = None, extra: dict | None = None):
        """Save one captured RGB-D frame (``depth_raw`` = depth before the scale correction, metres)."""
        try:
            with self._lock:
                self.n += 1
                n = self.n
            stem = f"{n:04d}_{_slug(label)}"
            if not cv2.imwrite(str(self.root / "frames" / f"{stem}.jpg"), cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, 93]):
                return
            d = frame.depth if depth_raw is None else depth_raw
            if not cv2.imwrite(str(self.root / "frames" / f"{stem}_d.png"), np.clip(np.round(d * 10000.0), 0, 65535).astype(np.uint16)):
                return
            rec = {"n": n, "kind": "frame", "time": time.time(), "label": label, "color": f"frames/{stem}.jpg",
                   "depth": f"frames/{stem}_d.png", "depth_unit_m": 1e-4, "q": [float(v) for v in frame.q],
                   "K": [float(v) for v in np.asarray(frame.K).ravel()],
                   "dist": None if frame.dist is None else [float(v) for v in np.ravel(frame.dist)]}
            if extra:
                rec.update(extra)
            self._index(rec)
        except Exception:  # noqa: BLE001
            pass

    def image(self, img: np.ndarray, label: str = "dbg"):
        try:
            with self._lock:
                self.n += 1
                n = self.n
            name = f"frames/{n:04d}_{_slug(label)}.jpg"
            if not cv2.imwrite(str(self.root / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88]):
                return
            self._index({"n": n, "kind": "overlay", "time": time.time(), "label": label, "image": name})
        except Exception:  # noqa: BLE001
            pass

    def note(self, kind: str, **data):
        self._index(dict({"kind": kind, "time": time.time()}, **data))

    def log(self, line: str):
        try:
            with self._lock, open(self.root / "log.txt", "a") as f:
                f.write(f"{time.strftime('%H:%M:%S')}  {line}\n")
        except Exception:  # noqa: BLE001
            pass


def _git_rev() -> str:
    try:
        cmd = ["git", "-C", str(ROOT)]
        revision = subprocess.check_output(cmd + ["rev-parse", "--short", "HEAD"], text=True,
                                           stderr=subprocess.DEVNULL, timeout=3).strip()
        changed = subprocess.check_output(cmd + ["status", "--porcelain", "--", "domino", "bridge",
                                          "config/default.yaml", "web"], text=True, stderr=subprocess.DEVNULL, timeout=3)
        return revision + (" + local changes" if changed else "")
    except Exception:  # noqa: BLE001
        return "?"


SOFTWARE_REVISION = _git_rev()


def _read_log_span(path, start, end):
    """Read the captured byte interval, respecting log file rotation and truncation."""
    if path not in end:
        return b""
    device, inode, last = end[path]
    try:
        with path.open("rb") as f:
            st = os.fstat(f.fileno())
            if (st.st_dev, st.st_ino) != (device, inode) or st.st_size < last:
                return b""
            prev = start.get(path)
            first = prev[2] if prev and prev[:2] == (device, inode) and prev[2] <= last else 0
            f.seek(first)
            return f.read(last - first)
    except FileNotFoundError:
        return b""


def pack_bundle(session: Recorder, robot: str, scope: str, extra: dict | None = None) -> tuple[Path, str | None]:
    """Export the active recording or its most recent job, using only indexed, completed frames."""
    job, start, end = session.snapshot(scope)
    index_path = session.root / "index.jsonl"
    index = _read_log_span(index_path, start, end)
    entries = [json.loads(line) for line in index.splitlines() if line]
    images = {e[key] for e in entries for key in ("color", "depth", "image") if key in e and
              isinstance(e[key], str) and Path(e[key]).parent == Path("frames")}
    job_ids = {e["job"] for e in entries if isinstance(e.get("job"), str) and Path(e["job"]).name == e["job"]}
    completed = {e.get("job") for e in entries if e["kind"] == "job_timing"}
    if job is not None:
        job_ids = {job}
    info = {"packed": time.strftime("%Y-%m-%d %H:%M:%S"), "git": SOFTWARE_REVISION,
            "robot": robot, "session": session.root.name, "scope": scope, "job": job, **(extra or {})}
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = f"lab_data_{time.strftime('%Y%m%d_%H%M%S')}_"
    fd, name = tempfile.mkstemp(prefix=prefix, suffix=".part", dir=RUNS_DIR)
    os.close(fd)
    tmp = Path(name)
    out = tmp.with_suffix(".zip")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
            z.writestr("info.json", json.dumps(info, indent=1, default=str))
            base = f"sessions/{session.root.name}"
            z.writestr(f"{base}/index.jsonl", index)
            z.writestr(f"{base}/log.txt", _read_log_span(session.root / "log.txt", start, end))
            for image in sorted(images):
                z.write(session.root / image, f"{base}/{image}")
            for log in ("bridge.log", "server.log"):
                data = _read_log_span(RUNS_DIR / log, start, end)
                if data:
                    z.writestr(f"misc/{log}", data)
            calib = Config.calibration_file(robot)
            if calib.is_file():
                z.write(calib, f"calibration/{calib.name}")
            for name in ("default.yaml", "local.yaml"):
                if (CONFIG_DIR / name).is_file():
                    z.write(CONFIG_DIR / name, f"misc/{name}")
            for job_id in sorted(job_ids):
                for name in ("structure.json", "result.json"):
                    if name == "result.json" and job_id not in completed:
                        continue
                    path = RUNS_DIR / job_id / name
                    if path.is_file():
                        data = path.read_bytes()
                        try:
                            json.loads(data)
                        except json.JSONDecodeError:
                            continue  # The job is still publishing its input or result.
                        z.writestr(f"jobs/{job_id}/{name}", data)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    return out, job
