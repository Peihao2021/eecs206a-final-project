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
import re
import subprocess
import threading
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np

from .config import CALIB_DIR, CONFIG_DIR, ROOT, RUNS_DIR


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (text or "frame").lower()).strip("_")[:40] or "frame"


class Recorder:
    def __init__(self, root: Path | None = None):
        self.root = root or (RUNS_DIR / f"real_{time.strftime('%Y%m%d_%H%M%S')}")
        (self.root / "frames").mkdir(parents=True, exist_ok=True)
        self.n = 0
        self._lock = threading.Lock()
        self.note("session_start", software=SOFTWARE_REVISION)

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
            cv2.imwrite(str(self.root / "frames" / f"{stem}.jpg"), cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 93])
            d = frame.depth if depth_raw is None else depth_raw
            cv2.imwrite(str(self.root / "frames" / f"{stem}_d.png"), np.clip(np.round(d * 10000.0), 0, 65535).astype(np.uint16))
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
            cv2.imwrite(str(self.root / name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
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


def pack_bundle(extra: dict | None = None, max_mb: float = 400.0) -> Path:
    """Zip everything needed to debug a lab session off-line: calibration files, the recorded sessions
    (newest first, until ``max_mb``), job results, the bridge log and a snapshot of the configuration."""
    RUNS_DIR.mkdir(exist_ok=True)
    out = RUNS_DIR / f"lab_data_{time.strftime('%Y%m%d_%H%M%S')}.zip"
    budget = max_mb * 1e6
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        z.writestr("info.json", json.dumps(dict({"packed": time.strftime("%Y-%m-%d %H:%M:%S"), "git": _git_rev()},
                                                **(extra or {})), indent=1, default=str))
        for f in sorted(CALIB_DIR.glob("*.json")) if CALIB_DIR.exists() else []:
            z.write(f, f"calibration/{f.name}")
        for f in (CONFIG_DIR / "default.yaml", CONFIG_DIR / "local.yaml", RUNS_DIR / "bridge.log", RUNS_DIR / "server.log"):
            if f.exists():
                z.write(f, f"misc/{f.name}")
        # small per-job files (structure / result) of the last days
        for d in sorted(RUNS_DIR.glob("2*_*"), reverse=True)[:40]:
            for name in ("structure.json", "result.json"):
                if (d / name).exists():
                    z.write(d / name, f"jobs/{d.name}/{name}")
        # recorded sessions, newest first
        for d in sorted(RUNS_DIR.glob("real_*"), reverse=True):
            files = sorted(p for p in d.rglob("*") if p.is_file())
            size = sum(p.stat().st_size for p in files)
            if size > budget and budget < max_mb * 1e6:
                break
            for p in files:
                z.write(p, f"sessions/{d.name}/{p.relative_to(d)}")
            budget -= size
            if budget <= 0:
                break
    return out
