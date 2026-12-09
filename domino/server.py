"""Web server: design -> simulate -> (calibrate) -> execute on the real UR7e.   python -m domino.server"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import threading
import time
import webbrowser
from collections import Counter
from pathlib import Path

from . import scene as S

S.setup_gl()                      # must run before mujoco is imported anywhere

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from fastapi import Body, FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from . import assembly as A  # noqa: E402
from . import calibration as C  # noqa: E402
from . import generator as Gn  # noqa: E402
from . import geometry as g  # noqa: E402
from . import perception as pc  # noqa: E402
from . import planner as P  # noqa: E402
from . import simsetup  # noqa: E402
from .backends.base import RobotError, Stopped  # noqa: E402
from .backends.ros import BridgeProcess, RosRobot, ros_available  # noqa: E402
from .backends.sim import SimRobot  # noqa: E402
from .config import RELEASE_TRIM_LIMIT_MM, RUNS_DIR, WEB_DIR, Config, checked_release_trim_mm, robot_name  # noqa: E402
from .executor import ROUTES, Action, Executor, TaskError  # noqa: E402
from .jobs import Job, Jobs  # noqa: E402
from .kinematics import UR  # noqa: E402
from .recorder import Recorder, SOFTWARE_REVISION, pack_bundle  # noqa: E402
from .structure import Structure  # noqa: E402
from .video import LiveFeed, VideoSink, put_label  # noqa: E402
from .world import GripperWorld  # noqa: E402


class AppState:
    def __init__(self):
        self.lock = threading.RLock()
        self.cfg = Config.load()
        self.gw = GripperWorld(self.cfg, max(12, sum(self.cfg.inventory.values())))
        self.jobs = Jobs(on_finished=self.record_job_time, on_started=self.record_job_start)
        self.sim_feed = LiveFeed()
        self.cam_feed = LiveFeed()
        self.bridge = BridgeProcess(self.cfg)
        self.robot: RosRobot | None = None
        self.preview_thread: threading.Thread | None = None
        self.preview_stop = threading.Event()
        self.scan: dict | None = None          # last real scan: {'poses': [...], 'detections': [...], 'time': t}
        self.scan_error: str | None = None
        self.tag_cache: dict | None = None
        self.last_marker_check: dict | None = None
        self.plane: pc.Plane | None = None
        self.touch_lock = threading.Lock()
        self.jog_lock = threading.Lock()        # one observe-pose jog at a time; key repeats are dropped
        self.touch_ref: dict | None = None     # surface measured for the fingertip touch-off (calibration.touch_prepare)
        self.rec: Recorder | None = None       # records every frame / log line of the real-robot session
        self.llm_key: str | None = None
        self.last_sim_ok: str | None = None    # structure fingerprint of the last successful sim rollout
        self.fk_err_mm: float | None = None    # |our FK - TF(base_link -> wrist_3_link)|, None until TF has answered
        self.fk_checked = 0.0                  # when a motion last asked for it again (time.monotonic)

    def record_job_start(self, job: Job):
        if job.kind == "scan":
            self.scan = None
            self.scan_error = None
            self.last_sim_ok = None
            self.last_marker_check = None
        if self.rec is not None:
            self.rec.start_job(job.id)

    def record_job_time(self, job: Job):
        if job.kind == "scan" and job.state in ("failed", "stopped"):
            self.scan_error = job.error or "Scan interrupted before the table snapshot was saved."
        if self.rec is not None:
            self.rec.note("job_timing", job=job.id, operation=job.kind, state=job.state,
                          wall_s=job.ended - job.started, camera_views=job.progress.get("camera_views", {}),
                          error=job.error)
            if job.kind == "calib" and job.progress.get("table_check"):
                self.rec.note("calibration_table_check", job=job.id, state=job.state,
                              table_check=_native(job.progress["table_check"]))
            self.rec.finish_job(job.id)

    def reload(self, *, keep_scan=False):
        with self.lock:
            self.cfg = Config.load()
            self.gw = GripperWorld(self.cfg, max(12, sum(self.cfg.inventory.values())))
            if self.robot is not None:
                self.robot.cfg = self.cfg
                self.robot.depth_fit = self.cfg.depth_fit
            self.bridge.cfg = self.cfg
            self.last_sim_ok = None
            if not keep_scan:
                self.scan = None
                self.scan_error = None
                self.last_marker_check = None

    def table_plane(self) -> pc.Plane:
        if self.plane is not None:
            return self.plane
        saved = self.cfg["workspace"].get("table_plane")
        if saved:
            return pc.Plane(np.asarray(saved["n"], float), float(saved["d"]))
        return pc.Plane.level(self.cfg.table_z)


ST = AppState()
app = FastAPI(title="Domino assembly")


def _bad(msg: str, code: int = 400):
    raise HTTPException(status_code=code, detail=msg)


def _real_speed(data: dict, default: float) -> float:
    try:
        speed = float(data.get("speed", default))
    except (TypeError, ValueError):
        _bad("robot speed must be a finite number")
    if not np.isfinite(speed):
        _bad("robot speed must be a finite number")
    return float(np.clip(speed, 0.05, ST.cfg["real"]["max_speed"]))


def _native(o):
    """numpy -> plain Python (for json files)."""
    if isinstance(o, dict):
        return {str(k): _native(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_native(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _rlog(msg: str):
    """Log line of a real-robot action that is not a job (also goes into the session record)."""
    print(msg, flush=True)
    if ST.rec is not None:
        ST.rec.log(msg)


def _sink():
    return ST.rec.log if ST.rec is not None else None


def _structure(data: dict) -> Structure:
    try:
        return Structure.from_json(data)
    except Exception as e:  # noqa: BLE001
        _bad(f"bad structure: {e}")


def _fingerprint(s: Structure, cfg: Config, guarded: bool, routes: list[str]) -> str:
    blocks = [[b.kind or cfg.default_kind, b.orient, b.yaw, b.x, b.y, b.z] for b in s.blocks]
    return json.dumps([blocks, cfg.release_trim_mm, guarded, routes], sort_keys=True)


def _routes(data: dict, cfg: Config) -> list[str]:
    """Permitted pick routes of a request (list or comma-separated names); the configured ones if it names none."""
    chosen = data.get("routes") or cfg["motion"].get("routes") or ROUTES
    if isinstance(chosen, str):
        chosen = [name.strip() for name in chosen.split(",") if name.strip()]
    if not isinstance(chosen, (list, tuple)) or not chosen or any(name not in ROUTES for name in chosen):
        _bad(f"pick routes must be chosen from {', '.join(ROUTES)}")
    return [name for name in ROUTES if name in chosen]


# ============================================================================= design
@app.get("/api/config")
def api_config():
    cfg = ST.cfg
    out = cfg.public()
    out["default_supply_size"] = Config.load(calib=None)["workspace"]["supply"]["size"]
    out["presets"] = [{"id": k, "title": v["title"], "count": len(v["blocks"])} for k, v in Gn.presets(cfg).items()]
    out["block_set_locked"] = bool(os.environ.get("DOMINO_BLOCKS"))
    out["gl"] = os.environ.get("MUJOCO_GL", "")
    out["ros"] = ros_available()
    out["llm"] = bool(ST.llm_key or Gn.llm_available())
    out["robot_name"] = robot_name()
    out["software_revision"] = SOFTWARE_REVISION
    out["connected"] = ST.robot is not None
    return out


@app.post("/api/blockset")
def api_blockset(data: dict = Body(...)):
    """Switch between the thin and the thick blocks (stored in config/local.yaml)."""
    if ST.jobs.busy():
        _bad(f"'{ST.jobs.current.title}' is running - wait or press Stop", 409)
    name = data.get("name")
    if name not in (*ST.cfg.d["block_sets"], "mixed"):
        _bad("unknown block set")
    if os.environ.get("DOMINO_BLOCKS"):
        _bad("the block set is fixed by the environment variable DOMINO_BLOCKS")
    import yaml
    from .config import CONFIG_DIR
    f = CONFIG_DIR / "local.yaml"
    loc = (yaml.safe_load(f.read_text()) or {}) if f.exists() else {}
    loc["block_set"] = name
    f.write_text(yaml.safe_dump(loc, sort_keys=False))
    ST.reload()
    ST.scan = None
    ST.last_sim_ok = None
    _rlog(f"[blocks] now using the '{name}' blocks {(ST.cfg.dims * 1000).round(1).tolist()} mm, at most {ST.cfg['block']['max_count']}")
    return api_config()


@app.get("/api/preset/{name}")
def api_preset(name: str):
    if name not in Gn.PRESETS:
        _bad("unknown preset", 404)
    return Gn.preset(name, ST.cfg).to_json()


@app.post("/api/validate")
def api_validate(data: dict = Body(...)):
    s = _structure(data.get("structure", data))
    with ST.lock:
        return Gn.check(s, ST.cfg, ST.gw, physics=bool(data.get("physics", True)))


@app.post("/api/random")
def api_random(data: dict = Body(default={})):
    with ST.lock:
        s = Gn.random_structure(ST.cfg, data.get("n"), data.get("seed"), ST.gw)
        return {"structure": s.to_json(), "check": Gn.check(s, ST.cfg, ST.gw)}


@app.post("/api/agent")
def api_agent(data: dict = Body(...)):
    key = (data.get("api_key") or "").strip() or ST.llm_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        _bad("No OpenAI API key. Paste one in the box (kept in memory only) or start the server with OPENAI_API_KEY set.")
    ST.llm_key = key
    log: list[str] = []
    try:
        gw = GripperWorld(ST.cfg, max(12, sum(ST.cfg.inventory.values())))              # own collision world: the LLM call is slow, do not hold the lock
        s, info = Gn.llm_structure(ST.cfg, data.get("prompt", ""), api_key=key, model=data.get("model") or None,
                                   gw=gw, log=log.append)
    except Exception as e:  # noqa: BLE001
        return JSONResponse({"ok": False, "error": str(e), "log": log})
    with ST.lock:
        return {"ok": True, "structure": s.to_json(), "check": Gn.check(s, ST.cfg, ST.gw), "info": info, "log": log}


# ============================================================================= jobs
@app.get("/api/job")
def api_job(since: int = 0):
    j = ST.jobs.current
    if j is None:
        return {"state": "idle"}
    return j.snapshot(since)


@app.post("/api/job/answer")
def api_job_answer(data: dict = Body(...)):
    """The operator's answer to the question the running job is waiting on."""
    j = ST.jobs.current
    if j is None or not j.answer(str(data.get("id", "")), str(data.get("choice", ""))):
        _bad("that question is no longer open", 409)
    return {"ok": True}


@app.post("/api/stop")
def api_stop():
    ST.jobs.stop()
    if ST.robot is not None:
        ST.robot.stop_event.set()
        try:
            ST.robot.req("stop", timeout=2.0)
        except Exception:  # noqa: BLE001
            pass
    return {"ok": True}


def _progress_hook(job: Job, feed: LiveFeed | None = None):
    def on_event(e: dict):
        t = e.get("type")
        if t == "plan":
            job.set(steps=[dict(s, state="pending") for s in e["steps"]])
        elif t == "step":
            steps = job.progress.get("steps", [])
            if e["index"] < len(steps):
                steps[e["index"]]["state"] = e["state"]
                if e.get("info"):
                    steps[e["index"]]["info"] = {k: v for k, v in e["info"].items() if k != "verify"}
            job.set(steps=steps, current=e["index"], phase="")
        elif t == "phase":
            job.set(phase=e["phase"])
        elif t == "camera_view_time":
            views = dict(job.progress.get("camera_views", {}))
            prior = views.get(e["label"], {"attempts": 0, "wall_s": 0.0})
            views[e["label"]] = {"attempts": prior["attempts"] + 1, "wall_s": prior["wall_s"] + e["wall_s"]}
            job.set(camera_views=views)
            if job.kind in ("real", "scan", "marker") and ST.rec is not None:
                ST.rec.note("camera_view_time", job=job.id, **{k: v for k, v in e.items() if k != "type"})
        elif t == "trajectory_time":
            if job.kind in ("real", "scan", "marker", "calib") and ST.rec is not None:
                ST.rec.note("trajectory_time", job=job.id, **{k: v for k, v in e.items() if k != "type"})
        elif t == "build_marker":
            check = _native(e["check"])
            job.set(build_marker=check)
            if job.kind in ("real", "scan"):
                ST.last_marker_check = check
                if ST.rec is not None:
                    ST.rec.note("build_marker", job=job.id, **check)
        elif t == "stage":
            job.set(stage=e["stage"])
        elif t == "inventory":
            job.set(inventory=e["inventory"])
            if job.kind in ("scan", "real") and ST.rec is not None:
                ST.rec.note("inventory", job=job.id, **e["inventory"])
        elif t == "placement_check":
            check = _native({k: e[k] for k in ("block", "decision", "views")})
            job.set(placement_check=check)
            if job.kind == "real" and ST.rec is not None:
                ST.rec.note("placement_check", job=job.id, **check)
        elif t == "release_height":
            check = {k: e[k] for k in ("planned_z_mm", "expected_open_z_mm", "measured_z_mm", "contact_z_mm")}
            check["release_site"] = e.get("release_site")
            job.set(release_height=check)
            if job.kind == "real" and ST.rec is not None:
                ST.rec.note("release_height", job=job.id, **check)
        elif t == "detect":
            job.set(detections=e.get("detections", []), warnings=e.get("warnings", []))
            if feed is not None and e.get("image") is not None:
                feed.push_rgb(e["image"])
    return on_event


# ============================================================================= simulation
@app.post("/api/sim/start")
def api_sim_start(data: dict = Body(...)):
    s = _structure(data["structure"])
    source = data.get("source", "random")
    with ST.lock:
        cfg = ST.cfg
        scan = ST.scan if source == "scan" else None
        expected_scan = data.get("scan_job")
        if source == "scan" and expected_scan is not None and (scan or {}).get("job") != expected_scan:
            _bad("The Step 7 scan changed. Review the latest snapshot before starting the simulation.", 409)
        verdict = Gn.check(s, cfg, ST.gw)
    if not verdict["ok"]:
        _bad(verdict["errors"][0]["msg"])
    if source == "scan" and scan is None:
        _bad("scan the work areas before starting a simulation with scanned blocks")
    if scan and scan.get("unconfirmed_existing"):
        blocks = ", ".join(f"#{i}" for i in scan["unconfirmed_existing"])
        ST.last_sim_ok = None
        _bad(f"The scan found occupied build targets with unconfirmed poses ({blocks}). "
             "Inspect those layers and scan again to simulate their measured arrangement.", 409)
    speed = float(data.get("speed", cfg["motion"]["speed"]))
    target_kinds = [b.kind or cfg.default_kind for b in s.blocks]
    if scan is None:
        seed = int(data.get("seed", cfg["sim"]["supply_seed"]))
        n_supply = int(data.get("blocks", sum(cfg.inventory.values())))
        stock_pose = data.get("stock_pose", "upright")
        try:
            if stock_pose == "design":
                # every block already rests as in the structure, in rows, with one spare of each sort
                stock = simsetup.design_stock(cfg, s.blocks)
                kinds, orients, n_supply = [k for k, _ in stock], [o for _, o in stock], len(stock)
            else:
                kinds = simsetup.supply_kinds(cfg, n_supply, seed, target_kinds)
                orients = simsetup.supply_orients(n_supply, seed, stock_pose)
        except ValueError as e:
            _bad(str(e))
        stock_source = {"source": "random", "seed": seed, "count": n_supply, "starting_poses": stock_pose}
    else:
        kinds = scan["kinds"]
        stock_source = {"source": "scan", "scan_job": scan.get("job"),
                        "scanned_at": scan.get("time"), "count": len(kinds)}
    guard = cfg["motion"]["guarded_place"] if data.get("guard") is None else bool(data["guard"])
    routes = _routes(data, cfg)
    record_video = bool(data.get("record_video", True))
    fp = _fingerprint(s, cfg, guard, routes)

    def run(job: Job):
        ST.last_sim_ok = None
        job.set(stock_source=stock_source)
        run_dir = RUNS_DIR / job.id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "structure.json").write_text(json.dumps(s.to_json(), indent=1))
        from . import corner_marker as M
        reference = cfg["workspace"].get("corner_marker")
        plane = scan["plane"] if scan else None
        if reference and scan is None:
            # The stored marker and build area were observed on this surface. Put
            # generated stock and the simulated print on the same physical plane.
            plane = pc.Plane.from_frame(np.asarray(reference["T_base_build"]))
        if scan is not None:
            supply = [np.array(T) for T in scan["poses"]]
            job.log(f"digital twin: {len(supply)} blocks at the poses scanned on the real table")
            unknown = (scan.get("inventory") or {}).get("unidentified_supply_regions", 0)
            if unknown:
                job.log(f"  twin includes confirmed blocks only; real planning also avoids {unknown} unidentified supply regions")
        elif stock_pose == "design":
            supply = simsetup.design_supply(cfg, list(zip(kinds, orients)), seed, plane=plane)
            job.log("supply laid out as the design needs it: "
                    + ", ".join(f"{orients.count(o)} {o}" for o in g.ORIENTS if orients.count(o)))
        else:
            supply = simsetup.random_supply(cfg, n_supply, seed, kinds=kinds, orients=orients, plane=plane)
            job.log(f"supply (seed {seed}): " + ", ".join(f"{orients.count(o)} {o}" for o in g.ORIENTS))
        target_frame = simsetup.true_build_frame(cfg, plane)
        corner_tag = None
        sim_cfg = cfg
        if reference:
            # The twin puts the print and every block on one modelled support plane.
            # Use that height/normal for its reference and target. Preserve the real
            # registration and any observed planar change when rendering the print.
            support = plane if plane is not None else pc.Plane.level(cfg.table_z)
            sim_reference = M.reference_on_plane(reference, support)
            sim_cfg = cfg.copy({"workspace": {"corner_marker": sim_reference}})
            corner_tag = M.tag_from_reference(sim_reference)
            if scan and "build_frame" in scan:
                target_frame = M.frame_on_plane(np.array(scan["build_frame"]), support)
                corner_tag = M.tag_from_reference(sim_reference, build_frame=target_frame) if scan["marker_visible"] else None
        if scan is not None and ST.rec is not None:
            ST.rec.note("twin_input", job=job.id, source_scan_job=scan.get("job"),
                        poses=[T.tolist() for T in supply], kinds=kinds,
                        plane={"n": plane.n.tolist(), "d": float(plane.d)} if plane is not None else None,
                        build_frame=target_frame.tolist(), marker_visible=corner_tag is not None,
                        speed=speed, guarded=guard, verify=bool(data.get("verify", True)))
        ST.sim_feed.clear()
        if not S.gl_available():
            job.log("no OpenGL backend: running the physics without video / simulated camera is impossible")
            raise RuntimeError("MuJoCo could not create an offscreen OpenGL context (tried egl, glfw, osmesa)")
        video = VideoSink(run_dir / "rollout.mp4", cfg["sim"]["video_fps"], feed=ST.sim_feed) if record_video else None
        sim = SimRobot(cfg, supply, video=video, block_kinds=kinds, table_plane=plane,
                       corner_tag=corner_tag)
        sim.stop_event = job.stop_event
        image = None
        try:
            renderer = sim.gl_renderer_name()
            job.log(f"OpenGL renderer: {renderer or 'unavailable'} · "
                    f"{'recording rollout video' if record_video else 'wrist detections and final build photo'}")
            if scan is not None and ST.rec is not None:
                ST.rec.note("twin_rendering", job=job.id, gl_renderer=renderer, record_video=record_video)
            ex = Executor(sim_cfg, sim, log=job.log, on_event=_progress_hook(job, None if video else ST.sim_feed))
            _show_supply_summary(sim, job, kinds, supply, scan)
            ex.set_speed(speed)
            ex.mo = dict(ex.mo, guarded_place=guard, routes=routes)
            ex.verify_each = bool(data.get("verify", True))
            rep = ex.run(s)
            targets = A.target_poses(s, cfg, target_frame)
            if not job.stop_event.is_set():
                sim.wait(0.6)
            errs = simsetup.placement_errors(targets, sim.block_poses(), target_kinds, kinds,
                                             placed_targets=ex.slot_of.keys() - ex.unconfirmed_existing.keys())
            if video is None and not job.stop_event.is_set():
                try:
                    rgb = sim.render_build()
                    if not cv2.imwrite(str(run_dir / "final.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                        raise OSError("could not write final.jpg")
                    image = f"/runs/{job.id}/final.jpg"
                except Exception as exc:  # only the optional display photo, after wrist and ground-truth checks
                    job.log(f"Final build photo unavailable: {exc}")
        finally:
            sim.close()
        ok = bool(rep.ok and all(e["ok"] for e in errs))
        if rep.ok and not ok:
            bad = [e["block"] for e in errs if not e["ok"]]
            rep.error = f"blocks {bad} did not end up at their target pose in the physics simulation"
        elif scan is not None and rep.inventory and not rep.steps and not job.stop_event.is_set():
            shortages = [kind for kind, stock in rep.inventory["by_kind"].items()
                         if stock["available"] < stock["needed"]]
            if shortages:
                scanned, required = Counter(kinds), Counter(target_kinds)
                detail = ", ".join(f"{kind} {scanned[kind]} in the snapshot / {required[kind]} in this design"
                                   for kind in shortages)
                if any(scanned[kind] < required[kind] for kind in shortages):
                    rep.error = (f"Step 7 snapshot is short for this design ({detail}). "
                                 "Scan the table with this design selected so missing stock gets another view. "
                                 "To test the design with generated stock, clear the digital twin checkbox.")
                else:
                    rep.error += f" The Step 7 snapshot has enough material ({detail}), but the simulated wrist did not confirm enough usable blocks."
                job.log(rep.error)
        job.result = {"ok": ok, "report": rep.to_json(), "placement": errs,
                      "video": f"/runs/{job.id}/rollout.mp4" if video and video.frames else None, "image": image,
                      "gl_renderer": renderer, "record_video": record_video,
                      "twin": scan is not None, "stock_source": stock_source,
                      "release_trim_mm": cfg.release_trim_mm, "guarded": guard}
        (run_dir / "result.json").write_text(json.dumps(job.result, indent=1, default=float))
        if ok:
            if cfg is ST.cfg:
                ST.last_sim_ok = fp
            job.log(f"simulation OK: {len(s.blocks)} blocks, robot time {rep.robot_time:.0f} s, "
                    f"max placement error {max(e['pos_mm'] for e in errs):.1f} mm")
        else:
            job.state = "stopped" if job.stop_event.is_set() else "failed"
            job.error = rep.error

    try:
        with ST.lock:
            if cfg is not ST.cfg:
                _bad("The station configuration changed. Review the simulation settings and try again.", 409)
            if scan is not None and scan is not ST.scan:
                _bad("The Step 7 scan changed. Review the latest snapshot before starting the simulation.", 409)
            job = ST.jobs.start("sim", run, "simulation rollout", sink=_sink())
    except RuntimeError as e:
        _bad(str(e), 409)
    return {"job": job.id}


def _mjpeg(feed: LiveFeed):
    async def gen():
        n = -1
        idle = 0
        while True:
            # A disconnected preview must release its request even while the
            # camera is idle. A synchronous iterator holds an API worker until it yields.
            n2, jpg = await asyncio.to_thread(feed.wait_next, n, 1.0)
            if n2 == n or jpg is None:
                idle += 1
                if idle > 900:                 # ~15 min without a new frame: let the client reconnect
                    return
                continue
            idle, n = 0, n2
            yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n"
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/stream/sim")
def api_stream_sim():
    return _mjpeg(ST.sim_feed)


@app.get("/api/stream/camera")
def api_stream_camera():
    return _mjpeg(ST.cam_feed)


# ============================================================================= real robot
def _robot() -> RosRobot:
    if ST.robot is None:
        _bad("not connected to the robot - press Connect first", 409)
    return ST.robot


def _idle():
    if ST.jobs.busy():
        _bad(f"'{ST.jobs.current.title}' is running - wait or press Stop", 409)


FK_LIMIT_MM = 6.0


def _executor(log=print, on_event=None) -> Executor:
    r = _robot()
    refused = ST.fk_err_mm is not None and ST.fk_err_mm > FK_LIMIT_MM
    if (refused or (ST.fk_err_mm is None and time.monotonic() - ST.fk_checked > 10.0)) and hasattr(r, "fk_check"):
        # Connect usually comes before the bridge has TF. Measure before the first motion instead.
        # A reading above the limit is measured again at every attempt (the arm may have been moving, TF and
        # joint states are sampled at different instants); only a new reading replaces it.
        ST.fk_checked = time.monotonic()
        try:
            from .kinematics import UR
            d = r.fk_check(UR.from_config(ST.cfg))
        except Exception:  # noqa: BLE001
            d = None
        if d is not None or not refused:
            ST.fk_err_mm = None if d is None else d * 1000
        (_rlog if log is print else log)("kinematics check (model vs. the robot's TF): "
            + ("not available - TF did not answer" if d is None else f"{d * 1000:.1f} mm"))
    if ST.fk_err_mm is not None and ST.fk_err_mm > FK_LIMIT_MM:
        _bad(f"refusing to move: our kinematic model disagrees with the robot's TF by {ST.fk_err_mm:.1f} mm "
             f"(base_link -> wrist_3_link). The arm has to stand still for this check - try again. "
             f"If it repeats, check `robot.dh` in config/default.yaml.", 409)
    r.stop_event.clear()
    ex = Executor(ST.cfg, r, log=log, on_event=on_event)
    ex.set_speed(min(ST.cfg["motion"]["speed"], ST.cfg["real"]["max_speed"]))
    if ST.cfg["workspace"].get("observe_q") is None:
        # no observe pose saved yet: plan around wherever the arm is right now
        ex.world.set_seed(r.get_q())
    return ex


def _preview_loop():
    """Wrist camera -> overlays -> MJPEG feed (also during jobs; the bridge serves several clients)."""
    last_tag = 0.0
    while not ST.preview_stop.is_set():
        r = ST.robot
        if r is None:
            time.sleep(0.3)
            continue
        try:
            f = r.preview()
        except Exception:  # noqa: BLE001
            time.sleep(0.5)
            continue
        img = f.color
        if r.debug_image is not None and time.time() < r.debug_until:
            img = r.debug_image.copy()
        else:
            img = img.copy()
            cfg = ST.cfg
            try:
                Tbc = UR.from_config(cfg).fk_flange(f.q) @ cfg.T_flange_cam
                done = cfg.d.get("_calibration", {}).get("done", {})
                if "handeye" in done:
                    plane = ST.table_plane()
                    for poly, name, color in ((cfg.build_polygon(), "build", (120, 255, 140)),
                                              (cfg.supply_polygon(), "supply", (90, 170, 255))):
                        heights = np.array([plane.z_at(p) for p in poly])
                        pc.draw_polygon(img, poly, heights, Tbc, f.K, color, 2, name)
            except Exception:  # noqa: BLE001
                pass
            if time.time() - last_tag > 0.7:
                last_tag = time.time()
                try:
                    current = ST.jobs.current
                    if current and current.state == "running" and current.kind in ("scan", "sim", "real"):
                        ref = cfg["workspace"].get("corner_marker")
                        tags = C.find_tags(f.color, [ref["dictionary"]]) if ref else []
                        ST.tag_cache = next((t for t in tags if t["id"] == ref["marker_id"]), None)
                    else:
                        tags = C.find_tags(f.color, [ST.tag_cache["dict"]] if ST.tag_cache else None)
                        ST.tag_cache = tags[0] if tags else None
                except Exception:  # noqa: BLE001
                    ST.tag_cache = None
            if ST.tag_cache is not None:
                img = C.draw_tag(img, ST.tag_cache)
        if r.label:
            put_label(img, r.label, (10, 24), 0.6)
            if r.sub:
                put_label(img, r.sub, (10, 46), 0.45, (225, 232, 240))
        if max(img.shape[:2]) > 960:
            sc = 960.0 / max(img.shape[:2])
            img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        ST.cam_feed.push_rgb(img, 75)
        time.sleep(0.12)


def _status() -> dict:
    cfg = ST.cfg
    scan = ST.scan
    out = {"connected": ST.robot is not None, "ros": ros_available(), "robot_name": robot_name(),
           "last_marker_check": ST.last_marker_check,
           "calibration": Config.calibration_status(robot_name()), "workspace": cfg["workspace"],
           "gripper": cfg["gripper"], "scan_error": ST.scan_error, "scan": None if scan is None else
           {"job": scan.get("job"), "time": scan["time"], "count": len(scan["detections"]),
            "age": time.time() - scan["time"], "detections": scan["detections"],
            "counts": None if scan.get("unconfirmed_existing") else dict(Counter(scan["kinds"])),
            "inventory": scan.get("inventory")},
           "sim_ok": ST.last_sim_ok is not None, "max_speed": cfg["real"]["max_speed"],
           "depth_fit": cfg.depth_fit, "touch_ready": ST.touch_ref is not None, "force": False,
           "release_trim_mm": cfg.release_trim_mm, "release_hold": getattr(ST.robot, "release_hold", None),
           "session": None if ST.rec is None else ST.rec.root.name}
    r = ST.robot
    if r is not None:
        try:
            out["bridge"] = r.status()
            age = out["bridge"].get("wrench_age")
            out["force"] = age is not None and age < 1.0
            out["gripper_closed"] = None if out["bridge"].get("gripper_uncertain") else r.gripper_closed
            out["q"] = [float(v) for v in r.get_q()] if out["bridge"].get("joint_age") is not None else None
        except Exception as e:  # noqa: BLE001
            out["bridge"] = {"ok": False, "error": str(e)}
    return out


@app.get("/api/real/status")
def api_real_status():
    return _status()


@app.post("/api/real/release-trim")
def api_release_trim(data: dict = Body(...)):
    """Save signed station-specific release adjustments without invalidating measured stock."""
    try:
        values = {surface: checked_release_trim_mm(surface, data.get(surface)) for surface in RELEASE_TRIM_LIMIT_MM}
    except ValueError as e:
        _bad(str(e))
    with ST.lock:
        _idle()
        changed = values != ST.cfg.release_trim_mm
        if changed:
            motion = {f"release_trim_{surface}": mm / 1000 for surface, mm in values.items()}
            Config.write_calibration(robot_name(), {"motion": motion})
            ST.reload(keep_scan=True)
            _rlog(f"[placement] release adjustment: table {values['table']:+g} mm, stack {values['stack']:+g} mm")
    return {"release_trim_mm": values, "changed": changed}


@app.post("/api/real/connect")
def api_real_connect():
    _idle()
    try:
        ST.bridge.ensure(log=print)
    except RobotError as e:
        _bad(str(e), 503)
    hold = (getattr(ST.robot, "release_hold", None) or
            Config.read_calibration(robot_name()).get("info", {}).get("release_hold"))
    was_closed = ST.robot.gripper_closed if ST.robot is not None else (None if hold else False)
    ST.robot = RosRobot(ST.cfg, ST.bridge.port)
    ST.robot.gripper_closed = was_closed               # a reconnect does not change what the gripper is doing
    ST.robot.release_hold = hold
    ST.robot.depth_fit = ST.cfg.depth_fit
    if ST.rec is None:
        ST.rec = Recorder()
    ST.robot.rec = ST.rec
    if ST.preview_thread is None or not ST.preview_thread.is_alive():
        ST.preview_stop.clear()
        ST.preview_thread = threading.Thread(target=_preview_loop, name="preview", daemon=True)
        ST.preview_thread.start()
    out = _status()
    if out.get("bridge", {}).get("gripper_uncertain"):
        ST.robot.gripper_closed = None
    try:
        from .kinematics import UR
        d = ST.robot.fk_check(UR.from_config(ST.cfg))
        out["fk_check_mm"] = ST.fk_err_mm = None if d is None else d * 1000
    except Exception:  # noqa: BLE001
        out["fk_check_mm"] = ST.fk_err_mm = None
    ST.fk_checked = 0.0                     # no reading yet: the first motion asks again
    try:
        fb = ST.robot.holding()
    except Exception:  # noqa: BLE001
        fb = None
    out["gripper_feedback"] = fb is not None
    # A restarted server believes the jaws are open. The Hand-E reports where its fingers are (about 0 open,
    # ~130 on a block, 230-255 closed on nothing): trust it, so the first pick never lowers closed fingers onto a block.
    pos = ST.robot._gripper_get("POS") if fb is not None else None
    if pos is not None and isinstance(ST.robot.gripper_closed, bool) and not ST.robot.release_hold:
        measured = pos > 50
        if measured != ST.robot.gripper_closed:
            _rlog(f"[connect] the gripper reports position {pos}/255: it is {'closed' if measured else 'open'}, not "
                  f"{'closed' if ST.robot.gripper_closed else 'open'} as remembered - using the gripper's reading")
            ST.robot.gripper_closed = measured
            out["gripper_closed"] = measured
            if measured and pos < int(ST.cfg["real"].get("gripper_empty_pos", 240)):
                # Something is between the jaws: never let a scan or a build open them over the table.
                ST.robot.release_hold = out["release_hold"] = (
                    "The gripper reports a block between its fingers. Support or remove it, then open the "
                    "gripper in Step 3 before scanning or executing.")
    _rlog(f"[connect] robot '{robot_name()}', FK vs TF {out['fk_check_mm']} mm, gripper feedback "
          f"{'available' if fb is not None else 'not available (the camera check after every placement is used)'}, "
          f"bridge {json.dumps(out.get('bridge'), default=str)}")
    ST.rec.note("connect", robot=robot_name(), fk_check_mm=out["fk_check_mm"], bridge=out.get("bridge"),
                calibration=out.get("calibration"), q=out.get("q"))
    return out


@app.post("/api/real/gripper")
def api_real_gripper(data: dict = Body(...)):
    r = _robot()
    previous_hold = r.release_hold
    act = data.get("action")
    try:
        if act == "toggle":
            _idle()
            r.stop_event.clear()
            r.toggle_gripper()
        elif act == "set":                     # only tell the software what the gripper currently is
            _idle()
            if not isinstance(data.get("closed"), bool):
                _bad("select the observed gripper state: open or closed")
            r.confirm_gripper_state(data["closed"])
        elif act == "geometry":
            _idle()
            patch = {}
            for k in ("open_width", "closed_width", "finger_thickness", "finger_width", "finger_length", "body_length"):
                if data.get(k + "_mm") is not None:
                    patch[k] = float(data[k + "_mm"]) / 1000.0
            if "closing_axis_deg" in data:
                patch["closing_axis_deg"] = float(data["closing_axis_deg"])
            if patch.get("open_width", 1) < ST.cfg.dims[1] + 0.006:
                _bad("the open width must be larger than the 25 mm block width plus clearance")
            update = {"gripper": patch}
            if any(k in patch and not np.isclose(patch[k], ST.cfg["gripper"][k]) for k in ("finger_length", "body_length")):
                Config.unset_done(robot_name(), ["touch"])
                Config.write_calibration(robot_name(), {}, info={"touch": {"trim_mm": None}})   # never carried over
                ST.touch_ref = None
                patch["tcp_z_trim"] = 0.0
                update["motion"] = {f"release_trim_{site}": 0.0 for site in RELEASE_TRIM_LIMIT_MM}
                _rlog("[gripper] fingertip length changed; repeat Step 5 fingertip touch-off before building")
            Config.write_calibration(robot_name(), update, step="gripper")
            ST.reload()
        elif act == "direction":
            # No motion: the user looks at the gripper (pointing down, e.g. at the observe pose) and says how
            # the two fingers sit relative to the line gripper -> robot base.
            _idle()
            ans = data.get("answer")
            if ans not in ("radial", "tangential"):
                _bad("answer must be 'radial' (one finger nearer the base) or 'tangential' (side by side)")
            from .kinematics import UR
            q = r.get_q()
            T = UR.from_config(ST.cfg).fk_flange(q)
            if T[2, 2] > -0.85:
                _bad("the gripper has to point (roughly) straight down for this question - "
                     "run `ros2 run ur7e_utils tuck` or press 'Go to observe pose' first")
            rad = T[:2, 3] / max(np.linalg.norm(T[:2, 3]), 1e-6)
            cands = []
            for a in (0.0, 90.0):
                c = T[:3, :3] @ np.array([-np.sin(np.radians(a)), np.cos(np.radians(a)), 0.0])
                al = abs(float(c[:2] @ rad)) / max(float(np.linalg.norm(c[:2])), 1e-6)     # 1 radial ... 0 tangential
                cands.append((al if ans == "radial" else 1.0 - al, a, al))
            score, a, al = max(cands)
            off = float(np.degrees(np.arccos(np.clip(al, 0, 1))))                 # closing axis vs. the radial line
            if min(off, 90.0 - off) > 30.0:
                _bad(f"the wrist is turned about {min(off, 90 - off):.0f} deg away from the line gripper -> base, so "
                     f"neither answer fits. Bring the arm to the tuck / observe pose, or use the motion test below.")
            Config.write_calibration(robot_name(), {"gripper": {"closing_axis_deg": a}}, step="gripper_axis",
                                     info={"gripper_axis": {"answer": ans, "closing_axis_deg": a, "q": [float(v) for v in q]}})
            ST.reload()
            _rlog(f"[gripper] finger direction '{ans}' -> closing axis {a:.0f} deg in the flange frame "
                  f"({'flange y' if a == 0 else 'flange x'})")
        elif act == "rotate90":
            a = (ST.cfg["gripper"]["closing_axis_deg"] + 90.0) % 180.0
            Config.write_calibration(robot_name(), {"gripper": {"closing_axis_deg": a}}, step="gripper_axis")
            ST.reload()
        elif act == "axis_ok":
            Config.write_calibration(robot_name(), {}, step="gripper_axis")
            ST.reload()
        elif act == "align":
            _idle()
            ex = _executor()
            q = ex.q()
            T = ex.world.fk(q)
            rad = T[:2, 3] / max(np.linalg.norm(T[:2, 3]), 1e-6)
            y_t = np.array([rad[0], rad[1], 0.0])
            z_t = np.array([0, 0, -1.0])
            Tt = g.make_T(np.column_stack([np.cross(y_t, z_t), y_t, z_t]), T[:3, 3])
            cands = [Tt, Tt @ g.make_T(g.rot_z(np.pi))]
            qs = [s for Tc in cands for s in ex.world.ik(Tc, seed=q)[:1]]
            if not qs:
                _bad("cannot turn the wrist here - move the arm to the observe pose first")
            ex.move_joint(min(qs, key=lambda s: np.abs(s - q).max()), "align test", clearance=0.01)
        else:
            _bad("unknown gripper action")
    except (RobotError, P.PlanError, TaskError) as e:
        _bad(str(e), 500)
    except Stopped:
        _bad("stopped", 409)
    if previous_hold and not r.release_hold:
        Config.write_calibration(robot_name(), {}, info={"release_hold": None})
    return _status()


JOG_MAX_MM = 50.0          # longest single jog step
JOG_MAX_DEG = 15.0         # largest single turn of the view
JOG_FLOOR = 0.12           # fingertips stay this far above the table: stock is unknown before the first scan


def _view_axes(T_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Horizontal directions that move the live image: (forward = towards the top of the image, right)."""
    forward = np.r_[-T_cam[:2, 1], 0.0]
    if np.linalg.norm(forward) < 0.5:
        # The camera looks sideways (image up is nearly vertical): step along the viewing direction instead.
        forward = np.r_[T_cam[:2, 2], 0.0]
    forward /= max(np.linalg.norm(forward), 1e-9)
    return forward, np.cross(forward, [0.0, 0.0, 1.0])


def _view_report(ex: Executor) -> dict:
    T_cam = ex.T_base_cam(ex.q())
    tilt = float(np.degrees(np.arccos(np.clip(-T_cam[2, 2], -1.0, 1.0))))
    return {"camera_height_mm": float((T_cam[2, 3] - ex.z_table(T_cam[:2, 3])) * 1000), "camera_tilt_deg": tilt,
            "camera_xy_mm": (T_cam[:2, 3] * 1000).tolist()}


def _observe_jog(ex: Executor, data: dict) -> None:
    """Move the camera by one small step relative to the live image. The gripper keeps its orientation
    apart from an optional turn about the vertical axis through the camera, so the view rotates in place."""
    q = ex.q()
    T, T_cam = ex.world.fk(q), ex.T_base_cam(q)
    forward, right = _view_axes(T_cam)

    def step(key, limit):
        value = float(data.get(key) or 0.0)
        if not np.isfinite(value):
            _bad(f"invalid {key}")
        return float(np.clip(value, -limit, limit))

    shift = (step("forward_mm", JOG_MAX_MM) * forward + step("right_mm", JOG_MAX_MM) * right
             + step("up_mm", JOG_MAX_MM) * np.array([0.0, 0.0, 1.0])) / 1000.0
    yaw = np.radians(step("yaw_deg", JOG_MAX_DEG))
    if not np.any(shift) and not yaw:
        _bad("nothing to move")
    goal = T.copy()
    goal[:3, 3] += shift
    if yaw:
        turn, pivot = g.rot_z(yaw), T_cam[:3, 3] + shift
        goal[:3, :3] = turn @ goal[:3, :3]
        goal[:3, 3] = pivot + turn @ (goal[:3, 3] - pivot)
    floor = ex.z_table(goal[:2, 3]) + JOG_FLOOR
    if goal[2, 3] < floor and goal[2, 3] < T[2, 3] - 1e-4:
        _bad(f"the fingertips would come within {JOG_FLOOR * 100:.0f} cm of the table - move up instead "
             f"(blocks on the table are unknown before the first scan)")
    path = P.plan_cartesian(ex.world, q, goal, **ex._kw(clearance=ex.mo["clearance"]))
    ex.run_actions([Action("traj", ex._traj(path, fine=True, label="jog the observe view"))])


def _point_camera_down(ex: Executor) -> None:
    """Turn the camera to look straight down from where it is now (e.g. after `tuck` faces it at a wall)."""
    q = ex.q()
    T_cam = ex.T_base_cam(q)
    heading = float(np.arctan2(T_cam[1, 0], T_cam[0, 0]))       # keep the image's sideways direction
    height = float(np.clip(T_cam[2, 3] - ex.z_table(T_cam[:2, 3]), 0.30, ex.cfg["workspace"]["observe_height"]))
    goal, _ = ex.look_q(T_cam[:2, 3], height, long_axis=heading, seed=q)
    if np.abs(goal - q).max() > 2.6:
        _bad("pointing the camera down here needs a very large joint motion - bring the arm closer with "
             "`ros2 run ur7e_utils tuck` first")
    ex.move_joint(goal, "point the camera down", clearance=ex.mo["clearance"])


@app.post("/api/real/observe")
def api_real_observe(data: dict = Body(...)):
    r = _robot()
    act = data.get("action")
    if act in ("jog", "point_down"):
        _idle()
        if not ST.jog_lock.acquire(blocking=False):
            _bad("still moving", 409)
        try:
            ex = _executor()
            _observe_jog(ex, data) if act == "jog" else _point_camera_down(ex)
            return {**_status(), "view": _view_report(ex)}
        except (RobotError, P.PlanError, TaskError) as e:
            _bad(str(e), 500)
        except Stopped:
            _bad("stopped", 409)
        finally:
            ST.jog_lock.release()
    try:
        if act == "save":
            q = r.get_q()
            from .kinematics import UR
            T = UR.from_config(ST.cfg).fk(q)
            if T[2, 2] > -0.85:
                _bad("the gripper should point (roughly) straight down at the observe pose - "
                     "run `ros2 run ur7e_utils tuck` or use freedrive, then save again")
            Config.write_calibration(robot_name(), {"workspace": {"observe_q": [float(v) for v in q]},
                                                    "robot": {"seed_q": [float(np.degrees(v)) for v in q]}}, step="observe")
            ST.reload()
        elif act == "goto":
            _idle()
            obs = ST.cfg["workspace"].get("observe_q")
            if obs is None:
                _bad("no observe pose saved yet")
            ex = _executor()
            q = ex.q()
            if np.abs(np.array(obs) - q).max() > 2.6:
                _bad("the arm is very far from the observe pose - bring it closer with `tuck` / freedrive first")
            ex.move_joint(np.array(obs), "to observe pose", clearance=0.01)
        else:
            _bad("unknown observe action")
    except (RobotError, P.PlanError, TaskError) as e:
        _bad(str(e), 500)
    except Stopped:
        _bad("stopped", 409)
    return _status()


@app.post("/api/real/calib/handeye")
def api_calib_handeye(data: dict = Body(default={})):
    _robot()
    size = None
    entered = data.get("tag_size_mm")
    if entered is not None and entered != "":
        try:
            size = float(entered) / 1000.0
        except (TypeError, ValueError):
            _bad("enter a positive black square side in millimetres, or leave it blank")
        if isinstance(entered, bool) or not np.isfinite(size) or size <= 0:
            _bad("enter a positive black square side in millimetres, or leave it blank")
    def run(job: Job):
        previous_marker = ST.cfg["workspace"].get("corner_marker")
        before = Config.read_calibration(robot_name())
        # A failed calibration attempt also clears the Step 5 stamp; the saved trim and the surface it
        # was measured against still belong together (_carry_touch checks that they do).
        previous_touch = before.get("info", {}).get("touch")
        previous_trim = before.get("config", {}).get("gripper", {}).get("tcp_z_trim")
        invalidated = []

        def invalidate():
            # A failed recalibration after a mount change must not authorize a build with the old result.
            # Nothing is discarded before the tag has been identified: a job that never measured
            # (no tag in view, refused or stopped before the first wrist motion) changes nothing.
            if invalidated:
                return
            invalidated.append(True)
            Config.unset_done(robot_name(), ["handeye", "touch", "table"])
            if previous_marker:
                Config.write_calibration(robot_name(), {"workspace": {"corner_marker": None}})
            ST.touch_ref = None
            ST.plane = None
            ST.reload()

        if ST.cfg["workspace"].get("observe_q") is None:
            q = _robot().get_q()
            Config.write_calibration(robot_name(), {"workspace": {"observe_q": [float(v) for v in q]},
                                                    "robot": {"seed_q": [float(np.degrees(v)) for v in q]}}, step="observe")
            ST.reload()
            job.log("no observe pose was saved - using the current pose as the observe pose")
        ex = _executor(job.log, _progress_hook(job))
        ex.bk.stop_event = job.stop_event
        ex.set_speed(min(ST.cfg["real"].get("calib_speed", 0.8), ST.cfg["real"]["max_speed"]))
        res = C.run_handeye(ex, job.log, tag_size=size, progress=lambda **k: (invalidate(), job.set(**k)),
                            exclude_marker=previous_marker)
        invalidate()
        K, X, B = res["K"], res["X"], res["B"]
        dfit = res["depth_fit"]
        # A repeat view can verify the plane. Keep the workspace centred on the starting view.
        plane, Tbc = res["table_plane"], res["workspace_camera"]
        height, width = res["image_shape"]
        patch = {"camera": {"mount": {"matrix": X.tolist()}, "fx": float(K[0, 0]), "fy": float(K[1, 1]),
                            "cx": float(K[0, 2]), "cy": float(K[1, 2]), "width": int(width), "height": int(height),
                            "depth_fit": None if dfit is None else [float(dfit[0]), float(dfit[1])]}}
        o, zax = Tbc[:3, 3], Tbc[:3, 2]
        hit = o + zax * (-(plane.n @ o + plane.d) / (plane.n @ zax))
        ws = {"table_z": float(plane.z_at(hit[:2])), "table_plane": {"n": plane.n.tolist(), "d": float(plane.d)}}
        if "workspace" not in Config.read_calibration(robot_name()).get("done", {}):
            ws.update(C.default_areas(ST.cfg, Tbc, plane))
        z_depth, z_tag = float(plane.z_at(B[:2, 3])), float(B[2, 3])
        patch["workspace"] = ws
        info = {"handeye": {"rms_px": res["rms_px"], "spread_mm": res["spread_mm"], "views": res["views"],
                            "tag": res["tag"], "depth_ratio": res["depth_ratio"], "depth_fit": dfit,
                            "depth_info": res["depth_info"], "lateral": res["lateral"], "camera_xyz_mm": X[:3, 3] * 1000,
                            "median_px": res.get("median_px"), "p90_px": res.get("p90_px")},
                "table": {"z_mm": ws["table_z"] * 1000, "tilt_deg": plane.tilt_deg,
                          "downhill_deg": float(np.degrees(np.arctan2(plane.n[1], plane.n[0]))),
                          "tag_z_mm": z_tag * 1000, "depth_at_tag_mm": z_depth * 1000,
                          "check": res["table_check"]}}
        Config.write_calibration(robot_name(), patch, step=("handeye", "table"), info=_native(info))
        ST.plane = plane
        ST.reload()
        job.log(f"table at marker: depth {z_depth * 1000:.1f} mm, marker geometry {z_tag * 1000:.1f} mm; "
                f"tilt {plane.tilt_deg:.2f} deg")
        touch_carried = _carry_touch(job, previous_touch, previous_trim)
        if not touch_carried:
            job.log("next: 5 - fingertip touch-off (has to be repeated after every camera calibration)")
        job.result = _native({"ok": True, "median_px": res.get("median_px"),
                              "touch_carried": bool(touch_carried),
                              "rms_px": res["rms_px"], "spread_mm": res["spread_mm"], "views": res["views"],
                              "tag": res["tag"], "table_z_mm": ws["table_z"] * 1000, "depth_fit": patch["camera"]["depth_fit"],
                              "depth_ratio": res["depth_ratio"], "lateral": res["lateral"],
                              "table_check": res["table_check"]})

    try:
        job = ST.jobs.start("calib", run, "camera calibration", sink=_sink())
    except RuntimeError as e:
        _bad(str(e), 409)
    return {"job": job.id}


# Different camera results of the same rig move the table at the touch-off point by up to ~10 mm (lab frames of
# 12/6-12/7: 1.8-9.6 mm); the carried trim stays exact there. What it cannot see is a change of the surface itself,
# so the point has to lie in the table plane around it, as it did at the touch-off.
CARRY_TOUCH_LIMIT = 0.015         # beyond this the camera result itself is suspect: touch again
CARRY_TOUCH_STEP = 0.0025         # point vs. the table plane fitted in the same image (touch-offs without a stored step)
CARRY_TOUCH_STEP_CHANGE = 0.002   # the same, compared with the step stored at the touch-off


def _carry_touch(job: Job, touch: dict | None, trim: float | None) -> bool:
    """Keep the fingertip touch-off through a new camera calibration.

    The touch-off ties "where the depth camera puts the table" to "where the fingertips touch it"
    (calibration.touch_prepare). If neither the fingertips nor the surface at the touch-off point changed,
    measuring the same point again with the new calibration and moving the trim by the change gives what a
    new touch-off would. Returns True when Step 5 is done."""
    if not touch or trim is None or touch.get("surface_z_mm") is None or not touch.get("xy"):
        return False
    if touch.get("trim_mm") is None or abs(float(touch["trim_mm"]) / 1000 - float(trim)) > 5e-5:
        # The trim was changed since (a new finger length resets it): that touch-off no longer applies.
        job.log("fingertip touch-off: the saved trim does not belong to the last touch-off; repeat step 5")
        return False
    xy = np.asarray(touch["xy"], float)[:2]
    try:
        ex = _executor(job.log, _progress_hook(job))
        ex.bk.stop_event = job.stop_event
        ex.set_speed(min(ST.cfg["real"].get("calib_speed", 0.8), ST.cfg["real"]["max_speed"]))
        frame, _ = ex.look(xy, ST.cfg["workspace"]["observe_height"], None, "re-measure the touch-off point")
        z_new = C.surface_height(ex, frame, xy)
        step = C.local_step(ex, frame, xy, z_new)
    except Stopped:
        raise
    except Exception as e:  # noqa: BLE001 - the calibration is saved already; this only decides about step 5
        job.log(f"fingertip touch-off: could not measure the last touch-off point again ({e}); repeat step 5")
        return False
    change = z_new - float(touch["surface_z_mm"]) / 1000
    new_trim = float(trim) - change
    old_step = None if touch.get("step_mm") is None else float(touch["step_mm"]) / 1000
    why = None
    if step is None:
        why = "the table around the last touch-off point could not be measured"
    elif old_step is not None and abs(step - old_step) > CARRY_TOUCH_STEP_CHANGE:
        why = (f"the last touch-off point now sits {(step - old_step) * 1000:+.1f} mm differently from the table around "
               f"it than at the touch-off - something was put on it or taken away")
    elif old_step is None and abs(step) > CARRY_TOUCH_STEP:
        why = f"the last touch-off point reads {step * 1000:+.1f} mm off the table around it - something lies on it"
    elif abs(change) > CARRY_TOUCH_LIMIT or not (-0.04 < new_trim < 0.06):
        why = (f"the table at the last touch-off point now reads {change * 1000:+.1f} mm different "
               f"(limit {CARRY_TOUCH_LIMIT * 1000:.0f} mm)")
    if why:
        job.log(f"fingertip touch-off: {why}; repeat step 5")
        return False
    gr = ST.cfg["gripper"]
    nominal = gr["body_length"] + gr["finger_length"]
    Config.write_calibration(robot_name(), {"gripper": {"tcp_z_trim": new_trim}}, step="touch",
                             info={"touch": {"gripper_length_mm": (nominal + new_trim) * 1000, "trim_mm": new_trim * 1000,
                                             "how": "carried over", "surface_z_mm": z_new * 1000, "xy": xy.tolist(),
                                             "previous_trim_mm": float(trim) * 1000, "step_mm": step * 1000}})
    ST.reload()
    job.log(f"fingertip touch-off carried over: the table at the last touch-off point moved {change * 1000:+.1f} mm "
            f"with the new camera calibration, trim {float(trim) * 1000:+.1f} -> {new_trim * 1000:+.1f} mm. "
            "Step 5 is not needed if the fingers and the gripper's mounting were not touched "
            "(otherwise press Auto touch).")
    return True


def _save_touch(ex: Executor, res: dict, how: str) -> dict:
    trim = float(res["trim"])
    if not (-0.04 < trim < 0.06):
        _bad(f"measured gripper length {res['length'] * 1000:.0f} mm looks wrong (expected about "
             f"{res['nominal'] * 1000:.0f} mm) - nothing was saved. Are the fingertips really touching the table?")
    Config.write_calibration(robot_name(), {"gripper": {"tcp_z_trim": trim},
                                            "motion": {f"release_trim_{s}": 0.0 for s in RELEASE_TRIM_LIMIT_MM}}, step="touch",
                             info={"touch": {"gripper_length_mm": res["length"] * 1000, "trim_mm": trim * 1000, "how": how,
                                             "surface_z_mm": ST.touch_ref["z_surf"] * 1000 if ST.touch_ref else None,
                                             "xy": ST.touch_ref["xy"] if ST.touch_ref else None,
                                             "step_mm": (ST.touch_ref["step"] * 1000 if ST.touch_ref
                                                         and ST.touch_ref.get("step") is not None else None)}})
    ST.touch_ref = None
    ST.reload()
    return {"ok": True, "gripper_length_mm": res["length"] * 1000, "trim_mm": trim * 1000}


@app.post("/api/real/calib/touch")
def api_calib_touch(data: dict = Body(...)):
    """Fingertip touch-off.  approach (camera measures the surface, fingertips go ~50 mm above it), then
    either  auto (lower until the wrist force sensor feels the table)  or  jog ... + set."""
    _robot()
    _idle()
    act = data.get("action")
    logs: list[str] = []

    def log(m):
        logs.append(str(m))
        _rlog("[touch] " + str(m))

    if not ST.touch_lock.acquire(blocking=False):
        _bad("a fingertip touch-off action is already running", 409)
    try:
        ex = _executor(log)
        q = ex.q()
        T = ex.world.fk(q)
        free = dict(clearance=-1.0, finger_clearance=-1.0)       # we are deliberately going to touch the table
        if act == "approach" or (act == "auto" and ST.touch_ref is None):
            if "handeye" not in Config.calibration_status(robot_name())["done"]:
                _bad("calibrate the camera first (step 4): the touch-off is measured against the depth image")
            if act == "auto" and not ex.bk.has_force():
                _bad("Auto touch needs fresh wrist force. Check the wrist force topic and try again.", 409)
            ST.touch_ref = None
            ex.bk.set_gripper(True)             # closed fingers touch at one spot, right on the tool axis
            ST.touch_ref = C.touch_prepare(ex, data.get("xy") or T[:2, 3], log)
            if act == "approach":
                return {"ok": True, "log": logs, "force": ex.bk.has_force(),
                        "msg": "The fingertips are about 50 mm above the table. Now press 'Auto touch' "
                               "(or jog down until they just touch and press Set)."}
        if act == "auto":
            res = C.auto_touch(ex, ST.touch_ref["xy"], log, force=float(data.get("force_n", 8.0)), ref=ST.touch_ref)
            out = _save_touch(ex, res, "auto")
            ex.bk.set_gripper(False)
            out["log"] = logs
            return out
        if act == "jog":
            dz = float(np.clip(float(data.get("dz_mm", 0.0)), -10.0, 20.0)) / 1000.0
            Tg = T.copy()
            Tg[2, 3] += dz
            path = P.plan_cartesian(ex.world, q, Tg, step=0.001, **ex._kw(**free))
            ex.run_actions([Action("traj", ex._traj(path, fine=True))])
            return {"ok": True, "tcp_z_mm": float(Tg[2, 3] * 1000)}
        if act == "set":
            if ST.touch_ref is None:
                _bad("press 'Approach' first (the camera measures the table at the touch-off point)")
            res = C.touch_result(ex, ST.touch_ref)
            log(f"touch-off (manual): gripper length {res['length'] * 1000:.1f} mm, trim {res['trim'] * 1000:+.1f} mm")
            out = _save_touch(ex, res, "manual")
            ex = _executor(log)
            q = ex.q()
            Tg = ex.world.fk(q)
            Tg[2, 3] += 0.06
            path = P.plan_cartesian(ex.world, q, Tg, **ex._kw(**free))
            ex.run_actions([Action("traj", ex._traj(path, fine=True))])
            ex.bk.set_gripper(False)
            out["log"] = logs
            return out
        _bad("unknown touch action")
    except (RobotError, P.PlanError, TaskError, C.CalibError) as e:
        _rlog(f"[touch] ERROR: {e}")
        _bad(str(e), 500)
    except Stopped:
        _bad("stopped", 409)
    finally:
        ST.touch_lock.release()


def _workspace_version():
    plane = ST.table_plane()
    state = [robot_name(), ST.cfg["workspace"], ST.cfg.T_flange_cam.tolist(), plane.n.tolist(), plane.d,
             ST.cfg.d.get("_calibration", {}).get("done", {})]
    return hashlib.sha256(json.dumps(state, sort_keys=True, default=float).encode()).hexdigest()


@app.get("/api/real/workspace/editor")
def workspace_editor():
    robot = _robot()
    _idle()
    with ST.lock:
        cfg, plane = ST.cfg, ST.table_plane()
        frame = robot.preview()
        camera = UR.from_config(cfg).fk_flange(frame.q) @ cfg.T_flange_cam
        # Project base X/Y on this measured table into the exact frozen frame being edited.
        n, d = plane.n, plane.d
        if abs(n[2]) < 0.5:
            _bad("table plane is not usable for editing; repeat camera calibration", 409)
        table = np.array([[1, 0, 0], [0, 1, 0], [-n[0]/n[2], -n[1]/n[2], -d/n[2]], [0, 0, 1]])
        H = frame.K @ np.linalg.inv(camera)[:3] @ table
        if np.linalg.cond(H) > 1e9:
            _bad("the table is viewed edge-on; return to the observe pose", 409)
        ok, jpg = cv2.imencode(".jpg", cv2.cvtColor(frame.color, cv2.COLOR_RGB2BGR))
        if not ok:
            _bad("could not capture an editor image", 500)
        return {"image": "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii"),
                "width": frame.color.shape[1], "height": frame.color.shape[0], "projection": H.tolist(),
                "inverse": np.linalg.inv(H).tolist(), "version": _workspace_version(),
                "areas": {k: cfg["workspace"][k] for k in ("build", "supply")},
                "defaults": C.default_areas(cfg, camera, plane)}


@app.post("/api/real/workspace")
def api_real_workspace(data: dict = Body(...)):
    r = _robot()
    with ST.lock:
        _idle()
        if "version" in data and data["version"] != _workspace_version():
            _bad("the saved work areas or calibration changed; reopen the editor", 409)
        return _edit_workspace(r, data)


def _edit_workspace(r, data):
    act = data.get("action")
    cfg = ST.cfg
    ws = {k: dict(cfg["workspace"][k]) for k in ("build", "supply")}
    try:
        ex = _executor()
        if act == "click":
            f = r.preview()
            u, v = float(data["u"]) * f.color.shape[1], float(data["v"]) * f.color.shape[0]
            xy = C.pixel_to_table((u, v), f.q, f.K, ex.T_base_cam(f.q), ST.table_plane())
            tgt = data.get("target", "build")
            if tgt not in ws:
                _bad("select the build or supply area")
            ws[tgt]["center"] = [float(xy[0]), float(xy[1])]
            radial = xy / max(np.linalg.norm(xy), 1e-6)
            if data.get("auto_yaw", False):
                ws[tgt]["yaw_deg"] = float(np.degrees(np.arctan2(radial[0], -radial[1])))
        elif act == "set":
            for k in ("build", "supply"):
                if k in data:
                    ws[k].update({kk: vv for kk, vv in data[k].items() if kk in ("center", "yaw_deg", "size")})
        elif act == "default":
            f = r.preview()
            ws = C.default_areas(cfg, ex.T_base_cam(f.q), ST.table_plane())
        else:
            _bad("unknown workspace action")
        for area in ws.values():
            for key in ("center", "size"):
                vals = np.asarray(area[key], dtype=float)
                if vals.shape != (2,) or not np.isfinite(vals).all() or (key == "size" and min(vals) <= 0):
                    _bad(f"invalid work area {key}")
                area[key] = vals.tolist()
            yaw = float(area["yaw_deg"])
            if not np.isfinite(yaw):
                _bad("invalid work area heading")
            area["yaw_deg"] = (yaw + 180) % 360 - 180
        warn = C.reach_report(ex, ws)
        view = cfg.copy({"workspace": ws})
        overlap, _ = cv2.intersectConvexConvex(view.supply_polygon().astype("float32"), view.build_polygon().astype("float32"))
        if overlap > 1e-8:
            warn.append("the supply and build areas overlap")
        moved_build = not np.allclose(cfg.build_polygon(), view.build_polygon(), rtol=0, atol=1e-7)
        moved_supply = not np.allclose(cfg.supply_polygon(), view.supply_polygon(), rtol=0, atol=1e-7)
        if moved_build and cfg["workspace"].get("corner_marker"):
            ws["corner_marker"] = None
            warn.append("the build frame changed; register its corner marker again")
        if moved_build or moved_supply or "workspace" not in Config.calibration_status(robot_name())["done"]:
            Config.write_calibration(robot_name(), {"workspace": ws}, step="workspace")
            ST.reload()
        out = _status()
        out["warnings"] = warn
        return out
    except (ValueError, TypeError, KeyError) as e:
        _bad(f"invalid work area: {e}")
    except (RobotError, C.CalibError) as e:
        _bad(str(e), 500)


@app.post("/api/real/workspace/marker")
def api_workspace_marker(data: dict = Body(...)):
    _robot()
    _idle()
    if data.get("action") == "clear":
        Config.write_calibration(robot_name(), {"workspace": {"corner_marker": None}})
        ST.reload()
        return _status()
    corner = data.get("corner")
    if data.get("action") != "register" or corner not in ("+x+y", "+x-y", "-x+y", "-x-y"):
        _bad("select a build plate corner")
    from . import corner_marker as M
    # Older clients used this endpoint to locate the plate from an aligned print.
    mode = data.get("mode", "printed_corner")
    if mode not in ("saved_area", "printed_corner"):
        _bad("select a build marker registration method")
    try:
        workspace = ST.cfg["workspace"]
        saved = workspace.get("corner_marker") or {}
        default_size = saved.get("size_mm", workspace.get("corner_marker_size_mm", M.DEFAULT_SIZE_MM))
        size_mm = M.validate_size_mm(data.get("size_mm", default_size))
    except C.CalibError as exc:
        _bad(str(exc))
    done = Config.calibration_status(robot_name())["done"]
    if not {"handeye", "touch", "workspace"}.issubset(done):
        _bad("finish camera calibration, fingertip touch-off and work areas before registering the corner", 409)

    def run(job: Job):
        # A registration attempt can follow a physical marker move; invalidate the previous reference.
        Config.write_calibration(robot_name(), {"workspace": {"corner_marker": None}})
        ST.reload()
        ex = _executor(job.log, _progress_hook(job))
        ex.bk.stop_event = job.stop_event
        ex.set_speed(min(0.3, ST.cfg["real"]["max_speed"]))
        ex.table = ST.table_plane()
        job.log(f"looking near {corner} for the {size_mm:g} mm marker")
        reference = M.register(ex, corner, size_mm=size_mm, mode=mode)
        updated = dict(ST.cfg["workspace"]["build"], **reference["build"])
        Config.write_calibration(robot_name(), {"workspace": {"build": updated, "corner_marker": _native(reference)}},
                                 step="workspace")
        ST.reload()
        job.log("registered the fixed marker relative to the saved build area" if mode == "saved_area"
                else f"located the build plate from the marker at corner {corner}")
        job.result = {"ok": True, "build": updated, "corner": corner, "size_mm": size_mm, "mode": mode}

    try:
        job = ST.jobs.start("marker", run, "register build plate corner", sink=_sink())
    except RuntimeError as e:
        _bad(str(e), 409)
    return {"job": job.id}


def _show_supply_summary(sim, job, kinds, supply, scan, seconds: float = 4.0):
    """Hold a still first shot of the twin: how many blocks were recognised, of which type and pose."""
    counts = {}
    for kind, T in zip(kinds, supply):
        orient = g.classify_block_R(np.asarray(T)[:3, :3])[0]
        counts.setdefault(kind, {}).setdefault(orient, 0)
        counts[kind][orient] += 1
    parts = [f"{sum(c.values())} {kind} (" + ", ".join(f"{n} {o}" for o, n in sorted(c.items())) + ")"
             for kind, c in sorted(counts.items())]
    title = f"{'Recognised on the real table' if scan is not None else 'Generated supply'}: {len(supply)} blocks"
    sub = " + ".join(parts) or "none"
    unknown = ((scan or {}).get("inventory") or {}).get("unidentified_supply_regions", 0)
    if unknown:
        sub += f" | {unknown} unidentified region(s): avoided, not in the twin"
    job.log(f"{title}: {sub}")
    sim.annotate(title, sub)
    overlay = (scan or {}).get("overlay")
    if overlay is not None:
        sim.show_debug(overlay, seconds)        # the real wrist detection next to the twin
    sim.wait(seconds)


@app.post("/api/real/scan")
def api_real_scan(data: dict = Body(default={})):
    robot = _robot()
    if robot.release_hold:
        _bad(str(robot.release_hold), 409)
    speed = _real_speed(data, ST.cfg["motion"]["speed"])
    routes = _routes(data, ST.cfg)
    design = _structure(data["structure"]) if "structure" in data else None
    if design is not None:
        with ST.lock:
            verdict = Gn.check(design, ST.cfg, ST.gw)
        if not verdict["ok"]:
            _bad(verdict["errors"][0]["msg"])

    def run(job: Job):
        ex = _executor(job.log, _progress_hook(job))
        ex.bk.stop_event = job.stop_event
        ex.set_speed(speed)
        ex.mo = dict(ex.mo, routes=routes)
        job.log(f"scanning the table at {speed * 100:.0f} % speed")
        ex.bk.set_gripper(False)
        dets = ex.scan(need=0, check_build=True)
        ST.plane = ex.table
        # Include work already standing on the build plate in a resumed digital twin.
        need = None
        shortfall = None
        if design is not None:
            placed = ex._adopt_existing(design)
            need = ex.complete_supply_scan(design, placed, dets)
            open_targets = set(range(len(design.blocks))) - placed - ex._blocked_by_existing(design)
            shortfall = ex.stock_shortfall(Counter((design.blocks[i].kind or ST.cfg.default_kind, design.blocks[i].orient)
                                                   for i in open_targets))
        ex._report_inventory(need, shortfall)
        if shortfall:
            job.log(f"NOTE: {shortfall}")
        scanned = ex.supply
        ex.go_home()
        ST.scan = {"job": job.id, "poses": [b.T.tolist() for b in scanned], "kinds": [b.kind for b in scanned],
                   "build_frame": ex.T_base_build.tolist(),
                   "marker_visible": any(m["status"] in ("aligned", "corrected") for m in ex.marker_checks),
                   "detections": [d.to_json() for d in dets], "inventory": ex.inventory,
                   "unconfirmed_existing": dict(ex.unconfirmed_existing), "plane": ex.table, "time": time.time(),
                   "overlay": getattr(ex, "supply_overlay", None)}
        if ST.rec is not None:
            ST.rec.note("scan", job=job.id, speed=speed, detections=ST.scan["detections"],
                        table={"n": ex.table.n.tolist(), "d": float(ex.table.d)})
        job.result = {"ok": True, "speed": speed, "count": len(dets), "upright": sum(d.orient == "upright" for d in dets),
                      "inventory": ex.inventory, "unconfirmed_existing": dict(ex.unconfirmed_existing)}

    try:
        with ST.lock:
            job = ST.jobs.start("scan", run, "scan the table", sink=_sink())
    except RuntimeError as e:
        _bad(str(e), 409)
    return {"job": job.id}


@app.post("/api/real/execute")
def api_real_execute(data: dict = Body(...)):
    robot = _robot()
    if getattr(robot, "release_hold", None):
        _bad(str(robot.release_hold), 409)
    s = _structure(data["structure"])
    with ST.lock:
        cfg = ST.cfg
        verdict = Gn.check(s, cfg, ST.gw)
    if not verdict["ok"]:
        _bad(verdict["errors"][0]["msg"])
    done = Config.calibration_status(robot_name())["done"]
    names = {"gripper_axis": "3 - finger direction", "handeye": "4 - camera calibration", "touch": "5 - fingertip touch-off"}
    missing = [v for k, v in names.items() if k not in done]
    if missing and not data.get("force"):
        _bad("not ready yet - still to do: " + "; ".join(missing))
    guard = cfg["motion"]["guarded_place"] if data.get("guard") is None else bool(data["guard"])
    routes = _routes(data, cfg)
    fp = _fingerprint(s, cfg, guard, routes)
    if guard and not robot.has_force():
        _bad("set-down by feel needs fresh wrist force feedback; check the sensor before executing", 409)
    speed = _real_speed(data, 0.3)

    def run(job: Job):
        run_dir = RUNS_DIR / job.id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "structure.json").write_text(json.dumps(s.to_json(), indent=1))
        if ST.rec is not None:
            ST.rec.note("execute", job=job.id, structure=s.to_json(), speed=speed,
                        release_trim_mm=cfg.release_trim_mm, guarded=guard, routes=routes)
        ex = _executor(job.log, _progress_hook(job))
        ex.bk.stop_event = job.stop_event
        ex.set_speed(speed)
        ex.verify_each = bool(data.get("verify", True))          # look at every block after placing it, put it right

        def ask(question: dict) -> str | None:
            choice = job.ask(question)
            if ST.rec is not None:
                ST.rec.note("operator_answer", job=job.id, question=question, answer=choice)
            return choice
        ex.ask = ask                                              # a person at the robot decides what depth cannot
        ex.mo = dict(ex.mo, guarded_place=guard, routes=routes)
        job.log(f"executing on the real robot at {speed * 100:.0f} % speed, pick routes: {', '.join(routes)} "
                f"- keep a hand on the E-stop")
        try:
            rep = ex.run(s)
        finally:
            if ex.bk.release_hold:
                Config.write_calibration(robot_name(), {}, info={"release_hold": ex.bk.release_hold})
        job.result = {"ok": rep.ok, "report": rep.to_json(), "release_trim_mm": cfg.release_trim_mm, "guarded": guard}
        (run_dir / "result.json").write_text(json.dumps(job.result, indent=1, default=float))
        if not rep.ok:
            job.state = "stopped" if job.stop_event.is_set() else "failed"
            job.error = rep.error

    try:
        with ST.lock:
            # skip_sim: the operator chose to run without the digital-twin rehearsal (the run scans the table itself)
            if cfg is not ST.cfg or (ST.last_sim_ok != fp and not (data.get("force") or data.get("skip_sim"))):
                _bad("simulate this structure with the current pick routes, release adjustment and contact setting "
                     "first (press ② again after changing any of them)", 409)
            job = ST.jobs.start("real", run, "real robot execution", sink=_sink())
    except RuntimeError as e:
        _bad(str(e), 409)
    return {"job": job.id}


@app.post("/api/real/bundle")
def api_real_bundle(data: dict | None = None):
    """Export this connection's recording, optionally restricted to its latest job."""
    session = ST.rec
    if session is None:
        _bad("No active recording. Connect to the robot to start a lab session.", 409)
    scope = (data or {}).get("scope", "session")
    if scope not in ("session", "latest_job"):
        _bad("Choose session or latest_job.")
    try:
        status = _status()
    except Exception as e:  # noqa: BLE001
        status = {"error": str(e)}
    try:
        path, job = pack_bundle(session, robot_name(), scope, {"status": _native(status)})
    except ValueError as e:
        _bad(str(e), 409)
    return {"ok": True, "url": f"/runs/{path.name}", "path": str(path), "size_mb": path.stat().st_size / 1e6,
            "session": session.root.name, "scope": scope, "job": job}


# ============================================================================= static
RUNS_DIR.mkdir(exist_ok=True)
app.mount("/runs", StaticFiles(directory=str(RUNS_DIR)), name="runs")


@app.get("/")
def index():
    # version the script / stylesheet URLs: a browser that cached the previous release must not mix them
    v = int(max((WEB_DIR / f).stat().st_mtime for f in ("index.html", "app.js", "style.css")))
    html = (WEB_DIR / "index.html").read_text()
    html = html.replace('src="app.js"', f'src="app.js?v={v}"').replace('href="style.css"', f'href="style.css?v={v}"')
    return Response(html, media_type="text/html", headers={"Cache-Control": "no-store"})


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


app.mount("/", StaticFiles(directory=str(WEB_DIR)), name="web")


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    config = uvicorn.Config(app, host=args.host, port=args.port, log_level="warning")
    sock = config.bind_socket()
    port = sock.getsockname()[1]
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{port}"
    print(f"\n  Domino assembly UI:  {url}\n  OpenGL backend: {os.environ.get('MUJOCO_GL')}   ROS 2: "
          f"{'found' if ros_available() else 'not found (simulation only)'}   robot: {robot_name()}\n", flush=True)
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.Server(config).run(sockets=[sock])


if __name__ == "__main__":
    main()
