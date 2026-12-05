"""Web server: design -> simulate -> (calibrate) -> execute on the real UR7e.   python -m domino.server"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import webbrowser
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
from .config import RUNS_DIR, WEB_DIR, Config, robot_name  # noqa: E402
from .executor import Action, Executor, TaskError  # noqa: E402
from .jobs import Job, Jobs  # noqa: E402
from .structure import Structure  # noqa: E402
from .video import LiveFeed, VideoSink, put_label  # noqa: E402
from .world import GripperWorld  # noqa: E402


class AppState:
    def __init__(self):
        self.lock = threading.RLock()
        self.cfg = Config.load()
        self.gw = GripperWorld(self.cfg, 12)
        self.jobs = Jobs()
        self.sim_feed = LiveFeed()
        self.cam_feed = LiveFeed()
        self.bridge = BridgeProcess(self.cfg)
        self.robot: RosRobot | None = None
        self.preview_thread: threading.Thread | None = None
        self.preview_stop = threading.Event()
        self.scan: dict | None = None          # last real scan: {'poses': [...], 'detections': [...], 'time': t}
        self.tag_cache: dict | None = None
        self.plane: pc.Plane | None = None
        self.touch_ex: Executor | None = None
        self.llm_key: str | None = None
        self.last_sim_ok: str | None = None    # structure fingerprint of the last successful sim rollout
        self.fk_err_mm: float | None = None    # |our FK - TF(base_link -> wrist_3_link)| measured at connect

    def reload(self):
        with self.lock:
            self.cfg = Config.load()
            self.gw = GripperWorld(self.cfg, 12)
            if self.robot is not None:
                self.robot.cfg = self.cfg
            self.bridge.cfg = self.cfg

    def table_plane(self) -> pc.Plane:
        return self.plane or pc.Plane(np.array([0, 0, 1.0]), -self.cfg.table_z)


ST = AppState()
app = FastAPI(title="Domino assembly")


def _bad(msg: str, code: int = 400):
    raise HTTPException(status_code=code, detail=msg)


def _structure(data: dict) -> Structure:
    try:
        return Structure.from_json(data)
    except Exception as e:  # noqa: BLE001
        _bad(f"bad structure: {e}")


def _fingerprint(s: Structure) -> str:
    return json.dumps([[b.orient, b.yaw, round(b.x, 2), round(b.y, 2), round(b.z, 2)] for b in s.blocks])


# ============================================================================= design
@app.get("/api/config")
def api_config():
    cfg = ST.cfg
    out = cfg.public()
    out["presets"] = [{"id": k, "title": v["title"], "count": len(v["blocks"])} for k, v in Gn.PRESETS.items()]
    out["gl"] = os.environ.get("MUJOCO_GL", "")
    out["ros"] = ros_available()
    out["llm"] = bool(ST.llm_key or Gn.llm_available())
    out["robot_name"] = robot_name()
    out["connected"] = ST.robot is not None
    return out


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
        gw = GripperWorld(ST.cfg, 12)              # own collision world: the LLM call is slow, do not hold the lock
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
        elif t == "stage":
            job.set(stage=e["stage"])
        elif t == "detect":
            job.set(detections=e.get("detections", []), warnings=e.get("warnings", []))
            if feed is not None and e.get("image") is not None:
                feed.push_rgb(e["image"])
    return on_event


# ============================================================================= simulation
@app.post("/api/sim/start")
def api_sim_start(data: dict = Body(...)):
    s = _structure(data["structure"])
    with ST.lock:
        verdict = Gn.check(s, ST.cfg, ST.gw)
    if not verdict["ok"]:
        _bad(verdict["errors"][0]["msg"])
    cfg = ST.cfg
    use_scan = data.get("source") == "scan" and ST.scan is not None
    seed = int(data.get("seed", cfg["sim"]["supply_seed"]))
    speed = float(data.get("speed", cfg["motion"]["speed"]))
    n_supply = int(np.clip(int(data.get("blocks", cfg["block"]["max_count"])), len(s.blocks), 12))
    fp = _fingerprint(s)

    def run(job: Job):
        run_dir = RUNS_DIR / job.id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "structure.json").write_text(json.dumps(s.to_json(), indent=1))
        if use_scan:
            supply = [np.array(T) for T in ST.scan["poses"]]
            job.log(f"digital twin: {len(supply)} blocks at the poses scanned on the real table")
        else:
            supply = simsetup.random_supply(cfg, n_supply, seed)
            job.log(f"{len(supply)} upright blocks scattered in the supply area (seed {seed})")
        ST.sim_feed.clear()
        has_gl = S.gl_available()
        video = VideoSink(run_dir / "rollout.mp4", cfg["sim"]["video_fps"], feed=ST.sim_feed) if has_gl else None
        if not has_gl:
            job.log("no OpenGL backend: running the physics without video / simulated camera is impossible")
            raise RuntimeError("MuJoCo could not create an offscreen OpenGL context (tried egl, glfw, osmesa)")
        sim = SimRobot(cfg, supply, video=video)
        sim.stop_event = job.stop_event
        try:
            ex = Executor(cfg, sim, log=job.log, on_event=_progress_hook(job))
            ex.set_speed(speed)
            rep = ex.run(s)
            targets = A.target_poses(s, ex.cfg, ex.T_base_build)
            if rep.ok:
                sim.wait(0.6)
            errs = simsetup.placement_errors(targets, sim.block_poses()) if rep.ok else []
        finally:
            sim.close()
        ok = bool(rep.ok and all(e["ok"] for e in errs))
        if rep.ok and not ok:
            bad = [e["block"] for e in errs if not e["ok"]]
            rep.error = f"blocks {bad} did not end up at their target pose in the physics simulation"
        job.result = {"ok": ok, "report": rep.to_json(), "placement": errs,
                      "video": f"/runs/{job.id}/rollout.mp4" if video and video.frames else None,
                      "twin": use_scan}
        (run_dir / "result.json").write_text(json.dumps(job.result, indent=1, default=float))
        if ok:
            ST.last_sim_ok = fp
            job.log(f"simulation OK: {len(s.blocks)} blocks, robot time {rep.robot_time:.0f} s, "
                    f"max placement error {max(e['pos_mm'] for e in errs):.1f} mm")
        else:
            job.state = "stopped" if job.stop_event.is_set() else "failed"
            job.error = rep.error

    try:
        job = ST.jobs.start("sim", run, "simulation rollout")
    except RuntimeError as e:
        _bad(str(e), 409)
    return {"job": job.id}


def _mjpeg(feed: LiveFeed):
    def gen():
        n = -1
        idle = 0
        while True:
            n2, jpg = feed.wait_next(n, 1.0)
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
    if ST.fk_err_mm is not None and ST.fk_err_mm > FK_LIMIT_MM:
        _bad(f"refusing to move: our kinematic model disagrees with the robot's TF by {ST.fk_err_mm:.1f} mm "
             f"(base_link -> wrist_3_link). Check `robot.dh` in config (see README).", 409)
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
                from .kinematics import UR
                Tbc = UR.from_config(cfg).fk_flange(f.q) @ cfg.T_flange_cam
                z = cfg.table_z
                done = cfg.d.get("_calibration", {}).get("done", {})
                if "handeye" in done:
                    pc.draw_polygon(img, cfg.build_polygon(), z, Tbc, f.K, (120, 255, 140), 2, "build")
                    pc.draw_polygon(img, cfg.supply_polygon(), z, Tbc, f.K, (90, 170, 255), 2, "supply")
            except Exception:  # noqa: BLE001
                pass
            if time.time() - last_tag > 0.7:
                last_tag = time.time()
                try:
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
    out = {"connected": ST.robot is not None, "ros": ros_available(), "robot_name": robot_name(),
           "calibration": Config.calibration_status(robot_name()), "workspace": cfg["workspace"],
           "gripper": cfg["gripper"], "scan": None if ST.scan is None else
           {"count": len(ST.scan["poses"]), "age": time.time() - ST.scan["time"], "detections": ST.scan["detections"]},
           "sim_ok": ST.last_sim_ok is not None, "max_speed": cfg["real"]["max_speed"]}
    r = ST.robot
    if r is not None:
        try:
            out["bridge"] = r.status()
            out["gripper_closed"] = r.gripper_closed
            out["q"] = [float(v) for v in r.get_q()] if out["bridge"].get("joint_age") is not None else None
        except Exception as e:  # noqa: BLE001
            out["bridge"] = {"ok": False, "error": str(e)}
    return out


@app.get("/api/real/status")
def api_real_status():
    return _status()


@app.post("/api/real/connect")
def api_real_connect():
    try:
        ST.bridge.ensure(log=print)
    except RobotError as e:
        _bad(str(e), 503)
    ST.robot = RosRobot(ST.cfg, ST.bridge.port)
    if ST.preview_thread is None or not ST.preview_thread.is_alive():
        ST.preview_stop.clear()
        ST.preview_thread = threading.Thread(target=_preview_loop, name="preview", daemon=True)
        ST.preview_thread.start()
    out = _status()
    try:
        from .kinematics import UR
        d = ST.robot.fk_check(UR.from_config(ST.cfg))
        out["fk_check_mm"] = ST.fk_err_mm = None if d is None else d * 1000
    except Exception:  # noqa: BLE001
        out["fk_check_mm"] = None
    return out


@app.post("/api/real/gripper")
def api_real_gripper(data: dict = Body(...)):
    r = _robot()
    act = data.get("action")
    try:
        if act == "toggle":
            _idle()
            r.stop_event.clear()
            r.toggle_gripper()
        elif act == "set":                     # only tell the software what the gripper currently is
            r.gripper_closed = bool(data.get("closed"))
        elif act == "geometry":
            patch = {}
            for k in ("open_width", "closed_width", "finger_thickness", "finger_width", "finger_length", "body_length"):
                if data.get(k + "_mm") is not None:
                    patch[k] = float(data[k + "_mm"]) / 1000.0
            if "closing_axis_deg" in data:
                patch["closing_axis_deg"] = float(data["closing_axis_deg"])
            if patch.get("open_width", 1) < ST.cfg.dims[1] + 0.006:
                _bad("the open width must be larger than the 25 mm block width plus clearance")
            Config.write_calibration(robot_name(), {"gripper": patch}, step="gripper")
            ST.reload()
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
    return _status()


@app.post("/api/real/observe")
def api_real_observe(data: dict = Body(...)):
    r = _robot()
    act = data.get("action")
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
    size = float(data["tag_size_mm"]) / 1000.0 if data.get("tag_size_mm") else None

    def run(job: Job):
        if ST.cfg["workspace"].get("observe_q") is None:
            q = _robot().get_q()
            Config.write_calibration(robot_name(), {"workspace": {"observe_q": [float(v) for v in q]},
                                                    "robot": {"seed_q": [float(np.degrees(v)) for v in q]}}, step="observe")
            ST.reload()
            job.log("no observe pose was saved - using the current pose as the observe pose")
        ex = _executor(job.log)
        ex.bk.stop_event = job.stop_event
        ex.set_speed(min(0.35, ST.cfg["real"]["max_speed"]))
        res = C.run_handeye(ex, job.log, tag_size=size, progress=lambda **k: job.set(**k))
        K = res["K"]
        f = ex.bk.capture()
        patch = {"camera": {"mount": {"matrix": res["X"].tolist()}, "fx": float(K[0, 0]), "fy": float(K[1, 1]),
                            "cx": float(K[0, 2]), "cy": float(K[1, 2]), "width": int(f.color.shape[1]),
                            "height": int(f.color.shape[0])}}
        Config.write_calibration(robot_name(), patch, step="handeye",
                                 info={"handeye": {"rms_px": res["rms_px"], "spread_mm": res["spread_mm"],
                                                   "views": res["views"], "tag": res["tag"],
                                                   "depth_ratio": res["depth_ratio"]}})
        ST.reload()
        # table plane from depth with the fresh calibration, and default work areas around the view centre
        ex2 = _executor(job.log)
        plane = C.measure_table(ex2, f)
        ST.plane = plane
        Tbc = ex2.T_base_cam(f.q)
        o, zax = Tbc[:3, 3], Tbc[:3, 2]
        hit = o + zax * (-(plane.n @ o + plane.d) / (plane.n @ zax))
        ws = {"table_z": float(plane.z_at(hit[:2]))}
        if "workspace" not in Config.read_calibration(robot_name()).get("done", {}):
            ws.update(C.default_areas(ST.cfg, Tbc, plane))
        Config.write_calibration(robot_name(), {"workspace": ws}, step="table",
                                 info={"table": {"z_mm": ws["table_z"] * 1000,
                                                 "tilt_deg": float(np.degrees(np.arccos(np.clip(plane.n[2], -1, 1)))),
                                                 "tag_z_mm": res["table_z"] * 1000}})
        ST.reload()
        job.log(f"table plane from depth: z = {ws['table_z'] * 1000:.1f} mm in base_link "
                f"(tag says {res['table_z'] * 1000:.1f} mm)")
        job.result = {"ok": True, "rms_px": res["rms_px"], "spread_mm": res["spread_mm"], "views": res["views"],
                      "tag": res["tag"], "table_z_mm": ws["table_z"] * 1000}

    try:
        job = ST.jobs.start("calib", run, "hand-eye calibration")
    except RuntimeError as e:
        _bad(str(e), 409)
    return {"job": job.id}


@app.post("/api/real/calib/touch")
def api_calib_touch(data: dict = Body(...)):
    """Fingertip touch-off: approach -> jog down in small steps -> set."""
    _robot()
    _idle()
    act = data.get("action")
    try:
        ex = _executor()
        q = ex.q()
        T = ex.world.fk(q)
        free = dict(clearance=-1.0, finger_clearance=-1.0)       # we are deliberately going to touch the table
        if act == "approach":
            plane = C.measure_table(ex)
            ST.plane = plane
            z = plane.z_at(T[:2, 3]) + 0.045
            x_t = T[:3, 0] * [1, 1, 0]                      # make the tool exactly vertical, keep its heading
            x_t /= np.linalg.norm(x_t)
            z_t = np.array([0, 0, -1.0])
            Tg = g.make_T(np.column_stack([x_t, np.cross(z_t, x_t), z_t]), [T[0, 3], T[1, 3], z])
            path = P.plan_cartesian(ex.world, q, Tg, **ex._kw(clearance=0.004, finger_clearance=0.004))
            ex.run_actions([Action("traj", ex._traj(path, fine=True))])
            return {"ok": True, "msg": "fingertips are ~45 mm above the table (if the gripper length guess is right). "
                                       "Now jog down until they just touch."}
        if act == "jog":
            dz = float(np.clip(float(data.get("dz_mm", 0.0)), -10.0, 20.0)) / 1000.0
            Tg = T.copy()
            Tg[2, 3] += dz
            path = P.plan_cartesian(ex.world, q, Tg, step=0.001, **ex._kw(**free))
            ex.run_actions([Action("traj", ex._traj(path, fine=True))])
            return {"ok": True, "tcp_z_mm": float(Tg[2, 3] * 1000)}
        if act == "set":
            plane = ST.plane
            if plane is None:
                _bad("press 'Approach' first (it measures the table with the camera)")
            flange_z = ex.ur.fk_flange(q)[2, 3]
            length = float(flange_z - plane.z_at(T[:2, 3]))
            gr = ST.cfg["gripper"]
            trim = length - (gr["body_length"] + gr["finger_length"])
            if not (-0.04 < trim < 0.06):
                _bad(f"measured gripper length {length * 1000:.0f} mm looks wrong - is the gripper really touching?")
            Config.write_calibration(robot_name(), {"gripper": {"tcp_z_trim": trim}}, step="touch",
                                     info={"touch": {"gripper_length_mm": length * 1000, "trim_mm": trim * 1000}})
            ST.reload()
            ex = _executor()
            q = ex.q()
            Tg = ex.world.fk(q)
            Tg[2, 3] += 0.06
            path = P.plan_cartesian(ex.world, q, Tg, **ex._kw(**free))
            ex.run_actions([Action("traj", ex._traj(path, fine=True))])
            return {"ok": True, "gripper_length_mm": length * 1000, "trim_mm": trim * 1000}
        _bad("unknown touch action")
    except (RobotError, P.PlanError, TaskError, C.CalibError) as e:
        _bad(str(e), 500)
    except Stopped:
        _bad("stopped", 409)


@app.post("/api/real/workspace")
def api_real_workspace(data: dict = Body(...)):
    r = _robot()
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
            ws[tgt]["center"] = [float(xy[0]), float(xy[1])]
            radial = xy / max(np.linalg.norm(xy), 1e-6)
            if data.get("auto_yaw", True):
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
        d = np.linalg.norm(np.array(ws["build"]["center"]) - np.array(ws["supply"]["center"]))
        warn = C.reach_report(ex, ws)
        if d < 0.26:
            warn.append(f"the supply and build areas are only {d * 100:.0f} cm apart - they overlap")
        Config.write_calibration(robot_name(), {"workspace": ws}, step="workspace")
        ST.reload()
        out = _status()
        out["warnings"] = warn
        return out
    except (RobotError, C.CalibError) as e:
        _bad(str(e), 500)


@app.post("/api/real/scan")
def api_real_scan():
    _robot()

    def run(job: Job):
        ex = _executor(job.log, _progress_hook(job))
        ex.bk.stop_event = job.stop_event
        ex.bk.set_gripper(False)
        dets = ex.scan(need=0, check_build=True)
        ST.plane = ex.table
        ST.scan = {"poses": [d.T.tolist() for d in dets], "detections": [d.to_json() for d in dets], "time": time.time()}
        ex.go_home()
        job.result = {"ok": True, "count": len(dets), "upright": sum(d.orient == "upright" for d in dets)}

    try:
        job = ST.jobs.start("scan", run, "scan the table")
    except RuntimeError as e:
        _bad(str(e), 409)
    return {"job": job.id}


@app.post("/api/real/execute")
def api_real_execute(data: dict = Body(...)):
    _robot()
    s = _structure(data["structure"])
    with ST.lock:
        verdict = Gn.check(s, ST.cfg, ST.gw)
    if not verdict["ok"]:
        _bad(verdict["errors"][0]["msg"])
    done = Config.calibration_status(robot_name())["done"]
    missing = [k for k in ("handeye", "touch") if k not in done]
    if missing and not data.get("force"):
        _bad("calibration incomplete: " + ", ".join(missing) + " (finish the calibration steps first)")
    if ST.last_sim_ok != _fingerprint(s) and not data.get("force"):
        _bad("run the simulation for this exact structure first (it must succeed before the real robot moves)")
    speed = float(np.clip(float(data.get("speed", 0.3)), 0.05, ST.cfg["real"]["max_speed"]))

    def run(job: Job):
        run_dir = RUNS_DIR / job.id
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "structure.json").write_text(json.dumps(s.to_json(), indent=1))
        ex = _executor(job.log, _progress_hook(job))
        ex.bk.stop_event = job.stop_event
        ex.set_speed(speed)
        ex.verify_each = bool(data.get("verify", False))
        job.log(f"executing on the real robot at {speed * 100:.0f} % speed - keep a hand on the E-stop")
        rep = ex.run(s)
        job.result = {"ok": rep.ok, "report": rep.to_json()}
        (run_dir / "result.json").write_text(json.dumps(job.result, indent=1, default=float))
        if not rep.ok:
            job.state = "stopped" if job.stop_event.is_set() else "failed"
            job.error = rep.error

    try:
        job = ST.jobs.start("real", run, "real robot execution")
    except RuntimeError as e:
        _bad(str(e), 409)
    return {"job": job.id}


# ============================================================================= static
RUNS_DIR.mkdir(exist_ok=True)
app.mount("/runs", StaticFiles(directory=str(RUNS_DIR)), name="runs")


@app.get("/")
def index():
    return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


app.mount("/", StaticFiles(directory=str(WEB_DIR)), name="web")


def main():
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    print(f"\n  Domino assembly UI:  {url}\n  OpenGL backend: {os.environ.get('MUJOCO_GL')}   ROS 2: "
          f"{'found' if ros_available() else 'not found (simulation only)'}   robot: {robot_name()}\n", flush=True)
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
