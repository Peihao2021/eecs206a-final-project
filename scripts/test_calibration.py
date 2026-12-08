"""Calibration test in simulation.

The simulated "truth" deliberately differs from what the software assumes, the way a real station does:
the camera mount is off, the joint encoders have small zero offsets and the link lengths differ from the
nominal DH table (so no single hand-eye transform is exact everywhere), the depth image has a scale
error and the tag may not have the size the user typed in.

After the calibration the test measures what finally matters - the AIM error: detect a block with a
close-up look, send the fingertips to it, and compare where the real fingertips end up with where the
real block is.

    python scripts/test_calibration.py            # all cases
    python scripts/test_calibration.py --case 3   # one case, verbose
    python scripts/test_calibration.py --api-state    # web job: saving, failures, mistyped size, raised/moved print, touch-off carried over
    python scripts/test_calibration.py --table-check  # table plane from depth around the printed marker
    python scripts/test_calibration.py --auto-touch   # retry the interrupted Step 5 through the web API
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from domino import calibration as C, geometry as g, perception as pc, planner as P, simsetup  # noqa: E402
from domino.backends.sim import SimRobot  # noqa: E402
from domino.config import Config  # noqa: E402
from domino.executor import Action, Executor  # noqa: E402

CASES = [
    # name,                 mount rot [deg],     mount shift [m],          joint offs [deg], dh err [mm], depth (a1, a2), tag true/given [mm]
    ("ideal robot",         (2.0, -1.5, 3.0),    (0.004, -0.005, 0.003),   0.0,  0.0, None,           (100, 100)),
    ("big mount error",     (-4.0, 5.0, -8.0),   (-0.012, 0.010, -0.008),  0.0,  0.0, None,           (100, None)),
    ("camera turned 95deg", (3.0, 3.0, 95.0),    (0.03, 0.02, 0.01),       0.0,  0.0, None,           (100, None)),
    # the mount our lab reported: camera 14 cm off the tool axis on the +y side; depth reads 4 % short
    ("lab-like",            (1.5, -2.0, 184.0),  (-0.024, 0.2265, 0.012),  0.08, 0.8, (0.962, 0.0),   (150, 150)),
    ("depth z^2 error",     (-2.0, 1.0, -3.0),   (0.006, 0.004, -0.004),   0.05, 0.5, (1.0, -0.09),   (150, 150)),
    ("wrong tag size",      (2.5, 2.0, -2.0),    (0.005, -0.003, 0.006),   0.05, 0.5, None,           (144, 150)),
    ("sloppy robot",        (-1.0, 2.5, 6.0),    (0.010, 0.008, 0.002),    0.15, 1.5, (1.03, 0.0),    (150, 150)),
]


def aim_test(cfg_b: Config, sim: SimRobot, ex: Executor, n: int = 5) -> list[np.ndarray]:
    """For the upright blocks standing in the supply area: close-up look -> fingertips to the detected
    block top -> (true fingertip - true block top) in mm [dx, dy, dz]."""
    out = []
    ex.scan(need=0, check_build=False)
    for sb in list(ex.supply)[:n]:
        if not ex.refine(sb):
            continue
        top = sb.T[:3, 3] + np.array([0, 0, cfg_b.dims[0] / 2])
        T = g.make_T(np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, -1.0]]), top + [0, 0, 0.004])
        try:
            q = ex._ik_free(T, ex.q(), clearance=0.0005, finger_clearance=0.0005)
            ex.move_joint(q, "aim", clearance=0.0005, finger_clearance=0.0005)
        except P.PlanError:
            continue
        tcp = sim.sc.tcp_pose(sim.d)[:3, 3]
        truth = min(sim.block_poses(), key=lambda Tb: np.linalg.norm(Tb[:2, 3] - sb.T[:2, 3]))
        t_top = truth[:3, 3] + np.array([0, 0, cfg_b.dims[0] / 2 + 0.004])
        out.append((tcp - t_top) * 1000)
        # The aim point only clears the part by 4 mm. Retract vertically with
        # the approach clearance before the next free-space camera transfer.
        retreat = ex.world.fk(ex.q())
        retreat[2, 3] += 0.04
        path = P.plan_cartesian(ex.world, ex.q(), retreat, step=0.002,
                                **ex._kw(clearance=0.0005, finger_clearance=0.0005))
        ex.run_actions([Action("traj", ex._traj(path, fine=True, label="leave aim point"))])
    return out


def touch_off(cfg_b: Config, sim: SimRobot, ex: Executor, xy) -> float:
    """Automatic fingertip touch-off (same routine as the web UI).  Returns tcp_z_trim."""
    res = C.auto_touch(ex, xy, log=lambda m: None)
    return res["trim"]


def run_case(idx: int, verbose: bool) -> dict:
    name, rot, shift, joff, dherr, derr, (tag_true, tag_given) = CASES[idx]
    rng = np.random.default_rng(40 + idx)
    truth = Config.load(calib=None)
    # what the software believes: nominal DH table; the simulated arm has other link lengths and encoder zeros
    dh = {k: list(v) for k, v in truth["robot"]["dh"].items()}
    dh["a"][1] += rng.uniform(-1, 1) * dherr / 1000
    dh["a"][2] += rng.uniform(-1, 1) * dherr / 1000
    dh["d"][3] += rng.uniform(-1, 1) * dherr / 1000
    dh["d"][0] += rng.uniform(-1, 1) * dherr / 1000
    belief = truth.copy({"robot": {"dh": dh}})
    T_true = truth.T_flange_cam.copy()
    T_true[:3, :3] = T_true[:3, :3] @ g.rotvec_to_R(np.radians(rot))
    T_true[:3, 3] += shift
    supply = simsetup.random_supply(truth, 6, 3 + idx)
    tag = {"id": 0, "size": tag_true / 1000, "xy": [0.52, 0.02], "yaw": 0.4, "dictionary": "DICT_4X4_250"}
    sim = SimRobot(truth, supply, T_flange_cam=T_true, tag=tag)
    sim.depth_err = derr
    sim.set_joint_offset(np.radians(rng.uniform(-1, 1, 6) * joff))
    log = print if verbose else (lambda m: None)
    ex = Executor(belief, sim, log=log)
    # the operator jogs the arm until the camera sees the tag (here: computed with the true mount)
    q0, _ = Executor(belief.copy({"camera": {"mount": {"matrix": T_true.tolist()}}}), sim, log=log).look_q([0.52, 0.02], 0.45)
    ex.move_joint(q0, "start")
    t0 = time.time()
    motion0 = ex.robot_time
    captures = [0]
    capture = sim.capture
    sim.capture = lambda: (captures.__setitem__(0, captures[0] + 1), capture())[1]
    res = C.run_handeye(ex, log=log, tag_size=None if tag_given is None else tag_given / 1000)
    sim.capture = capture
    calib_motion = ex.robot_time - motion0
    X = res["X"]
    # adopt the result the way the server does
    patch = {"camera": {"mount": {"matrix": X.tolist()}, "depth_fit": list(res["depth_fit"]) if res["depth_fit"] else None}}
    belief = belief.copy(patch)
    sim.depth_fit = belief.depth_fit
    ex = Executor(belief, sim, log=log)
    trim = touch_off(belief, sim, ex, res["B"][:2, 3])
    belief = belief.copy({"gripper": {"tcp_z_trim": trim}})
    ex = Executor(belief, sim, log=log)
    aims = np.array(aim_test(belief, sim, ex))
    sim.close()
    lat = np.linalg.norm(aims[:, :2], axis=1) if len(aims) else np.array([99.0])
    out = dict(name=name, dp=np.linalg.norm(X[:3, 3] - T_true[:3, 3]) * 1000,
               da=np.degrees(g.rot_angle(X[:3, :3], T_true[:3, :3])), tag=res["tag"], lateral=res["lateral"],
               depth=res["depth_info"], dfit=res["depth_fit"], aim_lat=float(lat.max()), aim_lat_mean=float(lat.mean()),
               aim_z=float(np.abs(aims[:, 2]).max()) if len(aims) else 99.0, n=len(aims), trim=trim * 1000,
               spread=res["spread_mm"], rms=res["rms_px"], wall=time.time() - t0, robot=ex.robot_time,
               captures=captures[0], calib_motion=calib_motion, median=res.get("median_px"))
    return out


def check_saved_calibration():
    """Exercise the web calibration job against a simulated wrist: the saved and restored result, invalid
    inputs, and a failed recalibration (the print slides during the run) that invalidates the old one."""
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import json
    import os
    from fastapi import HTTPException
    from domino import config, server

    with TemporaryDirectory() as tmp, patch.object(config, "CALIB_DIR", Path(tmp)), \
            patch.dict(os.environ, {"DOMINO_ROBOT": "testbench"}):
        app = server.AppState()
        app.rec = server.Recorder(root=Path(tmp) / "session")
        cfg = app.cfg
        tag = {"id": 0, "size": 0.15, "xy": [0.50, 0.0], "yaw": 0.3, "dictionary": "DICT_4X4_250"}
        sim = SimRobot(cfg, [], tag=tag)
        try:
            q, _ = Executor(cfg, sim).look_q(tag["xy"], 0.42)
            sim.sc.set_arm(sim.d, q)
            sim.d.ctrl[sim.sc.act_pos] = q
            sim.wait(0.4)
            Config.write_calibration("testbench", {"workspace": {"observe_q": q.tolist()},
                                                  "robot": {"seed_q": np.degrees(q).tolist()}}, step="observe")
            app.robot = sim
            app.reload()
            # Drive the real-backend telemetry path with simulated motion.
            with patch.object(server, "ST", app), patch.object(sim, "name", "real"):
                server.api_calib_handeye({"tag_size_mm": 150})
                job = app.jobs.current
                job.thread.join(90)
                assert job.state == "done", job.error
                first_job_id = job.id
                first = Config.read_calibration("testbench")
                assert {"handeye", "table"}.issubset(first["done"])
                first_report = first["info"]["table"]["check"]
                assert first_report == job.result["table_check"] == job.progress["table_check"]
                assert first_report["accepted_view"] == 1 and first_report["attempts"][0]["status"] == "ok"
                restored = server.AppState().table_plane()
                assert np.allclose(restored.n, app.plane.n) and np.isclose(restored.d, app.plane.d)
                Config.write_calibration("testbench", {}, step="touch")
                app.last_sim_ok = "previous structure"
                before_invalid_input = Config.read_calibration("testbench")
                for invalid in (0, -150, True, float("nan"), "15cm"):
                    try:
                        server.api_calib_handeye({"tag_size_mm": invalid})
                    except HTTPException as err:
                        assert err.status_code == 400, err
                    else:
                        raise AssertionError(f"invalid tag side {invalid!r} started a calibration job")
                assert Config.read_calibration("testbench") == before_invalid_input
                assert app.last_sim_ok == "previous structure" and app.jobs.current is job
                capture, count = sim.capture, [0]

                def sliding():
                    count[0] += 1
                    if count[0] == 10:
                        sim.m.geom("tag").pos[0] += 0.02
                        sim.mj.mj_forward(sim.m, sim.d)
                    return capture()

                sim.capture = sliding
                server.api_calib_handeye({"tag_size_mm": 150})
                job = app.jobs.current
                job.thread.join(90)
                sim.capture = capture
                saved = Config.read_calibration("testbench")
                assert job.state == "failed" and ("views disagree" in job.error or "moved during" in job.error), \
                    (job.state, job.error)
                assert not {"handeye", "table", "touch"} & saved["done"].keys(), saved["done"]
                assert app.last_sim_ok is None and saved["config"] == first["config"]
                events = [json.loads(line) for line in (app.rec.root / "index.jsonl").read_text().splitlines()]
                observed = [(e["state"], e["table_check"]) for e in events if e["kind"] == "calibration_table_check"]
                assert observed == [("done", first_report)], observed
                for job_id, finished in ((first_job_id, True), (job.id, False)):
                    moves = [e for e in events if e["kind"] == "trajectory_time" and e["job"] == job_id]
                    assert sum(e["label"].startswith("probe ") for e in moves) == 8, moves
                    assert any(e["label"] == "back to start" for e in moves) == finished, moves
                    assert all(e["planned_s"] > 0 and e["wall_s"] > 0 and e["outcome"] == "finished"
                               for e in moves), moves
                print("PASS: invalid inputs preserve readiness; the table view reaches Lab Data; "
                      "a failed recalibration invalidates touch and prior rollout")
                app.scan, app.last_sim_ok = {"poses": []}, "previous structure"
                with patch.object(Executor, "scan", side_effect=RuntimeError("depth unavailable")):
                    server.api_real_scan({})
                    job = app.jobs.current
                    job.thread.join(5)
                assert job.state == "failed" and app.scan is None and app.last_sim_ok is None
                print("PASS: a new scan that loses depth invalidates the previous table and rollout")
        finally:
            sim.close()


def check_calibration_api():
    """Calibration through the web job: a mistyped tag side is measured by the arm, a print that lies
    8 mm above the table is accepted with a note, and a marker that moves during the run is refused."""
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import json
    import os
    from domino import config, server

    with TemporaryDirectory() as tmp, patch.object(config, "CALIB_DIR", Path(tmp)), \
            patch.dict(os.environ, {"DOMINO_ROBOT": "testbench"}):
        app = server.AppState()
        app.rec = server.Recorder(root=Path(tmp) / "session")
        cfg = app.cfg
        tag = {"id": 0, "size": 0.15, "xy": [0.50, 0.0], "yaw": 0.3, "dictionary": "DICT_4X4_250"}
        sim = SimRobot(cfg, [], tag=tag)
        try:
            q, _ = Executor(cfg, sim).look_q(tag["xy"], 0.42)
            sim.sc.set_arm(sim.d, q)
            sim.d.ctrl[sim.sc.act_pos] = q
            sim.wait(0.4)
            Config.write_calibration("testbench", {"workspace": {"observe_q": q.tolist()},
                                                  "robot": {"seed_q": np.degrees(q).tolist()}}, step="observe")
            app.robot = sim
            app.reload()
            captures = [0]
            capture = sim.capture
            sim.capture = lambda: (captures.__setitem__(0, captures[0] + 1), capture())[1]
            with patch.object(server, "ST", app), patch.object(sim, "name", "real"):
                # 1. The operator types 157 mm for a 150 mm print: the arm's motion measures it.
                Config.write_calibration("testbench", {}, step="touch")
                server.api_calib_handeye({"tag_size_mm": 157})
                job = app.jobs.current
                job.thread.join(90)
                assert job.state == "done", job.error
                saved = Config.read_calibration("testbench")
                handeye = saved["info"]["handeye"]
                assert {"handeye", "table"}.issubset(saved["done"]) and "touch" not in saved["done"], saved["done"]
                assert handeye["median_px"] < 1.5, handeye
                assert abs(handeye["tag"]["size"] - 0.150) < 0.0015, handeye["tag"]
                assert 13 <= captures[0] <= 18, captures
                events = [json.loads(line) for line in (app.rec.root / "index.jsonl").read_text().splitlines()]
                moves = [e["label"] for e in events if e["kind"] == "trajectory_time" and e["job"] == job.id]
                assert sum(m.startswith("probe ") for m in moves) == 8 and moves[-1] == "back to start", moves
                assert any(e["kind"] == "calibration_table_check" and e["job"] == job.id for e in events)
                print(f"PASS: calibration in {captures[0]} captures; 157 mm typed for a 150 mm print -> "
                      f"{handeye['tag']['size'] * 1000:.1f} mm; touch-off invalidated")
                # 2. The print lies on an 8 mm pad: the hand-eye result stands, the table comes from depth.
                sim.m.geom("tag").pos[2] += .008
                sim.mj.mj_forward(sim.m, sim.d)
                server.api_calib_handeye({"tag_size_mm": 150})
                job = app.jobs.current
                job.thread.join(90)
                assert job.state == "done", job.error
                lines = [entry["text"] for entry in job.snapshot()["log"]]
                assert any("more than usual" in line for line in lines), lines[-5:]
                plane = Config.read_calibration("testbench")["config"]["workspace"]["table_plane"]
                assert abs(-plane["d"] / plane["n"][2] - cfg.table_z) < 0.003, plane
                print("PASS: a raised print keeps the measured table and is reported")
                sim.m.geom("tag").pos[2] -= .008
                # 3. The marker slides 20 mm after the wrist turns: the views contradict each other.
                captures[0] = 0

                def shifting():
                    captures[0] += 1
                    if captures[0] == 10:
                        sim.m.geom("tag").pos[0] += 0.02
                        sim.mj.mj_forward(sim.m, sim.d)
                    return capture()

                sim.capture = shifting
                server.api_calib_handeye({"tag_size_mm": 150})
                job = app.jobs.current
                job.thread.join(90)
                assert job.state == "failed" and ("views disagree" in (job.error or "") or "moved during" in (job.error or "")), \
                    (job.state, job.error)
                assert "handeye" not in Config.read_calibration("testbench")["done"]
                print(f"PASS: a marker moved during the run is refused: {job.error[:90]}")
        finally:
            sim.close()


def check_touch_carry_over():
    """A recalibration after the camera was remounted keeps the fingertip touch-off: the last touch-off
    point is measured again and the trim moves by the change. It must agree with a new Auto touch. With a
    block lying on that point the change is too large and Step 5 is asked for instead."""
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import os
    from domino import config, server

    with TemporaryDirectory() as tmp, patch.object(config, "CALIB_DIR", Path(tmp)), \
            patch.dict(os.environ, {"DOMINO_ROBOT": "carry"}):
        app = server.AppState()
        cfg = app.cfg
        tag = {"id": 0, "size": 0.15, "xy": [0.50, 0.0], "yaw": 0.3, "dictionary": "DICT_4X4_250"}
        xy = [0.47, 0.06]
        remounted = cfg.T_flange_cam.copy()
        remounted[:3, :3] = remounted[:3, :3] @ g.rotvec_to_R(np.radians([0.8, -0.6, 1.5]))
        remounted[:3, 3] += [0.004, -0.003, 0.005]

        def station(mount, blocks=()):
            sim = SimRobot(cfg, list(blocks), tag=tag, T_flange_cam=mount)
            q, _ = Executor(cfg.copy({"camera": {"mount": {"matrix": mount.tolist()}}}), sim).look_q(tag["xy"], 0.42)
            sim.sc.set_arm(sim.d, q)
            sim.d.ctrl[sim.sc.act_pos] = q
            sim.wait(0.4)
            if not Config.read_calibration("carry").get("done", {}).get("observe"):
                Config.write_calibration("carry", {"workspace": {"observe_q": q.tolist()},
                                                   "robot": {"seed_q": np.degrees(q).tolist()}}, step="observe")
            app.robot = sim
            app.reload()
            return sim

        def calibrate():
            server.api_calib_handeye({"tag_size_mm": 150})
            job = app.jobs.current
            job.thread.join(120)
            assert job.state == "done", job.error
            return job

        def touch():
            server.api_calib_touch({"action": "auto", "xy": xy})
            return Config.read_calibration("carry")

        sims = []
        try:
            with patch.object(server, "ST", app):
                sims.append(station(cfg.T_flange_cam))
                assert not calibrate().result["touch_carried"]
                first = touch()
                assert first["info"]["touch"]["how"] == "auto", first["info"]["touch"]
                sims.append(station(remounted))
                # A failed attempt first (the print slides mid-run) clears the Step 5 stamp ...
                capture, shifted = sims[-1].capture, [0]

                def sliding():
                    shifted[0] += 1
                    if shifted[0] == 10:
                        sims[-1].m.geom("tag").pos[0] += 0.02
                        sims[-1].mj.mj_forward(sims[-1].m, sims[-1].d)
                    return capture()

                sims[-1].capture = sliding
                server.api_calib_handeye({"tag_size_mm": 150})
                app.jobs.current.thread.join(120)
                assert app.jobs.current.state == "failed" and "touch" not in Config.read_calibration("carry")["done"]
                sims[-1].capture = capture
                sims[-1].m.geom("tag").pos[0] -= 0.02
                sims[-1].mj.mj_forward(sims[-1].m, sims[-1].d)
                # ... and the next calibration still carries the touch-off over.
                job = calibrate()
                carried = Config.read_calibration("carry")
                assert job.result["touch_carried"] and "touch" in carried["done"], job.result
                assert carried["info"]["touch"]["how"] == "carried over", carried["info"]["touch"]
                trim_carried = carried["config"]["gripper"]["tcp_z_trim"]
                trim_fresh = touch()["config"]["gripper"]["tcp_z_trim"]
                assert abs(trim_carried - trim_fresh) < 0.0007, (trim_carried, trim_fresh)
                print(f"PASS: remounted camera, recalibration keeps the touch-off: trim "
                      f"{first['config']['gripper']['tcp_z_trim'] * 1000:+.2f} -> carried {trim_carried * 1000:+.2f} mm, "
                      f"a new Auto touch gives {trim_fresh * 1000:+.2f} mm")
                # A 3 mm board slid under the last touch-off point (camera unchanged): the camera alone would
                # move the trim by those 3 mm, so the point must still lie in the table plane around it.
                now = Config.read_calibration("carry")
                tag_geom = sims[-1].m.geom("tag")
                tag_geom.pos[0], tag_geom.pos[1] = xy[0] + 0.03, xy[1] + 0.03
                tag_geom.pos[2] += 0.003
                sims[-1].mj.mj_forward(sims[-1].m, sims[-1].d)
                from domino.jobs import Job
                job = Job("calib", "carry over")              # on this thread: the touch-off rendered here last
                ok = server._carry_touch(job, now["info"]["touch"], now["config"]["gripper"]["tcp_z_trim"])
                lines = [e["text"] for e in job.snapshot()["log"]]
                assert ok is False and any("differently from the table" in line for line in lines), lines
                tag_geom.pos[2] -= 0.003
                print("PASS: with a 3 mm board under the last touch-off point the touch-off is asked for again")
                dims = cfg.dims_for(cfg.default_kind)
                sims.append(station(cfg.T_flange_cam, [g.block_pose("flat", 0.0, xy, cfg.table_z, dims)]))
                job = calibrate()
                assert not job.result["touch_carried"] and "touch" not in Config.read_calibration("carry")["done"]
                print("PASS: with a block on the last touch-off point the touch-off is asked for again")
        finally:
            for sim in sims:
                sim.close()


def check_auto_touch_retry():
    """Interrupt a real API touch trajectory partway through its descent in the digital twin."""
    import os
    from tempfile import TemporaryDirectory
    from unittest import TestCase
    from unittest.mock import patch
    from fastapi import HTTPException
    from domino import config, server
    from domino.backends.base import RobotError

    with TemporaryDirectory() as tmp, patch.object(config, "CALIB_DIR", Path(tmp)), \
            patch.dict(os.environ, {"DOMINO_ROBOT": "touch_retry"}):
        Config.write_calibration("touch_retry", {}, step="handeye")
        app = server.AppState()
        sim = app.robot = SimRobot(app.cfg, [])
        ex = Executor(app.cfg, sim)
        execute, guarded = sim.execute, sim.execute_guarded
        trajectories, refs = [], []
        prepare = C.touch_prepare
        xy = [.50, 0.]

        def prepared(*args, **kwargs):
            ref = prepare(*args, **kwargs)
            refs.append(ref)
            return ref

        def moving(traj):
            trajectories.append(("move", np.array([ex.world.fk(q)[:3, 3] for q in traj.q])))
            return execute(traj)

        def probing(traj, force):
            trajectories.append(("probe", np.array([ex.world.fk(q)[:3, 3] for q in traj.q])))
            if sum(kind == "probe" for kind, _ in trajectories) == 1:
                with tc.assertRaises(HTTPException) as duplicate:
                    server.api_calib_touch({"action": "auto"})
                assert duplicate.exception.status_code == 409
                end = max(2, len(traj.t) // 3)
                execute(P.Trajectory(traj.t[:end], traj.q[:end], traj.qd[:end], traj.label))
                raise RobotError("wrist force feedback stale during guarded motion; final controller status 5")
            return guarded(traj, force)

        try:
            start, _ = ex.look_q(xy, .42)
            ex.move_joint(start, "observe table")
            tc = TestCase()
            with patch.object(server, "ST", app), patch.object(C, "touch_prepare", side_effect=prepared), \
                    patch.object(sim, "execute", side_effect=moving), patch.object(sim, "execute_guarded", side_effect=probing):
                with patch.object(sim, "has_force", return_value=False), tc.assertRaises(HTTPException):
                    server.api_calib_touch({"action": "auto", "xy": xy})
                assert not refs and not trajectories, "Auto touch moved before checking for a force stream"
                with tc.assertRaisesRegex(HTTPException, "wrist force feedback stale"):
                    server.api_calib_touch({"action": "auto", "xy": xy})
                assert "touch" not in Config.read_calibration("touch_retry")["done"]
                surface = refs[-1]["z_surf"]
                stopped = ex.world.fk(sim.get_q())[:3, 3]
                assert surface < stopped[2] < surface + .04, stopped
                n = len(trajectories)
                with patch.object(sim, "has_force", return_value=False), tc.assertRaises(HTTPException):
                    server.api_calib_touch({"action": "auto"})
                assert all(kind != "probe" for kind, _ in trajectories[n:])
                n = len(trajectories)
                assert server.api_calib_touch({"action": "auto"})["ok"]
                retry = trajectories[n:]
                first_probe = next(i for i, (kind, _) in enumerate(retry) if kind == "probe")
                assert first_probe > 0, "retry descended from the interrupted pose"
                lift = retry[0][1]
                assert np.max(np.linalg.norm(lift[:, :2] - stopped[:2], axis=1)) < .002, lift[[0, -1]]
                assert abs(lift[-1, 2] - (surface + .05)) < .002, lift[[0, -1]]
                probes = [path for kind, path in retry if kind == "probe"]
                assert len(probes) == 2 and abs(probes[0][-1, 2] - (surface - .035)) < .00025, probes[0][-1]
                assert Config.read_calibration("touch_retry")["info"]["touch"]["how"] == "auto"
                print("PASS: direct Auto touch starts from a fresh hover after interruption and saves both contacts")

                for shifted, tilt in ((.03, 0.), (0., np.radians(15))):
                    server.api_calib_touch({"action": "approach", "xy": xy})
                    pose = ex.world.fk(sim.get_q())
                    pose[0, 3] += shifted
                    pose[:3, :3] = pose[:3, :3] @ g.rotvec_to_R([tilt, 0., 0.])
                    q = ex.world.ik(pose, seed=sim.get_q())[0]
                    sim.sc.set_arm(sim.d, q)
                    sim.d.ctrl[sim.sc.act_pos] = q
                    sim.wait(.25)
                    n, count = len(trajectories), len(refs)
                    try:
                        server.api_calib_touch({"action": "auto"})
                    except HTTPException:
                        assert all(kind != "probe" for kind, _ in trajectories[n:])
                    else:
                        assert len(refs) > count, "used an old touch reference after the wrist moved"
                print("PASS: interrupted force or a changed XY/tool angle cannot start an unchecked descent")
        finally:
            sim.close()


def check_table_edge():
    """Depth from a sloped desk, with a visible lower surface beyond one desk edge."""
    from domino.backends.base import Frame

    w, h = 640, 480
    K = np.array([[510., 0., (w - 1) / 2], [0., 510., (h - 1) / 2], [0., 0., 1.]])
    camera = g.make_T(np.diag([1., -1., -1.]), [-.025, .012, .46])
    v, u = np.indices((h, w))
    optical = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
    rays = optical @ camera[:3, :3].T
    n = np.array([-.04, .02, 1.])
    n /= np.linalg.norm(n)
    plane = pc.Plane(n, 0.)
    marker = plane.frame([0., 0.], .23)
    depth = -float(n @ camera[:3, 3]) / (rays @ n)
    x = camera[0, 3] + depth * rays[:, :, 0]
    depth[x > .105] += .060
    for seed in range(4):
        rng = np.random.default_rng(seed)
        measured = np.round((depth + rng.normal(0., .0005, depth.shape)) * 1000) / 1000
        measured[rng.random(depth.shape) < .35] = 0.
        f = Frame(color=np.zeros((h, w, 3), np.uint8), depth=measured.astype(np.float32),
                  K=K, q=np.zeros(6))
        observed, info = C._table_view(f, camera, marker, .150)
        assert observed is not None and info["status"] == "ok", info
        assert abs(observed.z_at([0., 0.])) < .001, observed
        assert np.degrees(np.arccos(np.clip(n @ observed.n, -1, 1))) < .5, observed
    print("PASS: sloped tabletop at a desk edge, four quantised depth frames with 35% dropout")

    # A white sheet extends beyond its printed black square. Its perimeter
    # cannot independently establish that the desk below a raised marker is visible.
    marker[:3, 3] += .008 * n
    lifted_depth = (n @ (marker[:3, 3] - camera[:3, 3])) / (rays @ n)
    paper_points = camera[:3, 3] + lifted_depth[:, :, None] * rays
    marker_xy = (paper_points - marker[:3, 3]) @ marker[:3, :2]
    for paper_size in ((.200, .200), (.210, .297)):
        inside = np.all(np.abs(marker_xy) <= np.asarray(paper_size) / 2, axis=2)
        f.depth = np.where(inside, lifted_depth, 0.).astype(np.float32)
        observed, info = C._table_view(f, camera, marker, .150)
        assert observed is None and info["status"] == "insufficient_table", (paper_size, info)
    print("PASS: raised 200 mm and A4 sheets with no visible desk depth")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int, default=None)
    ap.add_argument("--api-state", action="store_true",
                    help="the calibration through the web job: saving, failures, a mistyped size, carrying the touch-off over")
    ap.add_argument("--table-check", action="store_true", help="table plane from depth around the printed marker")
    ap.add_argument("--auto-touch", action="store_true", help="check Step 5 automatic recovery after a force dropout")
    a = ap.parse_args()
    if a.api_state:
        check_saved_calibration()
        check_calibration_api()
        check_touch_carry_over()
        sys.exit(0)
    if a.table_check:
        check_table_edge()
        sys.exit(0)
    if a.auto_touch:
        check_auto_touch_retry()
        sys.exit(0)
    ids = range(len(CASES)) if a.case is None else [a.case]
    ok = True
    for i in ids:
        r = run_case(i, a.case is not None)
        good = r["aim_lat"] < 1.5 and r["aim_z"] < 1.5 and r["n"] >= 3
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} case {i} {r['name']:20s} "
              f"{r['captures']} captures, {r['calib_motion']:.0f} s calibration motion | aim error: lateral max {r['aim_lat']:.2f} (mean {r['aim_lat_mean']:.2f}) mm, "
              f"z max {r['aim_z']:.2f} mm over {r['n']} blocks | mount err {r['dp']:.2f} mm {r['da']:.2f} deg | "
              f"corner error median {r['median']:.2f} px spread {r['spread']:.2f} mm | "
              f"tag {r['tag']['size'] * 1000:.1f} mm (motion {r['tag']['size_motion'] * 1000:.1f}+-{r['tag']['size_sigma'] * 1000:.1f}) | "
              f"depth {((r['depth'].get('ratio_median') or 1) - 1) * 100:+.1f}% fit {r['dfit']} | trim {r['trim']:+.2f} mm | {r['wall']:.0f} s")
    sys.exit(0 if ok else 1)
