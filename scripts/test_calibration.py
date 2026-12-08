"""Calibration test in simulation.

The simulated "truth" deliberately differs from what the software assumes, the way a real station does:
the camera mount is off, the joint encoders have small zero offsets and the link lengths differ from the
nominal DH table (so no single hand-eye transform is exact everywhere), the depth image has a scale
error and the tag may not have the size the user typed in.

After the calibration the test measures what finally matters - the AIM error: detect a block with a
close-up look, send the fingertips to it, and compare where the real fingertips end up with where the
real block is.

    python scripts/test_calibration.py            # all cases, quick and thorough calibration
    python scripts/test_calibration.py --case 3   # one case, verbose
    python scripts/test_calibration.py --quick-api    # quick calibration through the web job: wrong size, raised or moved tag
    python scripts/test_calibration.py --table-check  # 150 mm final RGB-D validation and retries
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


def run_case(idx: int, verbose: bool, quick: bool = False) -> dict:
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
    res = C.run_handeye(ex, log=log, tag_size=None if tag_given is None else tag_given / 1000, quick=quick)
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


def check_spin_skipped_without_moving():
    """Where the wrist cannot turn above the tag, the optional spin check must not move the arm at all."""
    from unittest.mock import patch
    cfg = Config.load(calib=None)
    tag = {"id": 0, "size": 0.15, "xy": [0.52, 0.02], "yaw": 0.4, "dictionary": "DICT_4X4_250"}
    sim = SimRobot(cfg, [], tag=tag)
    logs, moves, refused = [], [], [0]
    ex = Executor(cfg, sim, log=lambda m: None)
    try:
        ex.move_joint(ex.look_q(tag["xy"], 0.45)[0], "start")
        ik, move = ex._ik_free, ex.move_joint

        def unreachable_spin(*args, **kwargs):
            # The six spin views are planned right after the hand-eye fit: none of them can be reached.
            if any(m.startswith("hand-eye:") for m in logs) and refused[0] < 6:
                refused[0] += 1
                raise P.PlanError("no IK solution")
            return ik(*args, **kwargs)

        def moving(q, label="", **kwargs):
            moves.append(label)
            return move(q, label, **kwargs)

        with patch.object(ex, "_ik_free", side_effect=unreachable_spin), patch.object(ex, "move_joint", side_effect=moving):
            res = C.run_handeye(ex, log=logs.append, tag_size=0.15)
        assert refused[0] == 6, refused
        assert not [m for m in moves if m.startswith("spin")], moves
        assert any("spin check skipped without moving: 0/6" in m for m in logs), logs
        assert res["lateral"] is None and res["rms_px"] < 1.0, res["rms_px"]
    finally:
        sim.close()
    print("PASS: an unreachable spin check is skipped before the arm moves; the calibration still completes")


def check_saved_calibration():
    """Exercise the web calibration job against a simulated wrist, including a failed recalibration."""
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
                server.api_calib_handeye({"tag_size_mm": 150, "quick": False})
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
                sim.m.geom("tag").pos[2] += .008
                sim.mj.mj_forward(sim.m, sim.d)
                server.api_calib_handeye({"tag_size_mm": 150, "quick": False})
                job = app.jobs.current
                job.thread.join(90)
                saved = Config.read_calibration("testbench")
                assert job.state == "failed", job.state
                assert not {"handeye", "table", "touch"} & saved["done"].keys(), saved["done"]
                assert app.last_sim_ok is None and saved["config"] == first["config"]
                failed_report = job.progress["table_check"]
                assert failed_report["accepted_view"] is None
                assert any(a["status"] == "height_mismatch" for a in failed_report["attempts"]), failed_report
                events = [json.loads(line) for line in (app.rec.root / "index.jsonl").read_text().splitlines()]
                observed = [(e["state"], e["table_check"]) for e in events if e["kind"] == "calibration_table_check"]
                assert observed == [("done", first_report), ("failed", failed_report)], observed
                for job_id in (first_job_id, job.id):
                    moves = [e for e in events if e["kind"] == "trajectory_time" and e["job"] == job_id]
                    assert any(e["label"].startswith("probe ") for e in moves), moves
                    assert any(e["label"] == "back to start" for e in moves), moves
                    assert all(e["planned_s"] > 0 and e["wall_s"] > 0 and e["outcome"] == "finished"
                               for e in moves), moves
                print("PASS: invalid inputs preserve readiness; accepted and rejected table views reach Lab Data; "
                      "failed recalibration invalidates touch and prior rollout")
                app.scan, app.last_sim_ok = {"poses": []}, "previous structure"
                with patch.object(Executor, "scan", side_effect=RuntimeError("depth unavailable")):
                    server.api_real_scan({})
                    job = app.jobs.current
                    job.thread.join(5)
                assert job.state == "failed" and app.scan is None and app.last_sim_ok is None
                print("PASS: a new scan that loses depth invalidates the previous table and rollout")
        finally:
            sim.close()


def check_quick_calibration_api():
    """Quick calibration through the web job: a mistyped tag side is measured by the arm, a print that lies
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
                assert handeye["quick"] and handeye["median_px"] < 1.5, handeye
                assert abs(handeye["tag"]["size"] - 0.150) < 0.0015, handeye["tag"]
                assert 13 <= captures[0] <= 18, captures
                events = [json.loads(line) for line in (app.rec.root / "index.jsonl").read_text().splitlines()]
                moves = [e["label"] for e in events if e["kind"] == "trajectory_time" and e["job"] == job.id]
                assert sum(m.startswith("probe ") for m in moves) == 8 and moves[-1] == "back to start", moves
                assert any(e["kind"] == "calibration_table_check" and e["job"] == job.id for e in events)
                print(f"PASS: quick calibration in {captures[0]} captures; 157 mm typed for a 150 mm print -> "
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
                assert job.state == "failed" and "views disagree" in (job.error or ""), (job.state, job.error)
                assert "handeye" not in Config.read_calibration("testbench")["done"]
                print(f"PASS: a marker moved during the run is refused: {job.error[:90]}")
        finally:
            sim.close()


def check_touch_carry_over():
    """A quick recalibration after the camera was remounted keeps the fingertip touch-off: the last touch-off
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
                # ... and the next quick calibration still carries the touch-off over.
                job = calibrate()
                carried = Config.read_calibration("carry")
                assert job.result["touch_carried"] and "touch" in carried["done"], job.result
                assert carried["info"]["touch"]["how"] == "carried over", carried["info"]["touch"]
                trim_carried = carried["config"]["gripper"]["tcp_z_trim"]
                trim_fresh = touch()["config"]["gripper"]["tcp_z_trim"]
                assert abs(trim_carried - trim_fresh) < 0.0007, (trim_carried, trim_fresh)
                print(f"PASS: remounted camera, quick recalibration keeps the touch-off: trim "
                      f"{first['config']['gripper']['tcp_z_trim'] * 1000:+.2f} -> carried {trim_carried * 1000:+.2f} mm, "
                      f"a new Auto touch gives {trim_fresh * 1000:+.2f} mm")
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


def check_table_validation():
    """Exercise the whole 150 mm hand-eye job, including previously unseen RGB-D frames."""
    from unittest.mock import patch
    import cv2

    cfg = Config.load(calib=None)
    tag = {"id": 0, "size": .150, "xy": [.50, 0.], "yaw": .3, "dictionary": "DICT_4X4_250"}
    # The long-range case is inside the 36–66 cm interval shown in the lab photo.
    cases = [
        ("clean table", .42, 1., 0., "normal", None),
        ("depth missing during initial identification", .42, 1., 0., "identify_dropout", None),
        ("small depth bias at long range", .55, 1.011, 0., "normal", None),
        ("148.4 mm print entered as 150 mm", .55, 1.014, 0., "small_print", None),
        ("first independent depth frame missing at long range", .55, 1., 0., "one_empty", None),
        ("marker hidden after fit", .42, 1., 0., "no_marker", "marker ID 0 was not detected"),
        ("visible marker shifted in the image after fit", .42, 1., 0., "shifted_marker", "0/4 corners agree"),
        ("only marker depth survives", .42, 1., 0., "marker_only", "insufficient bare table depth"),
        ("marker 8 mm above table", .42, 1., .008, "normal", "table and tag disagree in height"),
        ("raised marker with one misleading frame", .42, 1., .008, "one_false_height", "table views disagree"),
    ]
    for name, height, depth_gain, marker_lift, fault, expected_error in cases:
        physical_tag = {**tag, "size": .1484} if fault == "small_print" else tag
        sim = SimRobot(cfg, [], tag=physical_tag)
        try:
            sim.depth_err = (depth_gain, 0.)
            sim.m.geom("tag").pos[2] += marker_lift
            sim.mj.mj_forward(sim.m, sim.d)
            ex = Executor(cfg, sim, log=lambda _: None)
            q, _ = ex.look_q(tag["xy"], height)
            ex.move_joint(q, "start calibration")
            validating, captures = False, 0
            validation_stamps = []
            identification_frames = []
            fit_depth, capture = C.fit_depth, sim.capture

            def fitted(*args, **kwargs):
                nonlocal validating
                fit = fit_depth(*args, **kwargs)
                validating = True
                return fit

            def capture_with_fault():
                nonlocal captures
                f = capture()
                if sim._sub == "identify marker":
                    identification_frames.append((f.stamp, f.q.copy()))
                    if fault == "identify_dropout" and len(identification_frames) == 1:
                        f.depth.fill(0.)
                if not validating:
                    return f
                captures += 1
                validation_stamps.append(f.stamp)
                if fault == "one_empty" and captures == 1:
                    f.depth.fill(0.)
                elif fault == "no_marker":
                    f.color.fill(127)
                elif fault == "shifted_marker":
                    f.color = np.roll(f.color, 10, axis=1)
                elif fault == "marker_only":
                    inside = np.zeros(f.depth.shape, np.uint8)
                    for ob in C.find_tags(f.color, [tag["dictionary"]]):
                        cv2.fillConvexPoly(inside, np.round(ob["corners"]).astype(np.int32), 1)
                    f.depth[inside == 0] = 0.
                elif fault == "one_false_height" and captures == 2:
                    f.depth[f.depth > 0.] -= marker_lift
                return f

            with patch.object(C, "fit_depth", side_effect=fitted), patch.object(sim, "capture", capture_with_fault):
                progress = {}
                try:
                    res = C.run_handeye(ex, log=lambda _: None, tag_size=tag["size"], spin=False,
                                        progress=lambda **data: progress.update(data))
                except C.CalibError as err:
                    if expected_error is None or expected_error not in str(err) or captures == 0:
                        raise AssertionError(f"{name} failed: {err}") from err
                    if fault == "shifted_marker":
                        assert "errors:" in str(err) and "within 4 px" in str(err)
                        attempts = progress["table_check"]["attempts"]
                        assert all(v["status"] == "marker_pose_mismatch" and v["matching_corners"] == 0
                                   and len(v["corner_errors_px"]) == 4 and min(v["corner_errors_px"]) > 4
                                   for v in attempts), attempts
                else:
                    assert expected_error is None, f"{name} certified the wrong table"
                    report = res["table_check"]
                    assert report["accepted_view"] == len(report["attempts"]) == captures, report
                    z = res["table_plane"].z_at(tag["xy"])
                    assert abs(z - cfg.table_z) < .004, (name, z, cfg.table_z)
                    if depth_gain != 1.:
                        assert res["depth_fit"] is not None, "consistent range error was discarded"
                    if fault == "small_print":
                        fitted_tag = res["tag"]
                        assert fitted_tag["scale_used"] and len(fitted_tag["size_validation"]) == 2, fitted_tag
                        assert abs(fitted_tag["size"] - physical_tag["size"]) < .0006, fitted_tag
                        # Repeated views from one distance cannot independently confirm a changed print size.
                        repeated = [dict(res["samples"][0], kind="cap")] * 18
                        confirmed, _ = C._confirm_tag_scale(res["X"], res["B"], repeated, np.ones((18, 4), bool),
                                                            tag["size"], res["K"], fitted_tag["size"] / tag["size"])
                        assert not confirmed
                    if fault in ("normal", "small_print", "identify_dropout"):
                        assert captures == 1, "a clean independent frame should complete immediately"
                    if fault == "identify_dropout":
                        assert len(identification_frames) == 2
                        (t1, q1), (t2, q2) = identification_frames
                        assert t2 > t1 and np.max(abs(q2 - q1)) < .002
                    else:
                        assert len(identification_frames) == 1
                    if fault == "one_empty":
                        assert captures == 2 and validation_stamps[1] > validation_stamps[0], validation_stamps
                        depth = (g.inv_T(res["table_camera"]) @ res["B"])[2, 3]
                        assert .35 <= depth <= .45, f"expected an independent working-range table view, got {depth} m"
            assert 1 <= captures <= 3, f"{name} used {captures} independent captures"
            assert not sim.raw_depth
            print(f"PASS: {name} ({captures} independent RGB-D frames)")
        finally:
            sim.close()
    check_table_edge()
    # Reproduce the reported 22 observations, 36–66 cm and +1.4% median.
    # The old fit ignored this quadratic correction because the error at 40 cm alone was <4 mm.
    measured = np.linspace(.36, .66, 22)
    true = 1.027 * measured - .08 * measured**2
    fit, info = C.fit_depth(measured, true)
    assert abs(info["ratio_median"] - 1.014) < .0001 and abs(info["error_at_40cm_mm"]) < 4., info
    assert fit is not None and np.max(abs(fit[0] * measured + fit[1] * measured**2 - true)) < .001, (fit, info)
    print("PASS: depth fit corrects the measured 36–66 cm range when a 40 cm reference alone would pass")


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


def check_print_size_diagnostic():
    """Project a known square from varied wrist poses and independently change the entered size."""
    K = np.array([[900., 0., 640.], [0., 900., 360.], [0., 0., 1.]])
    physical_size = .162
    samples = []
    for index in range(24):
        angle = index * np.pi * (3 - np.sqrt(5))
        R = g.rotvec_to_R([.32 * np.cos(angle), .30 * np.sin(angle), .20 * np.cos(angle / 2)]) @ np.diag([1, -1, -1])
        pose = g.make_T(R, [.035 * np.cos(angle), .05 * np.sin(angle), (.33, .54, .62, .43)[index % 4]])
        pixels = (C._obj(physical_size) @ R.T + pose[:3, 3]) @ K.T
        samples.append({"T_bf": g.inv_T(pose), "T_cam_tag": pose, "kind": "cap",
                        "corners": pixels[:, :2] / pixels[:, 2, None]})
    try:
        C._fit_views(np.eye(4), np.eye(4), samples, .150, K)
    except C.CalibError as err:
        assert "162.0 mm black square" in str(err) and "150.0 mm used" in str(err), err
    else:
        raise AssertionError("a provisional size estimate alone certified the inconsistent fit")
    _, _, rms, mask = C._fit_views(np.eye(4), np.eye(4), samples, physical_size, K)
    assert rms < 1.e-6 and mask.all(), (rms, mask)
    print("PASS: wrong entered size gives a measurement hint and rejects the fit, measured size fits all views")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int, default=None)
    ap.add_argument("--api-state", action="store_true", help="check calibration persistence and failure through the web job")
    ap.add_argument("--table-check", action="store_true", help="check 150 mm table validation and bounded recapture")
    ap.add_argument("--auto-touch", action="store_true", help="check Step 5 automatic recovery after a force dropout")
    ap.add_argument("--quick-api", action="store_true", help="check the quick calibration through the web job")
    a = ap.parse_args()
    if a.api_state:
        check_saved_calibration()
        sys.exit(0)
    if a.table_check:
        check_print_size_diagnostic()
        check_table_validation()
        sys.exit(0)
    if a.auto_touch:
        check_auto_touch_retry()
        sys.exit(0)
    if a.quick_api:
        check_quick_calibration_api()
        check_touch_carry_over()
        sys.exit(0)
    ids = range(len(CASES)) if a.case is None else [a.case]
    ok = True
    for i, quick in [(i, q) for q in (True, False) for i in ids]:
        r = run_case(i, a.case is not None, quick)
        lat = r["lateral"] or {}
        good = r["aim_lat"] < 1.5 and r["aim_z"] < 1.5 and r["n"] >= 3
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {'quick' if quick else 'full '} case {i} {r['name']:20s} "
              f"{r['captures']} captures, {r['calib_motion']:.0f} s calibration motion | aim error: lateral max {r['aim_lat']:.2f} (mean {r['aim_lat_mean']:.2f}) mm, "
              f"z max {r['aim_z']:.2f} mm over {r['n']} blocks | mount err {r['dp']:.2f} mm {r['da']:.2f} deg | "
              f"reproj {r['rms']:.2f} px spread {r['spread']:.2f} mm | spin {lat.get('before_mm', 0):.2f}->{lat.get('after_mm', 0):.2f} mm | "
              f"tag {r['tag']['size'] * 1000:.1f} mm (motion {r['tag']['size_motion'] * 1000:.1f}+-{r['tag']['size_sigma'] * 1000:.1f}) | "
              f"depth {((r['depth'].get('ratio_median') or 1) - 1) * 100:+.1f}% fit {r['dfit']} | trim {r['trim']:+.2f} mm | {r['wall']:.0f} s")
    if a.case is None:
        check_spin_skipped_without_moving()
    sys.exit(0 if ok else 1)
