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
    res = C.run_handeye(ex, log=log, tag_size=None if tag_given is None else tag_given / 1000)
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
               spread=res["spread_mm"], rms=res["rms_px"], wall=time.time() - t0, robot=ex.robot_time)
    return out


def check_saved_calibration():
    """Exercise the web calibration job against a simulated wrist, including a failed recalibration."""
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    import os
    from domino import config, server

    with TemporaryDirectory() as tmp, patch.object(config, "CALIB_DIR", Path(tmp)), \
            patch.dict(os.environ, {"DOMINO_ROBOT": "testbench"}):
        app = server.AppState()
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
            with patch.object(server, "ST", app):
                server.api_calib_handeye({"tag_size_mm": 150})
                job = app.jobs.current
                job.thread.join(90)
                assert job.state == "done", job.error
                first = Config.read_calibration("testbench")
                assert {"handeye", "table"}.issubset(first["done"])
                restored = server.AppState().table_plane()
                assert np.allclose(restored.n, app.plane.n) and np.isclose(restored.d, app.plane.d)
                Config.write_calibration("testbench", {}, step="touch")
                app.last_sim_ok = "previous structure"
                with patch.object(C, "run_handeye", side_effect=C.CalibError("unreadable marker")):
                    server.api_calib_handeye({"tag_size_mm": 150})
                    job = app.jobs.current
                    job.thread.join(5)
                saved = Config.read_calibration("testbench")
                assert job.state == "failed", job.state
                assert not {"handeye", "table", "touch"} & saved["done"].keys(), saved["done"]
                assert app.last_sim_ok is None and saved["config"] == first["config"]
                print("PASS: camera and table saved together; failed recalibration invalidates touch and prior rollout")
                app.scan, app.last_sim_ok = {"poses": []}, "previous structure"
                with patch.object(Executor, "scan", side_effect=RuntimeError("depth unavailable")):
                    server.api_real_scan({})
                    job = app.jobs.current
                    job.thread.join(5)
                assert job.state == "failed" and app.scan is None and app.last_sim_ok is None
                print("PASS: a new scan that loses depth invalidates the previous table and rollout")
        finally:
            sim.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", type=int, default=None)
    ap.add_argument("--api-state", action="store_true", help="check calibration persistence and failure through the web job")
    a = ap.parse_args()
    if a.api_state:
        check_saved_calibration()
        sys.exit(0)
    ids = range(len(CASES)) if a.case is None else [a.case]
    ok = True
    for i in ids:
        r = run_case(i, a.case is not None)
        lat = r["lateral"] or {}
        good = r["aim_lat"] < 1.5 and r["aim_z"] < 1.5 and r["n"] >= 3
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} case {i} {r['name']:20s} aim error: lateral max {r['aim_lat']:.2f} (mean {r['aim_lat_mean']:.2f}) mm, "
              f"z max {r['aim_z']:.2f} mm over {r['n']} blocks | mount err {r['dp']:.2f} mm {r['da']:.2f} deg | "
              f"reproj {r['rms']:.2f} px spread {r['spread']:.2f} mm | spin {lat.get('before_mm', 0):.2f}->{lat.get('after_mm', 0):.2f} mm | "
              f"tag {r['tag']['size'] * 1000:.1f} mm (motion {r['tag']['size_motion'] * 1000:.1f}+-{r['tag']['size_sigma'] * 1000:.1f}) | "
              f"depth {((r['depth'].get('ratio_median') or 1) - 1) * 100:+.1f}% fit {r['dfit']} | trim {r['trim']:+.2f} mm | {r['wall']:.0f} s")
    sys.exit(0 if ok else 1)
