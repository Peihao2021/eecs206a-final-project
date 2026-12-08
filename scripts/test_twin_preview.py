"""Compare the demo's Step ② with a recorded rollout on identical scanned stock."""
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np

from domino import calibration, generator, geometry, perception, server, simsetup, structure
from domino.backends.base import RobotError
from domino.backends.sim import SimRobot
from domino.config import Config
from domino.executor import Executor


def test_wrist_projection():
    cfg = Config.load(calib=None, overrides={"camera": {"fx": 570.0, "fy": 480.0, "cx": 296.3, "cy": 251.7,
                                                          "mount": {"xyz": [0, -0.145, 0.030]}}})
    tag = {"id": 7, "size": .075, "xy": [.49, .025], "yaw": .3, "dictionary": "DICT_4X4_250"}
    sim = SimRobot(cfg, [], tag=tag)
    try:
        frame, Tbc = Executor(cfg, sim).look([.51, 0], .47)
        np.testing.assert_allclose(frame.K, cfg.K)
        corners = calibration.find_tags(frame.color, [tag["dictionary"]])[0]["corners"]
        printed = calibration._obj(tag["size"]) @ geometry.rot_z(tag["yaw"]).T
        printed += [*tag["xy"], cfg.table_z + .00015]
        predicted = perception.project(printed, Tbc, cfg.K)
        assert np.linalg.norm(corners - predicted, axis=1).max() < 1.0, (corners, predicted)
    finally:
        sim.close()


def run_twin(st, design, speed, record, runs, *, should_succeed=True):
    start = time.monotonic()
    req = {"structure": design.to_json(), "source": "scan", "speed": speed, "guard": True, "verify": True}
    if not record:
        req["record_video"] = False  # existing API clients omit this field and receive an MP4
    server.api_sim_start(req)
    job = st.jobs.current
    job.thread.join(500)
    elapsed = time.monotonic() - start
    assert not job.thread.is_alive(), "simulation still running"
    assert job.result and job.result["ok"] == should_succeed, job.error
    assert job.result["twin"] and job.result["guarded"] and st.sim_feed.latest()
    assert job.result["stock_source"] == job.progress["stock_source"] == {
        "source": "scan", "scan_job": st.scan.get("job"), "scanned_at": st.scan.get("time"),
        "count": len(st.scan["kinds"])}
    assert job.result["record_video"] == record and "gl_renderer" in job.result
    st.rec.note.assert_any_call("twin_rendering", job=job.id, gl_renderer=job.result["gl_renderer"], record_video=record)
    assert bool(st.last_sim_ok) == should_succeed
    if record:
        assert job.result["video"] and not job.result["image"]
        clip = cv2.VideoCapture(str(runs / job.id / "rollout.mp4"))
        try:
            assert clip.read()[0], "rollout video is unreadable"
        finally:
            clip.release()
    else:
        assert job.result["image"] and not job.result["video"]
        saved = cv2.imread(str(runs / job.id / "final.jpg"))
        assert saved is not None and np.ptp(saved) > 0
        assert not (runs / job.id / "rollout.mp4").exists()
    return job.result, elapsed


def main():
    test_wrist_projection()
    # On a partial build the unfilled target precedes a placed one of the same material.
    # It must not claim either that block or one sitting in the supply area.
    poses = [np.eye(4), np.eye(4)]
    poses[1][0, 3] = .050
    supply_pose = np.eye(4)
    supply_pose[0, 3] = .46
    errors = simsetup.placement_errors(poses, [poses[1], supply_pose], ["thick"] * 2, ["thick"] * 2,
                                      placed_targets={1})
    assert errors[0]["pos_mm"] is None and errors[0]["status"] == "no_confirmed_placement"
    assert errors[1]["ok"] and errors[1]["pos_mm"] == 0.
    st = server.AppState()
    cfg = st.cfg = Config.load(calib=None, overrides={"block_set": "mixed"})
    st.gw = server.GripperWorld(cfg, max(12, sum(cfg.inventory.values())))
    st.rec = Mock()
    plane = perception.Plane.level(cfg.table_z)
    with TemporaryDirectory() as tmp, patch.object(server, "ST", st), patch.object(server, "RUNS_DIR", Path(tmp)):
        for name, speed in (("stairs", .30), ("pillars", .60)):
            design = generator.preset(name, cfg)
            kinds = simsetup.supply_kinds(cfg, 11, 37, [b.kind for b in design.blocks])
            stock = simsetup.random_supply(cfg, len(kinds), 37, ["flat"] * len(kinds), kinds=kinds, plane=plane)
            st.scan = {"poses": [T.tolist() for T in stock], "kinds": kinds, "plane": plane}
            full, t_full = run_twin(st, design, speed, True, Path(tmp))
            quick, t_quick = run_twin(st, design, speed, False, Path(tmp))
            assert full["report"]["robot_time"] == quick["report"]["robot_time"]
            for key in ("pos_mm", "ang_deg"):
                np.testing.assert_allclose([e[key] for e in full["placement"]], [e[key] for e in quick["placement"]], atol=1e-7)
            print(f"{name} at {speed:.0%}: recorded {t_full:.2f} s, Step ② {t_quick:.2f} s, same physical placements", flush=True)
        one = structure.make([("flat", 0, 0, 0)], cfg, kinds=["thin"])
        for fault, valid in ((patch.object(SimRobot, "capture", side_effect=RobotError("wrist depth unavailable")), False),
                             (patch.object(SimRobot, "render_build", side_effect=RuntimeError("photo renderer")), True),
                             (patch.object(cv2, "imwrite", return_value=False), True)):
            with fault:
                server.api_sim_start({"structure": one.to_json(), "source": "scan", "record_video": False})
                job = st.jobs.current
                job.thread.join(60)
            assert job.result["ok"] == valid and bool(st.last_sim_ok) == valid, job.error
            if valid:
                assert job.result["image"] is None and all(e["ok"] for e in job.result["placement"])
            else:
                assert "wrist depth unavailable" in job.error
                assert job.result["placement"][0]["status"] == "no_confirmed_placement"
        # Distinguish missing simulated observations from missing pieces in the Step 7 snapshot.
        detect = perception.detect_blocks
        def no_thin(*args, **kw):
            dets, overlay, table, info = detect(*args, **kw)
            return [d for d in dets if d.kind != "thin"], overlay, table, info
        with patch.object(perception, "detect_blocks", side_effect=no_thin):
            failed, _ = run_twin(st, one, speed, False, Path(tmp), should_succeed=False)
        assert "simulated wrist did not confirm" in failed["report"]["error"], failed["report"]
        # A quick check must still reject a table with insufficient thin stock and clear the last success.
        st.scan.update(poses=[T.tolist() for T, k in zip(stock, kinds) if k == "thick"], kinds=[k for k in kinds if k == "thick"])
        with patch.object(SimRobot, "gl_renderer_name", return_value=None):
            failed, _ = run_twin(st, design, speed, False, Path(tmp), should_succeed=False)
        assert "thin 0 in the snapshot" in failed["report"]["error"], failed["report"]
        print("PASS: insufficient stock blocked execution after a previous successful twin")


if __name__ == "__main__":
    main()
