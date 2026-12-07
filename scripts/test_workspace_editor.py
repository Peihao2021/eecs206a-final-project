"""Check camera-to-table editing, optimistic saves, and invalidation. --serve PORT uses only a simulated wrist."""
import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from fastapi import HTTPException

from domino import config, server, simsetup
from domino.backends.sim import SimRobot
from domino.executor import Executor


class BenchWrist(SimRobot):
    def preview(self):
        return self.capture()

    def status(self):
        return {"joint_age": 0, "controller": True, "gripper": True, "color_age": 0, "depth_age": 0}


def run(port):
    with TemporaryDirectory() as tmp, patch.object(config, "CALIB_DIR", Path(tmp)), patch.dict(os.environ, {"DOMINO_ROBOT":"area_bench"}):
        app = server.AppState()
        cfg = app.cfg
        app.plane = simsetup.tilted_table(cfg, 1.2, .6)
        physical_marker = {"id": 23, "dictionary": "DICT_4X4_250", "size": 0.047,
                           "xy": [0.53, 0.34], "yaw": np.radians(-42)}
        wrist = BenchWrist(cfg, [], table_plane=app.plane, corner_tag=physical_marker)
        app.robot = wrist
        try:
            ex = Executor(cfg, wrist)
            q, _ = ex.look_q([.50, .03], .50)
            wrist.sc.set_arm(wrist.d, q)
            wrist.d.ctrl[wrist.sc.act_pos] = q
            wrist.wait(.25)
            config.Config.write_calibration("area_bench", {"workspace": {"observe_q": q.tolist()}},
                                            step=("workspace","observe","handeye","touch"))
            app.reload()
            with patch.object(server, "ST", app):
                if port:
                    import uvicorn
                    uvicorn.run(server.app, host="127.0.0.1", port=port, log_level="warning")
                    return
                snap = server.workspace_editor()
                H, Hi = map(np.array, (snap["projection"],snap["inverse"]))
                f = wrist.preview()
                camera = ex.T_base_cam(f.q)
                for x,y in ((.49,.03),(.48,-.04),(.53,.02)):
                    pixel = H @ [x,y,1]
                    recovered = Hi @ (pixel/pixel[2])
                    assert np.allclose(recovered[:2]/recovered[2],[x,y])
                    assert np.allclose(server.C.pixel_to_table(pixel[:2]/pixel[2],f.q,f.K,camera,app.plane), [x,y], atol=1e-5)
                config.Config.write_calibration("area_bench", {"workspace": {"corner_marker": {"marker_id":23}}})
                app.reload()
                current = server.workspace_editor()
                app.last_sim_ok = "accepted twin"
                server.api_real_workspace({"action":"set", **current["areas"], "version":current["version"]})
                assert app.last_sim_ok == "accepted twin"
                yaw = current["areas"]["supply"]["yaw_deg"]
                result = server.api_real_workspace({"action":"click","target":"supply","u":.48,"v":.52,
                                                    "version":current["version"]})
                assert result["workspace"]["supply"]["yaw_deg"] == yaw and result["workspace"]["corner_marker"]
                try:
                    server.api_real_workspace({"action":"set","version":current["version"],"build":{"yaw_deg":8}})
                    raise AssertionError("stale editor save succeeded")
                except HTTPException as e:
                    assert e.status_code == 409
                new = server.api_real_workspace({"action":"set","build":{"yaw_deg":35}})
                assert new["workspace"]["corner_marker"] is None and new["workspace"]["build"]["yaw_deg"]==35
                area = new["workspace"]["build"]
                register = {"action": "register", "mode": "saved_area", "corner": "+x+y", "size_mm": 47}
                wrist.close()   # let the job thread own a fresh simulated-camera GL context
                server.api_workspace_marker(register)
                app.jobs.current.thread.join(30)
                assert app.jobs.current.state == "done", app.jobs.current.error
                app.reload()
                reference = app.cfg["workspace"]["corner_marker"]
                assert reference["mode"] == "saved_area" and reference["size_mm"] == 47
                assert app.cfg["workspace"]["build"] == area
                np.testing.assert_allclose(np.array(reference["T_base_tag"])[:2, 3], physical_marker["xy"], atol=0.001)
                material = app.cfg.default_kind
                design = {"blocks": [{"kind": material, "orient": "flat", "yaw": 0, "x": 0, "y": 0,
                                      "z": app.cfg.dims_for(material)[2] * 500}]}
                app.cfg["sim"].update(video_size=[320, 180], video_speedup=15)
                with patch.object(server, "RUNS_DIR", Path(tmp)):
                    server.api_sim_start({"structure": design, "stock_pose": "flat", "blocks": 1})
                    app.jobs.current.thread.join(40)
                    sim_job = app.jobs.current
                    assert sim_job.state == "done", sim_job.error
                    assert sim_job.result["placement"][0]["ok"]
                    assert all(c["status"] == "aligned" for c in sim_job.result["report"]["marker_checks"])
                # A moved or swapped print must not silently revive an old reference on a failed registration.
                server.api_workspace_marker({**register, "size_mm": 39})
                app.jobs.current.thread.join(30)
                assert app.jobs.current.state == "failed" and "observed sides" in app.jobs.current.error
                app.reload()
                assert app.cfg["workspace"]["corner_marker"] is None and app.cfg["workspace"]["build"] == area
                try:
                    server.api_real_workspace({"action":"set","supply":{"center":[float('nan'),0]}})
                    raise AssertionError("nonfinite position saved")
                except HTTPException as e:
                    assert e.status_code == 400
        finally:
            wrist.close()
    print("PASS: tilted table projection, translation without rotation, stale save rejection, marker invalidation and finite geometry")


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--serve', type=int)
    run(ap.parse_args().serve)
