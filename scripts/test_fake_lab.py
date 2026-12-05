"""End-to-end test of the REAL-robot code path against scripts/fake_lab.py, driven through the web API
exactly like a user clicking through the "Real robot" tab:

    connect -> gripper state -> observe pose -> hand-eye -> touch-off -> work areas -> scan
            -> digital-twin simulation -> execute -> compare with the fake lab's ground truth

Prerequisites (two terminals with a ROS 2 Python that also has mujoco/opencv):
    python scripts/fake_lab.py --rate 4
    python bridge/ros2_bridge.py --port 5761
Then:  .venv/bin/python scripts/test_fake_lab.py [preset]
"""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from domino import assembly as A, generator as Gn, geometry as g, simsetup  # noqa: E402
from domino.config import CALIB_DIR, Config  # noqa: E402

PORT = 8021
BASE = f"http://127.0.0.1:{PORT}"
STATE = Path("/tmp/fake_lab_state.json")


def call(path, body=None, timeout=60):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path}: {json.loads(e.read().decode()).get('detail')}") from None


def wait_job(title, timeout=900):
    t0 = time.time()
    seen = 0
    while time.time() - t0 < timeout:
        j = call(f"/api/job?since={seen}")
        for l in j.get("log", []):
            print(f"      | {l['text']}")
        seen = j.get("log_next", seen)
        if j["state"] != "running":
            if j["state"] != "done":
                raise RuntimeError(f"{title}: {j['state']} - {j['error']}")
            return j
        time.sleep(0.5)
    raise RuntimeError(f"{title}: timeout")


def truth():
    for _ in range(20):
        try:
            return json.loads(STATE.read_text())
        except Exception:
            time.sleep(0.05)
    raise RuntimeError("fake lab state file not readable - is scripts/fake_lab.py running?")


def main():
    preset = sys.argv[1] if len(sys.argv) > 1 else "gate"
    (CALIB_DIR / "fakelab.json").unlink(missing_ok=True)
    env = dict(os.environ, DOMINO_ROBOT="fakelab", DOMINO_BRIDGE_PORT="5761")
    env.pop("PYTHONPATH", None)
    srv = subprocess.Popen([str(ROOT / ".venv/bin/python"), "-m", "domino.server", "--no-browser", "--port", str(PORT)],
                           cwd=ROOT, env=env, stdout=open("/tmp/fake_lab_server.log", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(60):
            try:
                call("/api/config")
                break
            except Exception:
                time.sleep(0.3)
        t_all = time.time()
        tr = truth()
        print("[1] connect")
        st = call("/api/real/connect", {})
        b = st["bridge"]
        assert b["controller"] and b["gripper"] and b["joint_age"] is not None, b
        print(f"    joints/controller/gripper ok, camera {b['color_size']}, FK vs TF {st.get('fk_check_mm')} mm")
        call("/api/real/gripper", {"action": "set", "closed": False})
        print("[2] save observe pose")
        call("/api/real/observe", {"action": "save"})
        print("[3] hand-eye calibration")
        call("/api/real/calib/handeye", {})
        j = wait_job("hand-eye")
        cfg = Config.load(calib="fakelab")
        X, Xt = cfg.T_flange_cam, np.array(tr["T_flange_cam"])
        e_t = np.linalg.norm(X[:3, 3] - Xt[:3, 3]) * 1000
        e_r = np.degrees(g.rot_angle(X[:3, :3], Xt[:3, :3]))
        print(f"    camera mount error vs truth: {e_t:.2f} mm, {e_r:.3f} deg; table z {cfg.table_z * 1000:.2f} mm "
              f"(truth {tr['table_z'] * 1000:.2f})")
        assert e_t < 3.0 and e_r < 0.5, "hand-eye result is off"
        print("[4] fingertip touch-off")
        call("/api/real/calib/touch", {"action": "approach"})
        time.sleep(0.6)
        for _ in range(80):
            gap = truth()["fingertip_gap"] * 1000
            if gap < 0.25:
                break
            step = -5 if gap > 6 else -1 if gap > 1.3 else -0.2
            call("/api/real/calib/touch", {"action": "jog", "dz_mm": step})
            time.sleep(0.35)
        r = call("/api/real/calib/touch", {"action": "set"})
        print(f"    gripper length {r['gripper_length_mm']:.2f} mm (truth {tr['gripper_length'] * 1000:.2f}), "
              f"contact gap was {gap:.2f} mm")
        assert abs(r["gripper_length_mm"] - tr["gripper_length"] * 1000) < 1.5
        print("[5] work areas")
        r = call("/api/real/workspace", {"action": "click", "target": "build", "u": 0.5, "v": 0.5})
        print(f"    click at the image centre -> build centre {np.round(r['workspace']['build']['center'], 3)}")
        true_cfg = Config.load(calib=None)
        ws = true_cfg["workspace"]
        r = call("/api/real/workspace", {"action": "set", "build": {"center": ws["build"]["center"], "yaw_deg": ws["build"]["yaw_deg"]},
                                         "supply": {"center": ws["supply"]["center"], "yaw_deg": ws["supply"]["yaw_deg"],
                                                    "size": ws["supply"]["size"]}})
        print(f"    areas set; warnings: {r.get('warnings')}")
        print("[6] scan the table")
        call("/api/real/scan", {})
        j = wait_job("scan")
        print(f"    {j['result']['count']} blocks found ({j['result']['upright']} upright)")
        assert j["result"]["count"] == len(tr["blocks"])
        s = call(f"/api/preset/{preset}")
        print(f"[7] digital-twin simulation of '{preset}' ({len(s['blocks'])} blocks)")
        call("/api/sim/start", {"structure": s, "source": "scan", "speed": 0.5})
        j = wait_job("sim")
        assert j["result"]["ok"], j["result"]
        print(f"    sim ok, video {j['result']['video']}")
        print("[8] EXECUTE on the (fake) real robot")
        call("/api/real/execute", {"structure": s, "speed": 0.5})
        j = wait_job("real", timeout=1500)
        assert j["result"]["ok"], j["result"]
        time.sleep(1.5)
        # ground truth evaluation in the fake lab's true frame
        from domino.structure import Structure
        true_cfg = Config.load(calib=None, overrides={"workspace": {"table_z": tr["table_z"]}})
        targets = A.target_poses(Structure.from_json(s), true_cfg)
        errs = simsetup.placement_errors(targets, [np.array(T) for T in truth()["blocks"]])
        for e in errs:
            print(f"    block {e['block']}: {e['pos_mm']:.2f} mm, {e['ang_deg']:.2f} deg {'OK' if e['ok'] else 'BAD'}")
        ok = all(e["ok"] for e in errs)
        print(f"\n{'PASS' if ok else 'FAIL'}: real-robot pipeline on the fake lab, robot time "
              f"{j['result']['report']['robot_time']:.0f} s, wall {time.time() - t_all:.0f} s")
        return 0 if ok else 1
    finally:
        srv.terminate()
        (CALIB_DIR / "fakelab.json").unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
