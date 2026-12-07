"""End-to-end test of the REAL-robot code path against scripts/fake_lab.py, driven through the web API
exactly like a user clicking through the "Real robot" tab:

    connect -> observe pose -> finger direction -> camera calibration -> touch-off (force) -> work areas
            -> scan -> digital-twin simulation -> execute -> pack lab data -> compare with the ground truth

The fake lab is deliberately imperfect, like the real station: camera 14 cm off the tool axis, depth image
4 % short, joint encoder offsets, table tilted 0.5 deg, gripper longer than nominal, fingers turned 90 deg
with respect to the software default.

Prerequisites (two terminals with a ROS 2 Python that also has mujoco/opencv):
    python scripts/fake_lab.py --rate 4
    python bridge/ros2_bridge.py --port 5761
Then:  .venv/bin/python scripts/test_fake_lab.py [preset or saved design.json]  (E2E_GUARD=1: set blocks down by feel)
To test the offset 47 mm print in fake_lab.py's example, set E2E_CORNER=+x+y,
E2E_MARKER_MODE=saved_area and E2E_MARKER_SIZE_MM=47. Set E2E_RELEASE_TRIM_MM=table,stack
in millimetres to exercise manual release adjustments in the same build.
For demo timing start fake_lab.py with --rate 1, then set E2E_SPEED=0.30 and E2E_RECORD_VIDEO=0.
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

PORT = int(os.environ.get("E2E_PORT", "8021"))
BASE = f"http://127.0.0.1:{PORT}"
STATE = Path(os.environ.get("FAKE_LAB_STATE", "/tmp/fake_lab_state.json"))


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
            print(f"    {title} elapsed {j['elapsed']:.1f} s")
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


def verify_scanned_poses(detections, state):
    """Match by physical location first so swapping two material or pose labels fails."""
    poses = np.asarray(state["blocks"])
    xy = np.asarray([[d["x"], d["y"]] for d in detections])
    distances = np.linalg.norm(xy[:, None] - poses[None, :, :2, 3], axis=2)
    matches = distances.argmin(axis=1)
    assert len(detections) == len(poses) == len(set(matches)), "missing or duplicate supply detection"
    errors = []
    for detection, index, row in zip(detections, matches, distances):
        kind = state["block_kinds"][index]
        orient, yaw, _ = g.classify_block_R(poses[index, :3, :3])
        assert (detection["kind"], detection["orient"]) == (kind, orient), (index, detection, kind, orient)
        xy_mm = 1000 * row[index]
        yaw_deg = abs(np.degrees(g.wrap_pi(2 * (detection["yaw"] - yaw)))) / 2
        assert xy_mm < 6 and yaw_deg < 8, (index, detection, xy_mm, yaw_deg)
        errors.append((xy_mm, yaw_deg))
    return np.asarray(errors)


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "gate"
    saved_design = json.loads(Path(target).read_text()) if Path(target).suffix == ".json" else None
    from uuid import uuid4
    robot = f"fakelab_{uuid4().hex[:10]}"
    env = dict(os.environ, DOMINO_ROBOT=robot, DOMINO_BRIDGE_PORT=os.environ.get("DOMINO_BRIDGE_PORT", "5761"))
    env.pop("PYTHONPATH", None)
    with STATE.with_name(f"{STATE.stem}_server_{PORT}.log").open("w") as log:
        srv = subprocess.Popen([str(ROOT / ".venv/bin/python"), "-m", "domino.server", "--no-browser", "--port", str(PORT)],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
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
        print(f"    joints/controller/gripper ok, camera {b['color_size']}, FK vs TF {st.get('fk_check_mm')} mm, "
              f"wrist force signal: {st['force']}")
        call("/api/real/gripper", {"action": "set", "closed": False})
        print("[2] save observe pose")
        call("/api/real/observe", {"action": "save"})
        print("[3] finger direction (answering what a person would see)")
        from domino.kinematics import UR
        true_cfg = Config.load(calib=None)
        Tf = UR.from_config(true_cfg).fk_flange(np.array(st["q"]))
        a_true = np.radians(tr["closing_axis_deg"])
        c = Tf[:3, :3] @ np.array([-np.sin(a_true), np.cos(a_true), 0.0])
        rad = Tf[:2, 3] / np.linalg.norm(Tf[:2, 3])
        answer = "radial" if abs(c[:2] @ rad) > 0.7 else "tangential"
        st = call("/api/real/gripper", {"action": "direction", "answer": answer})
        got = st["gripper"]["closing_axis_deg"]
        print(f"    answered '{answer}' -> closing axis {got:.0f} deg (truth {tr['closing_axis_deg']:.0f} deg)")
        assert abs(((got - tr["closing_axis_deg"] + 90) % 180) - 90) < 1, "finger direction is wrong"
        print("[4] camera calibration (tag side entered: 150 mm)")
        call("/api/real/calib/handeye", {"tag_size_mm": 150})
        j = wait_job("camera calibration")
        cfg = Config.load(calib=robot)
        X, Xt = cfg.T_flange_cam, np.array(tr["T_flange_cam"])
        e_t = np.linalg.norm(X[:3, 3] - Xt[:3, 3]) * 1000
        e_r = np.degrees(g.rot_angle(X[:3, :3], Xt[:3, :3]))
        print(f"    camera mount error vs truth: {e_t:.2f} mm, {e_r:.3f} deg; depth correction {cfg.depth_fit}; "
              f"table z {cfg.table_z * 1000:.2f} mm (truth {tr['table_z'] * 1000:.2f} at the centre)")
        assert e_t < 4.0 and e_r < 0.6, "hand-eye result is off"
        assert cfg.depth_fit is not None and abs(cfg.depth_fit[0] * 0.4 + cfg.depth_fit[1] * 0.16 - 0.4 / 0.962) < 0.002, \
            "the 4 % depth error was not found"
        print("[5] fingertip touch-off (automatic, wrist force)")
        r = call("/api/real/calib/touch", {"action": "approach"}, timeout=120)
        for l in r["log"]:
            print(f"      | {l}")
        r = call("/api/real/calib/touch", {"action": "auto"}, timeout=180)
        for l in r["log"]:
            print(f"      | {l}")
        print(f"    gripper length {r['gripper_length_mm']:.2f} mm (truth {tr['gripper_length'] * 1000:.2f})")
        assert abs(r["gripper_length_mm"] - tr["gripper_length"] * 1000) < 1.5
        print("[6] work areas")
        r = call("/api/real/workspace", {"action": "click", "target": "build", "u": 0.5, "v": 0.5})
        print(f"    click at the image centre -> build centre {np.round(r['workspace']['build']['center'], 3)}")
        ws = true_cfg["workspace"]
        r = call("/api/real/workspace", {"action": "set", "build": {"center": ws["build"]["center"], "yaw_deg": ws["build"]["yaw_deg"]},
                                         "supply": {"center": ws["supply"]["center"], "yaw_deg": ws["supply"]["yaw_deg"],
                                                    "size": ws["supply"]["size"]}})
        print(f"    areas set; warnings: {r.get('warnings')}")
        corner = os.environ.get("E2E_CORNER")
        if corner:
            mode = os.environ.get("E2E_MARKER_MODE", "printed_corner")
            size_mm = float(os.environ.get("E2E_MARKER_SIZE_MM", 50))
            saved_build = r["workspace"]["build"]
            call("/api/real/workspace/marker", {"action": "register", "corner": corner, "mode": mode, "size_mm": size_mm})
            wait_job("corner registration")
            w = call("/api/real/status")["workspace"]
            ref = w["corner_marker"]
            assert (ref["corner"], ref["mode"], ref["size_mm"]) == (corner, mode, size_mm)
            if mode == "saved_area":
                assert w["build"] == saved_build, "registration moved the user-defined build area"
            assert np.linalg.norm(np.array(w["build"]["center"]) - ws["build"]["center"]) < .005
            print(f"    registered {ref['size_mm']:g} mm marker ({mode}); build centre {w['build']['center']}")
        demo_started = time.monotonic()
        print("[7] scan the table")
        s = saved_design if saved_design is not None else call(f"/api/preset/{target}")
        speed = float(os.environ.get("E2E_SPEED", "0.5"))
        call("/api/real/scan", {"structure": s, "speed": speed})
        j = wait_job("scan")
        assert j["result"]["speed"] == speed
        print(f"    {j['result']['count']} blocks found ({j['result']['upright']} upright)")
        assert j["result"]["count"] == len(tr["blocks"])
        from collections import Counter
        seen = call("/api/real/status")["scan"]["detections"]
        xy_max, yaw_max = verify_scanned_poses(seen, truth()).max(axis=0)
        print(f"    every scanned material and resting pose matched; max XY {xy_max:.2f} mm, max yaw {yaw_max:.2f} deg")
        stock = j["result"]["inventory"]["by_kind"]
        needs = Counter(b.get("kind") or true_cfg.default_kind for b in s["blocks"])
        assert all(stock[k]["available"] == n for k, n in Counter(tr["block_kinds"]).items()), stock
        assert all(stock[k]["needed"] == n for k, n in needs.items()), (stock, needs)
        trim_spec = os.environ.get("E2E_RELEASE_TRIM_MM")
        if trim_spec:
            table, stack = (float(v) for v in trim_spec.split(","))
            trims = {"table": table, "stack": stack}
            assert call("/api/real/release-trim", trims)["release_trim_mm"] == trims
            assert call("/api/real/status")["scan"]["detections"] == seen
        else:
            trims = call("/api/real/status")["release_trim_mm"]
        print(f"[8] digital-twin simulation of '{target}' ({len(s['blocks'])} blocks)")
        guard = os.environ.get("E2E_GUARD") == "1"
        record_video = os.environ.get("E2E_RECORD_VIDEO", "1") != "0"
        call("/api/sim/start", {"structure": s, "source": "scan", "speed": speed, "guard": guard,
                                "record_video": record_video})
        j = wait_job("sim")
        assert j["result"]["ok"], j["result"]
        assert j["result"]["release_trim_mm"] == trims and j["result"]["guarded"] == guard
        print(f"    sim ok, video {j['result']['video']}")
        print("[9] EXECUTE on the (fake) real robot")
        call("/api/real/execute", {"structure": s, "speed": speed, "guard": guard, "verify": True})
        j = wait_job("real", timeout=1500)
        assert j["result"]["ok"], j["result"]
        assert j["result"]["release_trim_mm"] == trims and j["result"]["guarded"] == guard
        last_open = j["progress"]["release_height"]
        assert abs(last_open["measured_z_mm"] - last_open["expected_open_z_mm"]) <= 3, last_open
        assert (last_open["contact_z_mm"] is not None) == guard, last_open
        print(f"    scan button to finished physical execution: {time.monotonic() - demo_started:.1f} s")
        assert j["progress"]["inventory"] == j["result"]["report"]["inventory"]
        if corner:
            checks = j["result"]["report"]["marker_checks"]
            placed = {c["block"] for c in checks if c["phase"] == "placement" and c["status"] == "aligned"}
            assert placed == set(range(len(s["blocks"]))), checks
            print(f"    fixed corner confirmed after all {len(placed)} placements")
        time.sleep(1.5)
        # ground truth evaluation in the fake lab's true frame (the table is tilted)
        from domino.perception import Plane
        from domino.structure import Structure
        true_cfg = Config.load(calib=None, overrides={"workspace": {"table_z": tr["table_z"]}})
        plane = Plane(np.array(tr["plane"]["n"]), tr["plane"]["d"]) if tr.get("plane") else None
        structure = Structure.from_json(s)
        targets = A.target_poses(structure, true_cfg, simsetup.true_build_frame(true_cfg, plane))
        got = truth()
        errs = simsetup.placement_errors(targets, [np.array(T) for T in got["blocks"]],
                                         [b.kind or true_cfg.default_kind for b in structure.blocks], got["block_kinds"])
        for e in errs:
            if e["pos_mm"] is None:
                print(f"    block {e['block']}: matching material missing")
            else:
                print(f"    block {e['block']}: {e['pos_mm']:.2f} mm, {e['ang_deg']:.2f} deg {'OK' if e['ok'] else 'BAD'}")
        ok = all(e["ok"] for e in errs)
        print("[10] pack lab data")
        r = call("/api/real/bundle", {}, timeout=120)
        import zipfile
        with zipfile.ZipFile(r["path"]) as archive:
            names = archive.namelist()
            events = [event for name in names if name.endswith("/index.jsonl") for line in archive.read(name).splitlines()
                      if (event := json.loads(line)).get("job") == j["id"]]
            openings = [e for e in events if e["kind"] == "release_height"]
            released = {e["release_site"] for e in openings if e["release_site"] is not None}
            assert released == set(range(len(s["blocks"]))), openings
            timing, = [e for e in events if e["kind"] == "job_timing"]
            views = [e for e in events if e["kind"] == "camera_view_time"]
            assert timing["state"] == "done" and abs(timing["wall_s"] - j["elapsed"]) < 0.1
            assert len(views) == sum(v["attempts"] for v in timing["camera_views"].values()) > 0
            assert any(e["kind"] == "trajectory_time" and e["planned_s"] > 0 and e["wall_s"] > 0 for e in events)
        n_frames = sum(n.endswith("_d.png") for n in names)
        print(f"    {r['path']} ({r['size_mb']:.1f} MB): {n_frames} RGB-D frames, "
              f"log: {any(n.endswith('log.txt') for n in names)}, calibration: {any(n.startswith('calibration/') for n in names)}")
        assert n_frames > 20 and any(n.endswith("log.txt") for n in names)
        Path(r["path"]).unlink(missing_ok=True)
        print(f"\n{'PASS' if ok else 'FAIL'}: real-robot pipeline on the fake lab, robot time "
              f"{j['result']['report']['robot_time']:.0f} s, wall {time.time() - t_all:.0f} s")
        return 0 if ok else 1
    finally:
        srv.terminate()
        (CALIB_DIR / f"{robot}.json").unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
