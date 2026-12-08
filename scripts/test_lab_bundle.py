"""Regression tests for the Lab Data API's session and latest-job exports."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi import HTTPException
from domino import config, perception, recorder, server, simsetup, structure


class LabBundleTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.runs = root / "runs"
        self.runs.mkdir()
        calib = root / "calibration"
        calib.mkdir()
        for station in ("current", "other"):
            (calib / f"{station}.json").write_text(json.dumps({"station": station}))
        (root / "default.yaml").write_text("profile: lab")
        self.app = server.AppState()
        for p in (patch.object(recorder, "RUNS_DIR", self.runs), patch.object(recorder, "CONFIG_DIR", root),
                  patch.object(config, "CALIB_DIR", calib), patch.dict(os.environ, {"DOMINO_ROBOT": "current"}),
                  patch.object(server, "ST", self.app), patch.object(server, "_status", return_value={"connected": True})):
            p.start()
            self.addCleanup(p.stop)
        self.bridge = self.runs / "bridge.log"
        self.bridge.write_text("before-session\n")
        self.frame = SimpleNamespace(color=np.zeros((8, 8, 3), np.uint8), depth=np.ones((8, 8)), q=np.zeros(6),
                                     K=np.eye(3), dist=None)

    def new_job(self, label, fail=False, started=None, resume=None):
        rec = self.app.rec

        def run(job):
            path = self.runs / job.id
            path.mkdir()
            (path / "structure.json").write_text(json.dumps({"label": label}))
            job.log(label)
            rec.frame(self.frame, label)
            rec.image(self.frame.color, label + " overlay")
            with self.bridge.open("a") as f:
                f.write(label + "\n")
            if started is not None:
                started.set()
                self.assertTrue(resume.wait(4))
            if fail:
                server._progress_hook(job)({"type": "build_marker", "check": {
                    "status": "unsafe", "pair_checks": [{"views": [1, 2], "heading_separation_deg": 60.,
                        "max_corner_mm": 4.3, "yaw_deg": .55, "dz_mm": 1.2, "tilt_deg": .8}]}})
                raise RuntimeError(label + " rejected")
            (path / "result.json").write_text(json.dumps({"ok": True}))

        job = self.app.jobs.start("scan", run, sink=rec.log)
        if started is None:
            job.thread.join(4)
            self.assertFalse(job.thread.is_alive())
        return job

    def entries(self, response):
        with ZipFile(response["path"]) as z:
            self.assertIsNone(z.testzip())
            files = {name: z.read(name) for name in z.namelist()}
        base = "sessions/" + response["session"]
        rows = [json.loads(line) for line in files[base + "/index.jsonl"].splitlines()]
        images = {base + "/" + r[k] for r in rows for k in ("color", "depth", "image") if k in r}
        self.assertEqual(images, {name for name in files if "/frames/" in name})
        self.assertEqual({name.split("/")[1] for name in files if name.startswith("sessions/")}, {response["session"]})
        info = json.loads(files["info.json"])
        self.assertEqual((info["scope"], info["session"], info["job"]), (response["scope"], response["session"], response["job"]))
        return files, rows, files[base + "/log.txt"].decode()

    def test_scope_is_the_active_recording_or_last_job(self):
        with self.assertRaises(HTTPException) as exc:
            server.api_real_bundle()
        self.assertEqual(exc.exception.status_code, 409)
        self.app.rec = recorder.Recorder()
        old = self.new_job("prior station session")
        self.app.rec = recorder.Recorder()
        with self.assertRaises(HTTPException) as exc:
            server.api_real_bundle({"scope": "latest_job"})
        self.assertEqual(exc.exception.status_code, 409)
        first = self.new_job("first current scan")
        self.app.rec.log("touch between jobs")
        last = self.new_job("failed current scan", fail=True)
        self.app.rec.log("touch after both jobs")
        self.app.rec.note("touch")
        self.app.rec.frame(self.frame, "outside job")
        (self.app.rec.root / "frames" / "pending.jpg").touch()
        with self.bridge.open("a") as f:
            f.write("outside job\n")
        files, rows, log = self.entries(server.api_real_bundle())
        self.assertEqual({r["label"] for r in rows if r["kind"] == "frame"},
                         {"first current scan", "failed current scan", "outside job"})
        self.assertIn("touch between jobs", log)
        self.assertIn("touch after both jobs", log)
        self.assertNotIn("prior station session", log)
        self.assertEqual(files["misc/bridge.log"], b"first current scan\nfailed current scan\noutside job\n")
        self.assertIn(f"jobs/{first.id}/result.json", files)
        self.assertIn(f"jobs/{last.id}/structure.json", files)
        self.assertNotIn(f"jobs/{old.id}/result.json", files)
        self.assertIn("calibration/current.json", files)
        self.assertNotIn("calibration/other.json", files)
        response = server.api_real_bundle({"scope": "latest_job"})
        self.assertEqual(response["job"], last.id)
        files, rows, log = self.entries(response)
        self.assertEqual({r["label"] for r in rows if r["kind"] == "frame"}, {"failed current scan"})
        self.assertEqual([r["state"] for r in rows if r["kind"] == "job_timing"], ["failed"])
        self.assertEqual(self.app.scan_error, last.error)
        self.assertEqual(next(r["error"] for r in rows if r["kind"] == "job_timing"), last.error)
        marker, = (r for r in rows if r["kind"] == "build_marker")
        self.assertEqual(marker["job"], last.id)
        self.assertEqual(marker["status"], "unsafe")
        self.assertEqual(marker["pair_checks"], last.progress["build_marker"]["pair_checks"])
        self.assertEqual(marker["pair_checks"][0]["max_corner_mm"], 4.3)
        self.assertIn("failed current scan rejected", log)
        self.assertNotIn("first current scan", log)
        self.assertNotIn("touch after both jobs", log)
        self.assertEqual(files["misc/bridge.log"], b"failed current scan\n")
        self.assertEqual([n for n in files if n.startswith("jobs/")], [f"jobs/{last.id}/structure.json"])
        self.new_job("successful rescan")
        self.assertIsNone(self.app.scan_error)
        self.assertIsNone(self.app.last_marker_check)

    def test_concurrent_exports_of_a_running_job(self):
        self.app.rec = recorder.Recorder()
        started, resume = Event(), Event()
        job = self.new_job("active", started=started, resume=resume)
        try:
            self.assertTrue(started.wait(2))
            with ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(lambda _: server.api_real_bundle({"scope": "latest_job"}), range(2)))
            self.assertNotEqual(results[0]["path"], results[1]["path"])
            for res in results:
                files, rows, log = self.entries(res)
                self.assertIn("active", log)
                self.assertNotIn("job_timing", {r["kind"] for r in rows})
                self.assertIn(f"jobs/{job.id}/structure.json", files)
                self.assertNotIn(f"jobs/{job.id}/result.json", files)
        finally:
            resume.set()
            job.thread.join(4)
        files, _, _ = self.entries(server.api_real_bundle({"scope": "latest_job"}))
        self.assertIn(f"jobs/{job.id}/result.json", files)
        self.assertEqual(list(self.runs.glob("*.part")), [])

    def test_latest_twin_contains_its_exact_input(self):
        self.app.rec = recorder.Recorder()
        source = self.new_job("previous real scan")
        cfg = self.app.cfg
        design = structure.make([("flat", 0, 0, 0)], cfg)
        plane = perception.Plane.level(cfg.table_z)
        kinds = [cfg.default_kind] * 2
        poses = [T.tolist() for T in simsetup.random_supply(cfg, 2, 7, kinds=kinds, plane=plane)]
        self.app.scan = {"job": source.id, "time": 1234., "poses": poses, "kinds": kinds, "plane": plane}
        req = {"source": "scan", "structure": design.to_json(), "speed": .3, "verify": False,
               "guard": True, "record_video": False}
        with self.assertRaises(HTTPException) as exc:
            server.api_sim_start(dict(req, scan_job="replaced-snapshot"))
        self.assertEqual(exc.exception.status_code, 409)
        self.assertIs(self.app.jobs.current, source)
        # A new scan can also arrive during request validation.
        snapshot = self.app.scan
        fingerprint = server._fingerprint

        def replace_scan(*args):
            self.app.scan = dict(snapshot, job="new-scan")
            return fingerprint(*args)

        with patch.object(server, "_fingerprint", side_effect=replace_scan), self.assertRaises(HTTPException) as exc:
            server.api_sim_start(dict(req, scan_job=source.id))
        self.assertEqual(exc.exception.status_code, 409)
        self.assertIs(self.app.jobs.current, source)
        self.app.scan = snapshot

        # Even a failure before the first rendered view needs the input to replay it.
        with patch.object(server, "RUNS_DIR", self.runs), patch.object(server.S, "gl_available", return_value=False):
            server.api_sim_start(dict(req, scan_job=source.id, seed="unused", blocks=-8, stock_pose="unused"))
            sim = self.app.jobs.current
            sim.thread.join(4)
        self.assertEqual(sim.progress["stock_source"], {"source": "scan", "scan_job": source.id,
                                                       "scanned_at": 1234., "count": 2})
        files, rows, _ = self.entries(server.api_real_bundle({"scope": "latest_job"}))
        twin, = (r for r in rows if r["kind"] == "twin_input")
        self.assertEqual((twin["job"], twin["source_scan_job"]), (sim.id, source.id))
        self.assertEqual((twin["poses"], twin["kinds"]), (poses, kinds))
        self.assertEqual(twin["plane"], {"n": plane.n.tolist(), "d": plane.d})
        self.assertEqual(twin["build_frame"], simsetup.true_build_frame(cfg, plane).tolist())
        self.assertEqual((twin["speed"], twin["guarded"], twin["verify"], twin["marker_visible"]),
                         (.3, True, False, False))
        self.assertIn(f"jobs/{sim.id}/structure.json", files)
        self.assertFalse(any(key.startswith(f"jobs/{source.id}/") for key in files))

        # A generated simulation may run while this exact scan remains loaded.
        with patch.object(server, "RUNS_DIR", self.runs), patch.object(server.S, "gl_available", return_value=False):
            server.api_sim_start(dict(req, source="random", seed=19, blocks=3, stock_pose="side"))
            generated = self.app.jobs.current
            generated.thread.join(4)
        self.assertEqual(generated.progress["stock_source"], {"source": "random", "seed": 19,
                                                              "count": 3, "starting_poses": "side"})
        self.assertEqual(self.app.scan["job"], source.id)


if __name__ == "__main__":
    unittest.main(verbosity=2)
