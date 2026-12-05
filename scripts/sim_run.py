"""Run one full simulated rollout from the command line.

    python scripts/sim_run.py --preset bridge --video runs/bridge.mp4
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np  # noqa: E402

from domino import assembly as A  # noqa: E402
from domino import simsetup, structure as St  # noqa: E402
from domino.backends.sim import SimRobot  # noqa: E402
from domino.config import Config  # noqa: E402
from domino.executor import Executor  # noqa: E402
from domino.video import VideoSink  # noqa: E402

SPECS = {
    "bridge": [("upright", 90, -20, 0), ("upright", 90, 20, 0), ("flat", 0, 0, 0)],
    "single_up": [("upright", 0, 0, 0)],
    "single_side": [("side", 0, 0, 0)],
    "single_flat": [("flat", 0, 0, 0)],
    "mix3": [("upright", 0, -60, 0), ("side", 0, 0, 0), ("flat", 90, 60, 0)],
    "tower4x": [("flat", 0, 0, 0), ("flat", 90, 0, 0), ("flat", 0, 0, 0), ("flat", 90, 0, 0)],
    "arch10": [("upright", 90, -45, 0), ("upright", 90, -5, 0), ("upright", 90, 5, 0), ("upright", 90, 45, 0),
               ("flat", 0, -25, 0), ("flat", 0, 25, 0), ("upright", 90, -25, 0), ("upright", 90, 25, 0),
               ("flat", 0, 0, 0), ("side", 0, 0, 0)],
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="bridge")
    ap.add_argument("--json", default=None, help="structure json file instead of a preset")
    ap.add_argument("--video", default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()
    cfg = Config.load(calib=None)
    dm = cfg.dims * 1000
    if args.json:
        s = St.Structure.from_json(json.loads(Path(args.json).read_text()))
    else:
        s = St.make(SPECS[args.preset], dm, args.preset)
    supply = simsetup.random_supply(cfg, args.blocks, args.seed)
    video = VideoSink(Path(args.video), cfg["sim"]["video_fps"]) if args.video else None
    t0 = time.time()
    sim = SimRobot(cfg, supply, video=video)
    ex = Executor(cfg, sim, log=(lambda m: None) if args.quiet else print)
    if args.speed:
        ex.set_speed(args.speed)
    rep = ex.run(s)
    targets = A.target_poses(s, ex.cfg, ex.T_base_build)
    sim.wait(0.5)
    errs = simsetup.placement_errors(targets, sim.block_poses())
    sim.close()
    ok = rep.ok and all(e["ok"] for e in errs)
    print(f"\n[{args.preset}] ok={ok} planner_ok={rep.ok} error='{rep.error}' wall={time.time() - t0:.1f}s "
          f"robot_time={rep.robot_time:.0f}s collision_checks={ex.world.checks}")
    for e in errs:
        print(f"  block {e['block']}: pos {e['pos_mm']:.2f} mm  ang {e['ang_deg']:.2f} deg  {'OK' if e['ok'] else 'BAD'}")
    if rep.verify:
        print("  verify:", [(b.get("block"), round(b.get("match", -1), 2), round(b.get("dz_mm", 0), 1)) for b in rep.verify["blocks"]])
    sys.exit(0 if ok else 1)
