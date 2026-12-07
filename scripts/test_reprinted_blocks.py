"""Build the lab's seven-block bridge with lying stock and independently varied block masses.

    .venv/bin/python scripts/test_reprinted_blocks.py
    .venv/bin/python scripts/test_reprinted_blocks.py --mass-g 16.5 44 --seed 21 --guarded

Mass pairs are (thin, thick) in grams. Only the simulated plant gets the reprint masses,
so the simulated controller uses the site's configured masses just as before weighing a batch.
The model assumes the configured outer dimensions and friction and uniform mass distribution.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from domino import assembly, generator, simsetup
from domino.backends.sim import SimRobot
from domino.config import Config
from domino.executor import Executor


def build(cfg, masses_g, seed, verbose):
    mass = {kind: grams * 0.001 for kind, grams in zip(("thin", "thick"), masses_g)}
    plant = cfg.copy({"block_sets": {kind: {"mass": kg} for kind, kg in mass.items()},
                      "sim": {"supply_seed": seed}})
    design = generator.preset("pillars", cfg)
    kinds = [b.kind for b in design.blocks]
    stock_kinds = simsetup.supply_kinds(cfg, len(kinds), seed, required=kinds)
    poses = simsetup.random_supply(plant, len(kinds), seed, ["flat"] * len(kinds), kinds=stock_kinds)
    targets = assembly.target_poses(design, cfg)
    sim = SimRobot(plant, poses, block_kinds=stock_kinds)
    try:
        np.testing.assert_allclose(sim.m.body_mass[sim.sc.block_bid], [mass[k] for k in stock_kinds])
        report = Executor(cfg, sim, log=print if verbose else lambda _: None, verify=True).run(design)
        sim.wait(1.0)
        errors = simsetup.placement_errors(targets, sim.block_poses(), kinds, stock_kinds)
        assert report.ok and len(report.steps) == len(kinds), (report.error, report.steps, errors)
        assert all(e["ok"] for e in errors), errors
        by_kind = []
        for kind in ("thin", "thick"):
            selected = [e for e, k in zip(errors, kinds) if k == kind]
            mm = max(e["pos_mm"] for e in selected)
            angle = max(e["ang_deg"] for e in selected)
            by_kind.append(f"{kind} {1000 * mass[kind]:g} g ({len(selected)} placed, max {mm:.2f} mm, {angle:.2f} deg)")
        attempts = sum(st["attempts"] for st in report.steps)
        print(f"seed {seed}, guarded {cfg['motion']['guarded_place']}, " + ", ".join(by_kind) +
              f", {attempts} step attempts, {len(report.final_repairs)} final repairs", flush=True)
    finally:
        sim.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mass-g", type=float, nargs=2, action="append", metavar=("THIN", "THICK"))
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--guarded", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    cfg = Config.load(calib=None, overrides={"block_set": "mixed", "motion": {"guarded_place": args.guarded}})
    configured_masses = tuple(1000 * cfg.block_spec(kind)["mass"] for kind in ("thin", "thick"))
    cases = args.mass_g or [configured_masses, (16.5, 33), (22, 44), (22, 33), (16.5, 44)]
    if not all(np.isfinite(g) and g > 0 for pair in cases for g in pair):
        parser.error("each block mass must be finite and positive")
    print("Controller masses " + ", ".join(f"{k} {1000 * cfg.block_spec(k)['mass']:g} g"
                                           for k in ("thin", "thick")), flush=True)
    for masses_g in cases:
        build(cfg, masses_g, args.seed, args.verbose)


if __name__ == "__main__":
    main()
