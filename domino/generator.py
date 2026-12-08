"""Where target structures come from: presets, a rule-based random generator and an optional
LLM "architect" (OpenAI API) whose proposals are always validated by the same rule checker and
assembly planner as hand-made designs."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

import numpy as np

from . import assembly as A
from . import geometry as g
from . import structure as St
from .config import Config
from .world import GripperWorld

# (orient, yaw, x, y) in mm, dropped in order; z comes from gravity
PRESETS: dict[str, dict] = {
    "bridge": {"title": "Bridge", "blocks": [("upright", 90, -20, 0), ("upright", 90, 20, 0), ("flat", 0, 0, 0)]},
    "gate": {"title": "Gate with crest", "blocks": [("upright", 90, -20, 0), ("upright", 90, 20, 0), ("flat", 0, 0, 0),
                                                    ("side", 0, 0, 0)]},
    "tower": {"title": "Cross tower", "blocks": [("flat", 0, 0, 0), ("flat", 90, 0, 0), ("flat", 0, 0, 0),
                                                 ("flat", 90, 0, 0), ("upright", 0, 0, 0)]},
    "double_bridge": {"title": "Double bridge", "blocks": [("upright", 90, -45, 0), ("upright", 90, -5, 0),
                                                           ("upright", 90, 5, 0), ("upright", 90, 45, 0),
                                                           ("flat", 0, -25, 0), ("flat", 0, 25, 0)]},
    "stairs": {"title": "Stairs", "blocks": [("flat", 0, -50, 0), ("flat", 0, 0, 0), ("flat", 0, 0, 0),
                                             ("flat", 0, 50, 0), ("flat", 0, 50, 0), ("flat", 0, 50, 0)]},
    "pyramid": {"title": "Pyramid", "blocks": [("flat", 0, -50, 0), ("flat", 0, 0, 0), ("flat", 0, 50, 0),
                                               ("flat", 0, -25, 0), ("flat", 0, 25, 0), ("flat", 0, 0, 0)]},
    "temple": {"title": "Temple", "blocks": [("upright", 90, -45, 0), ("upright", 90, -5, 0), ("upright", 90, 5, 0),
                                             ("upright", 90, 45, 0), ("flat", 0, -25, 0), ("flat", 0, 25, 0),
                                             ("upright", 90, -20, 0), ("upright", 90, 20, 0), ("flat", 0, 0, 0),
                                             ("side", 0, 0, 0)]},
    "pillars": {"title": "Stonehenge", "blocks": [("upright", 90, -60, 0), ("upright", 90, -20, 0), ("flat", 0, -40, 0),
                                                  ("upright", 90, 20, 0), ("upright", 90, 60, 0), ("flat", 0, 40, 0),
                                                  ("flat", 0, 0, 0)]},
}


# small structures for the thick blocks (50 x 25 x 20 mm, only 5 of them)
PRESETS.update({
    "pyramid5": {"title": "Pyramid", "only": "thick", "blocks": [("flat", 0, -50, 0), ("flat", 0, 0, 0), ("flat", 0, 50, 0),
                                                                ("flat", 0, -25, 0), ("flat", 0, 25, 0)]},
    "double_bridge3": {"title": "Double bridge", "only": "thick",
                       "blocks": [("upright", 90, -40, 0), ("upright", 90, 0, 0), ("upright", 90, 40, 0),
                                  ("flat", 0, -25, 0), ("flat", 0, 25, 0)]},
    "arch": {"title": "Arch with post", "only": "thick", "blocks": [("upright", 90, -20, 0), ("upright", 90, 20, 0),
                                                                   ("flat", 0, 0, 0), ("upright", 90, 0, 0)]},
    "steps": {"title": "Steps", "only": "thick", "blocks": [("flat", 0, -25, 0), ("flat", 0, 25, 0), ("flat", 0, 25, 0)]},
})

# A six-block build for the mixed stock in which every block is picked as it will rest: three thick
# posts, two thin lintels that share the middle post, and a thin cap across both lintels.
PRESETS["capped_bridge"] = {"title": "Capped double bridge", "only": "mixed",
                            "blocks": [("upright", 90, -40, 0), ("upright", 90, 0, 0), ("upright", 90, 40, 0),
                                       ("flat", 0, -25, 0), ("flat", 0, 25, 0), ("flat", 90, 0, 0)]}

# Kinds follow the preset's drop order. Spanning beams have level supports.
MIXED_PRESETS = {
    "bridge": ("thick", "thick", "thin"),
    "gate": ("thick", "thick", "thin", "thick"),
    "tower": ("thick", "thin", "thick", "thin", "thick"),
    "double_bridge": ("thin", "thin", "thin", "thin", "thick", "thick"),
    "stairs": ("thin", "thick", "thin", "thin", "thick", "thin"),
    "pyramid": ("thick", "thick", "thick", "thin", "thin", "thick"),
    "temple": ("thin", "thin", "thin", "thin", "thick", "thick", "thin", "thin", "thin", "thick"),
    "pillars": ("thin", "thin", "thick", "thin", "thin", "thick", "thin"),
    "pyramid5": ("thick", "thick", "thick", "thin", "thin"),
    "double_bridge3": ("thick", "thick", "thick", "thin", "thin"),
    "arch": ("thick", "thick", "thin", "thick"),
    "steps": ("thick", "thick", "thin"),
    "capped_bridge": ("thick", "thick", "thick", "thin", "thin", "thin"),
}

# Thin posts under heavy lintels need more bearing area. These x centres bring the posts
# under their lintels and leave a wider bearing for the upper span in the Stonehenge design.
MIXED_POST_LAYOUTS = {
    "double_bridge": (-40, -10, 10, 40, -25, 25),
    "temple": (-40, -10, 10, 40, -25, 25, -15, 15, 0, 0),
    "pillars": (-47.5, -17.5, -32.5, 17.5, 47.5, 32.5, 0),
}


def presets(cfg: Config) -> dict[str, dict]:
    """The presets that can be built with the block set in use."""
    sel, n = cfg.d.get("block_set"), cfg["block"]["max_count"]
    if sel == "mixed":
        inventory = cfg.inventory
        return {k: PRESETS[k] for k, kinds in MIXED_PRESETS.items()
                if all(kinds.count(kind) <= qty for kind, qty in inventory.items())}
    return {k: v for k, v in PRESETS.items() if len(v["blocks"]) <= n and v.get("only", sel) == sel}


def preset(name: str, cfg: Config) -> St.Structure:
    p = PRESETS[name]
    kinds = MIXED_PRESETS[name] if cfg.d["block_set"] == "mixed" else None
    blocks = p["blocks"]
    if kinds and name in MIXED_POST_LAYOUTS:
        blocks = [(o, yaw, x, y) for (o, yaw, _, y), x in zip(blocks, MIXED_POST_LAYOUTS[name], strict=True)]
    return St.make(blocks, cfg, p["title"], kinds=kinds)


def check(s: St.Structure, cfg: Config, gw: GripperWorld | None = None, physics: bool = True) -> dict:
    """Full verdict used by the UI: rules -> assembly order -> physics."""
    rep = s.validate(cfg)
    out = {"ok": False, "rules": rep, "errors": list(rep["errors"]), "warnings": list(rep["warnings"]),
           "plan": None, "physics": None}
    if not rep["ok"]:
        return out
    try:
        steps = A.plan_assembly(s, cfg, gw)
    except A.AssemblyError as e:
        out["errors"] = e.details or [{"block": None, "code": "unreachable", "msg": str(e)}]
        return out
    out["plan"] = [st.to_json() for st in steps]
    if physics:
        ph = A.robust_check(s, [st.block for st in steps], cfg)
        out["physics"] = ph
        if not ph["ok"]:
            k = ph["failed_block"]
            msg = (f"Too delicate for a real robot: with every block misplaced by {ph['tol_mm']:g} mm the structure "
                   f"collapses when block {k} is added. Give block {k} (or what it stands on) a wider footing."
                   if ph["delicate"] else
                   f"The physics check says the structure collapses when block {k} is added.")
            out["errors"] = [{"block": k, "code": "physics", "msg": msg}]
            return out
    out["ok"] = True
    return out


def _good_footing(s: St.Structure, i: int, dims_mm) -> bool:
    """Cheap pre-filter for the generator: every bearing at least 9 mm deep and no upright standing
    on another upright (the full robust physics check has the last word)."""
    b = s.blocks[i]
    for j, r in s.supporters(i, dims_mm):
        if min(r[2] - r[0], r[3] - r[1]) < 9.0:
            return False
        if b.orient == "upright" and s.blocks[j].orient == "upright":
            return False
    return True


# ----------------------------------------------------------------------------- random generator
def random_structure(cfg: Config, n: int | None = None, seed: int | None = None,
                     gw: GripperWorld | None = None, tries: int = 40) -> St.Structure:
    """Grow a random, rule-abiding, gripper-buildable structure block by block."""
    rng = np.random.default_rng(seed)
    nmax = cfg["block"]["max_count"]
    gw = gw or GripperWorld(cfg, max(12, nmax))
    inventory = cfg.inventory
    mixed = len(inventory) > 1
    best = None
    for attempt in range(tries):
        target = int(n) if n else int(rng.integers(min(5, max(3, nmax - 2)), nmax + 1))
        target = min(target, nmax)
        symmetric = rng.random() < 0.6
        s = St.Structure(name="Random")
        fails = 0
        while len(s.blocks) < target and fails < 60:
            kind = cfg.default_kind
            if mixed:
                used = {k: sum(b.kind == k for b in s.blocks) for k in inventory}
                available = [k for k in inventory if used[k] < inventory[k]]
                unseen = [k for k in available if not used[k]]
                kind = str(rng.choice(unseen or available))
            orient = rng.choice(["upright", "flat", "side"], p=[0.42, 0.42, 0.16])
            yaw = int(rng.choice([0, 90]))
            e = g.block_extents(orient, yaw, cfg.dims_for(kind) * 1000)
            if s.blocks and rng.random() < 0.75:
                # anchor on an existing block (its centre, its ends, or the midpoint to a neighbour)
                a = s.blocks[int(rng.integers(len(s.blocks)))]
                cands = [(a.x, a.y)]
                ea = a.ext(cfg)
                cands += [(a.x + sx * (ea[0] - e[0]) / 2, a.y + sy * (ea[1] - e[1]) / 2) for sx in (-1, 1) for sy in (-1, 1)]
                for b in s.blocks:
                    if b is not a and abs(b.hi(cfg)[2] - a.hi(cfg)[2]) < 0.5 and \
                       np.hypot(b.x - a.x, b.y - a.y) < 62:
                        cands.append(((a.x + b.x) / 2, (a.y + b.y) / 2))
                x, y = cands[int(rng.integers(len(cands)))]
            else:
                x = float(rng.integers(-8, 9)) * 10.0
                y = float(rng.integers(-3, 4)) * 10.0
            new = []
            mirror = symmetric and abs(x) > 6 and not (mixed and target == 2 and not s.blocks)
            for mx in ((1, -1) if mirror else (1,)):
                trial = St.make([(orient, yaw, mx * x, y)], cfg, kinds=[kind])
                b = trial.blocks[0]
                b.z = s.drop_height(orient, yaw, b.x, b.y, cfg, kind=kind)
                new.append(b)
            cand = s.copy()
            ok = True
            for b in new:
                cand.blocks.append(b)
                cand.renumber()
                if len(cand.blocks) > target or not cand.validate(cfg)["ok"] \
                        or not _good_footing(cand, len(cand.blocks) - 1, cfg) \
                        or not A.feasible_last(cand, cfg, gw):
                    ok = False
                    break
            if ok:
                s = cand
            else:
                fails += 1
        if len(s.blocks) < min(target, 3) or (mixed and target >= 2 and len({b.kind for b in s.blocks}) < 2):
            continue
        verdict = check(s, cfg, gw)
        if verdict["ok"]:
            score = len(s.blocks) + verdict["rules"]["height_mm"] / 25.0 - abs(len(s.blocks) - target) * 2
            if best is None or score > best[0]:
                best = (score, s)
            if len(s.blocks) == target:
                break
    if best is None:
        return preset("bridge", cfg)
    return best[1]


# ----------------------------------------------------------------------------- LLM architect
def llm_available() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY"))


def _system_prompt(cfg: Config) -> str:
    W = cfg.dims[1] * 1000
    px, py = (np.array(cfg["workspace"]["build"]["size"]) * 1000).round()
    gr = cfg["gripper"]
    side_gap = (gr["open_width"] / 2 + gr["finger_thickness"]) * 1000 + 2
    material = "\n".join(f"  {kind}: at most {qty} blocks, L x W x T = "
                         + " x ".join(f"{v:g}" for v in cfg.dims_for(kind) * 1000) + " mm"
                         for kind, qty in cfg.inventory.items())
    selection = ("Use both available kinds unless the user asks for only one."
                 if len(cfg.block_kinds) > 1 else f"Use {cfg.default_kind} blocks.")
    return f"""You design small free-standing structures made of domino blocks that a robot arm will build.

BLOCK INVENTORY (L = length, W = width, T = thickness, all in mm):
{material}
{selection} Set kind on each block. For bridges, the supports must finish at the same elevation.
ORIENTATIONS (axis-aligned sizes at yaw=0 as x,y,z; yaw=90 swaps x and y):
  "upright": W x T x L  (standing on its smallest face)
  "side":    L x T x W  (lying on its long thin edge)
  "flat":    L x W x T  (lying on its largest face)
COORDINATES: x,y in mm are the block CENTRE on a build plate of {px:g} x {py:g} mm centred at (0,0).
Blocks are dropped straight down in the order you list them and come to rest on the table or on
whatever is below, so you never give z.  Use multiples of 2.5 mm so that faces line up.

RULES
 1. Every block must be stable: its centre must be above its support (e.g. a flat lintel across two
    pillars, or a block centred on the block below).  No floating, no overlapping.
 2. The robot gripper has two fingers that open to {gr['open_width'] * 1000:g} mm and are {gr['finger_thickness'] * 1000:g} mm thick, and it releases a
    block by opening fully.  Consequences:
    - a "flat" block is held across its {W:g} mm width: keep both long sides free (no neighbour at the
      same height within {side_gap - W / 2:.0f} mm of the long edges); blocks may touch end-to-end.
    - an "upright" block is held either across its thickness or across its {W:g} mm width, near
      its top; at least one of those two directions must be free of other tall blocks within {side_gap:.0f} mm
      of the block centre.  Two uprights may touch face to face.
    - a "side" block is held across its thickness: no neighbour within {side_gap:.0f} mm of its big faces.
    - a block cannot be inserted under something that is already there, nor squeezed between two
      blocks that touch it on opposite sides.
 3. The robot places blocks with about {cfg['design']['tolerance_mm']:g} mm error, so every block needs a wide footing: each
    supporting contact should be at least 10 mm deep, and never stand an upright block directly on
    another upright block (put a flat block in between).
 4. Prefer interesting 2-3 level structures: pillars with lintels, arches, towers, stairs, gates.

Answer with JSON only:
{{"name": "<short name>", "blocks": [{{"kind": "{'|'.join(cfg.block_kinds)}", "orient": "upright|side|flat", "yaw": 0|90, "x": <mm>, "y": <mm>}}, ...],
  "note": "<one sentence>"}}"""


def _chat(messages: list, model: str, api_key: str, timeout: float = 90.0) -> str:
    body = {"model": model, "messages": messages, "response_format": {"type": "json_object"}}
    req = urllib.request.Request("https://api.openai.com/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="ignore")[:300]
        raise RuntimeError(f"OpenAI API error {e.code}: {detail}") from None
    return data["choices"][0]["message"]["content"]


def llm_structure(cfg: Config, prompt: str, api_key: str | None = None, model: str | None = None,
                  gw: GripperWorld | None = None, rounds: int = 4, log=print) -> tuple[St.Structure, dict]:
    """Ask the LLM for a structure; feed rule/assembly errors back until it is buildable."""
    api_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("no OpenAI API key (set OPENAI_API_KEY or paste a key in the UI)")
    model = model or os.environ.get("DOMINO_LLM_MODEL", "gpt-5.4")
    gw = gw or GripperWorld(cfg, max(12, cfg["block"]["max_count"]))
    msgs = [{"role": "system", "content": _system_prompt(cfg)},
            {"role": "user", "content": prompt.strip() or "Surprise me with a nice structure using the available blocks."}]
    last_err = "no answer"
    for r in range(rounds):
        txt = _chat(msgs, model, api_key)
        try:
            data = json.loads(txt)
            spec = [(str(b["orient"]), int(round(float(b.get("yaw", 0)))) % 180, float(b["x"]), float(b["y"]))
                    for b in data["blocks"]]
            if any(o not in g.ORIENTS for o, *_ in spec) or any(y not in (0, 90) for _, y, *_ in spec):
                raise ValueError("orient must be upright/side/flat and yaw 0 or 90")
            kinds = [b["kind"] if len(cfg.block_kinds) > 1 else b.get("kind", cfg.default_kind) for b in data["blocks"]]
            if any(k not in cfg.block_kinds for k in kinds):
                raise ValueError(f"kind must be one of {', '.join(cfg.block_kinds)}")
            s = St.make(spec, cfg, str(data.get("name", "Agent design"))[:40], kinds=kinds)
        except Exception as e:                          # malformed answer
            last_err = f"could not parse the answer: {e}"
            msgs += [{"role": "assistant", "content": txt}, {"role": "user", "content": f"Invalid JSON/fields ({e}). Send corrected JSON only."}]
            continue
        verdict = check(s, cfg, gw)
        log(f"agent round {r + 1}: '{s.name}' with {len(s.blocks)} blocks -> {'OK' if verdict['ok'] else verdict['errors'][0]['msg']}")
        if verdict["ok"]:
            return s, {"rounds": r + 1, "note": str(data.get("note", "")), "model": model}
        last_err = "; ".join(e["msg"] for e in verdict["errors"][:4])
        heights = ", ".join(f"block {b.id}: centre z={b.z:g}" for b in s.blocks)
        msgs += [{"role": "assistant", "content": txt},
                 {"role": "user", "content": f"That design is not buildable: {last_err}\n(After dropping: {heights}.) "
                                             f"Blocks are numbered from 0 in your list order. Fix it and send the full corrected JSON only."}]
    raise RuntimeError(f"the agent could not produce a buildable structure in {rounds} rounds ({last_err})")
