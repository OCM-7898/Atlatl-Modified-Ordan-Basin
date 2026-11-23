"""
Is a trained hex-action model just replaying pass / agg? For every decision of the model it works out what
the two postures would do with the same unit in the same position (same rule as train_ordan.expert_action:
fire if an enemy is on an action hex, else the best-scoring move if it beats staying, else wait; equally
good hexes all count), which posture the per-unit teacher model would pick, and compares.

  same as teacher        the model did what the teacher's posture does
  pass / agg / both      the model's action is what pass does, what agg does, or what both do
  neither                something no posture does (broken down by what the model did instead)
Also the plain mix of the model's actions: wait, fire, 1-hex move, 2-hex move.

  uv run --directory server python sbl3/mimic_audit.py --root ../models/ordan-basin \
      --run <run> --teacher ../models/ordan-basin/ddqn_2000k_b1000k_unit-pass-agg_c64x7_s0/best_model.zip
"""
import argparse, collections, json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_replays import make_env, LAUNCH_DIR   # chdirs to server/
import server
import map as hexmap
import torch as th
th.set_num_threads(1)

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--model", default="final_model")
ap.add_argument("--teacher", type=Path, required=True)
ap.add_argument("--games", type=int, default=25)
ap.add_argument("--seed", type=int, default=1000)
args = ap.parse_args()
root = LAUNCH_DIR / args.root
cfg = json.loads((root / args.run / "config.json").read_text())
role = cfg.get("role", "blue"); opp = "red" if role == "blue" else "blue"
sign = -1.0 if role == "red" else 1.0
n = int(cfg["actions"])

from train_ordan import DoubleDQN, legal_actions, teacher_posture
from stable_baselines3 import DQN
model = {"dqn": DQN, "ddqn": DoubleDQN}[cfg["algo"]].load(str(root / args.run / f"{args.model}.zip"), device="cpu")
teacher = DoubleDQN.load(str(LAUNCH_DIR / args.teacher), device="cpu")
env = make_env(cfg)


def posture_sets(ai):
    """({actions pass would take}, {actions agg would take}, fire actions, move actions) for the unit about to move."""
    legal, m = legal_actions(n)
    moves = m.findMoveTargets(ai.mapData, ai.unitData)
    offs = ai.oddXOffsets18 if m.hex.x_offset % 2 else ai.evenXOffsets18
    move_acts, fire_acts = [], []
    for a in range(1, n):
        if legal[a]:
            d = offs[a - 1]
            h = ai.mapData.hexIndex[f"hex-{m.hex.x_offset + d[0]}-{m.hex.y_offset + d[1]}"]
            (move_acts if h in moves else fire_acts).append((a, h))
    fires = {a for a, _ in fire_acts}
    if fires:
        return fires, fires, fires, set()
    enemies = [u.hex for u in ai.unitData.units() if u.faction == opp and not u.ineffective and u.hex]
    cities = [ai.mapData.hexIndex[c] for c in (getattr(ai, "city_owners", None) or {})]
    inf = float("inf")

    def score(h, attack):
        dist = lambda hs: min((hexmap.gridDistance(h.x_grid, h.y_grid, t.x_grid, t.y_grid) for t in hs), default=inf)
        s = dist(enemies) if attack else inf
        dc = dist(cities)
        if dc < inf:
            s = dc if s == inf else s + dc
        return s

    out = []
    for attack in (False, True):
        best = min((score(h, attack) for _, h in move_acts), default=inf)
        out.append({a for a, h in move_acts if score(h, attack) == best} if best < score(m.hex, attack) else {0})
    return out[0], out[1], fires, {a for a, _ in move_acts}


C = collections.Counter()
by_type = collections.defaultdict(collections.Counter)
scores = []
for k in range(args.games):
    random.seed(args.seed + k); np.random.seed(args.seed + k)
    obs, _ = env.reset()
    done = False
    while not done:
        ai = server.getGymAI()
        m = ai.nextMover()
        a, _ = model.predict(obs, deterministic=True); a = int(a)
        if m is not None and m.hex is not None:
            p_set, g_set, fires, moves = posture_sets(ai)
            rs = random.getstate(); ns = np.random.get_state()
            t_agg = teacher_posture(teacher)
            random.setstate(rs); np.random.set_state(ns)
            kind = "wait" if a == 0 else "fire" if a in fires else "move1" if a <= 6 else "move2"
            in_p, in_g = a in p_set, a in g_set
            rel = "both" if in_p and in_g else "pass" if in_p else "agg" if in_g else "neither"
            keys = ["n", "kind_" + kind, "rel_" + rel, "teacher_agg" if t_agg else "teacher_pass"]
            if a in (g_set if t_agg else p_set):
                keys.append("same_as_teacher")
            if p_set != g_set:
                keys.append("postures_differ")
                if rel != "neither":
                    keys.append("differ_" + rel)
            if rel == "neither":
                want = "fire" if fires else "wait" if p_set == g_set == {0} else "move"
                keys.append(f"neither_{kind}_when_postures_{want}")
            for key in keys:
                C[key] += 1; by_type[m.type][key] += 1
        obs, _, done, _, info = env.step(a)
    scores.append(sign * info["score"])
    print(f"game {k}: {scores[-1]:.0f}", flush=True)

N = C["n"]
pct = lambda key: round(100.0 * C[key] / max(N, 1), 1)
print(f"\n{role} {args.run} {args.model}: {args.games} games, mean score {np.mean(scores):.0f}, {N} decisions")
print("what the model does      :", {k[5:]: pct(k) for k in sorted(C) if k.startswith("kind_")})
print("same as teacher's posture:", pct("same_as_teacher"), "| teacher says agg:", pct("teacher_agg"))
print("matches pass/agg/both/neither:", {k[4:]: pct(k) for k in sorted(C) if k.startswith("rel_")})
print("postures differ on", pct("postures_differ"), "% of decisions; there the model follows",
      {k[7:]: round(100.0 * C[k] / max(C["postures_differ"], 1), 1) for k in ("differ_pass", "differ_agg", "differ_both")},
      "neither", round(100.0 * (C["postures_differ"] - C["differ_pass"] - C["differ_agg"] - C["differ_both"])
                       / max(C["postures_differ"], 1), 1))
print("neither, broken down     :", {k[8:]: pct(k) for k in sorted(C) if k.startswith("neither_")})
print("MIMIC", json.dumps(dict(run=args.run, role=role, model=args.model, mean=float(np.mean(scores)), counts=C,
                               by_type={t: dict(c) for t, c in by_type.items()})))
