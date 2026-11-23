"""Scripted policies played through the masked hex menu (what is reachable with 7 / 19 actions?).
  wait      always action 0
  fire      fire if an enemy is on a reachable action hex, else wait   (what the scratch agents converge to)
  random    uniform over legal actions
  expert    pass-agg restricted to the menu (train_ordan.expert_action)
  rush      fire if possible; a unit on a city stays; else step to the legal hex closest to the nearest city
            the side does not own (terrain-blind), else wait
  uv run --directory server python sbl3/menu_baselines.py --role blue --actions 19 --games 10
"""
import argparse, json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_replays import make_env
import server
import map as hexmap
from train_ordan import legal_actions, expert_action

ap = argparse.ArgumentParser()
ap.add_argument("--role", default="blue")
ap.add_argument("--actions", type=int, default=19)
ap.add_argument("--games", type=int, default=10)
ap.add_argument("--seed", type=int, default=1000)
args = ap.parse_args()
n = args.actions
env = make_env(dict(role=args.role, opponent="pass-agg", scenario="ordan-basin", obs="gym18", actions=n,
                    mask_actions=True))
sign = -1.0 if args.role == "red" else 1.0


def split(ai):
    legal, m = legal_actions(n)
    moves, fires = [], []
    if m is None or m.hex is None:
        return m, moves, fires
    mt = m.findMoveTargets(ai.mapData, ai.unitData)
    offs = ai.oddXOffsets18 if m.hex.x_offset % 2 else ai.evenXOffsets18
    for a in range(1, n):
        if legal[a]:
            d = offs[a - 1]
            h = ai.mapData.hexIndex[f"hex-{m.hex.x_offset + d[0]}-{m.hex.y_offset + d[1]}"]
            (moves if h in mt else fires).append((a, h))
    return m, moves, fires


def act(policy, ai):
    m, moves, fires = split(ai)
    if policy == "wait":
        return 0
    if policy == "random":
        return int(np.random.choice(np.flatnonzero(legal_actions(n)[0])))
    if policy == "expert":
        return expert_action(n)
    if fires:
        return random.choice(fires)[0]
    if policy == "fire" or m is None:
        return 0
    owners = ai.city_owners
    if m.hex.id in owners:
        return 0
    targets = [ai.mapData.hexIndex[c] for c, o in owners.items() if o != args.role] or \
              [ai.mapData.hexIndex[c] for c in owners]
    dist = lambda h: min(hexmap.gridDistance(h.x_grid, h.y_grid, t.x_grid, t.y_grid) for t in targets)
    if moves:
        a, h = min(moves, key=lambda ah: dist(ah[1]))
        if dist(h) < dist(m.hex):
            return a
    return 0


out = {}
for policy in ["wait", "fire", "random", "expert", "rush"]:
    scores = []
    for k in range(args.games):
        random.seed(args.seed + k); np.random.seed(args.seed + k)
        env.reset()
        done = False
        while not done:
            _, _, done, _, info = env.step(act(policy, server.getGymAI()))
        scores.append(sign * info["score"])
    out[policy] = dict(mean=round(float(np.mean(scores))), min=round(min(scores)), max=round(max(scores)),
                       wins=sum(s > 0 for s in scores))
    print(policy, out[policy], flush=True)
print("BASE", json.dumps(dict(role=args.role, actions=n, **out)))
