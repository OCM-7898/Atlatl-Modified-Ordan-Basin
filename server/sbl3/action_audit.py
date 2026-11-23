"""
Count what the 7 / 19 hex actions actually do: for every decision, how many of the actions are legal
(move or fire), and whether the chosen action was a move, a shot, a wait, or an illegal pick that the
environment turned into a wait. No masking exists, so illegal picks silently become waits.

  uv run --directory server python sbl3/action_audit.py --root ../models/ordan-basin \
      --run ddqn_2000k_b1000k_gym18_a7_c64x7_s0 --games 3 [--random]
"""
import argparse, collections, json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_replays import make_env   # chdirs to server/
import server
import torch as th
th.set_num_threads(1)


def classify(ai, action):
    m = ai.nextMover()
    if m is None or m.hex is None:
        return "no mover", 0
    moves = m.findMoveTargets(ai.mapData, ai.unitData)
    fires = m.findFireTargets(ai.unitData)
    hex = m.hex
    offs = ai.oddXOffsets18 if hex.x_offset % 2 else ai.evenXOffsets18
    n = ai.action_space_n if hasattr(ai, "action_space_n") else None
    legal = 0
    kinds = []
    for a in range(1, N):
        d = offs[a - 1]
        h = ai.mapData.hexIndex.get(f"hex-{hex.x_offset + d[0]}-{hex.y_offset + d[1]}")
        k = "move" if h in moves else ("fire" if h is not None and any(f.hex == h for f in fires) else "illegal")
        kinds.append(k)
        legal += k != "illegal"
    if not moves and not fires:
        return "forced wait", legal
    if action == 0:
        return ("wait on city" if hex.id in ai.city_owners else "chose wait"), legal
    return {"move": "move", "fire": "fire", "illegal": "illegal -> wait"}[kinds[action - 1]], legal


ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--games", type=int, default=3)
ap.add_argument("--seed", type=int, default=1000)
ap.add_argument("--random", action="store_true", help="uniform random actions instead of the trained model")
a = ap.parse_args()
cfg = json.loads((a.root / a.run / "config.json").read_text())
N = cfg["actions"]
env = make_env(cfg)
if not a.random:
    from train_ordan import DoubleDQN
    model = DoubleDQN.load(str(a.root / a.run / "best_model.zip"), device="cpu")
c, legal_sum, n_dec, rets = collections.Counter(), 0, 0, []
for g in range(a.games):
    random.seed(a.seed + g); np.random.seed(a.seed + g)
    obs, _ = env.reset(); done = False; ep_ret = 0.0
    while not done:
        act = random.randrange(N) if a.random else int(model.predict(obs, deterministic=True)[0])
        kind, legal = classify(server.getGymAI(), act)
        c[kind] += 1
        if kind not in ("no mover", "forced wait"):
            legal_sum += legal; n_dec += 1
        obs, r, done, _, _ = env.step(act); ep_ret += r
    rets.append(round(float(ep_ret), 1))
tot = sum(c.values())
row = dict(role=cfg.get("role", "blue"), actions=N, policy="random" if a.random else "trained", decisions=tot, episode_returns=rets, mask=bool(cfg.get("mask_actions")),
           avg_legal_of_nonwait=round(legal_sum / max(n_dec, 1), 2),
           **{k: round(100 * v / tot, 1) for k, v in sorted(c.items())})
print("AUDIT", json.dumps(row), flush=True)
