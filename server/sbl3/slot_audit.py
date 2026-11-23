"""
Are the first units of a turn learned worse than the last? (the Lydian presentation's diagnostic, for Ordan)

For every decision of a trained DQN model it records the Q value of the chosen action and the return that
actually followed (discounted with the model's gamma, on the reward the model was trained on), then reports,
per slot in the turn (1 = first unit asked) and per unit:
  R2   = 1 - Var(G - Q) / Var(G)   (explained variance: 1 = Q tracks the real return, 0 = no better than a constant)
  bias = mean(Q - G)               (negative = the model expects less than it gets)
  wait = share of decisions that were action 0
Slot and unit are confounded (units always act in stored order), so both tables are printed.

  uv run --directory server python sbl3/slot_audit.py --root ../models/ordan-basin \
      --run ddqn_2000k_b1000k_gym18_a19_mask_c64x7_s0 --games 10
"""
import argparse, collections, json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_replays import make_env, LAUNCH_DIR   # chdirs to server/
import server
import torch as th
th.set_num_threads(1)

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--model", default="best_model")
ap.add_argument("--games", type=int, default=10)
ap.add_argument("--seed", type=int, default=1000)
args = ap.parse_args()
root = LAUNCH_DIR / args.root
cfg = json.loads((root / args.run / "config.json").read_text())

from train_ordan import DoubleDQN, PotentialShaping
from stable_baselines3 import DQN
model = {"dqn": DQN, "ddqn": DoubleDQN}[cfg["algo"]].load(str(root / args.run / f"{args.model}.zip"), device="cpu")
gamma = model.gamma
env = make_env(cfg)
if cfg.get("shaping_params"):   # Q was trained on the shaped reward: score it against that reward
    env = PotentialShaping(env, cfg.get("role", "blue"), **cfg["shaping_params"])

rows = []   # (slot, unit, q, reward, game, is_wait)
for k in range(args.games):
    random.seed(args.seed + k); np.random.seed(args.seed + k)
    obs, _ = env.reset()
    ai = server.getGymAI()
    done, slot, phase, start = False, 0, None, len(rows)
    while not done:
        if ai.phaseCount != phase:
            phase, slot = ai.phaseCount, 0
        slot += 1
        m = ai.nextMover()
        unit = m.longName if m is not None else "?"
        a, _ = model.predict(obs, deterministic=True)
        a = int(a)
        with th.no_grad():
            q = model.q_net(th.as_tensor(np.asarray(obs, dtype=np.float32)[None]))[0, a].item()
        obs, r, done, _, info = env.step(a)
        ai = server.getGymAI()
        rows.append([slot, unit, q, float(r), k, a == 0])
    # discounted return-to-go for this game's decisions
    g = 0.0
    for row in reversed(rows[start:]):
        g = row[3] + gamma * g
        row.append(g)
    print(f"game {k}: score {info['score']:.1f} decisions {len(rows) - start}", flush=True)


def table(key, label):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    out = []
    for name in sorted(groups, key=lambda x: (isinstance(x, str), x)):
        g = groups[name]
        G = np.array([r[6] for r in g]); Q = np.array([r[2] for r in g])
        r2 = 1 - np.var(G - Q) / np.var(G) if np.var(G) > 1e-9 else float("nan")
        out.append(dict(**{label: name}, n=len(g), r2=round(float(r2), 3), bias=round(float(np.mean(Q - G)), 1),
                        mean_G=round(float(np.mean(G)), 1), wait=round(float(np.mean([r[5] for r in g])), 3)))
    return out


G = np.array([r[6] for r in rows]); Q = np.array([r[2] for r in rows])
overall = dict(n=len(rows), r2=round(float(1 - np.var(G - Q) / np.var(G)), 3), bias=round(float(np.mean(Q - G)), 1),
               wait=round(float(np.mean([r[5] for r in rows])), 3))
by_slot, by_unit = table(0, "slot"), table(1, "unit")
print("overall", overall)
for t in by_slot:
    print("slot", t)
for t in by_unit:
    print("unit", t)
print("SLOT", json.dumps(dict(run=args.run, role=cfg.get("role", "blue"), gamma=gamma, overall=overall,
                              by_slot=by_slot, by_unit=by_unit)))
