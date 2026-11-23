"""
Is the waiting policy a trap that one unit cannot leave on its own? In each game, k of the side's 13 units
(a random set, fixed for the game) play the per-unit teacher's move; the other units play the trained hex
model (e.g. the from-scratch one that waits). Mean score as k goes from 0 (the model alone) to 13 (the teacher
alone) shows whether a few units acting well already pay off, or only many together.

  uv run --directory server python sbl3/mix_eval.py --root ../models/ordan-basin \
      --run ddqn_2000k_b1000k_gym18_a19_mask_c64x7_s0 --teacher <per-unit zip> --k 0 1 2 4 7 10 13
"""
import argparse, json, random, sys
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
ap.add_argument("--teacher", type=Path, required=True)
ap.add_argument("--k", type=int, nargs="+", default=[0, 1, 2, 4, 7, 10, 13])
ap.add_argument("--games", type=int, default=10)
ap.add_argument("--seed", type=int, default=1000)
args = ap.parse_args()
root = LAUNCH_DIR / args.root
cfg = json.loads((root / args.run / "config.json").read_text())
role = cfg.get("role", "blue")
sign = -1.0 if role == "red" else 1.0
n = int(cfg["actions"])

from train_ordan import DoubleDQN, teacher_action
from stable_baselines3 import DQN
model = {"dqn": DQN, "ddqn": DoubleDQN}[cfg["algo"]].load(str(root / args.run / f"{args.model}.zip"), device="cpu")
teacher = DoubleDQN.load(str(LAUNCH_DIR / args.teacher), device="cpu")
env = make_env(cfg)

out = {}
for k in args.k:
    scores = []
    for g in range(args.games):
        random.seed(args.seed + g); np.random.seed(args.seed + g)
        obs, _ = env.reset()
        ai = server.getGymAI()
        own = [u.uniqueId for u in ai.unitData.units() if u.faction == role]
        chosen = set(np.random.RandomState(7919 * k + g).choice(own, size=min(k, len(own)), replace=False))
        done = False
        while not done:
            m = server.getGymAI().nextMover()
            if m is not None and m.uniqueId in chosen:
                a = teacher_action(n, teacher)
            else:
                a, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(int(a))
        scores.append(sign * info["score"])
    out[k] = dict(mean=round(float(np.mean(scores))), min=round(min(scores)), max=round(max(scores)),
                  wins=sum(s > 0 for s in scores), n=len(scores), units=len(own))
    print("k", k, out[k], flush=True)
print("MIX", json.dumps(dict(run=args.run, role=role, model=args.model, **{str(k): v for k, v in out.items()})))
