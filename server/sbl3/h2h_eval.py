"""
Head to head: a trained model (hex actions or per-unit postures) against the per-unit posture RL model of
the other side, instead of the scripted pass-agg. Scores are from the first model's side (positive = it won).

  uv run --directory server python sbl3/h2h_eval.py --root ../models/ordan-basin --run <blue run> \
      --opp ../models/ordan-basin-red/ddqn_2000k_b1000k_unit-pass-agg_c64x7_s0/best_model.zip
"""
import argparse, json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_replays import make_env, LAUNCH_DIR   # chdirs to server/
import torch as th
th.set_num_threads(1)

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--model", default="final_model")
ap.add_argument("--opp", type=Path, required=True, help="per-unit posture model zip of the OTHER side")
ap.add_argument("--games", type=int, default=25)
ap.add_argument("--seed", type=int, default=1000)
args = ap.parse_args()
root = LAUNCH_DIR / args.root
cfg = json.loads((root / args.run / "config.json").read_text())
role = cfg.get("role", "blue")
sign = -1.0 if role == "red" else 1.0

from train_ordan import DoubleDQN
from stable_baselines3 import DQN
import airegistry   # first: it imports the ai modules in an order that avoids a circular import
import ai.unit_rl_opponent as opp_ai
opp_ai.AI.model = DoubleDQN.load(str(LAUNCH_DIR / args.opp), device="cpu")
model = {"dqn": DQN, "ddqn": DoubleDQN}[cfg["algo"]].load(str(root / args.run / f"{args.model}.zip"), device="cpu")
env = make_env(dict(cfg, opponent="unit-rl"))

scores = []
for k in range(args.games):
    random.seed(args.seed + k); np.random.seed(args.seed + k)
    obs, _ = env.reset()
    done = False
    while not done:
        a, _ = model.predict(obs, deterministic=True)
        obs, _, done, _, info = env.step(int(a))
    scores.append(sign * info["score"])
    print(f"game {k}: {scores[-1]:.0f}", flush=True)
c = opp_ai.AI.counts
out = dict(run=args.run, role=role, model=args.model, opp=str(args.opp), mean=round(float(np.mean(scores))),
           median=round(float(np.median(scores))), min=round(min(scores)), max=round(max(scores)),
           wins=sum(s > 0 for s in scores), n=len(scores), opp_agg_share=round(c[1] / max(sum(c), 1), 3))
print("H2H", json.dumps(out))
