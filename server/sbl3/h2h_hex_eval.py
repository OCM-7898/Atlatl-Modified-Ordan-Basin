import argparse, json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_replays import make_env, LAUNCH_DIR
import torch as th
th.set_num_threads(1)

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--opp-root", type=Path, required=True)
ap.add_argument("--opp-run", required=True)
ap.add_argument("--model", default="final_model")
ap.add_argument("--games", type=int, default=25)
ap.add_argument("--seed", type=int, default=1000)
ap.add_argument("--eps", type=float, nargs="*", default=[0.0, 0.05])
args = ap.parse_args()
cfg = json.loads((LAUNCH_DIR / args.root / args.run / "config.json").read_text())
ocfg = json.loads((LAUNCH_DIR / args.opp_root / args.opp_run / "config.json").read_text())
role = cfg.get("role", "blue")
assert ocfg.get("role", "blue") != role, "opponent must be the other side"
assert cfg.get("mask_actions") and ocfg.get("mask_actions") and not ocfg.get("shuffle_units")
sign = -1.0 if role == "red" else 1.0

from train_ordan import DoubleDQN, legal_actions
import airegistry
import ai.hex_rl_opponent as opp_ai
opp_ai.AI.model = DoubleDQN.load(str(LAUNCH_DIR / args.opp_root / args.opp_run / f"{args.model}.zip"), device="cpu")
model = DoubleDQN.load(str(LAUNCH_DIR / args.root / args.run / f"{args.model}.zip"), device="cpu")
env = make_env(dict(cfg, opponent="hex-rl"))
n_act = int(cfg["actions"])

out = {}
for eps in args.eps:
    opp_ai.AI.eps = eps
    scores = []
    for k in range(args.games):
        random.seed(args.seed + k); np.random.seed(args.seed + k)
        obs, _ = env.reset()
        done = False
        while not done:
            if eps and np.random.rand() < eps:
                a = np.random.choice(np.flatnonzero(legal_actions(n_act)[0]))
            else:
                a, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(int(a))
        scores.append(sign * info["score"])
    out[eps] = dict(mean=round(float(np.mean(scores))), median=round(float(np.median(scores))),
                    min=round(min(scores)), max=round(max(scores)),
                    wins=sum(s > 0 for s in scores), n=len(scores))
    print("eps", eps, out[eps], flush=True)
print("H2H", json.dumps(dict(run=args.run, role=role, opp=args.opp_run, results=out, opp_wait_move=opp_ai.AI.counts)))
