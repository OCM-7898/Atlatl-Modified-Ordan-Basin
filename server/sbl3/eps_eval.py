"""Play a trained masked-DQN model greedily and with epsilon-random legal actions on the same seeds.
  uv run --directory server python sbl3/eps_eval.py --root ../models/ordan-basin --run <run> --model final_model --games 25
"""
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
ap.add_argument("--model", default="final_model")
ap.add_argument("--games", type=int, default=25)
ap.add_argument("--seed", type=int, default=1000)
ap.add_argument("--eps", type=float, nargs="*", default=[0.0, 0.05])
ap.add_argument("--teacher", type=Path, default=None,
                help="per-unit posture model: play IT through this run's hex menu instead of the run's own model")
ap.add_argument("--fixed-order", action="store_true", help="units act in the scenario's own order, also for shuffle-trained models")
args = ap.parse_args()
root = LAUNCH_DIR / args.root
cfg = json.loads((root / args.run / "config.json").read_text())
if args.fixed_order:
    cfg["shuffle_units"] = False
sign = -1.0 if cfg.get("role") == "red" else 1.0
from train_ordan import DoubleDQN
from stable_baselines3 import DQN, PPO
model = {"dqn": DQN, "ddqn": DoubleDQN, "ppo": PPO}[cfg["algo"]].load(str(root / args.run / f"{args.model}.zip"), device="cpu")
env = make_env(cfg)
teacher = None
if args.teacher:
    from train_ordan import teacher_action, legal_actions
    teacher = DoubleDQN.load(str(LAUNCH_DIR / args.teacher), device="cpu")
    n_act = int(cfg["actions"])
out = {}
for eps in args.eps:
    model.exploration_rate = eps
    scores = []
    for k in range(args.games):
        random.seed(args.seed + k); np.random.seed(args.seed + k)
        obs, _ = env.reset()
        done = False
        while not done:
            if cfg["algo"] == "ppo":
                a = (np.random.choice(np.flatnonzero(obs[-1].flat[:int(cfg["actions"])] > 0.5)) if eps and np.random.rand() < eps
                     else model.predict(obs, deterministic=True)[0])
            elif teacher is None:
                a, _ = model.predict(obs, deterministic=(eps == 0))
            elif eps and np.random.rand() < eps:
                a = np.random.choice(np.flatnonzero(legal_actions(n_act)[0]))
            else:
                a = teacher_action(n_act, teacher)
            obs, _, done, _, info = env.step(int(a))
        scores.append(sign * info["score"])
    out[eps] = dict(mean=round(float(np.mean(scores))), median=round(float(np.median(scores))),
                    min=round(min(scores)), max=round(max(scores)), wins=sum(s > 0 for s in scores), n=len(scores))
    print("eps", eps, out[eps], flush=True)
print("EPS", json.dumps(dict(run=args.run, role=cfg.get("role"), model="teacher" if teacher else args.model, **{str(k): v for k, v in out.items()})))
