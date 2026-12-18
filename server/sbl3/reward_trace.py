import argparse, csv, json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_replays import make_env, LAUNCH_DIR
import server
import torch as th
th.set_num_threads(1)

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--model", default="best_model")
ap.add_argument("--seed", type=int, default=1000)
ap.add_argument("--out", type=Path, required=True)
args = ap.parse_args()
root = LAUNCH_DIR / args.root
cfg = json.loads((root / args.run / "config.json").read_text())
role = cfg.get("role") or "blue"
sign = -1.0 if role == "red" else 1.0

from train_ordan import DoubleDQN
from stable_baselines3 import DQN
model = {"dqn": DQN, "ddqn": DoubleDQN}[cfg["algo"]].load(str(root / args.run / f"{args.model}.zip"), device="cpu")
env = make_env(cfg)
engine_score = lambda: float(server.server.game_state["status"]["score"])
engine_phase = lambda: int(server.server.game_state["status"]["phaseCount"])

random.seed(args.seed); np.random.seed(args.seed)
obs, _ = env.reset()
initial = 0.0
at_first_decision = engine_score()
rows, cum, done, step = [], 0.0, False, 0
while not done:
    ai = server.getGymAI()
    m = ai.nextMover()
    unit = m.longName if m is not None else ""
    phase, before = engine_phase(), (initial if step == 0 else engine_score())
    a, _ = model.predict(obs, deterministic=True)
    obs, r, done, _, info = env.step(int(a))
    after = engine_score()
    cum += float(r)
    turn_end = done or engine_phase() != phase
    rows.append(dict(step=step, phase=phase, unit=unit, action=int(a), engine_score_before=before,
                     engine_score_after=after, engine_change=after - before, reward_to_network=float(r),
                     sign_x_engine_change=sign * (after - before), match=abs(float(r) - sign * (after - before)) < 1e-6,
                     cumulative_reward=cum, sign_x_engine_score=sign * after, ends_own_turn=turn_end))
    step += 1
final = engine_score()
out = LAUNCH_DIR / args.out
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
n = len(rows); ok = sum(r["match"] for r in rows)
bad = [r["step"] for r in rows if not r["match"]][:10]
nz = [r for r in rows if abs(r["reward_to_network"]) > 1e-9]
print(f"{role} {args.run} {args.model} seed {args.seed}: {n} steps, wrote {out}")
print(f"  engine score: at game start {initial:.4f}, when the agent first acts {at_first_decision:.4f}, "
      f"final {final:.4f}  (info['score'] at the end: {info['score']:.4f})")
print(f"  steps where reward == sign * (score after - score before): {ok} / {n}" + (f"   first mismatches at steps {bad}" if bad else ""))
print(f"  sum of rewards over the game: {cum:.4f}")
print(f"  sign * (final - initial score): {sign * (final - initial):.4f}   difference: {cum - sign * (final - initial):.2e}")
print(f"  steps with a non-zero reward: {len(nz)} / {n}; of those, on a step that ends the own turn: {sum(r['ends_own_turn'] for r in nz)}")
print(f"  largest single reward {max(abs(r['reward_to_network']) for r in rows):.1f}; "
      f"largest |cumulative| {max(abs(r['cumulative_reward']) for r in rows):.1f}  "
      f"(a cumulative-score reward would grow like the second number)")
