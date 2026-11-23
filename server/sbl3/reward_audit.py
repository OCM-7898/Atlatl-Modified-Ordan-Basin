"""
Bookkeeping checks on recorded Ordan Basin games (the identity checks of the Lydian reward paper, sec. 8).

  uv run --directory server python sbl3/reward_audit.py --root ../models/ordan-basin \
      --run ddqn_2000k_b1000k_gym18_a19_mask_c64x7_s0 --games 5 [--policy model|expert|random]

Per game it checks
  A  sum of rewards == final score (negated for Red)                      (RawRewArt is unclipped)
  B  potential shaping telescopes: sum_t g^t (shaped_t - r_t) == -V(s0)   (hex envs; g = 0.99)
     and reports the undiscounted sum, which does NOT telescope when g < 1
  C  the legal-action mask agrees with what the engine does with each action (hex envs)
  D  own strength is only ever lost on steps that end the own turn (enemy reply bundled into that step)
  E  discount bookkeeping: decisions per game / per turn, weight g^N of the final step,
     weight of next-phase city points as seen from each decision in a turn
Prints one AUDIT json line at the end.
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
ap.add_argument("--games", type=int, default=5)
ap.add_argument("--seed", type=int, default=1000)
ap.add_argument("--policy", default="model", choices=["model", "expert", "random"])
ap.add_argument("--capture", type=float, default=0.0, help="check the city-capture credit potential instead")
args = ap.parse_args()
root = LAUNCH_DIR / args.root
cfg = json.loads((root / args.run / "config.json").read_text())
role = cfg.get("role", "blue")
sign = -1.0 if role == "red" else 1.0
hexenv = not cfg.get("behaviors")
n_act = int(cfg.get("actions") or 2) if hexenv else 2

from train_ordan import PotentialShaping, legal_actions, expert_action, DoubleDQN
from stable_baselines3 import DQN
env = make_env(cfg)
G = 0.99
shaper = None
if hexenv:
    shaper = (PotentialShaping(env, role, gamma=G, w_city=0.0, w_strength=0.0, scale=1.0, w_capture=args.capture)
              if args.capture else
              PotentialShaping(env, role, gamma=G, w_city=200.0, w_strength=1.5, scale=1.0, w_dist=10.0))
model = None
if args.policy == "model":
    model = {"dqn": DQN, "ddqn": DoubleDQN}[cfg["algo"]].load(str(root / args.run / f"{args.model}.zip"), device="cpu")


def own_strength(ai):
    return sum(u.currentStrength for u in ai.unitData.units() if u.faction == role and not u.ineffective)


def engine_kind(ai, a):
    """What the engine's own translation does with action a for the current mover: 'move'/'fire'/'wait'."""
    m = ai.nextMover()
    saved = ai.attempted_moveD[m.uniqueId]
    msg = ai.actionMessageDiscrete(a)
    ai.attempted_moveD[m.uniqueId] = saved
    t = (msg or {}).get("action", {}).get("type")
    return t if t in ("move", "fire") else "wait"


games = []
for k in range(args.games):
    seed = args.seed + k
    random.seed(seed); np.random.seed(seed)
    obs, _ = env.reset()
    ai = server.getGymAI()
    v0 = 0.0
    if shaper:
        v0 = shaper.v = shaper.potential()
    rs, shaped, ends, lost_mid, mask_bad, outcome = [], [], [], 0.0, 0, {"ok": 0, "bad": 0, "fire_no_damage": 0}
    done, info = False, {}
    while not done:
        phase_before = ai.phaseCount
        s_before = own_strength(ai)
        mover = ai.nextMover() if hasattr(ai, "nextMover") else None
        if hexenv and mover is not None:
            legal, _ = legal_actions(n_act)
            for a in range(1, n_act):
                if bool(legal[a]) != (engine_kind(ai, a) != "wait"):
                    mask_bad += 1
        if args.policy == "model":
            a, _ = model.predict(obs, deterministic=True); a = int(a)
        elif args.policy == "expert" and hexenv:
            a = expert_action(n_act)
        else:
            a = random.randrange(n_act) if not hexenv else int(np.random.choice(np.flatnonzero(legal_actions(n_act)[0])))
        kind, target = "wait", None
        if hexenv and mover is not None and a > 0:
            kind = engine_kind(ai, a)
            hx = mover.hex
            d = (ai.oddXOffsets18 if hx.x_offset % 2 else ai.evenXOffsets18)[a - 1]
            to_id = f"hex-{hx.x_offset + d[0]}-{hx.y_offset + d[1]}"
            if kind == "fire":
                target = [(u, u.currentStrength) for u in ai.unitData.units()
                          if u.hex is not None and u.hex.id == to_id and u.faction != role and not u.ineffective]
        obs, r, done, _, info = env.step(a)
        ai = server.getGymAI()
        if shaper:
            v_next = 0.0 if done else shaper.potential()
            shaped.append(r + G * v_next - shaper.v)
            shaper.v = v_next
        rs.append(float(r))
        turn_end = done or ai.phaseCount != phase_before
        ends.append(turn_end)
        lost = s_before - own_strength(ai)
        if lost > 1e-9 and not turn_end:
            lost_mid += lost
        if kind == "move":
            outcome["ok" if mover.hex is not None and mover.hex.id == to_id else "bad"] += 1
        elif kind == "fire":
            dropped = any(u.ineffective or u.currentStrength < s0 - 1e-9 for u, s0 in target)
            outcome["ok" if dropped else "fire_no_damage"] += 1
    games.append(dict(rs=rs, shaped=shaped, ends=ends, v0=v0, score=float(info["score"]),
                      lost_mid=lost_mid, mask_bad=mask_bad, outcome=outcome))
    print(f"game {k}: score {info['score']:.1f} steps {len(rs)} turn-end steps {sum(ends)}", flush=True)

print("AUDIT", json.dumps(dict(run=args.run, role=role, policy=args.policy, games=games), default=float))
