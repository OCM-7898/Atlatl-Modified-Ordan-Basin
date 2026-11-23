"""
Per-unit posture models: how often each unit is given pass (0) vs agg (1), overall, by whether the side is
ahead in strength (pass-agg's own rule would say agg when ahead or equal, pass when behind), by unit type,
and by game third.

  uv run --directory server python sbl3/posture_audit.py --root ../models/ordan-basin \
      --run ddqn_2000k_b1000k_unit-pass-agg_c64x7_s0 --games 25
"""
import argparse, collections, json, random, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_replays import make_env   # chdirs to server/
import server
import torch as th
th.set_num_threads(1)

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--run", required=True)
ap.add_argument("--games", type=int, default=25)
ap.add_argument("--seed", type=int, default=1000)
a = ap.parse_args()
cfg = json.loads((a.root / a.run / "config.json").read_text())
role = cfg.get("role", "blue"); opp = "red" if role == "blue" else "blue"
env = make_env(cfg)
from train_ordan import DoubleDQN
model = DoubleDQN.load(str(a.root / a.run / "best_model.zip"), device="cpu")
c = collections.defaultdict(lambda: [0, 0])   # key -> [pass, agg]
for g in range(a.games):
    random.seed(a.seed + g); np.random.seed(a.seed + g)
    obs, _ = env.reset(); done = False
    while not done:
        act = int(model.predict(obs, deterministic=True)[0])
        ai = server.getGymAI()
        m = ai.nextMover()
        if m is not None:
            st = {role: 0, opp: 0}
            for u in ai.unitData.units():
                if not u.ineffective and u.faction in st:
                    st[u.faction] += u.currentStrength
            phase = (ai.last_status or {}).get("phaseCount", 0)
            pb = ("0-3" if phase <= 3 else "4-9" if phase <= 9 else "10-19" if phase <= 19
                  else "20-29" if phase <= 29 else "30-35")
            on_city = (getattr(ai, "city_owners", None) or {}).get(m.hex.id) == role if m.hex else False
            for key in ("all", "ahead/equal" if st[role] >= st[opp] else "behind", "type " + m.type,
                        "phases " + pb, "own city" if on_city else "not own city"):
                c[key][act] += 1
        obs, _, done, _, _ = env.step(act)
rows = {k: dict(n=v[0] + v[1], n_pass=v[0], n_agg=v[1], pass_pct=round(100 * v[0] / max(1, v[0] + v[1]), 1),
                agg_pct=round(100 * v[1] / max(1, v[0] + v[1]), 1)) for k, v in c.items()}
print("POSTURE", json.dumps(dict(role=role, games=a.games, **rows)), flush=True)
