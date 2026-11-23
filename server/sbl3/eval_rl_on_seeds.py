"""
Play trained RL models (from train_ordan.py) against pass-agg on a fixed list of seeds, writing results in the
same format as llm/run_games.py, so RL and LLM players can be compared game for game.

  uv run --directory server python sbl3/eval_rl_on_seeds.py --root ../models/ordan-basin \
      --runs dqn_2000k_b1000k_beh-pass-agg_c64x7_ws10k_s0 --games 25 --seed 1000

Each game: random.seed(seed) before reset (the opponent's only randomness), greedy (deterministic) actions.
Writes models/llm/<scenario>/rl_<run>/results.csv and summary.csv. One run per process (the game server is a
singleton), so several runs are played in subprocesses.
"""
import argparse
import json
import random
import subprocess
import sys
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SERVER_DIR.parent
LAUNCH_DIR = Path.cwd()


def play_run(root, run, games, seed0, out_root):
    import os
    os.chdir(SERVER_DIR)
    sys.path.insert(0, str(SERVER_DIR))
    sys.path.insert(0, str(SERVER_DIR / "sbl3"))
    import numpy as np
    import pandas as pd
    import torch as th
    th.set_num_threads(2)
    from stable_baselines3 import DQN, PPO
    from train_ordan import DoubleDQN
    from record_replays import make_env
    import server

    cfg = json.loads((root / run / "config.json").read_text())
    role = cfg.get("role", "blue")
    model = {"dqn": DQN, "ddqn": DoubleDQN, "ppo": PPO}[cfg["algo"]].load(str(root / run / "best_model.zip"), device="cpu")
    env = make_env(cfg)
    rows = []
    for k in range(games):
        seed = seed0 + k
        random.seed(seed)
        np.random.seed(seed)
        obs, _ = env.reset()
        done, info = False, {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(action)
        owners = list(server.getGymAI().city_owners.values())
        sign = 1 if role == "blue" else -1
        rows.append(dict(role=role, mode="rl-" + cfg.get("action_space", ""), model="RL " + run,
                         blue_score=float(info["score"]), own_score=sign * float(info["score"]),
                         own_cities=owners.count(role), enemy_cities=owners.count("red" if role == "blue" else "blue"),
                         calls=0, fallbacks=0, illegal_orders=0, latency_s=0.0, prompt_tokens=0, completion_tokens=0,
                         seed=seed))
        print(f"{run} {role} seed {seed}: own score {rows[-1]['own_score']:8.1f}", flush=True)
    out = out_root / cfg["scenario"] / f"rl_{role}_{run}"   # Blue and Red runs can share a folder name
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "results.csv", index=False)
    summ = df.groupby("role")["own_score"].agg(["count", "mean", "std", "min", "median", "max"]).round(1)
    summ["wins"] = df.groupby("role")["own_score"].apply(lambda x: int((x > 0).sum()))
    summ["win_rate"] = (summ["wins"] / summ["count"]).round(2)
    summ.to_csv(out / "summary.csv")
    print(summ.to_string(), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, action="append", required=True,
                    help="folder holding the run folders (repeat to mix Blue and Red runs, one per --runs group)")
    ap.add_argument("--runs", nargs="+", action="append", required=True)
    ap.add_argument("--games", type=int, default=25)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--out-root", type=Path, default=REPO_DIR / "models" / "llm")
    ap.add_argument("--one", nargs=2, help=argparse.SUPPRESS)   # internal: root run
    a = ap.parse_args()
    if a.one:
        return play_run(Path(a.one[0]), a.one[1], a.games, a.seed, a.out_root)
    for root, runs in zip(a.root, a.runs):
        root = (LAUNCH_DIR / root).resolve()
        for run in runs:
            subprocess.run([sys.executable, __file__, "--root", str(root), "--runs", run, "--games", str(a.games),
                            "--seed", str(a.seed), "--out-root", str(a.out_root), "--one", str(root), run], check=False)


if __name__ == "__main__":
    main()
