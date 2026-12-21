import argparse
import json
import os
import random
import sys
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SERVER_DIR.parent
sys.path.insert(0, str(SERVER_DIR))
LAUNCH_DIR = Path.cwd()
os.chdir(SERVER_DIR)

import numpy as np
import pandas as pd


def pick_runs(root):
    rows = []
    for cfg_path in root.glob("*/config.json"):
        cfg = json.loads(cfg_path.read_text())
        ev = cfg_path.parent / "eval.csv"
        if not ev.exists():
            continue
        e = pd.read_csv(ev)
        if len(e):
            rows.append((cfg.get("action_space", f"{cfg['obs']}_a{cfg['actions']}"), e["mean"].max(), cfg_path.parent.name))
    best = {}
    for space, score, name in rows:
        if space not in best or score > best[space][0]:
            best[space] = (score, name)
    return [name for _, name in sorted(best.values(), reverse=True)]


def make_env(cfg):
    import server
    from ai.gym_ai_surrogate import RawRewArt
    role = cfg.get("role", "blue")
    if cfg.get("behaviors"):
        import multigym
        env = multigym.GymEnvironment(role=role, subAIs=list(cfg["behaviors"]), versusAI=cfg["opponent"],
                                      scenario=cfg["scenario"], actions19=False,
                                      gymAI="multigym-unit" if cfg.get("unit_postures") else
                                      ("multigym-live" if cfg.get("live_obs") else "multigym"))
    else:
        import gym_interface
        env = gym_interface.GymEnvironment(role=role, versusAI=cfg["opponent"], scenario=cfg["scenario"],
                                           ai=cfg["obs"], actions19=(cfg["actions"] == 19))
    server.getGymAI().rewart_class = RawRewArt
    if cfg.get("shuffle_units"):
        server.getGymAI().shuffle_units = True
    if cfg.get("paper_reward") and not cfg.get("behaviors"):
        from train_ordan import TurnInfoObs
        env = TurnInfoObs(env)
    if cfg.get("mask_actions"):
        from train_ordan import ActionMaskObs
        env = ActionMaskObs(env)
    return env


class Recorder:
    def __init__(self, gs):
        self.gs, self.path = gs, None

    def start(self, path):
        self.path = Path(path)
        self.gs.blue_logfile = open(self.path, "w")
        self.gs.blue_logfile.write("replayData = [\n")

    def stop(self):
        f = self.gs.blue_logfile
        self.gs.blue_logfile = None
        f.write("]\n")
        f.close()
        text = self.path.read_text()
        msgs = [json.loads(line.strip().rstrip(",")[1:-1]) for line in text.splitlines()[1:-1] if line.strip()]
        return msgs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO_DIR / "models" / "ordan-basin")
    ap.add_argument("--runs", nargs="*", help="run folder names (default: best run per action space)")
    ap.add_argument("--models", nargs="*", default=["best_model"],
                    help="model files in each run folder, without .zip (best_model, final_model, model_500k, ...)")
    ap.add_argument("--games", type=int, default=2, help="games per model")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/replays")
    args = ap.parse_args()
    args.root = LAUNCH_DIR / args.root
    if args.out:
        args.out = LAUNCH_DIR / args.out

    out = args.out or args.root / "replays"
    out.mkdir(parents=True, exist_ok=True)
    runs = args.runs or pick_runs(args.root)
    print("runs:", runs, flush=True)

    import torch as th
    th.set_num_threads(2)
    from stable_baselines3 import DQN, PPO
    from train_ordan import DoubleDQN
    loaders = {"dqn": DQN, "ddqn": DoubleDQN, "ppo": PPO}

    index = []
    env = recorder = None
    env_key = None
    for run in runs:
        cfg = json.loads((args.root / run / "config.json").read_text())
        key = (cfg["scenario"], cfg.get("role", "blue"), cfg["opponent"], cfg.get("obs"), cfg.get("actions"),
               tuple(cfg.get("behaviors") or ()))
        if env is None:
            import server
            env = make_env(cfg)
            recorder = Recorder(server.server)
            env_key = key
        elif key != env_key:
            print(f"skip {run}: different env than {env_key}; run it in a separate call", flush=True)
            continue
        for mname in args.models:
            mpath = args.root / run / f"{mname}.zip"
            if not mpath.exists():
                print(f"skip {run}/{mname}: no such model", flush=True)
                continue
            model = loaders[cfg["algo"]].load(str(mpath), device="cpu")
            for k in range(args.games):
                seed = args.seed + k
                random.seed(seed); np.random.seed(seed)
                stem = out / run / f"{mname}_g{k}"
                stem.parent.mkdir(parents=True, exist_ok=True)
                recorder.start(stem.with_suffix(".js"))
                obs, _ = env.reset()
                done, info, steps = False, {}, 0
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, _, done, _, info = env.step(action)
                    steps += 1
                msgs = recorder.stop()
                score = float(info["score"])
                role = cfg.get("role", "blue")
                own_score = score if role == "blue" else -score
                final = msgs[-1]["observation"]["status"] if msgs and msgs[-1].get("type") == "observation" else {}
                record = dict(run=run, model=mname, algo=cfg["algo"], action_space=cfg.get("action_space"),
                              buffer_size=cfg.get("buffer_size") if cfg["algo"] != "ppo" else None,
                              opponent=cfg["opponent"], scenario=cfg["scenario"], role=role, seed=seed,
                              own_score=own_score,
                              steps=steps, final_score=score, final_city_owner=final.get("cityOwner"),
                              messages=msgs)
                stem.with_suffix(".json").write_text(json.dumps(record))
                blue_city = sum(1 for v in (final.get("cityOwner") or {}).values() if v == "blue")
                red_city = sum(1 for v in (final.get("cityOwner") or {}).values() if v == "red")
                index.append(dict(run=run, model=mname, game=k, seed=seed, steps=steps, final_score=score,
                                  role=role, own_score=own_score,
                                  blue_cities=blue_city, red_cities=red_city,
                                  file_js=str(stem.with_suffix(".js").relative_to(out)),
                                  file_json=str(stem.with_suffix(".json").relative_to(out))))
                print(f"{run}/{mname} game {k}: {role} score {own_score:8.1f}  cities blue {blue_city} red {red_city}  "
                      f"steps {steps}  -> {stem}.js", flush=True)

    idx = out / "index.csv"
    table = pd.DataFrame(index)
    if idx.exists():
        old = pd.read_csv(idx)
        old["role"] = old.get("role", pd.Series("blue", index=old.index)).fillna("blue")
        old["own_score"] = old.get("own_score", old["final_score"]).fillna(old["final_score"])
        table = pd.concat([old, table], ignore_index=True)
    table.to_csv(idx, index=False)
    print(f"\n{len(index)} games written under {out}  (index: {idx})", flush=True)


if __name__ == "__main__":
    main()
