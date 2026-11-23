"""
Score rule-based baselines and trained models on the SAME held-out stream of
city-inf-5 maps vs pass-agg red, by final game score (blue's perspective).

  uv run --directory server python sbl3/score_models.py                       # every agent available
  uv run --directory server python sbl3/score_models.py --agents passive 1_cnn_dqn --n 50
  uv run --directory server python sbl3/score_models.py --mcts                # also mcts1k (slow)
  uv run --directory server python sbl3/score_models.py --list

Every agent is evaluated in its own subprocess so the game server's module-level state
never leaks between evaluations. Rule-based agents and AlphaZero go through server.py
headless; SB3 models go through the gym interface with the obs encoder they were
trained on.

Map alignment: GameServer draws map #1 when constructed. Headless mode plays it, but
the gym path's first reset() skips straight to map #2. So headless plays n+1 games and
drops the first; every agent then sees maps #2..#n+1 of the seed's stream.
Verified empirically (unit placements match) before this was written.
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SERVER_DIR.parent
MODELS_DIR = REPO_DIR / "models"

SCENARIO = "city-inf-5"
RED_AI = "pass-agg"
DEFAULT_SEED = 9001      # training used 4025; anything else is held out
DEFAULT_N = 30
MARKER = "SCORES_JSON:"  # last stdout line of a --single run

# name -> how to run it.  "requires" is a file that must exist or the agent is skipped.
AGENTS = {
    # rule-based baselines, headless
    "passive":   {"kind": "headless", "blueAI": "passive"},
    "random":    {"kind": "headless", "blueAI": "random"},
    "shootback": {"kind": "headless", "blueAI": "shootback"},
    "field":     {"kind": "headless", "blueAI": "field"},
    "pass-agg":  {"kind": "headless", "blueAI": "pass-agg"},
    "mcts1k":    {"kind": "headless", "blueAI": "mcts1k", "slow": True},
    # trained models (see train_all.sbatch)
    "1_cnn_dqn":      {"kind": "gym", "algo": "DQN", "ai": "gym18",
                       "requires": MODELS_DIR / "1_cnn_dqn.zip"},
    "2_mlp_ppo":      {"kind": "gym", "algo": "PPO", "ai": "gym",
                       "requires": MODELS_DIR / "2_mlp_ppo.zip"},
    "3_multigym_dqn": {"kind": "multigym", "algo": "DQN", "subAIs": ["pass", "agg"],
                       "requires": MODELS_DIR / "3_multigym_dqn.zip"},
    "4_hexcnn_ppo":   {"kind": "gym", "algo": "PPO", "ai": "gym12",
                       "requires": MODELS_DIR / "4_hexcnn_ppo.zip"},
    "5_alphazero":    {"kind": "headless", "blueAI": "alphazero",
                       "neuralNet": MODELS_DIR / "5_alphazero",
                       "env": {"ATLATL_NEURAL": "1"},
                       "requires": MODELS_DIR / "5_alphazero" / "best.pth.tar"},
}


# ---------------------------------------------------------------- headless path
def run_headless(spec, seed, n):
    cmd = [sys.executable, "server.py", SCENARIO,
           "--blueAI", spec["blueAI"], "--redAI", RED_AI,
           "--nReps", str(n + 1), "--scenarioSeed", str(seed), "--scenarioCycle", "0"]
    if "neuralNet" in spec:
        cmd += ["--blueNeuralNet", str(spec["neuralNet"])]
    env = dict(os.environ, **spec.get("env", {}))
    proc = subprocess.run(cmd, cwd=SERVER_DIR, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n--- stderr ---\n{proc.stderr[-3000:]}")
    scores = []
    for line in proc.stdout.splitlines():   # agents may print other things; keep only bare numbers
        try:
            scores.append(float(line.strip()))
        except ValueError:
            pass
    if len(scores) != n + 1:
        raise RuntimeError(f"expected {n + 1} scores, parsed {len(scores)}\n--- stdout tail ---\n{proc.stdout[-2000:]}")
    return scores[1:]   # drop map #1, see module docstring


# ---------------------------------------------------------------- gym path (runs in --single subprocess)
def run_gym_inprocess(spec, seed, n):
    sys.path.insert(0, str(SERVER_DIR))
    os.chdir(SERVER_DIR)
    from stable_baselines3 import DQN, PPO
    algo = {"DQN": DQN, "PPO": PPO}[spec["algo"]]
    model = algo.load(str(spec["requires"]))

    if spec["kind"] == "multigym":
        import multigym
        env = multigym.GymEnvironment(role="blue", subAIs=spec["subAIs"], versusAI=RED_AI,
                                      scenario=SCENARIO, actions19=False, scenarioSeed=seed, scenarioCycle=0)
    else:
        import gym_interface
        env = gym_interface.GymEnvironment(role="blue", versusAI=RED_AI, scenario=SCENARIO, ai=spec["ai"],
                                           actions19=False, scenarioSeed=seed, scenarioCycle=0)
    scores = []
    for _ in range(n):
        obs, _ = env.reset()
        done, info = False, {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, _, info = env.step(action)
        scores.append(float(info["score"]))
    return scores


def run_gym(spec, name, seed, n):
    cmd = [sys.executable, str(Path(__file__).resolve()), "--single", name, "--seed", str(seed), "--n", str(n)]
    proc = subprocess.run(cmd, cwd=SERVER_DIR, capture_output=True, text=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(MARKER):
            return json.loads(line[len(MARKER):])
    raise RuntimeError(f"{name}: no scores returned (rc={proc.returncode})\n--- stderr ---\n{proc.stderr[-3000:]}")


# ---------------------------------------------------------------- driver
def summarize(name, scores):
    return {
        "agent": name, "n": len(scores),
        "mean": statistics.mean(scores),
        "std": statistics.pstdev(scores) if len(scores) > 1 else 0.0,
        "min": min(scores), "max": max(scores),
        "win_pct": 100.0 * sum(s > 0 for s in scores) / len(scores),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agents", nargs="*", help="subset of agent names (default: all available)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="held-out scenario seed (train used 4025)")
    ap.add_argument("--n", type=int, default=DEFAULT_N, help="games per agent")
    ap.add_argument("--mcts", action="store_true", help="include mcts1k (1000 rollouts/move; slow)")
    ap.add_argument("--out", type=Path, default=None, help="CSV path (default models/scores_seed<seed>.csv)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--single", help=argparse.SUPPRESS)   # internal: run one gym agent, print scores
    args = ap.parse_args()

    if args.single:
        scores = run_gym_inprocess(AGENTS[args.single], args.seed, args.n)
        print(MARKER + json.dumps(scores), flush=True)
        return

    if args.list:
        for name, spec in AGENTS.items():
            req = spec.get("requires")
            status = "" if req is None else (" (ready)" if req.exists() else f" (missing {req.relative_to(REPO_DIR)})")
            print(f"{name:16s} {spec['kind']:9s}{status}")
        return

    names = args.agents or [n for n, s in AGENTS.items() if args.mcts or not s.get("slow")]
    unknown = [n for n in names if n not in AGENTS]
    if unknown:
        sys.exit(f"unknown agent(s): {unknown}; see --list")

    out = args.out or (MODELS_DIR / f"scores_seed{args.seed}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, per_game = [], {}
    for name in names:
        spec = AGENTS[name]
        req = spec.get("requires")
        if req is not None and not req.exists():
            print(f"{name:16s} SKIPPED (missing {req.relative_to(REPO_DIR)})", flush=True)
            continue
        print(f"{name:16s} running {args.n} games ...", end=" ", flush=True)
        try:
            scores = run_headless(spec, args.seed, args.n) if spec["kind"] == "headless" \
                else run_gym(spec, name, args.seed, args.n)
        except RuntimeError as e:
            print(f"FAILED\n{e}", flush=True)
            continue
        row = summarize(name, scores)
        rows.append(row)
        per_game[name] = scores
        print(f"mean {row['mean']:8.1f}  win {row['win_pct']:5.1f}%", flush=True)

    if not rows:
        sys.exit("nothing scored")
    rows.sort(key=lambda r: r["mean"], reverse=True)
    print(f"\ncity-inf-5 vs {RED_AI}, seed {args.seed}, maps #2..#{args.n + 1}, {args.n} games each")
    print(f"{'agent':16s} {'mean':>8s} {'std':>8s} {'min':>7s} {'max':>7s} {'win%':>6s}")
    for r in rows:
        print(f"{r['agent']:16s} {r['mean']:8.1f} {r['std']:8.1f} {r['min']:7.0f} {r['max']:7.0f} {r['win_pct']:6.1f}")

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(out.with_suffix(".json"), "w") as f:
        json.dump({"scenario": SCENARIO, "red": RED_AI, "seed": args.seed, "n": args.n, "scores": per_game}, f, indent=1)
    print(f"\nwrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
