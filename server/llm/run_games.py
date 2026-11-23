"""
Play an LLM (or the pass-agg script, as a baseline) against the pass-agg script on an Atlatl scenario.

  # 50 games as Blue and 50 as Red, LLM picks pass/agg per unit, model served by vLLM on localhost:8000
  uv run --directory server python llm/run_games.py --mode behavior --role both --games 50 \
      --endpoint http://localhost:8000/v1 --model gpt-oss-20b

  # same seeds, pass-agg playing itself (the baseline to compare against)
  uv run --directory server python llm/run_games.py --player pass-agg --role both --games 50

Game k uses seed (--seed + k) for the opponent's random fire targets, for both roles and every player,
so all players face the same draws.

Writes to models/llm/<scenario>/<label>/   (label default: <model or pass-agg>_<mode>)
  results.csv         one row per game: role, seed, own_score (agent's side), cities, LLM calls,
                      fallbacks (turns where the reply was unusable and pass-agg played instead), latency
  summary.csv         mean / std / min / median / max of own_score per role, wins (own_score > 0) and win rate
  games/<role>_s<seed>.js     replay (copy to browser/replay.js and open playback.html)
  games/<role>_s<seed>.jsonl  LLM log: per turn the prompt, reply, reasoning, parsed orders
  config.json
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = SERVER_DIR.parent


def play_one(a):
    """Runs inside a fresh process: one game, then the game server exits the process."""
    os.chdir(SERVER_DIR)
    sys.path.insert(0, str(SERVER_DIR))
    random.seed(a.seed)
    import airegistry
    import server
    from ai import llm_player, pass_agg

    game_dir = Path(a.game_dir)
    stem = game_dir / f"{a.role}_s{a.seed}"
    result_path = str(stem) + ".result.json"
    if a.player == "llm":
        kwargs = dict(mode=a.mode, endpoint=a.endpoint, model=a.model, temperature=a.temperature,
                      max_tokens=a.max_tokens, reasoning_effort=a.reasoning_effort or None,
                      memory_turns=a.memory_turns,
                      log_path=str(stem) + ".jsonl", result_path=result_path)
        airegistry.ai_registry["llm-player"] = (llm_player.AI, kwargs)
    else:
        class PassAggResult(pass_agg.AI):
            """pass-agg that writes the same result file at the end of the game."""
            def process(self, message, response_fn=None):
                msg = json.loads(message)
                if msg["type"] == "observation" and msg["observation"]["status"]["isTerminal"]:
                    st = msg["observation"]["status"]
                    owners = list(st["cityOwner"].values())
                    sign = 1 if self.role == "blue" else -1
                    with open(result_path, "w") as f:
                        json.dump(dict(role=self.role, mode="script", model=a.player, blue_score=st["score"],
                                       own_score=sign * st["score"], phases=st["phaseCount"],
                                       own_cities=owners.count(self.role),
                                       enemy_cities=owners.count("red" if self.role == "blue" else "blue")), f)
                return super().process(message, response_fn)
        # pass-agg switches posture by strength; agg / pass hold one posture all game (same script)
        airegistry.ai_registry["llm-player"] = (PassAggResult, {} if a.player == "pass-agg" else {"mode": a.player})

    me, opp = "llm-player", a.opponent
    args = argparse.Namespace(
        scenario=a.scenario, v=False, openSocket=False, logActions=False, nReps=1,
        blueAI=me if a.role == "blue" else opp, redAI=opp if a.role == "blue" else me,
        blueReplay=None if a.no_replay else str(stem) + ".js", redReplay=None, scenarioSeed=None, scenarioCycle=None,
        blueNeuralNet=None, redNeuralNet=None, blueDepthLimit=None, redDepthLimit=None,
        blueSearch=None, redSearch=None, blueSubAIs=None, redSubAIs=None)
    server.init(args)   # plays the game; the server calls sys.exit(0) when it is over


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--player", default="llm", choices=["llm", "pass-agg", "agg", "pass"],
                    help="llm, or a scripted baseline: pass-agg, agg (always attack), pass (always defend)")
    ap.add_argument("--mode", default="behavior", choices=["behavior", "direct"],
                    help="behavior: LLM picks pass/agg per unit; direct: LLM picks each unit's move/fire/hold")
    ap.add_argument("--role", default="both", choices=["blue", "red", "both"])
    ap.add_argument("--games", type=int, default=50, help="games per role")
    ap.add_argument("--seed", type=int, default=1000, help="game k uses seed + k")
    ap.add_argument("--workers", type=int, default=8, help="games played at the same time")
    ap.add_argument("--scenario", default="ordan-basin")
    ap.add_argument("--opponent", default="pass-agg")
    ap.add_argument("--endpoint", default="http://localhost:8000/v1", help="OpenAI-compatible base URL")
    ap.add_argument("--model", default="gpt-oss-20b", help="model name as served by the endpoint")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--reasoning-effort", default="low", help="for reasoning models (gpt-oss): low/medium/high; '' = omit")
    ap.add_argument("--memory-turns", type=int, default=0,
                    help="show the LLM its last N turns (plan, orders, what happened); 0 = no memory")
    ap.add_argument("--no-replay", action="store_true", help="skip the replay files (~1 MB per game)")
    ap.add_argument("--game-timeout", type=int, default=3600, help="seconds before a game is abandoned")
    ap.add_argument("--label", default=None)
    ap.add_argument("--out-root", type=Path, default=REPO_DIR / "models" / "llm")
    # internal: play a single game in this process
    ap.add_argument("--one-game", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--game-dir", help=argparse.SUPPRESS)
    a = ap.parse_args()

    if a.one_game:
        return play_one(a)

    # default label: <model>_<mode>, plus _<reasoning> unless low and _mem<N> when memory is on
    label = a.label or (f"{a.model}_{a.mode}" + (f"_{a.reasoning_effort}" if a.reasoning_effort != "low" else "")
                        + (f"_mem{a.memory_turns}" if a.memory_turns else "") if a.player == "llm" else a.player)
    out = a.out_root / a.scenario / label
    games = out / "games"
    games.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=2))
    roles = ["blue", "red"] if a.role == "both" else [a.role]
    tasks = [(r, a.seed + k) for r in roles for k in range(a.games)]

    def run(task):
        role, seed = task
        res = games / f"{role}_s{seed}.result.json"
        if res.exists():   # already played (rerun resumes)
            return json.loads(res.read_text()) | dict(seed=seed)
        for ext in (".jsonl", ".js"):   # leftovers of an abandoned attempt: start this game's files fresh
            (games / f"{role}_s{seed}{ext}").unlink(missing_ok=True)
        cmd = [sys.executable, str(Path(__file__).resolve()), "--one-game", "--game-dir", str(games), "--role", role, "--seed", str(seed)]
        if a.no_replay:
            cmd.append("--no-replay")
        for k in ("player", "mode", "scenario", "opponent", "endpoint", "model", "temperature",
                  "max_tokens", "reasoning_effort", "memory_turns"):
            cmd += [f"--{k.replace('_', '-')}", str(getattr(a, k))]
        t0 = time.time()
        with open(games / f"{role}_s{seed}.stdout", "w") as log:
            try:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=a.game_timeout)
            except subprocess.TimeoutExpired:
                return dict(role=role, seed=seed, error="timeout")
        if not res.exists():
            return dict(role=role, seed=seed, error="no result (see .stdout)")
        return json.loads(res.read_text()) | dict(seed=seed, wall_s=round(time.time() - t0, 1))

    import pandas as pd
    rows = []
    print(f"{len(tasks)} games -> {out}", flush=True)
    with ThreadPoolExecutor(a.workers) as pool:
        futs = [pool.submit(run, t) for t in tasks]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            rows.append(r)
            msg = (f"own score {r['own_score']:8.1f}  cities {r['own_cities']}-{r['enemy_cities']}"
                   + (f"  fallbacks {r['fallbacks']}/{r['calls']}" if "calls" in r else "")) if "error" not in r else r["error"]
            print(f"[{i:3d}/{len(tasks)}] {r['role']:4s} seed {r['seed']}: {msg}", flush=True)

    df = pd.DataFrame(rows).sort_values(["role", "seed"])
    df.to_csv(out / "results.csv", index=False)
    ok = df[df.get("own_score").notna()] if "own_score" in df else df.iloc[0:0]
    if len(ok):
        # The game has no official winner: a game counts as a win when the agent's side finishes ahead (own_score > 0).
        summ = ok.groupby("role")["own_score"].agg(["count", "mean", "std", "min", "median", "max"]).round(1)
        summ["wins"] = ok.groupby("role")["own_score"].apply(lambda x: int((x > 0).sum()))
        summ["win_rate"] = (summ["wins"] / summ["count"]).round(2)
        summ.to_csv(out / "summary.csv")
        print("\nown_score (agent's side) by role:\n" + summ.to_string(), flush=True)
    print(f"failed games: {len(df) - len(ok)}", flush=True)


if __name__ == "__main__":
    main()
