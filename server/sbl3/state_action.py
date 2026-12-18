import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

SERVER_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SERVER_DIR))
sys.path.insert(0, str(SERVER_DIR / "sbl3"))
LAUNCH_DIR = Path.cwd()
os.chdir(SERVER_DIR)

import numpy as np

N_ACT = 19
KINDS = ("wait", "move", "fire")


def load_model(root, run, model="final_model", require_mask=True):
    import torch as th
    th.set_num_threads(1)
    from train_ordan import DoubleDQN
    cfg = json.loads((root / run / "config.json").read_text())
    m = DoubleDQN.load(str(root / run / f"{model}.zip"), device="cpu")
    if require_mask:
        assert m.action_mask_n == N_ACT, f"{run}: model has no action mask (action_mask_n={m.action_mask_n})"
    return cfg, m


def decision_info(action):
    import server
    import map as hexmap
    from train_ordan import legal_actions
    ai = server.getGymAI()
    legal, mover = legal_actions(N_ACT)
    info = dict(unit=mover.uniqueId if mover else "", unit_type=mover.type if mover else "",
                n_legal=int(legal.sum()), kind="wait", phase=int(ai.phaseCount),
                hex_before=mover.hex.id if mover is not None and mover.hex is not None else "", target_hex="",
                city_owners=";".join(f"{c}:{o}" for c, o in sorted((getattr(ai, "city_owners", None) or {}).items())))
    if mover is None or mover.hex is None:
        return info, legal
    owners = getattr(ai, "city_owners", None) or {}
    targets = [ai.mapData.hexIndex[c] for c, o in owners.items() if o != ai.role and c in ai.mapData.hexIndex]

    def dist(h):
        return min((hexmap.gridDistance(h.x_grid, h.y_grid, t.x_grid, t.y_grid) for t in targets), default=-1)

    d0 = dist(mover.hex)
    info.update(city_dist_before=d0, city_dist_after=d0)
    if action > 0:
        offs = ai.oddXOffsets18 if mover.hex.x_offset % 2 else ai.evenXOffsets18
        d = offs[action - 1]
        h = ai.mapData.hexIndex.get(f"hex-{mover.hex.x_offset + d[0]}-{mover.hex.y_offset + d[1]}")
        moves = mover.findMoveTargets(ai.mapData, ai.unitData)
        if h is not None:
            info["target_hex"] = h.id
        if h is not None and h in moves:
            info.update(kind="move", city_dist_after=dist(h))
        elif h is not None and h in [f.hex for f in mover.findFireTargets(ai.unitData)]:
            info["kind"] = "fire"
        else:
            info["kind"] = "illegal"
    return info, legal


def record(args):
    from record_replays import make_env
    import server
    root = LAUNCH_DIR / args.root
    cfg, model = load_model(root, args.run, args.model, require_mask=False)
    sign = -1.0 if cfg.get("role") == "red" else 1.0
    env = make_env(cfg)
    out = LAUNCH_DIR / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, obs_all = [], []
    scores = []
    for k in range(args.games):
        seed = args.seed + k
        random.seed(seed); np.random.seed(seed)
        obs, _ = env.reset()
        done, step = False, 0
        while not done:
            a = int(model.predict(obs, deterministic=True)[0])
            info, legal = decision_info(a)
            if model.action_mask_n:
                assert legal[a], "masked model chose an illegal action"
            before = sign * server.getGymAI().score
            obs_all.append(obs.astype(np.float16))
            obs, _, done, _, ginfo = env.step(a)
            step += 1
            d0, d1 = info.get("city_dist_before", -1), info.get("city_dist_after", -1)
            unit_now = server.getGymAI().unitData.unitIndex.get(info["unit"]) if info["unit"] else None
            hex_after = unit_now.hex.id if unit_now is not None and unit_now.hex is not None else ""
            rows.append(dict(game=seed, step=step, phase=info["phase"], unit=info["unit"], unit_type=info["unit_type"],
                             hex_before=info.get("hex_before", ""), action=a, kind=info["kind"],
                             target_hex=info.get("target_hex", ""), hex_after=hex_after, n_legal=info["n_legal"],
                             city_dist_before=d0, city_dist_after=d1,
                             toward_city=int(info["kind"] == "move" and 0 <= d1 < d0),
                             own_score_before=before, own_score_after=sign * ginfo["score"],
                             city_owners_before=info.get("city_owners", "")))
        scores.append(sign * ginfo["score"])
        print(f"{args.run} game {seed}: own score {scores[-1]:.0f}, {step} decisions", flush=True)
    with open(out.with_suffix(".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    np.savez_compressed(out.with_suffix(".npz"), obs=np.stack(obs_all), action=np.array([r["action"] for r in rows]))
    meta = dict(run=args.run, root=str(args.root), role=cfg.get("role"), model=args.model, games=args.games,
                seed=args.seed, decisions=len(rows), mean_own_score=float(np.mean(scores)),
                wins=int(sum(s > 0 for s in scores)))
    out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print("RECORD", json.dumps(meta), flush=True)


def cross(args):
    src = LAUNCH_DIR / args.states
    data = np.load(src.with_suffix(".npz"))
    obs, act_a = data["obs"].astype(np.float32), data["action"]
    _, model = load_model(LAUNCH_DIR / args.root, args.run, args.model)
    act_b = np.concatenate([model.predict(obs[i:i + 512], deterministic=True)[0] for i in range(0, len(obs), 512)])
    with open(src.with_suffix(".csv")) as f:
        kinds_a = [r["kind"] for r in csv.DictReader(f)]
    out = LAUNCH_DIR / args.out
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "action_a", "kind_a", "action_b"])
        for i, (a, ka, b) in enumerate(zip(act_a, kinds_a, act_b)):
            w.writerow([i, int(a), ka, int(b)])
    print(f"CROSS {src.name} asked {args.run}: same action {np.mean(act_a == act_b):.3f} on {len(act_a)} positions",
          flush=True)


def summary(args):
    import pandas as pd
    d = LAUNCH_DIR / args.dir
    print("Table A: action mix in each model's own games (greedy, final model)")
    rows = []
    for p in sorted(d.glob("*.meta.json")):
        meta = json.loads(p.read_text())
        name = p.name[:-len(".meta.json")]
        role, reward, seed = name.split("_")
        df = pd.read_csv(d / f"{name}.csv")
        moves = df[df.kind == "move"]
        rows.append(dict(side=role, reward=reward, seed=int(seed[1:]), decisions=len(df),
                         wait=(df.kind == "wait").mean(), move=(df.kind == "move").mean(),
                         fire=(df.kind == "fire").mean(),
                         toward_city_of_moves=moves.toward_city.mean() if len(moves) else float("nan"),
                         score=meta["mean_own_score"], wins=meta["wins"]))
    a = pd.DataFrame(rows)
    a.to_csv(d / "tableA_per_seed.csv", index=False)
    g = a.groupby(["side", "reward"])[["wait", "move", "fire", "toward_city_of_moves", "score"]].agg(["mean", "std"])
    print(g.round(3).to_string())
    g.to_csv(d / "tableA.csv")

    print("\nTable B: same positions, both models asked (positions from model a, model b asked)")
    rows = []
    for p in sorted(d.glob("*__asked_*.csv")):
        a_name, b_name = p.stem.split("__asked_")
        df = pd.read_csv(p)
        same = df.action_a == df.action_b
        b_wait = df.action_b == 0
        rows.append(dict(side=a_name.split("_")[0], positions_from=a_name.split("_")[1], asked=b_name.split("_")[1],
                         seed=int(a_name.split("_")[2][1:]), positions=len(df), same_action=same.mean(),
                         a_moves_b_waits=((df.kind_a == "move") & b_wait).mean(),
                         a_fires_b_waits=((df.kind_a == "fire") & b_wait).mean(),
                         a_waits_b_acts=((df.kind_a == "wait") & ~b_wait).mean(),
                         other=(~same & ~(((df.kind_a != "wait") & b_wait) | ((df.kind_a == "wait") & ~b_wait))).mean()))
    b = pd.DataFrame(rows)
    b.to_csv(d / "tableB_per_seed.csv", index=False)
    gb = b.groupby(["side", "positions_from", "asked"])[["same_action", "a_moves_b_waits", "a_fires_b_waits",
                                                        "a_waits_b_acts", "other"]].agg(["mean", "std"])
    print(gb.round(3).to_string())
    gb.to_csv(d / "tableB.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--run", required=True)
    r.add_argument("--model", default="final_model")
    r.add_argument("--games", type=int, default=25)
    r.add_argument("--seed", type=int, default=1000)
    r.add_argument("--out", type=Path, required=True, help="path without extension")
    c = sub.add_parser("cross")
    c.add_argument("--states", type=Path, required=True, help="a record --out path (without extension)")
    c.add_argument("--root", type=Path, required=True)
    c.add_argument("--run", required=True)
    c.add_argument("--model", default="final_model")
    c.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("summary")
    s.add_argument("--dir", type=Path, required=True)
    args = ap.parse_args()
    {"record": record, "cross": cross, "summary": summary}[args.cmd](args)


if __name__ == "__main__":
    main()
