"""
Plot results written by train_ordan.py. Safe to run while jobs are still training.

  uv run python server/sbl3/plot_ordan.py
  uv run python server/sbl3/plot_ordan.py --root models/_smoke/ordan-basin --window 20

Reads every <root>/<run>/ that has a config.json and writes to <root>/plots/:
  eval_by_buffer_<space>.png     one panel per replay-buffer size; DQN, Double DQN, and PPO lines
                                 (PPO has no buffer, so it appears in every panel as the same reference)
  eval_by_algo_<space>.png       one panel per algorithm; one line per buffer size
  train_by_buffer_<space>.png    same as eval_by_buffer, for TRAINING episode score (exploration included)
  compare_action_spaces.png      one panel per algorithm; one line per action space (7 / 19 / behaviors),
                                 DQN-family runs at --compare-buffer
  summary.csv                    one row per run: best / final eval, late-training score, speed

<space> is the action space (gym18_a7, gym18_a19, beh-pass-agg). Runs that also differ in conv size,
seed, opponent, or training length get their own figures.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[2]

# Reference palette, light mode. Slots 1-3 are validated colourblind-safe as a set.
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a"]
ALGO_STYLE = {"ddqn": ("Double DQN", SLOTS[1]), "dqn": ("DQN", SLOTS[0]), "ppo": ("PPO", SLOTS[2])}
DQN_FAMILY = ("ddqn", "dqn")
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]   # ordinal blue, light -> dark (buffer size)
SURFACE, INK, INK2, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e8e7e3", "#c3c2b7"
REF = "#8a8984"

# Scripted Blue agents vs pass-agg Red on ordan-basin, measured 2026-09-22, 5 games each (noisy).
BLUE_BASELINES = {"field (scripted)": 588, "pass-agg (scripted)": -743, "passive": -3010}
# Scripted RED agents vs pass-agg Blue, Red's point of view. pass-agg is the mirror of the Blue number above;
# fill in field / passive as Red once measured.
RED_BASELINES = {"pass-agg (scripted)": 743}
BASELINES = BLUE_BASELINES
SIDE = "Blue"   # set in main() from the runs' configs


# ----------------------------------------------------------------------------- data
def load_runs(root):
    runs = []
    for cfg_path in sorted(root.glob("*/config.json")):
        d = cfg_path.parent
        cfg = json.loads(cfg_path.read_text())
        ev = pd.read_csv(d / "eval.csv") if (d / "eval.csv").exists() else pd.DataFrame()
        frames = []
        for m in sorted((d / "monitor").glob("env*.monitor.csv")):
            try:
                f = pd.read_csv(m, skiprows=1)
            except (pd.errors.EmptyDataError, FileNotFoundError):
                continue
            if len(f):
                frames.append(f)
        tr = pd.DataFrame()
        if frames:
            tr = pd.concat(frames).sort_values("t").reset_index(drop=True)
            tr["timesteps"] = tr["l"].cumsum()   # all envs' steps, in wall-clock order
        space = cfg.get("action_space") or f"{cfg['obs']}_a{cfg['actions']}"   # gym18_a7, beh-pass-agg, ...
        arch = cfg.get("arch_tag") or f"c{cfg['conv_channels']}x{cfg['conv_layers']}"
        ws = f"_ws{cfg['wake_steps'] // 1000}k" if cfg.get("wake_steps") else ""
        rest = (f"{cfg['steps'] // 1000}k_{arch}{'_res' if cfg.get('residual') else ''}{ws}{cfg.get('shape_tag', '')}"
                f"_s{cfg['seed']}_{cfg.get('opponent', 'pass-agg')}")
        algo = cfg["algo"]
        runs.append(dict(dir=d, cfg=cfg, eval=ev, train=tr, algo=algo, space=space, rest=rest,
                         buffer=cfg.get("buffer_size") if algo in DQN_FAMILY else None))
    return runs


# ----------------------------------------------------------------------------- styling helpers
def fmt_steps(x, _=None):
    if x >= 1e6:
        return f"{x / 1e6:g}M"
    if x >= 1e3:
        return f"{x / 1e3:g}k"
    return f"{x:g}"


def space_label(space):
    if space.startswith("beh-"):
        return "behaviors: " + space[4:].replace("-", " / ")
    if space.endswith("_a7"):
        return "7 actions"
    if space.endswith("_a19"):
        return "19 actions"
    return space


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8.5, length=3)
    ax.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_steps))


def add_baselines(ax, label):
    """Dashed reference lines; names written inside the plot, just above each line, at the left."""
    trans = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
    for name, y in BASELINES.items():
        ax.axhline(y, color=REF, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        if label:
            ax.text(0.015, y, name, transform=trans, va="bottom", ha="left", fontsize=7.5, color=INK2)


def figure(n_panels, title, subtitle):
    width = max(8.0, 3.6 * n_panels + 1.0)
    fig, axes = plt.subplots(1, n_panels, figsize=(width, 4.4), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    fig.text(0.01, 0.975, title, ha="left", va="top", fontsize=12, color=INK, fontweight="bold")
    fig.text(0.01, 0.915, subtitle, ha="left", va="top", fontsize=8.5, color=INK2)
    return fig, list(axes[0])


def place_end_labels(ax, items, min_gap_px=11):
    """items: [(x, y, text)]. Label each line just right of its end; nudge labels apart vertically."""
    if not items:
        return
    ax.figure.canvas.draw()
    to_disp, to_data = ax.transData.transform, ax.transData.inverted().transform
    pts = sorted(((to_disp((x, y))[1], x, text) for x, y, text in items), key=lambda t: t[0])
    ys = [p[0] for p in pts]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap_px)
    shift = max(0.0, ys[-1] - ax.bbox.y1)
    for (_, x, text), y in zip(pts, ys):
        ax.annotate(text, xy=(x, to_data((0, y - shift))[1]), xytext=(5, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=7.5, color=INK2, annotation_clip=False)


def finish(fig, axes, ends, out):
    """Shared layout: one legend row under the title block, room right of each panel for end labels."""
    for ax in axes:
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo, hi + (hi - lo) * 0.18)
    seen, items = set(), []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l)
                items.append((h, l))
    if items:
        handles, labels = zip(*items)
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.865), ncol=len(labels),
                   frameon=False, fontsize=8.5, labelcolor=INK, handlelength=1.8, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    for ax, e in zip(axes, ends):
        place_end_labels(ax, e)
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    plt.close(fig)


def curve(r, kind, window):
    """(x, y, y_std or None) for one run: greedy eval or rolling training score."""
    if kind == "eval":
        e = r["eval"]
        return (e.timesteps, e["mean"], e["std"]) if len(e) else None
    t = r["train"]
    if not len(t):
        return None
    return t.timesteps, t["r"].rolling(window, min_periods=max(1, window // 5)).mean(), None


def draw(ax, r, kind, window, color, label, end_text, ends, band=True):
    c = curve(r, kind, window)
    if c is None:
        return
    x, y, s = c
    if band and s is not None:
        ax.fill_between(x, y - s, y + s, color=color, alpha=0.12, linewidth=0)
    ax.plot(x, y, color=color, linewidth=1.8 if kind == "eval" else 1.5, label=label, zorder=3)
    ends.append((x.iloc[-1], y.iloc[-1], end_text))


# ----------------------------------------------------------------------------- figures
def plot_by_buffer(runs, out, kind, window, title_extra, show_baselines):
    buffers = sorted({r["buffer"] for r in runs if r["buffer"] is not None}) or [None]
    ppo = [r for r in runs if r["algo"] == "ppo"]
    what = "Greedy evaluation score" if kind == "eval" else "Training episode score"
    how = ("Mean of eval games, band = 1 std." if kind == "eval"
           else f"Rolling mean over {window} games, exploration included.")
    fig, axes = figure(len(buffers), f"{what} by replay-buffer size",
                       f"Ordan Basin, {SIDE} vs pass-agg, {title_extra}. {how} PPO has no buffer, "
                       f"so it is the same line in every panel.")
    ends = []
    for ax, b in zip(axes, buffers):
        style_axes(ax)
        if show_baselines:
            add_baselines(ax, label=(ax is axes[0]))
        e_ax = []
        for algo in DQN_FAMILY:
            name, color = ALGO_STYLE[algo]
            for r in runs:
                if r["algo"] == algo and r["buffer"] == b:
                    draw(ax, r, kind, window, color, name, name, e_ax)
        for r in ppo:
            draw(ax, r, kind, window, ALGO_STYLE["ppo"][1], "PPO", "PPO", e_ax, band=False)
        ends.append(e_ax)
        ax.set_title(f"buffer {fmt_steps(b)}" if b else "", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("training steps", fontsize=8.5, color=INK2)
    axes[0].set_ylabel(f"final game score ({SIDE})" if kind == "eval" else f"game score ({SIDE})",
                       fontsize=8.5, color=INK2)
    finish(fig, axes, ends, out)


def plot_eval_by_algo(runs, out, title_extra, show_baselines):
    algos = [a for a in ALGO_STYLE if any(r["algo"] == a for r in runs)]
    buffers = sorted({r["buffer"] for r in runs if r["buffer"] is not None})
    colors = {b: RAMP[min(i + max(0, 4 - len(buffers)), 3)] for i, b in enumerate(buffers)}
    fig, axes = figure(len(algos), "Greedy evaluation score by algorithm",
                       f"Ordan Basin, {SIDE} vs pass-agg, {title_extra}. Darker line = larger replay buffer.")
    ends = []
    for ax, algo in zip(axes, algos):
        style_axes(ax)
        if show_baselines:
            add_baselines(ax, label=(ax is axes[0]))
        e_ax = []
        for r in sorted((r for r in runs if r["algo"] == algo), key=lambda r: r["buffer"] or 0):
            if r["buffer"] is None:
                draw(ax, r, "eval", 0, ALGO_STYLE[algo][1], "PPO (no buffer)", "PPO", e_ax, band=False)
            else:
                lab = f"buffer {fmt_steps(r['buffer'])}"
                draw(ax, r, "eval", 0, colors[r["buffer"]], lab, fmt_steps(r["buffer"]), e_ax, band=False)
        ends.append(e_ax)
        ax.set_title(ALGO_STYLE[algo][0], fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("training steps", fontsize=8.5, color=INK2)
    axes[0].set_ylabel(f"final game score ({SIDE})", fontsize=8.5, color=INK2)
    finish(fig, axes, ends, out)


def plot_compare_spaces(runs, out, buffer, title_extra, show_baselines):
    spaces = sorted({r["space"] for r in runs}, key=lambda s: (s.startswith("beh-"), s))
    if len(spaces) < 2:
        return False
    colors = {s: SLOTS[i % 3] for i, s in enumerate(spaces)}
    algos = [a for a in ALGO_STYLE if any(r["algo"] == a for r in runs)]
    fig, axes = figure(len(algos), "Action space comparison, greedy evaluation score",
                       f"Ordan Basin, {SIDE} vs pass-agg. DQN and Double DQN at buffer {fmt_steps(buffer)}."
                       + (f"   [{title_extra}]" if title_extra else ""))
    ends = []
    for ax, algo in zip(axes, algos):
        style_axes(ax)
        if show_baselines:
            add_baselines(ax, label=(ax is axes[0]))
        e_ax = []
        for s in spaces:
            for r in runs:
                if r["algo"] == algo and r["space"] == s and (r["buffer"] is None or r["buffer"] == buffer):
                    draw(ax, r, "eval", 0, colors[s], space_label(s), space_label(s).split(":")[0], e_ax)
        ends.append(e_ax)
        ax.set_title(ALGO_STYLE[algo][0], fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("training steps", fontsize=8.5, color=INK2)
    axes[0].set_ylabel(f"final game score ({SIDE})", fontsize=8.5, color=INK2)
    finish(fig, axes, ends, out)
    return True


# ----------------------------------------------------------------------------- table
def summarize(runs):
    rows = []
    for r in runs:
        e, t, c = r["eval"], r["train"], r["cfg"]
        last_train = t["r"].iloc[-max(1, len(t) // 10):].mean() if len(t) else np.nan
        rows.append(dict(
            run=c["run_name"], action_space=space_label(r["space"]), algo=ALGO_STYLE[r["algo"]][0],
            buffer=r["buffer"] if r["buffer"] is not None else "",
            train_steps=c["steps"], status="done" if "finished" in c else "running",
            steps_so_far=int(e.timesteps.max()) if len(e) else (int(t.timesteps.max()) if len(t) else 0),
            best_eval_mean=round(e["mean"].max(), 1) if len(e) else np.nan,
            best_eval_at_step=int(e.loc[e["mean"].idxmax(), "timesteps"]) if len(e) else np.nan,
            final_eval_mean=round(e["mean"].iloc[-1], 1) if len(e) else np.nan,
            final_eval_std=round(e["std"].iloc[-1], 1) if len(e) else np.nan,
            train_score_last10pct=round(last_train, 1),
            train_games=len(t),
            steps_per_second=c.get("steps_per_second"),
            hours=round(c["train_seconds"] / 3600, 2) if "train_seconds" in c else (
                round(e.wall_s.max() / 3600, 2) if len(e) else np.nan),
            rest=r["rest"],
        ))
    order = {"Double DQN": 0, "DQN": 1, "PPO": 2}
    df = pd.DataFrame(rows)
    df["_a"] = df.algo.map(order)
    df["_b"] = pd.to_numeric(df.buffer, errors="coerce").fillna(0)
    return df.sort_values(["rest", "action_space", "_b", "_a"]).drop(columns=["_a", "_b"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO_DIR / "models" / "ordan-basin")
    ap.add_argument("--out", type=Path, default=None, help="default: <root>/plots")
    ap.add_argument("--window", type=int, default=200, help="rolling window, in training games")
    ap.add_argument("--compare-buffer", type=int, default=1_000_000,
                    help="buffer size used for DQN-family runs in compare_action_spaces.png")
    ap.add_argument("--no-baselines", action="store_true", help="hide the scripted-agent reference lines")
    args = ap.parse_args()

    out = args.out or args.root / "plots"
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.root)
    global BASELINES, SIDE
    roles = {r["cfg"].get("role", "blue") for r in runs}
    if len(roles) > 1:
        raise SystemExit(f"runs under {args.root} mix sides {roles}; plot each side separately")
    if roles == {"red"}:
        BASELINES, SIDE = RED_BASELINES, "Red"
    scenarios = {r["cfg"].get("scenario") for r in runs}
    if scenarios != {"ordan-basin"}:
        # Reference scores were measured on the published 36-phase game; not valid for variants.
        print(f"note: no reference lines for {scenarios} (baselines are for ordan-basin only)")
        BASELINES = {}
    if not runs:
        raise SystemExit(f"no runs with config.json under {args.root}")
    base = not args.no_baselines

    n_fig = 0
    for rest in sorted({r["rest"] for r in runs}):
        rr = [r for r in runs if r["rest"] == rest]
        many_rest = len({r["rest"] for r in runs}) > 1
        for space in sorted({r["space"] for r in rr}):
            sr = [r for r in rr if r["space"] == space]
            tag = space + (f"_{rest}" if many_rest else "")
            extra = space_label(space) + (f", {rest}" if many_rest else "")
            plot_by_buffer(sr, out / f"eval_by_buffer_{tag}.png", "eval", args.window, extra, base)
            plot_by_buffer(sr, out / f"train_by_buffer_{tag}.png", "train", args.window, extra, base)
            plot_eval_by_algo(sr, out / f"eval_by_algo_{tag}.png", extra, base)
            n_fig += 3
        name = "compare_action_spaces" + (f"_{rest}" if many_rest else "") + ".png"
        if plot_compare_spaces(rr, out / name, args.compare_buffer, rest if many_rest else "", base):
            n_fig += 1

    summary = summarize(runs)
    summary.to_csv(out / "summary.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(summary.drop(columns=["rest"]).to_string(index=False))
    print(f"\nwrote {n_fig} figures and summary.csv to {out}")


if __name__ == "__main__":
    main()
