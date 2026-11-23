"""Summarize the AUDIT lines written by reward_audit.py.
  python3 server/sbl3/reward_audit_summary.py models/llm/reward_audit/*.log
"""
import json, sys
import numpy as np

G = 0.99
print(f"{'log':58s} {'A max|sum r - score|':>20s} {'B disc':>8s} {'B undisc':>9s} {'C mask':>6s} "
      f"{'C moves ok/bad/fire0':>20s} {'D mid-turn loss':>15s} {'N':>5s} {'per turn':>8s} {'.99^N':>6s} "
      f"{'.999^N':>6s} {'|r| at turn end':>15s}")
for path in sys.argv[1:]:
    line = next((l for l in open(path) if l.startswith("AUDIT ")), None)
    if line is None:
        print(f"{path.split('/')[-1]:58s} no AUDIT line"); continue
    d = json.loads(line[6:])
    sign = -1.0 if d["role"] == "red" else 1.0
    A, Bd, Bu, C, Dl, N, PT, frac = [], [], [], 0, 0.0, [], [], []
    out = {"ok": 0, "bad": 0, "fire_no_damage": 0}
    for g in d["games"]:
        r = np.array(g["rs"]); e = np.array(g["ends"])
        A.append(abs(r.sum() - sign * g["score"]))
        if g["shaped"]:
            f = np.array(g["shaped"]) - r
            Bd.append(abs((G ** np.arange(len(f)) * f).sum() + g["v0"]))
            Bu.append(f.sum() + g["v0"])
        C += g["mask_bad"]; Dl += g["lost_mid"]
        for k in out: out[k] += g["outcome"][k]
        N.append(len(r)); PT.append(len(r) / max(e.sum(), 1))
        frac.append(np.abs(r[e]).sum() / max(np.abs(r).sum(), 1e-9))
    n = np.mean(N)
    name = path.split("/")[-1].replace(".log", "")
    bd = f"{max(Bd):.1e}" if Bd else "-"
    bu = f"{np.mean(Bu):.0f}" if Bu else "-"
    print(f"{name:58s} {max(A):20.2e} {bd:>8s} {bu:>9s} {C:6d} "
          f"{out['ok']:>8d}/{out['bad']}/{out['fire_no_damage']:<8d} {Dl:15.1f} {n:5.0f} {np.mean(PT):8.1f} "
          f"{G ** n:6.3f} {0.999 ** n:6.3f} {np.mean(frac):15.1%}")
