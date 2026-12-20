"""Fig 7: drug sequences chosen in example evaluation episodes (delay 2, tested at real delay 2).
For each agent type, the seed whose mean fitness is closest to that agent's mean over seeds is shown,
and its first three evaluation episodes. Drug 12 (CPR, half of the best fixed cycle) is coloured, all others grey; drug 11 is never chosen in these episodes.
Note: each logged episode holds 21 actions; the first is the environment's fixed start drug (drug 1), so steps 1 to 20 here are actions 2 to 21.
Usage: python scripts/fig7_episodes.py results/raw figures"""
import glob, re, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

RAW = sys.argv[1] if len(sys.argv) > 1 else "results/raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none"})
NAME = {"state": "Stale reading only", "history": "Reading + drugs since", "decoy": "Reading + random drugs"}
COL = {12: "#1D4ED8"}
fig, ax = plt.subplots(figsize=(7.2, 3.6)); ax.set_xlim(-0.5, 20.5); ax.axis("off")
y = -0.7; ticks = []; info = []
for mode in ("history", "state", "decoy"):
    per = {}
    for f in glob.glob(f"{RAW}/main_{mode}_d2_s*_trace.csv"):
        s = int(re.search(r"_s(\d+)_trace", f).group(1)); t = pd.read_csv(f, keep_default_na=False)
        t = t[t.test_stale.astype(str) == "2"]; per[s] = (t, t.fitness.mean())
    mean = np.mean([v[1] for v in per.values()]); s = min(per, key=lambda k: abs(per[k][1] - mean)); t = per[s][0]
    info.append((mode, s))
    ax.text(-3.0, y - 0.1, f"{NAME[mode]} (seed {s})", fontsize=8, weight="bold", va="bottom")
    y -= 0.6
    eps = sorted(t.episode.unique())[:3]
    for e in eps:
        g = t[t.episode == e].sort_values("action_number")
        for _, r in g[g.action_number >= 2].iterrows():
            a = int(r.action); x = int(r.action_number) - 2
            ax.add_patch(Rectangle((x, y - 0.9), 0.92, 0.8, fc=COL.get(a, "#E5E7EB"), ec="white"))
            ax.text(x + 0.46, y - 0.5, str(a), ha="center", va="center", fontsize=7, color="white" if a in COL else "#374151")
        ax.text(-0.3, y - 0.5, f"episode {eps.index(e)+1}", ha="right", va="center", fontsize=7, color="#6B6B6B")
        y -= 1.0
    y -= 0.5
for k in range(20):
    ax.text(k + 0.46, 0.2, str(k + 1), ha="center", va="bottom", fontsize=7, color="#6B6B6B")
ax.text(10, 0.85, "Step in the episode", ha="center", fontsize=8)
ax.set_ylim(y, 1.4); ax.set_xlim(-3.2, 20.5)
ax.legend(handles=[Patch(fc=COL[12], label="drug 12 (CPR)"), Patch(fc="#E5E7EB", label="any other drug (number shown)")],
          loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUT}/fig7_episodes.pdf"); fig.savefig(f"{OUT}/fig7_episodes.png", dpi=300)
print(info)
