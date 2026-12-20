"""Fig 2: mean greedy-evaluation fitness by agent and delay (main batch). Lower is better.
Usage: python scripts/fig2_headline.py results/raw figures"""
import glob, re, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAW = sys.argv[1] if len(sys.argv) > 1 else "results/raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
rows = []
for f in glob.glob(f"{RAW}/main_*_eval.csv"):
    m = re.search(r"main_(\w+?)_d(\d)_s(\d+)_eval", f)
    mode, d, s = m.group(1), int(m.group(2)), int(m.group(3))
    ev = pd.read_csv(f, keep_default_na=False)
    for (pol, ts), g in ev.groupby(["policy", "test_stale"]):
        rows.append((mode, d, s, pol, str(ts), g.fitness.mean()))
R = pd.DataFrame(rows, columns=["mode", "delay", "seed", "policy", "test", "fit"])

def runs(mode, d):
    t = "train" if mode == "repo" else str(d)
    return R[(R["mode"] == mode) & (R.delay == d) & (R.policy == "RL") & (R.test == t)].sort_values("seed").fit.values

def mean_ci(x):
    n = len(x); m = x.mean(); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, h

naive = R[R.policy == "naive"].fit.mean(); dp = R[R.policy == "DP"].fit.mean()
best = pd.read_csv(f"{RAW}/fixed_cycles.csv").iloc[0].mean_fitness

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
FOCAL, MUT1, MUT2, REPO = "#C2410C", "#4B5563", "#9CA3AF", "#1D4ED8"
spec = [("state", "Stale reading only", MUT1, "s", -0.22), ("history", "Reading + drugs since", FOCAL, "o", 0.0),
        ("decoy", "Reading + random drugs", MUT2, "^", 0.22)]
fig, ax = plt.subplots(figsize=(3.5, 3.1))
for mode, lab, col, mk, off in spec:
    xs, ms, hs = [], [], []
    for d in (1, 2, 3):
        y = runs(mode, d); m, h = mean_ci(y)
        ax.scatter(np.full(len(y), d + off) + np.linspace(-0.04, 0.04, len(y)), y, s=7, color=col, alpha=0.35, marker=mk, lw=0, zorder=2)
        xs.append(d + off); ms.append(m); hs.append(h)
    ax.errorbar(xs, ms, yerr=hs, fmt=mk + "-", color=col, ms=5, lw=1.4 if mode == "history" else 1, capsize=2, zorder=4,
                mec="white", mew=0.5, label=lab)
y = runs("repo", 0); m, h = mean_ci(y)
ax.errorbar([0], [m], yerr=[h], fmt="D", color=REPO, ms=5, capsize=2, mec="white", mew=0.5, zorder=4)
ax.scatter(np.full(len(y), 0) + np.linspace(-0.04, 0.04, len(y)), y, s=7, color=REPO, alpha=0.35, marker="D", lw=0, zorder=2)
ax.hlines(naive, -0.4, 3.4, color="#6B6B6B", lw=0.8, ls=(0, (4, 2))); ax.hlines(best, -0.4, 3.4, color="#15803D", lw=0.8, ls=(0, (1, 1.5))); ax.hlines(dp, -0.4, 3.4, color="#6B6B6B", lw=0.8, ls=(0, (4, 2)))
ax.text(3.5, naive, "random drugs", ha="left", va="center", fontsize=7, color="#6B6B6B")
ax.text(3.5, best, "best fixed\ntwo-drug cycle", ha="left", va="center", fontsize=7, color="#15803D")
ax.text(3.5, dp, "exact optimum", ha="left", va="center", fontsize=7, color="#6B6B6B")
ax.text(0.12, 0.275, "no delay\n(repo agent)", ha="left", va="center", fontsize=7, color=REPO)
ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["0", "1", "2", "3"])
ax.set_xlim(-0.4, 4.6); ax.set_ylim(0, 1.25); ax.set_yticks([0,0.2,0.4,0.6,0.8,1.0])
ax.set_xlabel("Delay in genotype reading (steps)"); ax.set_ylabel("Mean fitness (↓ lower is better)")
ax.legend(loc="upper left", frameon=False, handlelength=1.5, bbox_to_anchor=(0.0, 1.04))
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_headline.pdf"); fig.savefig(f"{OUT}/fig2_headline_preview.png", dpi=300)
for mode, *_ in spec:
    print(mode, [tuple(round(v, 3) for v in mean_ci(runs(mode, d))) + (len(runs(mode, d)),) for d in (1, 2, 3)])
print("repo d0", mean_ci(runs("repo", 0)), "random", round(naive, 3), "optimum", round(dp, 3), "best cycle", round(best, 3))
