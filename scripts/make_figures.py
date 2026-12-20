"""Figures 1, 3, 4, 5, 6 and the numbers behind them. Fig 2 is scripts/fig2_headline.py.
Usage: python scripts/make_figures.py results/raw figures"""
import glob, re, sys, json
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

RAW = sys.argv[1] if len(sys.argv) > 1 else "results/raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "figures"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False})
C = {"state": "#4B5563", "history": "#C2410C", "decoy": "#9CA3AF"}
MK = {"state": "s", "history": "o", "decoy": "^"}
NAME = {"state": "Stale reading only", "history": "Reading + drugs since", "decoy": "Reading + random drugs"}

def load(prefix, mode, d, tests=None):
    """per-seed mean greedy fitness; returns {test: Series(seed->fit)}"""
    out = {}
    for f in glob.glob(f"{RAW}/{prefix}_{mode}_d{d}_s*_eval.csv"):
        s = int(re.search(r"_s(\d+)_eval", f).group(1))
        ev = pd.read_csv(f, keep_default_na=False); ev = ev[ev.policy == "RL"]
        for ts, g in ev.groupby(ev.test_stale.astype(str)):
            out.setdefault(ts, {})[s] = g.fitness.mean()
    return {k: pd.Series(v).sort_index() for k, v in out.items()}

def at(prefix, mode, d, test=None):
    r = load(prefix, mode, d)
    if test is None: test = "train" if "train" in r else str(d)
    return r[str(test)]

def ci(x):
    n = len(x); m = x.mean(); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return m, h, n

def paired(a, b):
    i = a.index.intersection(b.index); dlt = a.loc[i] - b.loc[i]; return ci(dlt)

NUM = {}
# ---------- Fig 3: paired differences with frozen thresholds ----------
fig, ax = plt.subplots(figsize=(3.5, 2.8))
rows = [("history − stale-only", "state", -0.15), ("history − decoy", "decoy", -0.10)]
for k, (lab, other, thr) in enumerate(rows):
    for j, d in enumerate((1, 2, 3)):
        a = at("main", "history", d); b = at("main", other, d)
        m, h, n = paired(a, b); NUM[f"H_{other}_d{d}"] = [m, h, n]
        x = k * 4 + j
        ax.errorbar(x, m, yerr=h, fmt="o", color=C["history"] if k == 0 else C["decoy"], mfc=C["history"] if k == 0 else "#6B7280", ms=5, capsize=2, mec="white", mew=0.5)
    ax.hlines(thr, k * 4 - 0.5, k * 4 + 2.5, color="#15803D", lw=0.9, ls=(0, (3, 2)))
    pass
ax.axhline(0, color="black", lw=0.6)
ax.text(3, -0.56, "green dashes: frozen thresholds (−0.15 and −0.10)", ha="center", fontsize=6.5, color="#15803D")
ax.set_xticks([0, 1, 2, 4, 5, 6]); ax.set_xticklabels(["1", "2", "3"] * 2)
ax.text(1, 0.05, "history − stale-only (H1)", ha="center", fontsize=7); ax.text(5, 0.05, "history − decoy (H2)", ha="center", fontsize=7)
ax.set_ylim(-0.6, 0.12); ax.set_xlim(-0.7, 6.7); ax.set_yticks([0,-0.2,-0.4,-0.6])
ax.set_xlabel("Delay in genotype reading (steps)"); ax.set_ylabel("Difference in mean fitness\n(↓ lower is better)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig3_paired_differences.pdf"); fig.savefig(f"{OUT}/fig3_paired_differences.png", dpi=300); plt.close(fig)

# ---------- Fig 4: mismatched delay ----------
fig, ax = plt.subplots(figsize=(3.5, 2.8))
for mode in ("state", "history", "decoy"):
    r = load("main", mode, 2); ks = [k for k in "01234" if k in r]
    ms = [ci(r[k])[0] for k in ks]; hs = [ci(r[k])[1] for k in ks]
    NUM[f"mismatch_{mode}"] = {k: list(ci(r[k])) for k in ks}
    ax.errorbar([int(k) for k in ks], ms, yerr=hs, fmt=MK[mode] + "-", color=C[mode], ms=4.5, lw=1.4 if mode == "history" else 1, capsize=2, mec="white", mew=0.5, label=NAME[mode])
ax.axvline(2, color="#6B6B6B", lw=0.6, ls=(0, (2, 2))); ax.text(1.95, 0.02, "trained at\ndelay 2", fontsize=6.5, color="#6B6B6B", va="bottom", ha="right")
ax.set_xlabel("Real delay at test time (steps)"); ax.set_ylabel("Mean fitness (↓ lower is better)")
ax.set_ylim(0, 1.3); ax.set_yticks([0,0.2,0.4,0.6,0.8,1.0]); ax.set_xticks([0,1,2,3,4]); ax.legend(loc="upper left", frameon=False, ncol=1, handlelength=1.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig4_mismatch.pdf"); fig.savefig(f"{OUT}/fig4_mismatch.png", dpi=300); plt.close(fig)

# ---------- Fig 5: mechanism ----------
rows = []
for f in sorted(glob.glob(f"{RAW}/main_*_trace.csv")):
    mode, d, s = re.search(r"main_(\w+?)_d(\d)_s(\d+)_trace", f).groups(); d = int(d)
    if mode in ("repo",) or d == 0: continue
    t = pd.read_csv(f, keep_default_na=False); t = t[(t.test_stale.astype(str) == str(d)) & (t.action_number >= 2)].sort_values(["episode", "action_number"])
    t["action"] = t.action.astype(int); prev = t.groupby("episode").action.shift()
    rows.append(dict(mode=mode, delay=d, seed=int(s), switch=(t.action != prev)[prev.notna()].mean(), fit=t.fitness.mean()))
M = pd.DataFrame(rows); r_all = stats.pearsonr(M.switch, M.fit)[0]; NUM["switch_fit_r"] = r_all
NUM["switch_means"] = M.groupby("mode").switch.mean().to_dict()
fig, ax = plt.subplots(figsize=(3.5, 2.8))
for mode in ("state", "decoy", "history"):
    g = M[M["mode"] == mode]; ax.scatter(g.switch, g.fit, s=14, color=C[mode], marker=MK[mode], alpha=0.8, lw=0.3, edgecolor="white", label=NAME[mode], zorder=3 if mode == "history" else 2)
ax.axhline(0.625, color="#6B6B6B", lw=0.7, ls=(0, (4, 2))); ax.text(0.0, 0.635, "random drugs", fontsize=6.5, color="#6B6B6B")
ax.set_xlabel("Share of steps where the drug changed"); ax.set_ylabel("Mean fitness (↓ lower is better)")
ax.set_xlim(-0.02, 1.02); ax.set_ylim(0.25, 1.05); ax.legend(loc="upper right", frameon=False, handlelength=1.2)
ax.text(0.02, 0.28, f"r = {r_all:.2f} across {len(M)} runs (delays 1 to 3)", fontsize=6.5, color="#374151")
fig.tight_layout(); fig.savefig(f"{OUT}/fig5_mechanism.pdf"); fig.savefig(f"{OUT}/fig5_mechanism.png", dpi=300); plt.close(fig)

# ---------- Fig 6: robustness of the history effect at delay 2 ----------
conds = [("Main (Dense, 500 ep)", "main", "main", 2), ("Conv1D network", "ext_conv", "ext_conv", 2), ("1500 episodes", "ext_long", "ext_long", 2),
         ("Noise 25%", "ext_noise25", "ext_noise25", 2), ("Noise 50%", "ext_noise50", "ext_noise50", 2), ("Random landscapes", "ext_random", "ext_random", 2)]
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for i, (lab, pre_h, pre_s, d) in enumerate(conds):
    h = at(pre_h, "history", d); s_ = at(pre_s, "state", d)
    m, hw, n = paired(h, s_); NUM[f"robust_{pre_h}"] = [m, hw, n]
    y = len(conds) - 1 - i
    ax.errorbar(m, y, xerr=hw, fmt="o", color=C["history"], ms=5, capsize=2, mec="white", mew=0.5)
    ax.text(0.2, y, f"n={n}", fontsize=6.5, va="center", color="#374151")
ax.axvline(0, color="black", lw=0.6); ax.axvline(-0.15, color="#15803D", lw=0.8, ls=(0, (3, 2)))
ax.text(-0.15, len(conds) - 0.35, "H1 threshold", fontsize=6.5, color="#15803D", ha="center")
ax.set_yticks(range(len(conds))); ax.set_yticklabels([c[0] for c in conds][::-1]); ax.set_xlim(-0.5, 0.32); ax.set_ylim(-0.6, len(conds) - 0.1)
ax.set_xlabel("History − stale-only at delay 2\n(↓ lower is better; bars are 95% intervals)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig6_robustness.pdf"); fig.savefig(f"{OUT}/fig6_robustness.png", dpi=300); plt.close(fig)

# ---------- Fig 1: schematic ----------
fig, ax = plt.subplots(figsize=(3.5, 2.6)); ax.axis("off"); ax.set_xlim(0, 11); ax.set_ylim(0, 8)
def box(x, y, w, h, t, fc="#F3F4F6", ec="#6B7280", fs=7, c="black"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=0.8)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=c)
ax.text(0, 7.6, "Time (steps)", fontsize=7, color="#374151")
ax.annotate("", xy=(10.6, 6.7), xytext=(0.2, 6.7), arrowprops=dict(arrowstyle="->", color="#6B7280", lw=0.8))
box(0.3, 5.6, 2.4, 0.8, "genotype\nreading taken", fc="#DBEAFE", ec="#1D4ED8", fs=6)
for k, x in enumerate((3.2, 4.8)):
    box(x, 5.6, 1.4, 0.8, f"drug {k+1}\ngiven", fc="#FFEDD5", ec="#C2410C")
box(7.4, 5.6, 2.4, 0.8, "agent picks\nnext drug", fc="#FEF3C7", ec="#B45309", fs=6)
ax.text(3.0, 4.9, "reading is d steps old when the agent chooses", fontsize=6.5, ha="center", color="#374151")
ys = {"Stale reading only": ("reading", None), "Reading + drugs since": ("reading", "drugs 1, 2"), "Reading + random drugs": ("reading", "random, random")}
for i, (n, (a, b)) in enumerate(ys.items()):
    y = 3.4 - i * 1.25
    ax.text(0.0, y + 0.35, n, fontsize=7, va="center", color=C[("state", "history", "decoy")[i]], weight="bold")
    box(5.0, y, 1.8, 0.7, a, fc="#DBEAFE", ec="#1D4ED8", fs=6.5)
    if b: box(6.95, y, 3.6, 0.7, b, fc="#FFEDD5" if i == 1 else "#E5E7EB", ec="#C2410C" if i == 1 else "#9CA3AF", fs=6.5)
ax.text(5.0, 4.35, "what the network sees", fontsize=6.5, color="#374151")
fig.savefig(f"{OUT}/fig1_setup.pdf", bbox_inches="tight"); fig.savefig(f"{OUT}/fig1_setup.png", dpi=300, bbox_inches="tight"); plt.close(fig)
json.dump(NUM, open(f"{OUT}/figure_numbers.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in NUM.items() if not k.startswith("mismatch")}, indent=1, default=lambda o: round(float(o), 3)))
