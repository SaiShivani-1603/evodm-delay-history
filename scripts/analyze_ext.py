"""Analysis of the extension batches E1-E8 (exploratory). Usage: python scripts/analyze_ext.py [results/raw]"""
import glob, re, sys
import numpy as np, pandas as pd
from scipy import stats
RAW = sys.argv[1] if len(sys.argv) > 1 else "results/raw"

def load():
    rows = []
    for f in glob.glob(f"{RAW}/*_eval.csv"):
        m = re.search(r"/((?:main|ext_long|ext_conv|ext_seeds|ext_noise25|ext_noise50|ext_extra|ext_random))_(\w+?)_d(\d)_s(\d+)_eval", f)
        if not m: continue
        batch, mode, d, s = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
        ev = pd.read_csv(f, keep_default_na=False)
        for (pol, ts), g in ev.groupby(["policy", "test_stale"]):
            rows.append((batch, mode, d, s, pol, str(ts), g.fitness.mean()))
    return pd.DataFrame(rows, columns=["batch", "mode", "delay", "seed", "policy", "test", "fit"])

def ci(x):
    n = len(x)
    if n < 2: return (float(x.mean()) if n else float('nan'), float('nan'), float('nan'), n)
    m = x.mean(); se = x.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(.975, n - 1)
    return m, m - t * se, m + t * se, n

R = load()
def rl(batch, mode, d, test=None):
    t = "train" if mode == "repo" else str(d if test is None else test)
    return R[(R.batch == batch) & (R["mode"] == mode) & (R.delay == d) & (R.policy == "RL") & (R.test == t)].set_index("seed").fit

def pdiff(a, b):
    i = a.index.intersection(b.index); return ci(a.loc[i] - b.loc[i])
fc = pd.read_csv(f"{RAW}/fixed_cycles.csv"); best = fc.iloc[0].mean_fitness
ref = R[R.policy.isin(["naive", "DP"]) & (R.batch == "main")].groupby("policy").fit.mean()
print(f"Beta-lactam references: random {ref['naive']:.3f}, exact optimum {ref['DP']:.3f}, best fixed cycle {fc.iloc[0].cycle} {best:.3f}")
f = lambda t: "%+.3f (95%% CI %+.3f to %+.3f, n=%d)" % t

if (R.batch == "ext_long").any():
    print("\n=== E1: 1500 vs 500 training episodes (same seeds, 10-17 after the E6 top-up), mean fitness at matched staleness ===")
    for mode, d in (("history", 2), ("state", 2), ("repo", 0)):
        a, b = rl("ext_long", mode, d), rl("main", mode, d)
        b = b.loc[b.index.intersection(a.index)]
        print(f"{mode:8s} d{d}: 500 ep {b.mean():.3f} | 1500 ep {a.mean():.3f} (per seed {a.round(3).tolist()}) | change {f(pdiff(a, b))}")
    h, s = rl("ext_long", "history", 2), rl("ext_long", "state", 2)
    print("1500-episode history - state:", f(pdiff(h, s)))
    print("1500-episode history vs best fixed cycle (%.3f):" % best, f(ci(h - best)))
    print("seeds where history beats the best fixed cycle:", int((h < best).sum()), "of", len(h))
    r = rl("ext_long", "repo", 0); print("1500-episode repo agent vs best fixed cycle:", f(ci(r - best)))
    print("\nlearning curve (mean RL fitness in 100-episode bins, training-time)")
    for mode, d in (("history", 2), ("state", 2), ("repo", 0)):
        cs = []
        for fn in glob.glob(f"{RAW}/ext_long_{mode}_d{d}_s*.csv"):
            if re.search(r"_(eval|trace|record)", fn): continue
            c = pd.read_csv(fn); cs.append(c.RL.groupby(np.arange(len(c)) // 100).mean().values)
        print(f"{mode:8s} d{d}:", np.round(np.mean(cs, axis=0), 3).tolist())

if (R.batch == "ext_conv").any():
    print("\n=== E2: convolutional front end, delay 2 (seeds 10-17 after the E6 top-up) ===")
    for mode in ("state", "history", "decoy"):
        a, b = rl("ext_conv", mode, 2), rl("main", mode, 2)
        b = b.loc[b.index.intersection(a.index)]
        print(f"{mode:8s}: Conv {a.mean():.3f} | Dense {b.mean():.3f} | Conv - Dense {f(pdiff(a, b))}")
    print("Conv history - state:", f(pdiff(rl("ext_conv", "history", 2), rl("ext_conv", "state", 2))))
    print("Conv history - decoy:", f(pdiff(rl("ext_conv", "history", 2), rl("ext_conv", "decoy", 2))))
    print("Conv history vs best fixed cycle:", f(ci(rl("ext_conv", "history", 2) - best)))
    print("Conv history tested at staleness 1/3 minus Conv state:",
          f(pdiff(rl("ext_conv", "history", 2, 1), rl("ext_conv", "state", 2, 1))), "|",
          f(pdiff(rl("ext_conv", "history", 2, 3), rl("ext_conv", "state", 2, 3))))

if (R.batch == "ext_seeds").any():
    print("\n=== E3: all 8 seeds (10-17) at delays 1 and 3 (main seeds 10-14 + extension seeds 15-17) ===")
    for d in (1, 3):
        v = {m: pd.concat([rl("main", m, d), rl("ext_seeds", m, d)]).sort_index() for m in ("state", "history", "decoy")}
        print(f"delay {d}: means", {m: round(x.mean(), 3) for m, x in v.items()}, "n =", len(v["history"]))
        print("   history - state:", f(pdiff(v["history"], v["state"])), "(threshold -0.15)")
        print("   history - decoy:", f(pdiff(v["history"], v["decoy"])), "(threshold -0.10)")
        print("   history vs best fixed cycle:", f(ci(v["history"] - best)))

for tag, p in (("ext_noise25", 0.25), ("ext_noise50", 0.5)):
    if (R.batch == tag).any():
        print(f"\n=== E4: observation noise p={p}, delay 2, Dense, seeds 10-14 ===")
        v = {m: rl(tag, m, 2) for m in ("state", "history", "decoy")}
        for m in v:
            print(f"{m:8s}: noisy {v[m].mean():.3f} | clean (main) {rl('main', m, 2).loc[v[m].index].mean():.3f} | noisy - clean {f(pdiff(v[m], rl('main', m, 2)))}")
        print("history - state:", f(pdiff(v["history"], v["state"])), "| history - decoy:", f(pdiff(v["history"], v["decoy"])))
        print("history vs best fixed cycle:", f(ci(v["history"] - best)))

if (R.batch == "ext_extra").any():
    print("\n=== E5: history agent also given drugs from before the stale reading ===")
    for d in (2, 3):
        a, b = rl("ext_extra", "history", d), rl("main", "history", d)
        print(f"delay {d}: extra {a.mean():.3f} | main history {b.loc[a.index].mean():.3f} | extra - main {f(pdiff(a, b))}")

if (R.batch == "ext_random").any():
    import json
    print("\n=== E7: second landscape family (random correlated landscapes, new for every seed), delay 2, Dense, 500 episodes ===")
    rr = R[R.batch == "ext_random"]
    naive = rr[rr.policy == "naive"].groupby("seed").fit.mean(); dp = rr[rr.policy == "DP"].groupby("seed").fit.mean()
    fixed = pd.Series({int(f.split("_s")[-1].split("_")[0]): json.load(open(f))["summary"]["best_fixed_fitness"]
                       for f in glob.glob(f"{RAW}/ext_random_state_d0_s*_record.json")}).sort_index()
    print(f"per-landscape references (means over seeds): random {naive.mean():.3f}, exact optimum {dp.mean():.3f}, best fixed cycle {fixed.mean():.3f}")
    v = {(m, d): rl("ext_random", m, d) for m, d in (("state", 0), ("state", 2), ("history", 2), ("decoy", 2))}
    for (m, d), x in v.items():
        print(f"{m:8s} d{d}: mean {x.mean():.3f}  per seed {x.round(3).tolist()}")
    print("history - state:", f(pdiff(v[("history", 2)], v[("state", 2)])), "(same landscapes, paired by seed)")
    print("history - decoy:", f(pdiff(v[("history", 2)], v[("decoy", 2)])))
    print("history vs the best fixed cycle on each run's own landscapes:", f(ci(v[("history", 2)] - fixed.reindex(v[("history", 2)].index))))
    print("history vs random on each landscape:", f(ci(v[("history", 2)] - naive.reindex(v[("history", 2)].index))))
