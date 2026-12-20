"""E8 (exploratory): the repository's own delay option (Conv1D 'repo' agent, 500 episodes, train_freq=1).
Usage: python scripts/analyze_e8.py [results/raw]
Mean greedy fitness per run = mean of the RL rows with test_stale == 'train' in *_eval.csv.
'+-' is the half-width of the 95% t-interval over seeds. Paired differences are against the d=0 repo agent (same seeds)."""
import glob, os, sys
import numpy as np, pandas as pd
RAW = sys.argv[1] if len(sys.argv) > 1 else "results/raw"
SEEDS = range(10, 15); T = 2.776; RANDOM = 0.625   # t(0.975, 4); random-policy fitness used in the paper

def run_fit(path):
    d = pd.read_csv(path, keep_default_na=False)
    d = d[(d.policy == "RL") & (d.test_stale.astype(str) == "train")]
    return d.fitness.astype(float).mean()

def ref_path(s):
    c = [p for p in glob.glob(f"{RAW}/*repo_d0_s{s}_eval.csv") if os.path.basename(p).startswith("main")]
    assert len(c) == 1, f"d=0 reference for seed {s}: found {c}"
    return c[0]

def ci(x):
    x = np.asarray(x, float); h = T * x.std(ddof=1) / np.sqrt(len(x)); return x.mean(), h, x.mean() - h, x.mean() + h

ref = pd.Series({s: run_fit(ref_path(s)) for s in SEEDS})
m, h, lo, hi = ci(ref)
print(f"d=0 repo agent (main batch, seeds 10-14): {m:.3f} +- {h:.3f}  per seed {ref.round(3).tolist()}")
for d in (1, 2, 3):
    x = pd.Series({s: run_fit(f"{RAW}/ext_repodelay_repo_d{d}_s{s}_eval.csv") for s in SEEDS})
    m, h, lo, hi = ci(x); dm, dh, dlo, dhi = ci(x - ref)
    print(f"d={d}: {m:.3f} +- {h:.3f} (SD {x.std(ddof=1):.3f}) | per seed {x.round(3).tolist()} | "
          f"minus d=0: {dm:+.3f} (95% CI {dlo:+.3f} to {dhi:+.3f}, n={len(x)}) | seeds worse than random ({RANDOM}): {int((x > RANDOM).sum())}/{len(x)}")
