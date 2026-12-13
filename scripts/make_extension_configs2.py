"""Configuration files for the second round of extension experiments (decided 13 December 2026).

Exploratory, added after the main batch and extensions E1-E3 had been analysed (see DESIGN_FREEZE.md).

  configs/ext_noise25/, ext_noise50/  E4  readings corrupted with probability 0.25 / 0.5 (replaced by a
                                          random genotype), delay 2, stale-only / history / decoy, seeds 10-14
  configs/ext_extra/                  E5  history agent also given drugs from BEFORE the stale reading
                                          (delay 2 + 2 extra, delay 3 + 3 extra), seeds 10-14
  configs/ext_long_more/              E6a seeds 15-17 for E1 (1500 episodes), so E1 has 8 seeds
  configs/ext_conv_more/              E6b seeds 15-17 for E2 (Conv1D), so E2 has 8 seeds
  configs/ext_random/                 E7  second landscape family: 15 randomly generated, correlated landscapes
                                          (the repository's own generator, sigma 0.5), new landscapes for every
                                          seed. Stale-only / history / decoy at delay 2 and a stale-only agent
                                          with no delay (reference), seeds 10-14. The best reading-free cycle is
                                          searched on each run's own landscapes.
All other settings are identical to the main batch (Dense unless stated, train_freq 1, 50 evaluation episodes).
"""
import json, os

EVAL_EPISODES, EVAL_STALE = 50, [0, 1, 2, 3, 4]

def write(folder, rid, mode, d, s, episodes=500, **extra):
    os.makedirs(folder, exist_ok=True)
    cfg = dict(id=rid, mode=mode, delay=d, seed=s, episodes=episodes, train_freq=1,
               eval_episodes=EVAL_EPISODES, eval_stale=EVAL_STALE, **extra)
    json.dump(cfg, open(f"{folder}/{rid}.json", "w"), indent=2)

for s in range(10, 15):
    for p, name in ((0.25, "ext_noise25"), (0.5, "ext_noise50")):
        for mode in ("state", "history", "decoy"):
            write(f"configs/{name}", f"{name}_{mode}_d2_s{s}", mode, 2, s, obs_noise=p)
    for d, e in ((2, 2), (3, 3)):
        write("configs/ext_extra", f"ext_extra_history_d{d}_s{s}", "history", d, s, obs_extra=e)
for s in range(15, 18):
    for mode, d in (("history", 2), ("state", 2), ("repo", 0)):
        write("configs/ext_long_more", f"ext_long_{mode}_d{d}_s{s}", mode, d, s, episodes=1500)
    for mode in ("state", "history", "decoy"):
        write("configs/ext_conv_more", f"ext_conv_{mode}_d2_s{s}", mode, 2, s, network="conv")
for s in range(10, 15):
    for mode, d in (("state", 0), ("state", 2), ("history", 2), ("decoy", 2)):
        write("configs/ext_random", f"ext_random_{mode}_d{d}_s{s}", mode, d, s, landscape="random", sigma=0.5)
for f in ("ext_random", "ext_noise25", "ext_noise50", "ext_extra", "ext_long_more", "ext_conv_more"):
    print(f, len(os.listdir(f"configs/{f}")), "configs")
