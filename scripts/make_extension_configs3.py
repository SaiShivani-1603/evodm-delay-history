"""E8 (decided 20 December 2026, after the main results): reproduce the original study's delay result.

configs/ext_repo_delay/  the repository's own agent with its own `delay` option (training tuples shifted,
                         acting on the true current genotype), delays 1, 2, 3, seeds 10-14, 500 episodes.
Same settings as the main batch otherwise (train_freq 1, 50 evaluation episodes, mira landscapes).
Purpose: check whether the original study's reported fall to about random performance at delays above 1
appears with the repository's delay option in this setup, for comparison with the true-delay agents.
"""
import json, os
os.makedirs("configs/ext_repo_delay", exist_ok=True)
for d in (1, 2, 3):
    for s in range(10, 15):
        rid = f"ext_repodelay_repo_d{d}_s{s}"
        json.dump(dict(id=rid, mode="repo", delay=d, seed=s, episodes=500, train_freq=1, eval_episodes=50,
                       eval_stale=[0, 1, 2, 3, 4]), open(f"configs/ext_repo_delay/{rid}.json", "w"), indent=2)
print(len(os.listdir("configs/ext_repo_delay")), "configs")
