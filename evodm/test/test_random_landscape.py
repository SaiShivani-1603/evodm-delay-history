"""Second landscape family: the best reading-free cycle is searched on the run's own landscapes."""
import random
import numpy as np
from evodm import evol_env
from evodm.evaluate import fixed_cycle_search


def test_fixed_cycle_search_on_random_landscapes():
    random.seed(0); np.random.seed(0)
    env = evol_env(N=4, num_drugs=4, sigma=0.5, train_input="delayed_state", obs_delay=0,
                   add_noise=False, normalize_drugs=True)
    cycle, best, table = fixed_cycle_search(env, 4, screen_episodes=3, final_episodes=10, top=3)
    assert cycle == table[0][0] and best == table[0][2]
    assert len(table) == 3 and all(0.0 <= m <= 1.0 for _, _, m in table)
    assert [m for _, _, m in table] == sorted(m for _, _, m in table)
    assert all(1 <= len(c.split("-")) <= 2 for c, _, _ in table)


def test_same_seed_gives_the_same_random_landscapes():
    def drugs(seed):
        random.seed(seed); np.random.seed(seed)
        return np.array(evol_env(N=4, num_drugs=4, sigma=0.5, train_input="delayed_state", obs_delay=0,
                                 add_noise=False, normalize_drugs=True).drugs)
    assert np.allclose(drugs(5), drugs(5)) and not np.allclose(drugs(5), drugs(6))
