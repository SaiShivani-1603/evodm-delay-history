"""Observation noise (obs_noise) and the extra pre-reading history window (obs_extra)."""
import random
import numpy as np
import pytest
from evodm import evol_env, define_mira_landscapes, evol_deepmind

N, K = 4, 15


def make_env(mode, d, noise=0.0, extra=0):
    return evol_env(N=N, num_drugs=K, drugs=define_mira_landscapes(), train_input=mode,
                    obs_delay=d, obs_noise=noise, obs_extra=extra, add_noise=False,
                    normalize_drugs=False)


def play(env, actions):
    for a in actions:
        env.action = a
        env.step()


def onehot(a):
    v = np.zeros(K); v[a - 1] = 1.0; return v


def test_zero_noise_matches_true_state_and_uses_no_randomness():
    random.seed(3); state_before = random.getstate()
    env = make_env("delayed_state", 0, noise=0.0)
    play(env, [1, 5, 7])
    assert np.allclose(env.cur_obs, np.array(env.state_vector).ravel())
    # building the env and playing used no draws from `random` (decoy not involved)
    assert random.getstate() == state_before


def test_noise_corrupts_at_the_requested_rate():
    random.seed(0)
    env = make_env("delayed_state", 1, noise=0.3)
    uniform = np.ones(16) / 16                    # a clean reading is never one-hot
    hits = sum(int(env.take_reading(uniform).max() == 1.0) for _ in range(4000))
    assert abs(hits / 4000 - 0.3) < 0.03


def test_a_stale_reading_does_not_change_when_looked_at_again():
    random.seed(0)
    env = make_env("delayed_state", 1, noise=0.5)
    play(env, [1, 2, 3, 4, 5])
    assert np.array_equal(env.build_obs(), env.build_obs())
    stored = [r.copy() for r in env.state_hist]
    play(env, [6])
    assert all(np.array_equal(a, b) for a, b in zip(stored, env.state_hist))


def test_noisy_reading_is_a_valid_distribution():
    random.seed(1)
    env = make_env("delayed_history", 2, noise=1.0)
    play(env, [3, 4, 5, 6])
    for r in env.state_hist:
        assert r.shape == (16,) and np.isclose(r.sum(), 1.0) and np.isclose(r.max(), 1.0)


def test_extra_history_shape_and_contents():
    env = make_env("delayed_history", 2, extra=2)
    assert env.ENVIRONMENT_SHAPE == (16 + 4 * K,)
    play(env, [1, 2, 3, 4, 5])     # t = 5, reading is s_3, drugs since: 4, 5; two before: 2, 3
    slots = env.cur_obs[16:].reshape(4, K)
    assert np.allclose(slots, np.stack([onehot(2), onehot(3), onehot(4), onehot(5)]))


def test_extra_history_is_left_padded_early_in_the_episode():
    env = make_env("delayed_history", 2, extra=2)
    play(env, [7])                  # t = 1: only one drug exists
    slots = env.cur_obs[16:].reshape(4, K)
    assert np.allclose(slots[:3], 0) and np.allclose(slots[3], onehot(7))


def test_extra_zero_is_unchanged_and_decoy_has_same_count():
    a = make_env("delayed_history", 2, extra=0); play(a, [1, 2, 3, 4])
    assert np.allclose(a.cur_obs[16:].reshape(2, K), np.stack([onehot(3), onehot(4)]))
    d = make_env("delayed_decoy", 2, extra=2); play(d, [1, 2, 3, 4, 5])
    assert d.cur_obs[16:].reshape(4, K).sum() == 4.0


@pytest.mark.parametrize("kw", [dict(obs_noise=0.5), dict(obs_extra=2)])
def test_short_training_run_works(kw):
    res = evol_deepmind(episodes=3, N=4, num_drugs=15, mira=True, train_input="delayed_history",
                        obs_delay=2, train_freq=1, **kw)
    agent = res[2]
    assert agent.model.output_shape == (None, 15)
    assert len(agent.get_qs()) == 15
