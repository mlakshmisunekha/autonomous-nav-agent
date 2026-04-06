"""tests/test_environment.py"""
import sys
sys.path.insert(0, "../src")

import numpy as np
import pytest
from environment import NavGridEnv


def make_env():
    env = NavGridEnv(map_size=10, num_obstacles=5, max_steps=50)
    env.reset(seed=42)
    return env


def test_reset_returns_correct_obs_shape():
    env = NavGridEnv(map_size=10, num_obstacles=5)
    obs, _ = env.reset(seed=0)
    expected_dim = 4 + 10 * 10
    assert obs.shape == (expected_dim,)


def test_step_returns_valid_reward_on_valid_move():
    env = make_env()
    obs, _ = env.reset(seed=1)
    obs, reward, terminated, truncated, info = env.step(0)
    assert isinstance(reward, float)


def test_episode_terminates_on_max_steps():
    env = NavGridEnv(map_size=5, num_obstacles=0, max_steps=5)
    obs, _ = env.reset(seed=10)
    done = False
    steps = 0
    while not done:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        done = terminated or truncated
        steps += 1
        if steps > 100:
            break
    assert done


def test_obstacle_count():
    env = NavGridEnv(map_size=10, num_obstacles=8)
    env.reset(seed=0)
    assert env._grid.sum() == 8
