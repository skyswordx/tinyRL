import math

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from algos.mc_basic import mc_basic
from algos.policy_iteration import policy_iteration
from algos.value_iteration import value_iteration
from core.contracts import (
    ActionPolicy,
    DiscretePolicyAdapter,
    MuJoCoEnvProtocol,
    TabularMDPProtocol,
    TabularPolicyAdapter,
)
from envs.gridworld import GridWorldEnv
from envs.pendulum import PendulumConfig, PendulumEnv


def test_custom_envs_pass_gymnasium_check_env() -> None:
    check_env(GridWorldEnv(), skip_render_check=True)
    check_env(PendulumEnv(), skip_render_check=True)


def test_official_gymnasium_mujoco_env_matches_protocol() -> None:
    env = gym.make("InvertedPendulum-v5")
    try:
        assert isinstance(env.unwrapped, MuJoCoEnvProtocol)
        assert hasattr(env.unwrapped, "dt")
    finally:
        env.close()


def test_gridworld_value_iteration_preserves_exact_solution() -> None:
    env = GridWorldEnv(max_episode_steps=10)
    assert isinstance(env, TabularMDPProtocol)

    policy_table, optimal_values = value_iteration(
        env.get_tabular_model(),
        gamma=0.9,
        convergence_threshold=1e-4,
        verbose=False,
    )
    assert policy_table == {"s1": "a3", "s2": "a3", "s3": "a2", "s4": "a5"}
    assert round(optimal_values["s1"], 1) == 9.0
    assert round(optimal_values["s4"], 1) == 10.0

    policy = TabularPolicyAdapter(policy_table, env)
    assert isinstance(policy, ActionPolicy)
    observation, _ = env.reset(seed=0)
    reached_goal = False
    for _ in range(10):
        observation, _, terminated, truncated, info = env.step(policy.select_action(observation))
        assert not terminated
        if info["state"] == "s4":
            reached_goal = True
        if truncated:
            break
    assert reached_goal


def test_pendulum_value_iteration_swings_up_upright() -> None:
    env = PendulumEnv(PendulumConfig(max_episode_steps=80))
    assert isinstance(env, TabularMDPProtocol)
    assert isinstance(env, MuJoCoEnvProtocol)

    policy_table, _ = value_iteration(
        env.get_tabular_model(),
        gamma=0.98,
        convergence_threshold=1e-2,
        max_iters=500,
        verbose=False,
    )
    policy = TabularPolicyAdapter(policy_table, env)

    observation, _ = env.reset(seed=0)
    tail_abs_angles: list[float] = []
    for step_idx in range(80):
        observation, _, _, truncated, _ = env.step(policy.select_action(observation))
        if step_idx >= 60:
            tail_abs_angles.append(abs(float(observation[0])))
        if truncated:
            break

    assert math.degrees(float(np.mean(tail_abs_angles))) < 5.0


def test_gridworld_mc_basic_finds_optimal_policy() -> None:
    env = GridWorldEnv(max_episode_steps=30)
    policy_array, _ = mc_basic(env, gamma=0.9, episode_length=15, num_episodes_per_pair=1, max_policy_iters=50)
    policy = DiscretePolicyAdapter(policy_array)
    assert isinstance(policy, ActionPolicy)
    assert [env.encode_state(s) for s in range(4)] == ["s1", "s2", "s3", "s4"]
    assert policy.select_action(0) == env.decode_action("a3")
    assert policy.select_action(1) == env.decode_action("a3")
    assert policy.select_action(2) == env.decode_action("a2")
    assert policy.select_action(3) == env.decode_action("a5")


def test_gridworld_policy_iteration_matches_value_iteration() -> None:
    env = GridWorldEnv(max_episode_steps=10)
    policy_table, optimal_values = policy_iteration(
        env.get_tabular_model(),
        gamma=0.9,
        convergence_threshold=1e-4,
    )
    assert policy_table == {"s1": "a3", "s2": "a3", "s3": "a2", "s4": "a5"}
    assert round(optimal_values["s1"], 1) == 9.0
    assert round(optimal_values["s4"], 1) == 10.0


def test_pendulum_policy_iteration_swings_up_upright() -> None:
    env = PendulumEnv(PendulumConfig(max_episode_steps=80))
    policy_table, _ = policy_iteration(
        env.get_tabular_model(),
        gamma=0.98,
        convergence_threshold=1e-2,
    )
    policy = TabularPolicyAdapter(policy_table, env)

    observation, _ = env.reset(seed=0)
    tail_abs_angles: list[float] = []
    for step_idx in range(80):
        observation, _, _, truncated, _ = env.step(policy.select_action(observation))
        if step_idx >= 60:
            tail_abs_angles.append(abs(float(observation[0])))
        if truncated:
            break

    assert math.degrees(float(np.mean(tail_abs_angles))) < 5.0


def test_gridworld_mc_basic_finds_optimal_policy() -> None:
    env = GridWorldEnv(max_episode_steps=30)
    policy_array, _ = mc_basic(env, gamma=0.9, episode_length=15, num_episodes_per_pair=1, max_policy_iters=50)
    policy = DiscretePolicyAdapter(policy_array)
    assert isinstance(policy, ActionPolicy)
    assert [env.encode_state(s) for s in range(4)] == ["s1", "s2", "s3", "s4"]
    assert policy.select_action(0) == env.decode_action("a3")
    assert policy.select_action(1) == env.decode_action("a3")
    assert policy.select_action(2) == env.decode_action("a2")
    assert policy.select_action(3) == env.decode_action("a5")
