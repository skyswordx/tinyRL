import math

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from algos.mc_basic import mc_basic
from algos.mc_epsilon_greedy import mc_epsilon_greedy
from algos.mc_exploring_starts import mc_exploring_starts
from algos.policy_iteration import policy_iteration
from algos.q_learning import q_learning
from algos.sarsa import sarsa
from algos.td_zero_prediction import td_zero_prediction
from algos.value_iteration import value_iteration
from core.contracts import (
    ActionPolicy,
    DeterministicPolicyAdapter,
    MuJoCoEnvProtocol,
    StochasticPolicyAdapter,
    TabularMDPProtocol,
    TabularPolicyAdapter,
)
from envs.franka_reach import FrankaJacobianReachPolicy, FrankaReachEnv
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
    policy = DeterministicPolicyAdapter(policy_array)
    assert isinstance(policy, ActionPolicy)
    assert [env.encode_state(s) for s in range(4)] == ["s1", "s2", "s3", "s4"]
    assert policy.select_action(0) == env.decode_action("a3")
    assert policy.select_action(1) == env.decode_action("a3")
    assert policy.select_action(2) == env.decode_action("a2")
    assert policy.select_action(3) == env.decode_action("a5")


def test_gridworld_mc_exploring_starts_and_epsilon_greedy() -> None:
    env = GridWorldEnv(max_episode_steps=30)

    es_policy, _ = mc_exploring_starts(env, gamma=0.9, episode_length=15, num_episodes=200, seed=0)
    assert int(es_policy[0]) == env.decode_action("a3")
    assert int(es_policy[2]) == env.decode_action("a2")
    assert int(es_policy[3]) == env.decode_action("a5")

    eg_probs, _ = mc_epsilon_greedy(env, gamma=0.9, epsilon=0.35, episode_length=30, num_episodes=1500, seed=0)
    assert np.allclose(eg_probs.sum(axis=1), 1.0)

    stochastic_adapter = StochasticPolicyAdapter(eg_probs, seed=0)
    assert isinstance(stochastic_adapter, ActionPolicy)
    assert 0 <= stochastic_adapter.select_action(0) < 5

    greedy_adapter = DeterministicPolicyAdapter(np.argmax(eg_probs, axis=1))
    assert greedy_adapter.select_action(0) == env.decode_action("a3")
    assert greedy_adapter.select_action(2) == env.decode_action("a2")
    assert greedy_adapter.select_action(3) == env.decode_action("a5")


def test_franka_reach_env_and_ik_baseline() -> None:
    env = FrankaReachEnv()
    check_env(env, skip_render_check=True)
    assert isinstance(env, MuJoCoEnvProtocol)

    policy = FrankaJacobianReachPolicy(env)
    assert isinstance(policy, ActionPolicy)

    observation, _ = env.reset(seed=0)
    final_dist = float("inf")
    for _ in range(120):
        observation, _, _, truncated, info = env.step(policy.select_action(observation))
        final_dist = float(info["distance"])
        if truncated:
            break
    env.close()
    assert final_dist < 0.05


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


def test_gridworld_td_zero_prediction_matches_exact_values() -> None:
    env = GridWorldEnv(max_episode_steps=30)
    policy_table, exact_values = value_iteration(
        env.get_tabular_model(),
        gamma=0.9,
        convergence_threshold=1e-4,
        verbose=False,
    )
    policy = TabularPolicyAdapter(policy_table, env)

    estimated_values = td_zero_prediction(
        env,
        policy,
        gamma=0.9,
        alpha=0.1,
        num_episodes=300,
        episode_length=30,
        exploring_starts=True,
        seed=0,
    )
    for state_idx in range(4):
        state_name = env.encode_state(state_idx)
        assert abs(float(estimated_values[state_idx]) - exact_values[state_name]) < 0.05


def test_gridworld_sarsa_and_q_learning_find_optimal_policy() -> None:
    env = GridWorldEnv(max_episode_steps=30)

    sarsa_probs, _ = sarsa(env, gamma=0.9, alpha=0.1, epsilon=0.2, episode_length=30, num_episodes=600, seed=0)
    assert np.allclose(sarsa_probs.sum(axis=1), 1.0)
    sarsa_greedy = DeterministicPolicyAdapter(np.argmax(sarsa_probs, axis=1))
    assert sarsa_greedy.select_action(0) == env.decode_action("a3")
    assert sarsa_greedy.select_action(2) == env.decode_action("a2")
    assert sarsa_greedy.select_action(3) == env.decode_action("a5")

    q_policy, _ = q_learning(env, gamma=0.9, alpha=0.1, epsilon=0.2, episode_length=30, num_episodes=600, seed=0)
    q_adapter = DeterministicPolicyAdapter(q_policy)
    assert q_adapter.select_action(0) == env.decode_action("a3")
    assert q_adapter.select_action(2) == env.decode_action("a2")
    assert q_adapter.select_action(3) == env.decode_action("a5")
