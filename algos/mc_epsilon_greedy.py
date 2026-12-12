import logging

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from core.contracts import DiscreteQTable, StochasticPolicy, Trajectory, TrajectoryStep

logger = logging.getLogger(__name__)


def update_epsilon_greedy_probs(
    policy_probs: StochasticPolicy,
    state: int,
    action_values: np.ndarray,
    epsilon: float,
) -> None:
    num_actions = len(action_values)
    best_action = int(np.argmax(action_values))
    policy_probs[state] = epsilon / float(num_actions)
    policy_probs[state, best_action] += 1.0 - epsilon


def rollout_stochastic_episode(
    env: gym.Env[int, int],
    policy_probs: StochasticPolicy,
    episode_length: int,
    rng: np.random.Generator,
) -> Trajectory:
    state, _ = env.reset()
    trajectory: Trajectory = []
    num_actions = policy_probs.shape[1]

    for _ in range(episode_length):
        action = int(rng.choice(num_actions, p=policy_probs[int(state)]))
        next_state, reward, terminated, truncated, _ = env.step(action)
        trajectory.append(TrajectoryStep(state=int(state), action=action, reward=float(reward)))
        state = next_state
        if terminated or truncated:
            break

    return trajectory


def mc_epsilon_greedy(
    env: gym.Env[int, int],
    gamma: float = 0.9,
    epsilon: float = 0.2,
    episode_length: int = 30,
    num_episodes: int = 500,
    seed: int = 0,
) -> tuple[StochasticPolicy, DiscreteQTable]:
    assert isinstance(env.observation_space, spaces.Discrete)
    assert isinstance(env.action_space, spaces.Discrete)
    num_states = int(env.observation_space.n)
    num_actions = int(env.action_space.n)

    rng = np.random.default_rng(seed)
    policy_probs: StochasticPolicy = np.full(
        (num_states, num_actions),
        1.0 / float(num_actions),
        dtype=np.float64,
    )
    q_table: DiscreteQTable = np.zeros((num_states, num_actions), dtype=np.float64)
    returns_sum = np.zeros((num_states, num_actions), dtype=np.float64)
    visit_counts = np.zeros((num_states, num_actions), dtype=np.float64)

    for _ in range(num_episodes):
        trajectory = rollout_stochastic_episode(
            env,
            policy_probs=policy_probs,
            episode_length=episode_length,
            rng=rng,
        )

        discounted_return = 0.0
        for step in reversed(trajectory):
            discounted_return = step.reward + gamma * discounted_return
            returns_sum[step.state, step.action] += discounted_return
            visit_counts[step.state, step.action] += 1.0
            q_table[step.state, step.action] = (
                returns_sum[step.state, step.action] / visit_counts[step.state, step.action]
            )
            update_epsilon_greedy_probs(policy_probs, step.state, q_table[step.state], epsilon)

    logger.info("MC Epsilon-Greedy finished %d episodes (epsilon=%.2f)", num_episodes, epsilon)
    return policy_probs, q_table
