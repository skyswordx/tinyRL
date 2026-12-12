import logging

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from algos.mc_basic import rollout_episode
from core.contracts import DeterministicPolicy, DiscreteQTable

logger = logging.getLogger(__name__)


def mc_exploring_starts(
    env: gym.Env[int, int],
    gamma: float = 0.9,
    episode_length: int = 15,
    num_episodes: int = 200,
    seed: int = 0,
) -> tuple[DeterministicPolicy, DiscreteQTable]:
    assert isinstance(env.observation_space, spaces.Discrete)
    assert isinstance(env.action_space, spaces.Discrete)
    num_states = int(env.observation_space.n)
    num_actions = int(env.action_space.n)

    rng = np.random.default_rng(seed)
    policy = np.zeros(num_states, dtype=np.int64)
    q_table = np.zeros((num_states, num_actions), dtype=np.float64)
    returns_sum = np.zeros((num_states, num_actions), dtype=np.float64)
    visit_counts = np.zeros((num_states, num_actions), dtype=np.float64)

    for episode_idx in range(num_episodes):
        if episode_idx < num_states * num_actions:
            start_state, first_action = divmod(episode_idx, num_actions)
        else:
            start_state = int(rng.integers(num_states))
            first_action = int(rng.integers(num_actions))

        trajectory = rollout_episode(
            env,
            start_state=start_state,
            first_action=first_action,
            policy=policy,
            episode_length=episode_length,
        )

        discounted_return = 0.0
        for step in reversed(trajectory):
            discounted_return = step.reward + gamma * discounted_return
            returns_sum[step.state, step.action] += discounted_return
            visit_counts[step.state, step.action] += 1.0
            q_table[step.state, step.action] = (
                returns_sum[step.state, step.action] / visit_counts[step.state, step.action]
            )
            policy[step.state] = int(np.argmax(q_table[step.state]))

    logger.info("MC Exploring Starts finished %d episodes", num_episodes)
    return policy, q_table
