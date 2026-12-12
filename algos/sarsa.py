import logging

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from core.contracts import DiscreteQTable, StochasticPolicy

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


def sarsa(
    env: gym.Env[int, int],
    gamma: float = 0.9,
    alpha: float = 0.1,
    epsilon: float = 0.2,
    episode_length: int = 50,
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

    for _ in range(num_episodes):
        state, _ = env.reset()
        action = int(rng.choice(num_actions, p=policy_probs[int(state)]))

        for _ in range(episode_length):
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_action = int(rng.choice(num_actions, p=policy_probs[int(next_state)]))

            bootstrap_q = 0.0 if terminated else float(q_table[int(next_state), next_action])
            td_target = float(reward) + gamma * bootstrap_q
            td_error = td_target - float(q_table[int(state), action])
            q_table[int(state), action] += alpha * td_error
            update_epsilon_greedy_probs(policy_probs, int(state), q_table[int(state)], epsilon)

            state = next_state
            action = next_action
            if terminated or truncated:
                break

    logger.info("SARSA finished %d episodes (alpha=%.3f, epsilon=%.2f)", num_episodes, alpha, epsilon)
    return policy_probs, q_table
