import logging

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from core.contracts import DeterministicPolicy, DiscreteQTable, SampleStep

logger = logging.getLogger(__name__)


def q_learning(
    env: gym.Env[int, int],
    gamma: float = 0.9,
    alpha: float = 0.1,
    epsilon: float = 0.2,
    episode_length: int = 50,
    num_episodes: int = 500,
    seed: int = 0,
) -> tuple[DeterministicPolicy, DiscreteQTable]:
    assert isinstance(env.observation_space, spaces.Discrete)
    assert isinstance(env.action_space, spaces.Discrete)
    num_states = int(env.observation_space.n)
    num_actions = int(env.action_space.n)

    rng = np.random.default_rng(seed)
    q_table: DiscreteQTable = np.zeros((num_states, num_actions), dtype=np.float64)

    for _ in range(num_episodes):
        state, _ = env.reset()

        for _ in range(episode_length):
            if float(rng.random()) < epsilon:
                action = int(rng.integers(num_actions))
            else:
                action = int(np.argmax(q_table[int(state)]))

            next_state, reward, terminated, truncated, _ = env.step(action)
            step = SampleStep(
                state=int(state),
                action=action,
                reward=float(reward),
                next_state=int(next_state),
                terminated=bool(terminated),
            )
            bootstrap_q = 0.0 if step.terminated else float(np.max(q_table[int(step.next_state)]))
            td_target = step.reward + gamma * bootstrap_q
            td_error = td_target - float(q_table[int(step.state), int(step.action)])
            q_table[int(step.state), int(step.action)] += alpha * td_error

            state = next_state
            if terminated or truncated:
                break

    greedy_policy: DeterministicPolicy = np.argmax(q_table, axis=1)
    logger.info("Q-learning finished %d episodes (alpha=%.3f, epsilon=%.2f)", num_episodes, alpha, epsilon)
    return greedy_policy, q_table
