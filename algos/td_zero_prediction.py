import logging

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from core.contracts import ActionPolicy, DiscreteValueTable, SampleStep

logger = logging.getLogger(__name__)


def td_zero_prediction(
    env: gym.Env[int, int],
    policy: ActionPolicy,
    gamma: float = 0.9,
    alpha: float = 0.05,
    num_episodes: int = 500,
    episode_length: int = 50,
    exploring_starts: bool = False,
    seed: int = 0,
) -> DiscreteValueTable:
    assert isinstance(env.observation_space, spaces.Discrete)
    num_states = int(env.observation_space.n)

    rng = np.random.default_rng(seed)
    value_table: DiscreteValueTable = np.zeros(num_states, dtype=np.float64)

    for episode_idx in range(num_episodes):
        if exploring_starts:
            start_state = episode_idx % num_states if episode_idx < num_states else int(rng.integers(num_states))
            state, _ = env.reset(options={"start_state": start_state})
        else:
            state, _ = env.reset()

        for _ in range(episode_length):
            action = int(policy.select_action(state))
            next_state, reward, terminated, truncated, _ = env.step(action)
            step = SampleStep(
                state=int(state),
                action=action,
                reward=float(reward),
                next_state=int(next_state),
                terminated=bool(terminated),
            )
            bootstrap_value = 0.0 if step.terminated else float(value_table[int(step.next_state)])
            td_target = step.reward + gamma * bootstrap_value
            td_error = td_target - float(value_table[int(step.state)])
            value_table[int(step.state)] += alpha * td_error

            state = next_state
            if terminated or truncated:
                break

    logger.info("TD(0) prediction finished %d episodes (alpha=%.3f)", num_episodes, alpha)
    return value_table
