import logging

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from core.contracts import DeterministicPolicy, DiscreteQTable, Trajectory, TrajectoryStep

logger = logging.getLogger(__name__)


def rollout_episode(
    env: gym.Env[int, int],
    start_state: int,
    first_action: int,
    policy: DeterministicPolicy,
    episode_length: int = 15,
) -> Trajectory:
    state, _ = env.reset(options={"start_state": start_state})
    trajectory: Trajectory = []

    action = first_action
    for _ in range(episode_length):
        next_state, reward, terminated, truncated, _ = env.step(action)
        trajectory.append(TrajectoryStep(state=state, action=action, reward=reward))
        state = next_state
        if terminated or truncated:
            break
        action = int(policy[state])
    return trajectory

def compute_discounted_return(
    trajectory: Trajectory,
    gamma: float = 0.9,
) -> float:
    discounted_return = 0.0
    for step in reversed(trajectory):
        discounted_return = step.reward + gamma * discounted_return
    return discounted_return

def mc_basic(
    env: gym.Env[int, int],
    gamma: float = 0.9,
    episode_length: int = 15,
    num_episodes_per_pair: int = 5,
    max_policy_iters: int = 50,
) -> tuple[DeterministicPolicy, DiscreteQTable]:
    assert isinstance(env.observation_space, spaces.Discrete)
    assert isinstance(env.action_space, spaces.Discrete)
    num_states = int(env.observation_space.n)
    num_actions = int(env.action_space.n)

    policy = np.zeros(num_states, dtype=np.int64)
    q_table = np.zeros((num_states, num_actions), dtype=np.float64)

    for iteration in range(max_policy_iters):
        for state in range(num_states):
            for action in range(num_actions):
                returns = [
                    compute_discounted_return(
                        rollout_episode(
                            env,
                            start_state=state,
                            first_action=action,
                            policy=policy,
                            episode_length=episode_length,
                        ),
                        gamma=gamma,
                    )
                    for _ in range(num_episodes_per_pair)
                ]
                q_table[state, action] = float(np.mean(returns))
        next_policy = np.argmax(q_table, axis=1)
        if np.array_equal(next_policy, policy):
            logger.info(
                "Converged after %d iterations (policy unchanged)",
                iteration + 1,
            )
            return policy, q_table
        policy = next_policy
    logger.warning("MC did not converge within %d iterations", max_policy_iters)
    return policy, q_table
