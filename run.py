import argparse
import logging
import math

import numpy as np

from algos.value_iteration import value_iteration
from core.contracts import TabularMDPProtocol, TabularPolicyAdapter
from envs.gridworld import GridWorldEnv
from envs.pendulum import PendulumEnv
from simulators.mujoco_web import run_mujoco_web_viewer

logger = logging.getLogger(__name__)


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RL algorithm on environment")
    parser.add_argument("--env", choices=("gridworld", "pendulum"), default="gridworld")
    parser.add_argument("--algo", choices=("vi",), default="vi")
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    configure_logging()

    env: GridWorldEnv | PendulumEnv = GridWorldEnv() if args.env == "gridworld" else PendulumEnv()

    if args.algo == "vi":
        assert isinstance(env, TabularMDPProtocol)
        gamma = 0.9 if args.env == "gridworld" else 0.98
        convergence_threshold = 1e-4 if args.env == "gridworld" else 1e-2
        policy_table, optimal_values = value_iteration(
            env.get_tabular_model(),
            gamma=gamma,
            convergence_threshold=convergence_threshold,
            max_iters=500,
        )
        policy = TabularPolicyAdapter(policy_table, env)

        if args.env == "gridworld":
            logger.info("Final policy: %s", policy_table)
            logger.info("Final value function: %s", {s: round(val, 2) for s, val in optimal_values.items()})

    if args.web:
        run_mujoco_web_viewer(env, policy, title=f"{args.env} ({args.algo})", port=args.port)
        return

    observation, _ = env.reset(seed=0)
    total_reward = 0.0
    tail_abs_angles: list[float] = []
    for step_idx in range(80):
        action = policy.select_action(observation)
        observation, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        if args.env == "pendulum" and step_idx >= 60:
            tail_abs_angles.append(abs(float(observation[0])))
        if terminated or truncated:
            logger.info("Evaluation finished | steps=%d | return=%.2f", step_idx + 1, total_reward)
            break

    if tail_abs_angles:
        mean_error_deg = math.degrees(float(np.mean(tail_abs_angles)))
        logger.info("Pendulum tail balance error = %.1f deg", mean_error_deg)


if __name__ == "__main__":
    main()
