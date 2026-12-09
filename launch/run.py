import argparse
import logging

from core.contracts import TabularMDPProtocol, TabularPolicyAdapter
from launch.registry import build_solver_registry, build_task_registry, configure_logging
from simulators.mujoco_web import run_mujoco_web_viewer

logger = logging.getLogger(__name__)


def main() -> None:
    tasks = build_task_registry()
    solvers = build_solver_registry()

    parser = argparse.ArgumentParser(description="Run registered RL solver on task")
    parser.add_argument("--env", choices=tuple(tasks), default="gridworld")
    parser.add_argument("--algo", choices=tuple(solvers), default="vi")
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    configure_logging()

    task = tasks[args.env]
    solver = solvers[args.algo]
    env = task.make_env()
    assert isinstance(env, TabularMDPProtocol)

    policy_table, optimal_values = solver(
        env.get_tabular_model(),
        task.gamma,
        task.convergence_threshold,
    )
    policy = TabularPolicyAdapter(policy_table, env)

    if len(optimal_values) <= 20:
        logger.info("Final policy: %s", policy_table)
        logger.info("Final value function: %s", {s: round(val, 2) for s, val in optimal_values.items()})

    if args.web:
        run_mujoco_web_viewer(env, policy, title=f"{task.name} ({args.algo})", port=args.port)
        return

    observation, _ = env.reset(seed=0)
    total_reward = 0.0
    for step_idx in range(task.eval_steps):
        observation, reward, terminated, truncated, _ = env.step(policy.select_action(observation))
        total_reward += float(reward)
        if terminated or truncated:
            logger.info("Evaluation finished | steps=%d | return=%.2f", step_idx + 1, total_reward)
            break
    env.close()


if __name__ == "__main__":
    main()
