from collections.abc import Callable
from dataclasses import dataclass
import logging
from typing import Any

import gymnasium as gym

from algos.policy_iteration import policy_iteration
from algos.value_iteration import value_iteration
from core.contracts import Policy, TransitionModel, ValueTable
from envs.gridworld import GridWorldEnv
from envs.pendulum import PendulumEnv


@dataclass(frozen=True)
class TaskSpec:
    name: str
    make_env: Callable[[], gym.Env[Any, Any]]
    gamma: float
    convergence_threshold: float
    eval_steps: int


type TabularSolver = Callable[[TransitionModel, float, float], tuple[Policy, ValueTable]]


def solve_with_value_iteration(
    transition_model: TransitionModel,
    gamma: float,
    convergence_threshold: float,
) -> tuple[Policy, ValueTable]:
    return value_iteration(
        transition_model,
        gamma=gamma,
        convergence_threshold=convergence_threshold,
        max_iters=500,
    )


def solve_with_policy_iteration(
    transition_model: TransitionModel,
    gamma: float,
    convergence_threshold: float,
) -> tuple[Policy, ValueTable]:
    return policy_iteration(
        transition_model,
        gamma=gamma,
        convergence_threshold=convergence_threshold,
    )


def build_task_registry() -> dict[str, TaskSpec]:
    return {
        "gridworld": TaskSpec(
            name="gridworld",
            make_env=GridWorldEnv,
            gamma=0.9,
            convergence_threshold=1e-4,
            eval_steps=50,
        ),
        "pendulum": TaskSpec(
            name="pendulum",
            make_env=PendulumEnv,
            gamma=0.98,
            convergence_threshold=1e-2,
            eval_steps=80,
        ),
    }


def build_solver_registry() -> dict[str, TabularSolver]:
    return {
        "vi": solve_with_value_iteration,
        "pi": solve_with_policy_iteration,
    }


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
