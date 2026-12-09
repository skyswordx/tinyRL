from collections.abc import Callable
import logging
from typing import Any

import gymnasium as gym

from algos.mc_basic import mc_basic
from algos.policy_iteration import policy_iteration
from algos.value_iteration import value_iteration
from core.contracts import (
    ActionPolicy,
    DiscretePolicyAdapter,
    TabularMDPProtocol,
    TabularPolicyAdapter,
)
from envs.gridworld import GridWorldEnv
from envs.pendulum import DiscretizePendulumWrapper, PendulumConfig, PendulumEnv

type EnvFactory = Callable[[dict[str, Any]], gym.Env[Any, Any]]
type AlgoRunner = Callable[[gym.Env[Any, Any], dict[str, Any]], ActionPolicy]


def _make_gridworld(params: dict[str, Any]) -> gym.Env[Any, Any]:
    return GridWorldEnv(**params)


def _make_pendulum(params: dict[str, Any]) -> gym.Env[Any, Any]:
    return PendulumEnv(PendulumConfig(**params))


def _make_pendulum_discrete(params: dict[str, Any]) -> gym.Env[Any, Any]:
    return DiscretizePendulumWrapper(PendulumEnv(PendulumConfig(**params)))


def _run_value_iteration(env: gym.Env[Any, Any], params: dict[str, Any]) -> ActionPolicy:
    assert isinstance(env, TabularMDPProtocol)
    policy_table, _ = value_iteration(env.get_tabular_model(), **params)
    return TabularPolicyAdapter(policy_table, env)


def _run_policy_iteration(env: gym.Env[Any, Any], params: dict[str, Any]) -> ActionPolicy:
    assert isinstance(env, TabularMDPProtocol)
    policy_table, _ = policy_iteration(env.get_tabular_model(), **params)
    return TabularPolicyAdapter(policy_table, env)


def _run_mc_basic(env: gym.Env[Any, Any], params: dict[str, Any]) -> ActionPolicy:
    policy_array, _ = mc_basic(env, **params)
    return DiscretePolicyAdapter(policy_array)


def build_env(env_cfg: dict[str, Any]) -> gym.Env[Any, Any]:
    factories: dict[str, EnvFactory] = {
        "gridworld": _make_gridworld,
        "pendulum": _make_pendulum,
        "pendulum_discrete": _make_pendulum_discrete,
    }
    params = dict(env_cfg)
    env_name = str(params.pop("name"))
    if env_name in factories:
        return factories[env_name](params)
    return gym.make(env_name, **params)


def solve_policy(algo_cfg: dict[str, Any], env: gym.Env[Any, Any]) -> ActionPolicy:
    runners: dict[str, AlgoRunner] = {
        "value_iteration": _run_value_iteration,
        "policy_iteration": _run_policy_iteration,
        "mc_basic": _run_mc_basic,
    }
    params = dict(algo_cfg)
    algo_name = str(params.pop("name"))
    if algo_name not in runners:
        raise ValueError(f"Unknown algorithm: {algo_name}")
    return runners[algo_name](env, params)


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
