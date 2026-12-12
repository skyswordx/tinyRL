from collections.abc import Callable
import logging
from typing import Any

import gymnasium as gym
import numpy as np

from algos.mc_basic import mc_basic
from algos.mc_epsilon_greedy import mc_epsilon_greedy
from algos.mc_exploring_starts import mc_exploring_starts
from algos.policy_iteration import policy_iteration
from algos.q_learning import q_learning
from algos.sarsa import sarsa
from algos.value_iteration import value_iteration
from core.contracts import (
    ActionPolicy,
    DeterministicPolicyAdapter,
    TabularMDPProtocol,
    TabularPolicyAdapter,
)
from envs.franka_reach import FrankaJacobianReachPolicy, FrankaReachConfig, FrankaReachEnv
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


def _make_franka_reach(params: dict[str, Any]) -> gym.Env[Any, Any]:
    return FrankaReachEnv(FrankaReachConfig(**params))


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
    return DeterministicPolicyAdapter(policy_array)


def _run_mc_exploring_starts(env: gym.Env[Any, Any], params: dict[str, Any]) -> ActionPolicy:
    policy_array, _ = mc_exploring_starts(env, **params)
    return DeterministicPolicyAdapter(policy_array)


def _run_mc_epsilon_greedy(env: gym.Env[Any, Any], params: dict[str, Any]) -> ActionPolicy:
    policy_probs, _ = mc_epsilon_greedy(env, **params)
    greedy_policy = np.argmax(policy_probs, axis=1)
    return DeterministicPolicyAdapter(greedy_policy)


def _run_sarsa(env: gym.Env[Any, Any], params: dict[str, Any]) -> ActionPolicy:
    policy_probs, _ = sarsa(env, **params)
    greedy_policy = np.argmax(policy_probs, axis=1)
    return DeterministicPolicyAdapter(greedy_policy)


def _run_q_learning(env: gym.Env[Any, Any], params: dict[str, Any]) -> ActionPolicy:
    policy_array, _ = q_learning(env, **params)
    return DeterministicPolicyAdapter(policy_array)


def _run_franka_ik_demo(env: gym.Env[Any, Any], params: dict[str, Any]) -> ActionPolicy:
    assert isinstance(env.unwrapped, FrankaReachEnv)
    return FrankaJacobianReachPolicy(env.unwrapped, **params)


def build_env(env_cfg: dict[str, Any]) -> gym.Env[Any, Any]:
    factories: dict[str, EnvFactory] = {
        "gridworld": _make_gridworld,
        "pendulum": _make_pendulum,
        "pendulum_discrete": _make_pendulum_discrete,
        "franka_reach": _make_franka_reach,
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
        "mc_exploring_starts": _run_mc_exploring_starts,
        "mc_epsilon_greedy": _run_mc_epsilon_greedy,
        "sarsa": _run_sarsa,
        "q_learning": _run_q_learning,
        "franka_ik_demo": _run_franka_ik_demo,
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
