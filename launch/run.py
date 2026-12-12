import argparse
import copy
from dataclasses import dataclass
import itertools
import logging
import math
from pathlib import Path
import time
from typing import Any

import gymnasium as gym
import numpy as np
import yaml

from core.contracts import ActionPolicy
from envs.pendulum import PendulumEnv
from launch.registry import build_env, configure_logging, solve_policy
from simulators.mujoco_web import run_mujoco_web_viewer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalSummary:
    label: str
    solve_sec: float
    steps: int
    episode_score: float
    tail_angle_err_deg: float | None


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    assert isinstance(data, dict)
    return data


def set_nested_value(config: dict[str, Any], dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    cursor = config
    for key in keys[:-1]:
        cursor = cursor[key]
    cursor[keys[-1]] = value


def evaluate_policy_rollout(
    env: gym.Env[Any, Any],
    policy: ActionPolicy,
    *,
    seed: int,
    steps: int,
) -> tuple[int, float, float | None]:
    observation, _ = env.reset(seed=seed)
    episode_score = 0.0
    tail_angles: list[float] = []
    steps_taken = 0
    raw_env = env.unwrapped

    for step_idx in range(steps):
        observation, reward, terminated, truncated, _ = env.step(policy.select_action(observation))
        episode_score += float(reward)
        steps_taken = step_idx + 1
        if isinstance(raw_env, PendulumEnv) and step_idx >= int(steps * 0.75):
            tail_angles.append(abs(float(raw_env._read_observation()[0])))
        if terminated or truncated:
            break

    tail_err_deg = math.degrees(float(np.mean(tail_angles))) if tail_angles else None
    return steps_taken, episode_score, tail_err_deg


def run_single_experiment(
    config: dict[str, Any],
    *,
    label: str | None = None,
    web: bool = False,
    port: int = 8080,
) -> EvalSummary:
    run_label = label or str(config.get("name", "experiment"))
    env = build_env(config["env"])
    eval_cfg = config.get("eval", {})

    start_time = time.perf_counter()
    policy = solve_policy(config["algo"], env)
    solve_sec = time.perf_counter() - start_time

    if web:
        run_mujoco_web_viewer(env, policy, title=run_label, port=port)
        return EvalSummary(run_label, solve_sec, 0, 0.0, None)

    steps, episode_score, tail_err_deg = evaluate_policy_rollout(
        env,
        policy,
        seed=int(eval_cfg.get("seed", 0)),
        steps=int(eval_cfg.get("steps", 80)),
    )
    env.close()
    return EvalSummary(run_label, solve_sec, steps, episode_score, tail_err_deg)


def run_sweep_experiment(sweep_config: dict[str, Any]) -> list[EvalSummary]:
    base_config = load_yaml(Path(sweep_config["base"]))
    sweep_spec: dict[str, list[Any]] = sweep_config["sweep"]
    keys = list(sweep_spec.keys())
    value_lists = [sweep_spec[key] for key in keys]

    summaries: list[EvalSummary] = []
    for combo in itertools.product(*value_lists):
        trial_config = copy.deepcopy(base_config)
        parts: list[str] = []
        for key, value in zip(keys, combo, strict=True):
            set_nested_value(trial_config, key, value)
            parts.append(f"{key}={value}")
        summaries.append(run_single_experiment(trial_config, label=", ".join(parts)))
    return summaries


def log_summary_table(title: str, summaries: list[EvalSummary]) -> None:
    header = f"{'Experiment':<34} | {'Solve (s)':>9} | {'Steps':>5} | {'Score':>8} | {'Tail Err':>9}"
    divider = "-" * len(header)
    logger.info("=== %s ===", title)
    logger.info("%s", header)
    logger.info("%s", divider)
    for row in summaries:
        err_text = f"{row.tail_angle_err_deg:6.1f} deg" if row.tail_angle_err_deg is not None else "      n/a"
        logger.info(
            "%-34s | %9.2f | %5d | %8.2f | %s",
            row.label,
            row.solve_sec,
            row.steps,
            row.episode_score,
            err_text,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run YAML experiment or controlled sweep")
    parser.add_argument("config", type=Path, help="Path to YAML experiment or sweep config")
    parser.add_argument("--web", action="store_true")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    configure_logging()
    config = load_yaml(args.config)

    if "sweep" in config:
        summaries = run_sweep_experiment(config)
        log_summary_table(str(config.get("name", args.config.stem)), summaries)
        return

    summary = run_single_experiment(config, web=args.web, port=args.port)
    if not args.web:
        log_summary_table(summary.label, [summary])


if __name__ == "__main__":
    main()
