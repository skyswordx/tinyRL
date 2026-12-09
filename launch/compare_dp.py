import argparse
from dataclasses import dataclass
import logging
import time

from algos.policy_iteration import policy_iteration
from algos.value_iteration import value_iteration
from core.contracts import TabularMDPProtocol, TransitionModel, ValueTable
from launch.registry import build_task_registry, configure_logging

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DPBenchmarkRow:
    method: str
    elapsed_ms: float
    policy_matches_vi: bool
    max_value_gap_vs_vi: float


def max_value_gap(values_a: ValueTable, values_b: ValueTable) -> float:
    return max(abs(values_a[state] - values_b[state]) for state in values_a)


def benchmark_dp_spectrum(
    transition_model: TransitionModel,
    gamma: float,
    convergence_threshold: float,
    eval_step_budgets: tuple[int, ...] = (1, 2, 5, 10, 500),
) -> list[DPBenchmarkRow]:
    start_time = time.perf_counter()
    vi_policy, vi_values = value_iteration(
        transition_model,
        gamma=gamma,
        convergence_threshold=convergence_threshold,
        max_iters=500,
        verbose=False,
    )
    vi_ms = (time.perf_counter() - start_time) * 1000.0

    rows = [
        DPBenchmarkRow(
            method="Value Iteration",
            elapsed_ms=vi_ms,
            policy_matches_vi=True,
            max_value_gap_vs_vi=0.0,
        )
    ]

    for max_eval_iters in eval_step_budgets:
        label = (
            "Policy Iteration (full, eval<=500)"
            if max_eval_iters >= 500
            else f"Truncated PI (max_eval_iters={max_eval_iters})"
        )
        start_time = time.perf_counter()
        pi_policy, pi_values = policy_iteration(
            transition_model,
            gamma=gamma,
            convergence_threshold=convergence_threshold,
            max_eval_iters=max_eval_iters,
            max_policy_iters=500,
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        rows.append(
            DPBenchmarkRow(
                method=label,
                elapsed_ms=elapsed_ms,
                policy_matches_vi=(pi_policy == vi_policy),
                max_value_gap_vs_vi=max_value_gap(pi_values, vi_values),
            )
        )

    return rows


def log_benchmark_table(task_name: str, rows: list[DPBenchmarkRow]) -> None:
    header = f"{'Method':<36} | {'Time (ms)':>10} | {'Policy==VI':>10} | {'Max |V-V_vi|':>12}"
    divider = "-" * len(header)
    logger.info("=== DP Spectrum Comparison on %s ===", task_name)
    logger.info("%s", header)
    logger.info("%s", divider)
    for row in rows:
        logger.info(
            "%-36s | %10.2f | %10s | %12.5f",
            row.method,
            row.elapsed_ms,
            str(row.policy_matches_vi),
            row.max_value_gap_vs_vi,
        )


def main() -> None:
    tasks = build_task_registry()
    parser = argparse.ArgumentParser(description="Compare Value Iteration, Truncated PI, and Full Policy Iteration")
    parser.add_argument("--env", choices=tuple(tasks), default="gridworld")
    args = parser.parse_args()

    configure_logging()

    task = tasks[args.env]
    env = task.make_env()
    assert isinstance(env, TabularMDPProtocol)

    rows = benchmark_dp_spectrum(
        env.get_tabular_model(),
        gamma=task.gamma,
        convergence_threshold=task.convergence_threshold,
    )
    log_benchmark_table(task.name, rows)
    env.close()


if __name__ == "__main__":
    main()
