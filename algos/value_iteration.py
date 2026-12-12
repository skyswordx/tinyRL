import logging

from algos.dp_ops import compute_q_table, greedy_update
from core.contracts import TabularPolicy, TabularTransitionModel, TabularValueTable

logger = logging.getLogger(__name__)


def value_iteration(
    transition_model: TabularTransitionModel,
    gamma: float = 0.9,
    convergence_threshold: float = 1e-4,
    max_iters: int = 1000,
    verbose: bool = True,
) -> tuple[TabularPolicy, TabularValueTable]:
    state_values: TabularValueTable = {state: 0.0 for state in transition_model}
    policy: TabularPolicy = {}
    max_value_change = float("inf")

    for iteration in range(max_iters):
        q_table = compute_q_table(transition_model, state_values, gamma)
        policy, next_values = greedy_update(q_table, previous_policy=policy)

        max_value_change = max(abs(next_values[state] - state_values[state]) for state in transition_model)
        state_values = next_values

        if verbose and iteration < 5 and len(transition_model) <= 20:
            rounded = {state: round(value, 2) for state, value in next_values.items()}
            logger.info(
                "iter=%d -> v_%d=%s | policy=%s | delta=%.4f",
                iteration,
                iteration + 1,
                rounded,
                policy,
                max_value_change,
            )

        if max_value_change < convergence_threshold:
            logger.info(
                "Converged after %d iterations (delta=%.6f < %g)",
                iteration + 1,
                max_value_change,
                convergence_threshold,
            )
            return policy, state_values

    logger.warning(
        "Did not converge within %d iterations (delta=%.6f >= %g)",
        max_iters,
        max_value_change,
        convergence_threshold,
    )
    return policy, state_values
