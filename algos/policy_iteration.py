import logging

from algos.dp_ops import compute_q_table, evaluate_policy, greedy_update
from core.contracts import TabularPolicy, TabularTransitionModel, TabularValueTable

logger = logging.getLogger(__name__)


def policy_iteration(
    transition_model: TabularTransitionModel,
    gamma: float = 0.9,
    convergence_threshold: float = 1e-4,
    max_eval_iters: int = 500,
    max_policy_iters: int = 100,
) -> tuple[TabularPolicy, TabularValueTable]:
    policy: TabularPolicy = {
        state: next(iter(action_transitions))
        for state, action_transitions in transition_model.items()
    }
    state_values: TabularValueTable = {state: 0.0 for state in transition_model}

    for iteration in range(max_policy_iters):
        next_values = evaluate_policy(
            transition_model,
            policy,
            state_values,
            gamma=gamma,
            convergence_threshold=convergence_threshold,
            max_iters=max_eval_iters,
        )
        max_value_change = max(
            abs(next_values[state] - state_values[state]) for state in transition_model
        )
        state_values = next_values

        q_table = compute_q_table(transition_model, state_values, gamma)
        next_policy, _ = greedy_update(q_table, previous_policy=policy)

        if next_policy == policy and max_value_change < convergence_threshold:
            logger.info(
                "Policy converged after %d iterations (delta=%.6f)",
                iteration + 1,
                max_value_change,
            )
            return policy, state_values

        policy = next_policy

    logger.warning("Policy did not converge within %d iterations", max_policy_iters)
    return policy, state_values
