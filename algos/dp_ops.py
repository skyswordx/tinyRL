import math

from core.contracts import (
    TabularPolicy,
    TabularQTable,
    TabularTransitionModel,
    TabularValueTable,
)


def compute_q_table(
    transition_model: TabularTransitionModel,
    state_values: TabularValueTable,
    gamma: float = 0.9,
) -> TabularQTable:
    q_table: TabularQTable = {}
    for state, action_transitions in transition_model.items():
        q_table[state] = {}
        for action, transition in action_transitions.items():
            q_table[state][action] = transition.reward + gamma * state_values[transition.next_state]
    return q_table


def greedy_update(
    q_table: TabularQTable,
    previous_policy: TabularPolicy | None = None,
) -> tuple[TabularPolicy, TabularValueTable]:
    policy: TabularPolicy = {}
    next_values: TabularValueTable = {}
    for state, action_values in q_table.items():
        best_action = max(action_values, key=lambda action: action_values[action])
        best_value = action_values[best_action]
        if previous_policy is not None and state in previous_policy:
            prev_action = previous_policy[state]
            if prev_action in action_values and math.isclose(
                action_values[prev_action], best_value, abs_tol=1e-12
            ):
                best_action = prev_action
        policy[state] = best_action
        next_values[state] = best_value
    return policy, next_values


def evaluate_policy(
    transition_model: TabularTransitionModel,
    policy: TabularPolicy,
    state_values: TabularValueTable,
    gamma: float = 0.9,
    convergence_threshold: float = 1e-4,
    max_iters: int = 500,
) -> TabularValueTable:
    current_values = dict(state_values)
    for _ in range(max_iters):
        next_values: TabularValueTable = {}
        for state in transition_model:
            selected_action = policy[state]
            transition = transition_model[state][selected_action]
            next_values[state] = transition.reward + gamma * current_values[transition.next_state]

        max_value_change = max(abs(next_values[state] - current_values[state]) for state in transition_model)
        current_values = next_values
        if max_value_change < convergence_threshold:
            return current_values
    return current_values
