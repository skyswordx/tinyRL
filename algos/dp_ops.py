import math

from core.contracts import Policy, QTable, TransitionModel, ValueTable


def compute_q_table(
    transition_model: TransitionModel,
    state_values: ValueTable,
    gamma: float = 0.9,
) -> QTable:
    q_table: QTable = {}
    for state, action_transitions in transition_model.items():
        q_table[state] = {}
        for action, transition in action_transitions.items():
            q_table[state][action] = transition.reward + gamma * state_values[transition.next_state]
    return q_table


def greedy_update(
    q_table: QTable,
    previous_policy: Policy | None = None,
) -> tuple[Policy, ValueTable]:
    policy: Policy = {}
    next_values: ValueTable = {}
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
