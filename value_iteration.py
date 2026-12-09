# %%

import logging

from gridworld import (
    Model,
    Policy,
    QTable,
    ValueTable,
    build_gridworld_model,
    setup_logging,
)

logger = logging.getLogger(__name__)


def backup_compute_q_table(
    model: Model,
    v_k: ValueTable,
    gamma: float = 0.9,
) -> QTable:
    q_table: QTable = {}
    for state, state_row in model.items():
        q_table[state] = {}
        for action, trans in state_row.items():
            q_table[state][action] = trans.reward + gamma * v_k[trans.next_state]
    return q_table


def greedy_update(q_table: QTable) -> tuple[Policy, ValueTable]:
    policy: Policy = {}
    v_next: ValueTable = {}
    for state, q_row in q_table.items():
        best_action = max(q_row, key=lambda a: q_row[a])
        policy[state] = best_action
        v_next[state] = q_row[best_action]
    return policy, v_next


def value_iteration(
    model: Model,
    gamma: float = 0.9,
    theta: float = 1e-4,
    max_iters: int = 1000,
) -> tuple[Policy, ValueTable]:
    v_k: ValueTable = {state: 0.0 for state in model}
    policy: Policy = {}

    for k in range(max_iters):
        q_table = backup_compute_q_table(model, v_k, gamma)
        policy, v_next = greedy_update(q_table)

        delta = max(abs(v_next[state] - v_k[state]) for state in model)
        v_k = v_next

        if k < 5:
            rounded = {s: round(val, 2) for s, val in v_next.items()}
            logger.info("k=%d -> v_%d=%s | policy=%s | delta=%.4f", k, k + 1, rounded, policy, delta)

        if delta < theta:
            logger.info("Converged after %d iterations, delta: %.6f < %g", k + 1, delta, theta)
            break

    return policy, v_k


def main() -> None:
    setup_logging()
    model = build_gridworld_model()

    policy, v_star = value_iteration(model, gamma=0.9, theta=1e-4, max_iters=1000)
    logger.info("Final policy: %s", policy)
    logger.info("Final value function: %s", {s: round(val, 2) for s, val in v_star.items()})

    assert policy == {"s1": "a3", "s2": "a3", "s3": "a2", "s4": "a5"}
    assert round(v_star["s1"], 1) == 9.0
    assert round(v_star["s4"], 1) == 10.0


if __name__ == "__main__":
    main()

# %%
