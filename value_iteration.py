# %%

from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

type State = str
type Action = str
type ValueTable = dict[State, float]
type QTable = dict[State, dict[Action, float]]
type Policy = dict[State, Action]
type Model = dict[State, dict[Action, Transition]]

@dataclass(frozen=True)
class Transition:
    reward: float
    next_state: State


def build_gridworld_model() -> Model:
    return {
        "s1": {
            "a1": Transition(-1.0, "s1"),
            "a2": Transition(-1.0, "s2"),
            "a3": Transition(0.0, "s3"),
            "a4": Transition(-1.0, "s1"),
            "a5": Transition(0.0, "s1"),
        },
        "s2": {
            "a1": Transition(-1.0, "s2"),
            "a2": Transition(-1.0, "s2"),
            "a3": Transition(1.0, "s4"),
            "a4": Transition(0.0, "s1"),
            "a5": Transition(-1.0, "s2"),
        },
        "s3": {
            "a1": Transition(0.0, "s1"),
            "a2": Transition(1.0, "s4"),
            "a3": Transition(-1.0, "s3"),
            "a4": Transition(-1.0, "s3"),
            "a5": Transition(0.0, "s3"),
        },
        "s4": {
            "a1": Transition(-1.0, "s2"),
            "a2": Transition(-1.0, "s4"),
            "a3": Transition(-1.0, "s4"),
            "a4": Transition(0.0, "s3"),
            "a5": Transition(1.0, "s4"),
        },
    }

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


        rounded = {s: round(val, 2) for s, val in v_next.items()} 
        logger.info("k=%d -> v_%d=%s | policy=%s | delta=%.4f", k, k + 1, rounded, policy, delta)

        if delta < theta:
            logger.info("Converged after %d iterations, delta: %.6f < %f", k + 1, delta, theta)
            break

    return policy, v_k

def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        )
    

    model = build_gridworld_model()

    policy, v_start = value_iteration(model, gamma=0.9, theta=1e-4, max_iters=1000)
    logger.info("Final policy: %s", policy)
    logger.info("Final value function: %s", {s: round(val, 2) for s, val in v_start.items()})

if __name__ == "__main__":
    main()

# %%
