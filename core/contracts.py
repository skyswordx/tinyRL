from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

type State = str
type Action = str
type ValueTable = dict[State, float]
type QTable = dict[State, dict[Action, float]]
type Policy = dict[State, Action]
type TransitionModel = dict[State, dict[Action, Transition]]


@dataclass(frozen=True)
class Transition:
    reward: float
    next_state: State


@runtime_checkable
class TabularMDPProtocol(Protocol):
    def get_tabular_model(self) -> TransitionModel: ...

    def encode_state(self, observation: Any) -> State: ...

    def decode_action(self, action: Action) -> Any: ...


@runtime_checkable
class MuJoCoEnvProtocol(Protocol):
    @property
    def model(self) -> Any: ...

    @property
    def data(self) -> Any: ...


@runtime_checkable
class ActionPolicy(Protocol):
    def select_action(self, observation: Any) -> Any: ...


class TabularPolicyAdapter:
    def __init__(self, policy: Policy, mdp: TabularMDPProtocol) -> None:
        self._policy = policy
        self._mdp = mdp

    def select_action(self, observation: Any) -> Any:
        state = self._mdp.encode_state(observation)
        action = self._policy[state]
        return self._mdp.decode_action(action)
