from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

type TabularState = str
type TabularAction = str
type TabularValueTable = dict[TabularState, float]
type TabularQTable = dict[TabularState, dict[TabularAction, float]]
type TabularPolicy = dict[TabularState, TabularAction]
type TabularTransitionModel = dict[TabularState, dict[TabularAction, Transition]]

type DeterministicPolicy = npt.NDArray[np.int64]
type StochasticPolicy = npt.NDArray[np.float64]
type DiscreteValueTable = npt.NDArray[np.float64]
type DiscreteQTable = npt.NDArray[np.float64]
type ContinuousObservation = npt.NDArray[np.float32]
type ContinuousAction = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Transition:
    reward: float
    next_state: TabularState


@dataclass(frozen=True)
class TrajectoryStep:
    state: int
    action: int
    reward: float


type Trajectory = list[TrajectoryStep]


@dataclass(frozen=True)
class SampleStep:
    state: int | ContinuousObservation
    action: int | ContinuousAction
    reward: float
    next_state: int | ContinuousObservation
    terminated: bool


@dataclass(frozen=True)
class TrainingBatch:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    terminateds: np.ndarray


@runtime_checkable
class ReplayBufferProtocol(Protocol):
    def push(self, step: SampleStep) -> None: ...

    def sample(self, batch_size: int) -> TrainingBatch: ...

    def __len__(self) -> int: ...


@runtime_checkable
class TabularMDPProtocol(Protocol):
    def get_tabular_model(self) -> TabularTransitionModel: ...

    def encode_state(self, observation: Any) -> TabularState: ...

    def decode_action(self, action: TabularAction) -> Any: ...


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
    def __init__(self, policy: TabularPolicy, mdp: TabularMDPProtocol) -> None:
        self._policy = policy
        self._mdp = mdp

    def select_action(self, observation: Any) -> Any:
        state = self._mdp.encode_state(observation)
        action = self._policy[state]
        return self._mdp.decode_action(action)


class DeterministicPolicyAdapter:
    def __init__(self, policy: DeterministicPolicy) -> None:
        self._policy = policy

    def select_action(self, observation: Any) -> int:
        return int(self._policy[int(observation)])


class StochasticPolicyAdapter:
    def __init__(
        self,
        policy_probs: StochasticPolicy,
        *,
        deterministic: bool = False,
        seed: int = 0,
    ) -> None:
        self._policy_probs = policy_probs
        self._deterministic = deterministic
        self._rng = np.random.default_rng(seed)

    def select_action(self, observation: Any) -> int:
        probs = self._policy_probs[int(observation)]
        if self._deterministic:
            return int(np.argmax(probs))
        return int(self._rng.choice(len(probs), p=probs))
