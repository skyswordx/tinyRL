from typing import Any

import gymnasium as gym
from gymnasium import spaces

from core.contracts import (
    Transition,
    TabularAction,
    TabularState,
    TabularTransitionModel,
)


def build_gridworld_transitions() -> TabularTransitionModel:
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


class GridWorldEnv(gym.Env[int, int]):
    def __init__(self, start_state: TabularState = "s1", max_episode_steps: int = 50) -> None:
        super().__init__()
        self._transition_model = build_gridworld_transitions()
        self._states: tuple[TabularState, ...] = tuple(self._transition_model.keys())
        self._actions: tuple[TabularAction, ...] = tuple(self._transition_model[self._states[0]].keys())
        self._start_state = start_state
        self._max_episode_steps = max_episode_steps
        self._current_state: TabularState = start_state
        self._step_count = 0
        self.observation_space = spaces.Discrete(len(self._states))
        self.action_space = spaces.Discrete(len(self._actions))

    def get_tabular_model(self) -> TabularTransitionModel:
        return self._transition_model

    def encode_state(self, observation: Any) -> TabularState:
        return self._states[int(observation)]

    def decode_action(self, action: TabularAction) -> int:
        return self._actions.index(action)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        super().reset(seed=seed)
        if options is not None and "start_state" in options:
            raw_start = options["start_state"]
            self._current_state = self._states[raw_start] if isinstance(raw_start, int) else raw_start
        else:
            self._current_state = self._start_state
        self._step_count = 0
        return self._states.index(self._current_state), {"state": self._current_state}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        action_name = self._actions[int(action)]
        transition = self._transition_model[self._current_state][action_name]
        self._current_state = transition.next_state
        self._step_count += 1
        truncated = self._step_count >= self._max_episode_steps
        return (
            self._states.index(self._current_state),
            transition.reward,
            False,
            truncated,
            {"state": self._current_state},
        )
