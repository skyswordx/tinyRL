from dataclasses import dataclass
import logging
import math
import time
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from core.contracts import (
    ContinuousAction,
    ContinuousObservation,
    Transition,
    TabularAction,
    TabularState,
    TabularTransitionModel,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PendulumConfig:
    num_angle_bins: int = 61
    num_velocity_bins: int = 51
    max_grid_velocity: float = 8.0
    max_torque: float = 6.5
    discrete_torques: tuple[tuple[TabularAction, float], ...] = (
        ("u-", -6.0),
        ("u0", 0.0),
        ("u+", 6.0),
    )
    sim_timestep_sec: float = 0.005
    control_substeps: int = 20
    max_episode_steps: int = 80


def wrap_angle_to_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def build_pendulum_spec(config: PendulumConfig) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    spec.modelname = "pendulum_swingup"

    spec.option.timestep = config.sim_timestep_sec
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    spec.worldbody.add_light(pos=[0.0, -2.5, 3.0], dir=[0.0, 0.6, -0.8])
    spec.worldbody.add_camera(
        name="front",
        pos=[0.0, -3.2, 1.3],
        xyaxes=[1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3.0, 3.0, 0.1],
        rgba=[0.16, 0.18, 0.22, 1.0],
    )
    spec.worldbody.add_geom(
        name="stand",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=[0.0, 0.15, 0.65],
        size=[0.05, 0.65, 0.0],
        rgba=[0.45, 0.48, 0.54, 1.0],
        contype=0,
        conaffinity=0,
    )
    spec.worldbody.add_geom(
        name="upright_target_marker",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, 2.3],
        size=[0.06, 0.0, 0.0],
        rgba=[0.2, 0.85, 0.4, 0.45],
        contype=0,
        conaffinity=0,
    )

    pole = spec.worldbody.add_body(name="pole", pos=[0.0, 0.0, 1.3])
    pole.add_joint(
        name="hinge",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=[0.0, 1.0, 0.0],
        damping=[0.05, 0.05, 0.05],
    )
    pole.add_geom(
        name="rod",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        size=[0.03, 0.0, 0.0],
        rgba=[0.85, 0.55, 0.2, 1.0],
        mass=0.05,
        contype=0,
        conaffinity=0,
    )
    pole.add_geom(
        name="bob",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=[0.0, 0.0, 1.0],
        size=[0.09, 0.0, 0.0],
        rgba=[0.2, 0.55, 0.98, 1.0],
        mass=1.0,
        contype=0,
        conaffinity=0,
    )

    motor = spec.add_actuator(
        name="torque",
        target="hinge",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
    )
    motor.set_to_motor()
    motor.ctrllimited = True
    motor.ctrlrange = [-config.max_torque, config.max_torque]
    return spec


class PendulumEnv(gym.Env[ContinuousObservation, ContinuousAction]):
    def __init__(self, config: PendulumConfig | None = None) -> None:
        super().__init__()
        self._config = config or PendulumConfig()
        self._angle_grid = np.linspace(-math.pi, math.pi, self._config.num_angle_bins, endpoint=False)
        self._velocity_grid = np.linspace(
            -self._config.max_grid_velocity,
            self._config.max_grid_velocity,
            self._config.num_velocity_bins,
        )
        self._torque_by_action: dict[TabularAction, float] = dict(self._config.discrete_torques)
        self._model: mujoco.MjModel = build_pendulum_spec(self._config).compile()
        self._data: mujoco.MjData = mujoco.MjData(self._model)
        self._step_count = 0
        self._cached_transition_model: TabularTransitionModel | None = None

        self.observation_space = spaces.Box(
            low=np.array([-math.pi, -np.inf], dtype=np.float32),
            high=np.array([math.pi, np.inf], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-self._config.max_torque], dtype=np.float32),
            high=np.array([self._config.max_torque], dtype=np.float32),
            dtype=np.float32,
        )

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        return self._data

    @property
    def dt(self) -> float:
        return self._config.sim_timestep_sec * self._config.control_substeps

    def encode_state(self, observation: Any) -> TabularState:
        wrapped_angle = wrap_angle_to_pi(float(observation[0]))
        angular_vel = float(observation[1])
        circular_angle_diffs = np.abs(
            np.arctan2(
                np.sin(self._angle_grid - wrapped_angle),
                np.cos(self._angle_grid - wrapped_angle),
            )
        )
        angle_idx = int(np.argmin(circular_angle_diffs))
        clipped_vel = np.clip(
            angular_vel,
            -self._config.max_grid_velocity,
            self._config.max_grid_velocity,
        )
        vel_idx = int(np.argmin(np.abs(self._velocity_grid - clipped_vel)))
        return f"{angle_idx},{vel_idx}"

    def decode_action(self, action: TabularAction) -> np.ndarray:
        return np.array([self._torque_by_action[action]], dtype=np.float32)

    def get_tabular_model(self) -> TabularTransitionModel:
        if self._cached_transition_model is not None:
            return self._cached_transition_model

        sweep_data = mujoco.MjData(self._model)
        transition_model: TabularTransitionModel = {}
        start_time = time.perf_counter()

        for angle_idx, angle in enumerate(self._angle_grid):
            for vel_idx, angular_vel in enumerate(self._velocity_grid):
                state: TabularState = f"{angle_idx},{vel_idx}"
                transition_model[state] = {}
                for action, torque in self._torque_by_action.items():
                    mujoco.mj_resetData(self._model, sweep_data)
                    sweep_data.joint("hinge").qpos[0] = float(angle)
                    sweep_data.joint("hinge").qvel[0] = float(angular_vel)
                    sweep_data.actuator("torque").ctrl[0] = torque
                    mujoco.mj_step(self._model, sweep_data, nstep=self._config.control_substeps)

                    next_angle = wrap_angle_to_pi(float(sweep_data.joint("hinge").qpos[0]))
                    next_vel = float(sweep_data.joint("hinge").qvel[0])
                    next_state = self.encode_state((next_angle, next_vel))
                    reward = self._compute_reward(next_angle, next_vel, torque)
                    transition_model[state][action] = Transition(reward=reward, next_state=next_state)

        logger.info(
            "Swept PendulumEnv transition model: %d states x %d actions in %.2fs",
            len(transition_model),
            len(self._torque_by_action),
            time.perf_counter() - start_time,
        )
        self._cached_transition_model = transition_model
        return transition_model

    @staticmethod
    def _compute_reward(angle: float, angular_vel: float, torque: float) -> float:
        reward = math.cos(angle) - 0.02 * angular_vel**2 - 0.0001 * torque**2
        if abs(angle) < 0.25 and abs(angular_vel) < 1.2:
            reward += 5.0
        return reward

    def _read_observation(self) -> np.ndarray:
        angle = wrap_angle_to_pi(float(self._data.joint("hinge").qpos[0]))
        angular_vel = float(self._data.joint("hinge").qvel[0])
        return np.array([angle, angular_vel], dtype=np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self._model, self._data)
        initial_offset = float(self.np_random.uniform(-0.15, 0.15))
        self._data.joint("hinge").qpos[0] = math.pi + initial_offset
        self._data.joint("hinge").qvel[0] = 0.0
        mujoco.mj_forward(self._model, self._data)
        self._step_count = 0
        return self._read_observation(), {}

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        limit = self._config.max_torque
        torque = float(np.clip(np.asarray(action).reshape(-1)[0], -limit, limit))
        self._data.actuator("torque").ctrl[0] = torque
        mujoco.mj_step(self._model, self._data, nstep=self._config.control_substeps)

        self._step_count += 1
        observation = self._read_observation()
        reward = self._compute_reward(float(observation[0]), float(observation[1]), torque)
        truncated = self._step_count >= self._config.max_episode_steps
        return observation, reward, False, truncated, {}


class DiscretizePendulumWrapper(gym.Wrapper[int, int, np.ndarray, np.ndarray]):
    def __init__(self, env: PendulumEnv) -> None:
        super().__init__(env)
        self._pendulum = env
        config = env._config
        self._num_vel_bins = config.num_velocity_bins
        self._torques = [torque for _, torque in config.discrete_torques]
        self.observation_space = spaces.Discrete(config.num_angle_bins * config.num_velocity_bins)
        self.action_space = spaces.Discrete(len(self._torques))

    def _to_discrete_state(self, observation: np.ndarray) -> int:
        angle_idx, vel_idx = map(int, self._pendulum.encode_state(observation).split(","))
        return angle_idx * self._num_vel_bins + vel_idx

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        observation, info = self._pendulum.reset(seed=seed, options=options)
        if options is not None and "start_state" in options:
            state_idx = int(options["start_state"])
            angle_idx, vel_idx = divmod(state_idx, self._num_vel_bins)
            self._pendulum.data.joint("hinge").qpos[0] = float(self._pendulum._angle_grid[angle_idx])
            self._pendulum.data.joint("hinge").qvel[0] = float(self._pendulum._velocity_grid[vel_idx])
            mujoco.mj_forward(self._pendulum.model, self._pendulum.data)
            observation = self._pendulum._read_observation()
        return self._to_discrete_state(observation), info

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        torque_action = np.array([self._torques[int(action)]], dtype=np.float32)
        observation, reward, terminated, truncated, info = self._pendulum.step(torque_action)
        return self._to_discrete_state(observation), float(reward), terminated, truncated, info
