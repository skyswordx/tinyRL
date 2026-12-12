from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from core.contracts import ContinuousAction, ContinuousObservation


@dataclass(frozen=True)
class FrankaReachConfig:
    scene_xml: Path = Path("assets/franka_emika_panda/scene.xml")
    control_substeps: int = 20
    max_delta_rad: float = 0.05
    max_episode_steps: int = 120
    reach_tolerance_m: float = 0.04


def build_franka_reach_model(config: FrankaReachConfig) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(config.scene_xml))
    target_body = spec.worldbody.add_body(name="target_marker", pos=[0.5, 0.0, 0.4], mocap=True)
    target_body.add_geom(
        name="target_sphere",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.035, 0.0, 0.0],
        rgba=[0.18, 0.85, 0.42, 0.75],
        contype=0,
        conaffinity=0,
    )
    return spec.compile()


class FrankaReachEnv(gym.Env[ContinuousObservation, ContinuousAction]):
    def __init__(self, config: FrankaReachConfig | None = None) -> None:
        super().__init__()
        self._config = config or FrankaReachConfig()
        self._model = build_franka_reach_model(self._config)
        self._data = mujoco.MjData(self._model)
        self._arm_joints = tuple(f"joint{idx}" for idx in range(1, 8))
        self._arm_actuators = tuple(f"actuator{idx}" for idx in range(1, 8))
        self._target_pos = np.array([0.5, 0.0, 0.4], dtype=np.float64)
        self._step_count = 0

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(20,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(7,),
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
        return float(self._model.opt.timestep) * self._config.control_substeps

    def _read_observation(self) -> np.ndarray:
        qpos = np.array([float(self._data.joint(name).qpos[0]) for name in self._arm_joints], dtype=np.float32)
        qvel = np.array([float(self._data.joint(name).qvel[0]) for name in self._arm_joints], dtype=np.float32)
        hand_pos = self._data.body("hand").xpos.astype(np.float32)
        return np.concatenate([qpos, qvel, hand_pos, self._target_pos.astype(np.float32)])

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self._model, self._data, self._model.key("home").id)
        self._target_pos = np.array(
            [
                float(self.np_random.uniform(0.35, 0.62)),
                float(self.np_random.uniform(-0.25, 0.25)),
                float(self.np_random.uniform(0.28, 0.58)),
            ],
            dtype=np.float64,
        )
        mocap_id = self._model.body("target_marker").mocapid[0]
        self._data.mocap_pos[mocap_id] = self._target_pos
        self._data.actuator("actuator8").ctrl[0] = 255.0
        mujoco.mj_forward(self._model, self._data)
        self._step_count = 0
        return self._read_observation(), {}

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        clipped = np.clip(np.asarray(action, dtype=np.float64).reshape(7), -1.0, 1.0)
        for idx, act_name in enumerate(self._arm_actuators):
            act = self._model.actuator(act_name)
            low, high = float(act.ctrlrange[0]), float(act.ctrlrange[1])
            target = float(self._data.actuator(act_name).ctrl[0]) + clipped[idx] * self._config.max_delta_rad
            self._data.actuator(act_name).ctrl[0] = float(np.clip(target, low, high))

        mujoco.mj_step(self._model, self._data, nstep=self._config.control_substeps)
        self._step_count += 1

        hand_pos = self._data.body("hand").xpos
        distance = float(np.linalg.norm(hand_pos - self._target_pos))
        reward = -distance + (1.0 if distance < self._config.reach_tolerance_m else 0.0)
        truncated = self._step_count >= self._config.max_episode_steps
        return self._read_observation(), reward, False, truncated, {"distance": distance}


class FrankaJacobianReachPolicy:
    def __init__(self, env: FrankaReachEnv, gain: float = 3.0, damping: float = 0.05) -> None:
        self._env = env
        self._gain = gain
        self._damping = damping
        self._jacp = np.zeros((3, env.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, env.model.nv), dtype=np.float64)

    def select_action(self, observation: ContinuousObservation) -> ContinuousAction:
        hand_pos = observation[14:17].astype(np.float64)
        target_pos = observation[17:20].astype(np.float64)
        error = target_pos - hand_pos

        hand_id = self._env.model.body("hand").id
        mujoco.mj_jacBody(self._env.model, self._env.data, self._jacp, self._jacr, hand_id)
        jac = self._jacp[:, :7]
        jjt = jac @ jac.T + (self._damping**2) * np.eye(3)
        delta_q = jac.T @ np.linalg.solve(jjt, self._gain * error)
        normalized = np.clip(delta_q / self._env._config.max_delta_rad, -1.0, 1.0)
        return normalized.astype(np.float32)
