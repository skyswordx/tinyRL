import logging
import time
from typing import Any

import gymnasium as gym
import mujoco

from core.contracts import ActionPolicy, MuJoCoEnvProtocol

logger = logging.getLogger(__name__)


def _get_mujoco_handles(env: gym.Env[Any, Any]) -> tuple[mujoco.MjModel, mujoco.MjData]:
    raw_env = env.unwrapped
    if isinstance(raw_env, MuJoCoEnvProtocol):
        return raw_env.model, raw_env.data
    raise TypeError(f"{type(raw_env).__name__} does not satisfy MuJoCoEnvProtocol (model/data)")


def run_mujoco_web_viewer(
    env: gym.Env[Any, Any],
    policy: ActionPolicy,
    *,
    title: str = "RL Policy Live Viewer",
    port: int = 8080,
    step_interval_sec: float | None = None,
) -> None:
    from mujoco.studio import app as studio_app
    from mujoco.studio import launch_web, viewer_protocol

    mj_model, mj_data = _get_mujoco_handles(env)
    interval_sec = (
        step_interval_sec if step_interval_sec is not None else float(getattr(env.unwrapped, "dt", 0.05))
    )
    config = viewer_protocol.ViewerConfig(
        title=title,
        http_port=port,
        open_browser=False,
    )
    logger.info("MuJoCo Studio WebViewer running at http://localhost:%d (dt=%.3fs)", port, interval_sec)

    try:
        with launch_web.launch(config, plugins=[studio_app.App()]) as handle:
            episode_idx = 0
            while handle.is_running():
                observation, _ = env.reset(seed=episode_idx)
                handle.sync(mj_model, mj_data)
                episode_score = 0.0
                step_count = 0

                while handle.is_running():
                    step_start = time.perf_counter()
                    action = policy.select_action(observation)
                    observation, reward, terminated, truncated, _ = env.step(action)
                    episode_score += float(reward)
                    step_count += 1

                    handle.sync(mj_model, mj_data)

                    sleep_sec = interval_sec - (time.perf_counter() - step_start)
                    if sleep_sec > 0:
                        time.sleep(sleep_sec)

                    if terminated or truncated:
                        break

                logger.info("Episode %d finished | steps=%d | score=%.2f", episode_idx, step_count, episode_score)
                episode_idx += 1
    finally:
        env.close()
