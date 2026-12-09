from dataclasses import dataclass
import logging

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


def setup_logging(level: int = logging.INFO) -> None:
    """配置入口脚本的日志格式（仅由各脚本 main() 显式调用）。"""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def build_gridworld_model() -> Model:
    """构建《强化学习的数学原理》图 4.2（表 4.1）的 2x2 确定性网格环境模型。"""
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
