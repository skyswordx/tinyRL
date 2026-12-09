# tinyRL

强化学习手写实践仓库（对照《强化学习的数学原理》），采用轻量六边形架构：核心算法与任务环境面向标准 `gymnasium.Env`，物理渲染与 3D 可视化通过外围 MuJoCo 适配器接入。

## 目录职责

```text
tinyRL/
├── core/           # 领域契约：核心数据结构、能力协议、策略推理包装（零任务/仿真依赖）
├── envs/           # 任务环境：遵循 gymnasium.Env (reset/step)，只管世界规则与即时奖励
├── algos/          # 纯算法区：只管怎么学习/求解 V、Q、策略，完全不知道 MuJoCo 存在
├── simulators/     # 外围适配器：把任意 MuJoCo 环境 + 任意策略推到浏览器 3D 实时运行
├── configs/        # YAML 实验档案与控制变量消融配置（单实验 + sweeps/）
├── launch/         # 统一 YAML 实验执行器（registry.py / run.py）
└── tests/          # 自动化验收（含 gymnasium check_env 与闭环任务测试）
```

### 依赖方向

- `envs/`、`algos/` 只依赖 `core/` 和标准 `gymnasium`；
- `algos/` **绝不** `import mujoco` 或 `simulators/`；
- `simulators/` 面向 `core/` 协议与标准 `gymnasium.Env`，不绑定具体算法或具体任务。

## 后续演进路线

| 阶段               | 算法范式                                        | 核心数据结构                                                 | 环境接口                                                                        | 代码加在哪里                                                                         |
| :----------------- | :---------------------------------------------- | :----------------------------------------------------------- | :------------------------------------------------------------------------------ | :----------------------------------------------------------------------------------- |
| **Ch 4**     | Model-based DP（值迭代 / 策略迭代）             | Python 字典（`TransitionModel` / `QTable` / `Policy`） | `TabularMDPProtocol`（已知转移表）                                            | `algos/value_iteration.py`、`algos/policy_iteration.py`                          |
| **Ch 5–7**  | Model-free 表格（MC / TD / SARSA / Q-learning） | **NumPy 矩阵** `np.zeros((n_s, n_a))`                | 标准 `gym.Env`（`reset` / `step`），连续环境用 `gym.Wrapper` 离散化     | 新建 `algos/q_learning.py` + `core/contracts.py` 新增 `NumpyQPolicyAdapter`    |
| **Ch 8–10** | Model-free 深度/连续（DQN / PPO / SAC）         | **PyTorch `torch.Tensor` + `nn.Module`**           | 标准 `gym.Env`（直接用 `gym.make("InvertedPendulum-v5")` / `Reacher-v5`） | 新建 `algos/ppo.py` 训练存权重 + `core/contracts.py` 新增 `TorchPolicyAdapter` |

### 数据边界铁律

- **`torch.Tensor` 绝不跨出 `algos/` 和策略包装层**；
- 模块之间流通的通用数据格式永远是 Python 原生类型或 `np.ndarray`（与 `gymnasium` 生态 100% 互通）；
- 无论算法内部从字典演进到 NumPy 还是 PyTorch，`simulators/mujoco_web.py` 均**零改动复用**。

## 常用命令

```bash
# 跑自动化测试（屏蔽系统 ROS 2 的 pytest 插件自动加载）
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/pytest -v

# 按 YAML 一键运行单个实验
.venv/bin/python -m launch.run configs/gridworld_vi.yaml
.venv/bin/python -m launch.run configs/pendulum_vi.yaml
.venv/bin/python -m launch.run configs/pendulum_pi.yaml
.venv/bin/python -m launch.run configs/pendulum_mc_basic.yaml

# 按 YAML 一键跑控制变量消融实验（Sweep）
.venv/bin/python -m launch.run configs/sweeps/pendulum_dp_eval_budget.yaml
.venv/bin/python -m launch.run configs/sweeps/pendulum_mc_episode_length.yaml

# 任意实验加 --web 直接在 MuJoCo Studio 浏览器 3D 实时看 (http://localhost:8080)
.venv/bin/python -m launch.run configs/pendulum_mc_basic.yaml --web --port 8080
```
