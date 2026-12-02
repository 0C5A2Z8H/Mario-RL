# HW4: 深度强化学习玩转超级马里奥（Super Mario Bros RL）工程实施方案

> **文档定位**：本文件为面向自动化编程代理（Codex）与开发者可直接执行的工程规格书。项目面向《具身智能》课程作业四（强化学习实现控制或操作任务），围绕 **Super Mario Bros** 从零使用**纯 PyTorch 模块化手写**完成**值函数演进线（Vanilla DQN → Double DQN → Rainbow-lite DQN）**、**策略梯度演进线（A2C → PPO）**、**内在好奇心探索（PPO + ICM 稀疏与纯零外在奖励）**以及**多关视觉泛化（8 关联合训练 + 4 关 Zero-Shot 迁移，NatureCNN vs IMPALA-ResNet 骨干消融）**，并自动产出论文级统计图表、视觉可解释性分析（Grad-CAM 与价值时间轴）、高清 HUD 对比视频、轻量 Gradio Web 演示与代码-公式映射文档，直接服务于满分课程报告与个人 GitHub 开源交付。

---

## 已确认的实施口径（2026-12-02）

- **核心工程原则**：严禁调用 `stable-baselines3`、`rllib`、`tianshou` 等高层黑盒 RL 库。所有环境封装、多进程并行采样器、Replay/Rollout Buffer、GAE、SumTree PER、DQN/DDQN/Dueling/N-step、A2C、PPO、ICM、Grad-CAM 均使用原生 PyTorch + NumPy 模块化实现；核心算法函数保持高内聚（单函数 30–80 行，配清晰数学公式注释），便于课程报告第 2 部分逐块截图剖析。
- **首轮执行停靠红线（Mandatory Stop Gate）**：本轮 Codex 仅执行 **Phase 0（新建独立 Conda 环境 `rl-mario` + 初始化独立 Git 仓库 + 环境与并行吞吐实测探针）** 与 **Phase 1（完成全部模块化业务代码、YAML 配置、全套 `pytest` 单元测试及所有算法/绘图/录屏/Gradio 管线的微型端到端冒烟验证）**。Phase 0–1 验收通过并提交汇报后**必须停止，等待人工检视代码结构与实测吞吐后再放行 Phase 2–7 正式长训**。
- **独立环境与仓库**：新建 Conda 环境 `/data/miniconda3/envs/rl-mario`（Python 3.11 + `torch==2.10.0+cu130` + `numpy==1.26.4` `<2.0` + `gym==0.26.2` + `nes-py==8.2.1` + `gym-super-mario-bros==7.4.0`）；在本目录初始化独立 Git 仓库（`git init -b main` + MIT License + 严格 `.gitignore`，仅做本地语义化提交，绝不自动 push）。
- **算力与资源配额**：以当前训练任务为重，但 RL 单实验显存仅约 `1.5–3 GB`（峰值控制在 `≤ 8 GB`），**无需停止宿主机现有 vLLM/其他 GPU 服务**。On-Policy 默认使用 **32 路并行环境**（48 核中保留余量给系统主控）；Off-Policy 单任务使用 **8–12 路并行环境**（`200k` uint8 Replay Buffer 驻内存），长训阶段允许 **2 个种子并行执行**。所有子进程强制 `spawn` 启动、屏蔽 worker CUDA、设置 `OMP_NUM_THREADS=1` 与 `cv2.setNumThreads(1)`。
- **算法全家桶与骨干配置**：
  - `World 1-1` 全部公平对照统一采用 **`NatureCNN`** 骨干与 **`SIMPLE_MOVEMENT`（7 动作）**；
  - 多关泛化主力采用 **`IMPALA-ResNet`** 骨干，并在同一 8+4 多关设定下做 **`NatureCNN` vs `IMPALA-ResNet`** 架构消融。
- **关卡范围与多关划分**：
  - 单关主基准：`SuperMarioBros-1-1-v0`；
  - 多关训练集（8 关）：`1-1, 1-2, 1-3, 1-4, 2-1, 3-1, 4-1, 5-1`（完整覆盖 World 1 地面/地下/高空/城堡四大画风 + 跨世界夜晚/敌人机制，显式避开水下关 `2-2, 7-2` 与无限迷宫循环城堡 `4-4, 7-4, 8-4`）；
  - 多关 Zero-Shot 未见测试集（4 关）：`2-3, 2-4, 6-1, 8-1`。
- **防背板协议与客观双口径指标**：训练默认开启 `RandomNoopReset(max_noop=30)`；所有实验统一在三档压力下评测（`Deterministic` / `Standard No-op 0-30` / `Sticky Actions p=0.15`），并强制汇报客观任务指标（`Flag Clear Rate %`、`Max X Position`、`Stage Progress %`、`Unshaped Raw Return`、`Cleared Steps`、`Score`），杜绝仅凭自定义塑形奖励自夸。
- **统计严谨度（论文级）**：`1-1` 主对照 4 强（`Double DQN` / `Rainbow-lite DQN` / `A2C` / `PPO`）全部跑 **`5M env steps × 3 seeds (42, 123, 2026)`**；全部诊断消融（`Vanilla DQN` / `Raw Reward` / `Fixed-Start` / `PPO Sparse` / `PPO+ICM Sparse` / `PPO+ICM Pure Curiosity`）跑 **`5M` 步**（Pure Curiosity 给到 **`8M` 步**）**× 2 seeds**；多关泛化对照（`IMPALA-ResNet` vs `NatureCNN`）各跑 **`20M env steps`**。
- **Pure Curiosity 零泄漏铁律**：`PPO+ICM (Pure Curiosity)` 模式下，环境每步返回的外在奖励必须**严格恒为 `0.0`**（含死亡与卡死截断，均不得注入任何非零外在惩罚），全部优化信号仅来自 ICM 内在好奇心预测误差，忠实复现 Pathak et al. (ICML 2017)。
- **报告资产与演示交付**：自动产出 9 张 300 DPI PNG 报告配图（`report/figures/`）、无头渲染高清 HUD/同屏对比 MP4 视频（`outputs/videos/`）与 Git 可追踪轻量 GIF（`report/gifs/`，单文件 `< 5 MB`）、`outputs/FINAL_METRICS_REPORT.md`、`outputs/CODE_ALGORITHM_MAP.md`、`outputs/benchmark_summary.json`、双语 `README.md` 及轻量 **Gradio Web 交互演示**（`src/demo/web_demo.py`）。

---

## 评分标准与本方案精准映射表

| 作业评分项 | 权重 | 本工程对应的核心交付物与提分设计 |
| :--- | :---: | :--- |
| **(1) 强化学习算法原理与知识点介绍** | **35%** | 覆盖完整教材演进脉络：Off-Policy 值函数（Bellman / TD / DQN 过估计 → Double DQN → Dueling + N-step + PER Rainbow-lite）→ On-Policy 策略梯度与 Actor-Critic（PG 定理 / 基线 / GAE → A2C → PPO Clip + VF Clip + KL）→ 内在动机探索（ICM 逆/前向动力学模型）→ 跨关视觉泛化（IMPALA-ResNet） |
| **(2) 各部分代码功能分析与算法对应关系（附截图）** | **25%** | 零黑盒纯 PyTorch 模块化拆分；每条核心公式对应独立 30–80 行高内聚函数与公式注释；自动生成 `outputs/CODE_ALGORITHM_MAP.md` 精确映射 `数学公式 ↔ 文件:行号` |
| **(3) 中间调试、训练过程或结果展示（图/曲线/数据）** | **25%** | 4+1 组受控诊断实验 + 丰富内部遥测：DQN 预测 $Q$ vs 真实 MC 回报过估计诊断、A2C vs PPO 熵/EV/KL/Clip 稳定性仪表盘、`1-1` 关卡障碍死亡热点分布图、确定性背板 vs 随机开局 Sticky 崩溃对照、ICM 稀疏与纯好奇心探索曲线、早/中/晚成长视频 |
| **(4) 最终效果展示（图/曲线/数据）与自我评估** | **15%** | 3 种子均值±标准差主曲线、8+4 多关泛化与 Zero-Shot 矩阵、关键帧 + $V(s_t)$ + 7 动作概率同步时间轴长图、CNN Grad-CAM 视觉显著性热力图、4 算法同屏 HUD 对比视频、World 1-1~1-4 连打集锦、Gradio Web 交互演示与客观局限性自评 |

---

## 1. 硬件环境与算力并发安排

### 1.1 宿主机配置
- **GPU**：1× NVIDIA RTX 6000D（Blackwell `sm_120`，~84 GB VRAM，当前空闲 ~40 GB；Driver 580 + CUDA 13.0）
- **CPU / RAM**：48 核 Hygon C86-4G / 123 GiB RAM（当前可用 ~113 GiB）
- **Conda 根目录**：`/data/miniconda3`
- **项目路径**：`/data/projects/coursework/embodied-ai/hw4-rl-mario`

### 1.2 资源使用与显存礼让规范
- **显存礼让（无需停服）**：视觉 CNN（`4×84×84` 输入）参数量仅 `0.6M–1.7M`，单进程训练显存仅约 `1.5–3.0 GB`；多任务并行时总显存严格保持 `≤ 8 GB`，绝不影响宿主机其他在跑服务。
- **CPU 多进程并发策略**：
  - On-Policy（`A2C / PPO / PPO+ICM / Multi-Stage`）：`num_envs = 32`（`multiprocessing.get_context("spawn")`），预计实测吞吐 `1,800–3,000 env steps/s`（等效 `7,200–12,000` 原始 NES 帧/秒）。
  - Off-Policy（`Vanilla DQN / Double DQN / Rainbow-lite`）：单进程 `num_envs = 8`（可在 Phase 0 探针后微调至 `8–12`），`200k` uint8 环形 Replay Buffer 驻 CPU 内存（约 `5.6–6.0 GB RAM`）；正式长训允许**最多 2 个 DQN 种子并发运行**（合计占 16–24 核 CPU、~12 GB RAM、~3–4 GB VRAM）。
  - **强制防线程踩踏环境变量**：所有仿真 worker 子进程启动时必须设置 `CUDA_VISIBLE_DEVICES=""`、`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`，并在进程入口调用 `cv2.setNumThreads(1)` 与 `torch.set_num_threads(1)`。

---

## 2. 工程基础设施（环境与 Git 规范）

### 2.1 独立 Conda 环境：`rl-mario`
- **环境路径**：`/data/miniconda3/envs/rl-mario`
- **Python 版本**：`3.11`
- **版本锁定与兼容性强约束**：
  1. **Blackwell CUDA 13.0 PyTorch**：`torch==2.10.0+cu130`（`--extra-index-url https://download.pytorch.org/whl/cu130`），严禁安装旧版 `cu121`/`cu124`。
  2. **NumPy `<2.0` 硬约束**：固定 `numpy==1.26.4`（规避 `gym==0.26.2` 引用已移除的 `np.bool8` 及 `nes-py` 的 `uint8` 标量减法回绕崩溃）。
  3. **NES 仿真栈**：`gym==0.26.2`、`nes-py==8.2.1`、`gym-super-mario-bros==7.4.0`（注意 `nes-py` 安装时需要 `g++`/`setuptools`/`wheel` 现场编译 C++ 扩展；若 pip 需无隔离构建或编译参数调整，在 `README.md` 与 `scripts/setup_env.sh` 中如实记录）。
  4. **视觉、绘图与无头录屏**：`opencv-python-headless`、`imageio[ffmpeg]`、`Pillow`、`matplotlib`、`seaborn`、`pandas`、`scipy`。
  5. **配置、监控、演示与测试**：`pyyaml`、`tqdm`、`tensorboard`、`gradio`、`pytest`、`ruff`。
- **导出要求**：Phase 0 完成后同时维护锁定后的 `requirements.txt` 与 `environment.yml`。

### 2.2 独立 Git 仓库规范
- **初始化**：在 `/data/projects/coursework/embodied-ai/hw4-rl-mario` 内执行 `git init -b main`，创建 MIT `LICENSE`。
- **`.gitignore` 强约束**：
  - 忽略：`checkpoints/`, `outputs/tb/`, `outputs/videos/*.mp4`, `outputs/videos/*.avi`, `*.pt`, `*.pth`, `*.npz`, `*.npy`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `*.egg-info/`
  - 追踪：`PLAN.md`, `README.md`, `LICENSE`, `requirements.txt`, `environment.yml`, `configs/`, `src/`, `scripts/`, `tests/`, `outputs/throughput_probe.json`, `outputs/benchmark_summary.json`, `outputs/FINAL_METRICS_REPORT.md`, `outputs/CODE_ALGORITHM_MAP.md`, `report/figures/*.png`, `report/gifs/*.gif`（单文件强制压缩至 `< 5 MB`）。
- **提交规范**：仅做本地语义化提交（`chore:`, `feat:`, `test:`, `exp:`, `eval:`, `docs:`），不执行 `git push`。

---

## 3. 环境封装、防坑兼容层与奖励塑形设计

### 3.1 兼容层与无头帧提取（`src/envs/compat.py`）
1. **彻底绕开 `JoypadSpace.reset()` 签名 Bug**：`nes_py.wrappers.JoypadSpace` 在 `gym==0.26` 下不接收 `seed`/`options` 参数。实现干净的 `MarioJoypadWrapper`，直接持有合法按键映射表（默认 `SIMPLE_MOVEMENT` 7 动作：`[['NOOP'], ['right'], ['right', 'A'], ['right', 'B'], ['right', 'A', 'B'], ['A'], ['left']]`），正确透传 `reset(seed=..., options=...)` 并统一返回 5 元组 `(obs, reward, terminated, truncated, info)`。
2. **零 X11 无头高清录屏**：绝不调用 `env.render()` 弹窗！原生 NES 观测即为 `(240, 256, 3)` `uint8` RGB 帧。仅当 `record_rgb=True`（评测/录屏/Gradio 模式）时在预处理前缓存最新 RGB 帧并通过 `get_rgb_frame()` / `info["raw_frame"]` 暴露；**高速训练模式必须设置 `record_rgb=False`**，避免把 240×256×3 大数组跨进程管道序列化拖慢采样！
3. **多关统一封装（`MultiStageMarioEnv`）**：维护目标关卡列表（如 8 个训练关），支持按 `round_robin` 或 `uniform_random` 策略在每次 episode `reset()` 时无缝切换关卡（内部按需懒加载并缓存各关底层 NES 实例，避免频繁重建销毁带来内存泄漏），并在 `info["stage_id"]` 与 `info["stage_max_x"]` 中标注当前关卡标识与标准旗杆距离。

### 3.2 标准化 Wrapper 堆栈（`src/envs/wrappers.py`，严格按此顺序叠加）

| 顺序 | Wrapper 类名 | 核心职责与设计依据 |
| :---: | :--- | :--- |
| 1 | `GymCompatWrapper` + `MarioJoypadWrapper` | 统一 5 元组 API、加载 `SuperMarioBros-<stage>-v0`、`SIMPLE_MOVEMENT` 7 动作映射；抑制底层 `nes-py` 冗余 `RuntimeWarning` |
| 2 | `RandomNoopResetWrapper(max_noop)` | 每次 `reset()` 后执行 `Uniform(0, max_noop)` 步 `NOOP`（默认 `30`；Fixed-Start 消融与 Deterministic 评测设为 `0`），打破 NES 确定性背板 |
| 3 | `SingleLifeWrapper` | 马里奥默认 3 条命且掉命会复活导致 `x_pos` 瞬移；监测 `info["life"] < prev_life`（或 `flag_get` 之外的死亡态）立即置 `terminated=True`，记录 `info["died"] = True` |
| 4 | `StuckTerminationWrapper(max_stuck_steps=250)` | 若连续 `250` 决策步（= 1000 帧 ≈ 16.7 秒）内 `max_x_pos` 未刷新，置 `truncated=True` 并标注 `info["stuck"] = True`（评测时放宽至 `500` 步保证公平） |
| 5 | `SkipFrameWrapper(skip=4, max_pool_last_2=True)` | 重复同一动作 4 帧，将 §3.3 逐帧计算的 raw 奖励求和，对最后 2 帧取像素最大值缓解精灵闪烁；提前遇到 `terminated`/`truncated` 立即中断 |
| 6 | `StickyActionWrapper(sticky_prob)` | 每个决策步独立地以概率 $p$ 重复上个决策实际执行的动作；由内层 SkipFrame 将选定动作连续执行 4 帧（提前终止时缩短）（训练默认 `0.0`，`Eval-Sticky` 压力测试设为 `0.15`），检验策略抗干扰与真视觉闭环控制能力 |
| 7 | `MarioRewardWrapper(mode)` | **全部改用 Python `int` 从 `info` 字典重算奖励，彻底免疫 `uint8` 溢出**；同时在 `info` 中独立累计客观任务统计量 |
| 8 | `GrayResizeWrapper(width=84, height=84)` | `cv2.cvtColor(RGB2GRAY)` + `cv2.resize(..., INTER_AREA)`，输出 `(84, 84)` `uint8` |
| 9 | `FrameStackWrapper(num_stack=4)` | 沿通道维堆叠最近 4 帧，输出 `(4, 84, 84)` `uint8`（延迟到 GPU 前向再 `/ 255.0` 转 `float32`，节省 4× 内存与 PCIe 带宽） |

### 3.3 四种奖励模式精确定义（`MarioRewardWrapper`）
在单步底层 4 帧跨度内，设 $\Delta x = \text{int}(x_t) - \text{int}(x_{t-1})$（过滤非法瞬移 $|\Delta x| > 40$ 归零）、$\Delta c = \max(0, \text{int}(\text{time}_{t-1}) - \text{int}(\text{time}_t))$、$\Delta s = \max(0, \text{int}(\text{score}_t) - \text{int}(\text{score}_{t-1}))$、$\mathbb{I}_{\text{flag}} \in \{0,1\}$、$\mathbb{I}_{\text{died}} \in \{0,1\}$：

1. **`shaped`（主训练默认模式）**：
   $$r_t^{\text{shaped}} = \text{clip}\!\left(\frac{\Delta x - 0.1\,\Delta c + 50\,\mathbb{I}_{\text{flag}} - 15\,\mathbb{I}_{\text{died}} + 0.02\,\Delta s}{10.0},\; -5.0,\; 10.0\right)$$
   - 解决原生奖励缺失摸旗大额终端回报、以及 4 帧累加数值过大引发 Critic 梯度爆炸两大痛点。
2. **`raw`（奖励塑形消融基线）**：
   - 严格复刻 `gym-super-mario-bros` 原生奖励：每原始帧 $r_{\text{frame}} = \text{clip}(\Delta x_{\text{frame}} - \Delta c_{\text{frame}} - 15\,\mathbb{I}_{\text{died}},\; -15,\; 15)$，4 帧直接求和，**无摸旗加成、无得分加成、无缩放**。
3. **`sparse`（稀疏奖励探索基线）**：
   $$r_t^{\text{sparse}} = 5.0\,\mathbb{I}_{\text{flag}} - 1.5\,\mathbb{I}_{\text{died}}$$
   - 彻底移除所有密集 `x_pos` / `score` 引导，仅保留终点成功与死亡反馈。
4. **`pure_curiosity`（ICML 2017 纯好奇心模式）**：
   $$r_t^{\text{ext}} \equiv 0.0 \quad (\forall t,\; \text{含死亡与卡死截断})$$
   - **硬性单测验收**：必须通过 `pytest` 证明在 `pure_curiosity` 模式下任意轨迹外在奖励全为 `0.0`，杜绝隐式外在信号泄漏。

### 3.4 客观双口径 Episode 统计（强制写入 `info["episode_metrics"]`）
每个 episode 结束时自动汇总以下客观字段（所有算法与消融均按此同一标尺对比）：
- `flag_get` (`0` 或 `1`，通关标志；`-4` 城堡关触碰库巴桥末斧头同样触发 `flag_get=True`，Phase 0 需实测核验)
- `max_x_pos`（本回合到达的最远水平像素）与 `stage_progress_pct`（`clip(max_x_pos / stage_flag_x * 100%, 0, 100)`）
- `terminal_x_pos`（终止时刻 `x_pos`，专供 `World 1-1` 障碍死亡热力图绘制）
- `death_cause`（`"flag" | "died" | "stuck" | "timeout"`）
- `raw_return`（按 §3.3 的 raw 公式逐帧计算，累计每决策步的 `info["raw_reward"]`）与 `shaped_return`（训练实际优化回报）
- `episode_steps`（决策步数）与 `game_score`（游戏内得分）

### 3.5 原生多进程并行采样器（`src/envs/vec_env.py`）
- 纯 Python `multiprocessing.get_context("spawn")` 实现 `SubprocVecEnv`（同时提供 `DummyVecEnv` 供单测与单进程调试）。
- 支持 `reset()`、`step_async()` / `step_wait()`、自动 auto-reset（episode 结束时将 `terminal_obs` 与 `episode_metrics` 写入 `info["final_info"]` / `info["terminal_observation"]` 并立刻重置子环境，保证 On-Policy GAE Bootstrap 与 Off-Policy N-step 边界语义 **100% 正确**！）。
- 支持子进程异常即时回传主进程与 `try/finally` 优雅 `close()`，杜绝僵尸进程残留。

---

## 4. 神经网络架构设计（纯 PyTorch 从零实现）

所有网络入口支持统一接收 `uint8` 或 `float32` 张量 `(B, 4, 84, 84)`，内部自动转为 `float32 / 255.0`；全部编码器统一提供 `forward_features(x)` 与 `get_last_conv_activations()` 接口（原生服务于 **Grad-CAM** 显著性计算）。

### 4.1 视觉特征提取骨干（`src/models/cnn.py`）
1. **`NatureCNN`（`1-1` 全算法公平对照骨干，~1.69M 参数）**：
   - `Conv2d(4, 32, kernel_size=8, stride=4)` → `ReLU`
   - `Conv2d(32, 64, kernel_size=4, stride=2)` → `ReLU`
   - `Conv2d(64, 64, kernel_size=3, stride=1)` → `ReLU`（**Grad-CAM 目标卷积层**，空间分辨率 `7×7`）
   - `Flatten(3136)` → `Linear(3136, 512)` → `ReLU`
   - 正交初始化（`nn.init.orthogonal_`, `gain=sqrt(2)`）。
2. **`ImpalaResNet`（多关泛化主力骨干 & 骨干消融对照，~0.63M–1.0M 参数）**：
   - 3 个残差阶段，通道数 `(16, 32, 32)`（可选 `(32, 64, 64)` 宽版，默认经典 `(16, 32, 32)` 兼顾速度与泛化）：
     - 每阶段：`Conv2d(in_c, out_c, 3, padding=1)` → `MaxPool2d(3, stride=2, padding=1)` → `2 × ResidualBlock(ReLU → Conv3×3 → ReLU → Conv3×3 + skip)`
   - 末阶段残差输出为 **Grad-CAM 目标卷积层**（空间分辨率 `11×11`，热力图空间定位比 NatureCNN 更细腻！）
   - `ReLU` → `Flatten` → `Linear(in_features, 512)` → `ReLU`。

### 4.2 算法专用网络头
- **`QNetwork` / `DuelingQNetwork`（`src/models/q_network.py`）**：
  - 标准 DQN：`Linear(512, num_actions)`
  - Dueling DQN：
    - Value 流：`Linear(512, 256) → ReLU → Linear(256, 1)` 输出 $V(s)$
    - Advantage 流：`Linear(512, 256) → ReLU → Linear(256, num_actions)` 输出 $A(s,a)$
    - 聚合公式：$Q(s,a) = V(s) + A(s,a) - \frac{1}{|\mathcal{A}|}\sum_{a'} A(s,a')$
- **`ActorCriticNet`（`src/models/actor_critic.py`）**：
  - 共享视觉骨干（`NatureCNN` 或 `ImpalaResNet`）→ 512 维表征
  - Actor 头：`Linear(512, num_actions)`（正交初始化 `gain=0.01`，保证初始策略接近均匀分布）
  - Critic 头：`Linear(512, 1)`（正交初始化 `gain=1.0`）
  - 提供清晰方法：`get_value(obs)`、`get_action_and_value(obs, action=None, deterministic=False)`（返回 `action, log_prob, entropy, value, probs`）。
- **`ICMModule`（`src/models/icm.py`，Intrinsic Curiosity Module）**：
  - **独立特征编码器 $\phi(s)$**：4 层轻量卷积 `Conv2d(4→32→32→32→32, k=3, s=2, p=1)` + `ELU` → 展平映射至 `feature_dim=288`（独立于 Actor-Critic 骨干，防止策略梯度破坏表征稳定性）。
  - **逆动力学模型 $g(\phi(s_t), \phi(s_{t+1}))$**：拼接 `(576,)` → `Linear(576, 256) → ReLU → Linear(256, num_actions)`，以交叉熵损失 $L_I = \text{CE}(\hat{a}_t, a_t)$ 过滤与智能体动作无关的背景噪声。
  - **前向动力学模型 $f(\phi(s_t), \text{onehot}(a_t))$**：拼接 `(288 + 7,)` → `Linear(295, 256) → ReLU → Linear(256, 288)`，预测 $\hat{\phi}(s_{t+1})$，前向损失 $L_F = \frac{1}{2}\|\hat{\phi}(s_{t+1}) - \phi(s_{t+1})\|_2^2$。
  - **内在好奇心奖励**：$r_t^i = \frac{\eta}{2}\|\hat{\phi}(s_{t+1}) - \phi(s_{t+1})\|_2^2$，配合滑动折扣回报标准差归一化（`RunningMeanStd` of discounted intrinsic returns，参考 Burda et al. 2018），彻底防止训练中后期内在奖励衰减导致 Critic 失调。
  - **联合 ICM 损失**：$L_{\text{ICM}} = (1 - \beta) L_I + \beta L_F$（默认 $\beta = 0.2$）。

> **参数统计工具**：`scripts/count_params.py` 必须精确打印每种模型（`NatureCNN-DQN` / `NatureCNN-Dueling` / `NatureCNN-AC` / `IMPALA-AC` / `ICMModule`）的总参数量、各子模块占比与单 batch 前向耗时，写入最终汇报。

---

## 5. 全家桶算法精确规格与超参基线

### 5.1 Off-Policy 值函数家族（`src/agents/dqn.py` + `src/buffers/replay_buffer.py`）
通过统一配置开关 `double_q`、`dueling`、`n_step`、`prioritized` 覆盖 3 档算法，做到代码零冗余且每个组件可独立剖析：

| 配置档位 | `double_q` | `dueling` | `n_step` | `prioritized` (PER) | 报告定位 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`vanilla_dqn`** | `False` | `False` | `1` | `False` | 过估计诊断基线（展示 Predicted Q 虚高） |
| **`double_dqn`** | `True` | `False` | `1` | `False` | 主对照基线（承接 PyTorch 官方教程升级至 7 动作 + 并行） |
| **`rainbow_lite`** | `True` | `True` | `3` | `True` | 现代值函数巅峰（Double + Dueling + 3-step + SumTree PER） |

- **关键算法实现细节**：
  - **Double DQN 目标**：$y_t = R_t^{(n)} + \gamma^n (1 - d_{t+n})\, Q_{\theta^-}\!\big(s_{t+n},\; \arg\max_{a'} Q_\theta(s_{t+n}, a')\big)$（Vanilla DQN 则把 $\arg\max$ 也换回 $Q_{\theta^-}$）。
  - **向量化 `NStepAccumulator`**：每个并行 env 维护独立 `deque(maxlen=n_step)`；遇到 `terminated=True` 时正确设置 `done=1` 并清空剩余短窗口，遇到 `truncated=True` 时置 `done=0`（仍保留 bootstrap 价值）并清空队列，严禁跨回合串扰！
  - **SumTree PER（`PrioritizedReplayBuffer`）**：纯 NumPy 数组实现 $O(\log N)$ `SumTree`；优先级 $p_i = (|\delta_i| + \epsilon)^\alpha$（$\alpha=0.6, \epsilon=10^{-5}$）；重要性采样权重 $w_i = (N \cdot P(i))^{-\beta} / \max_j w_j$（$\beta$ 随步数从 `0.4` 线性退火至 `1.0`）；对 Huber Loss (`SmoothL1Loss(reduction='none')`) 按 $w_i$ 加权求均值。
  - **推荐超参**：`num_envs=8`、`buffer_size=200_000`（uint8 存状态约 5.6 GB RAM）、`learning_starts=20_000`、`env_steps_per_update=8`（每次更新 1 个 gradient step，`batch_size=128`）、`lr=1e-4`（Adam `eps=1.5e-4`）、`gamma=0.99`、`target_update_freq=10_000` env steps（硬同步）、$\epsilon: 1.0 \to 0.05$（前 `1.0M` env steps 线性衰减）、`max_grad_norm=10.0`。
  - **Q 过估计专项遥测**：每次定期评测时，在同一批评测轨迹上同时计算并记录：
    - `eval/predicted_mean_q`：网络预测 $\frac{1}{T}\sum_t \max_a Q_\theta(s_t, a)$
    - `eval/empirical_mc_return`：真实蒙特卡洛折扣回报 $\frac{1}{T}\sum_t \sum_{k=0}^{T-1-t}\gamma^k r_{t+k}$
    - 两者之差直接量化 Q 值过估计偏差！

### 5.2 On-Policy Actor-Critic 家族（`src/agents/a2c.py`、`src/agents/ppo.py`、`src/buffers/rollout_buffer.py`）
共享 `RolloutBuffer` 与标准 **GAE($\lambda$)** 计算：
$$\delta_t = r_t + \gamma (1 - d_{t+1}) V(s_{t+1}) - V(s_t), \qquad \hat{A}_t = \sum_{l=0}^{T-1-t} (\gamma \lambda)^l \left(\prod_{j=1}^l (1 - d_{t+j})\right) \delta_{t+l}, \qquad \hat{R}_t = \hat{A}_t + V(s_t)$$
> 注意 `truncated` 与 `terminated` 的精确区别：因 `StuckTerminationWrapper` 触发的 `truncated=True`（非死亡）需利用 `terminal_observation` bootstrap $V(s_{\text{terminal}})$，而真实死亡/通关 `terminated=True` 的 bootstrap 价值为 `0`。

- **A2C 超参基线**：
  - `num_envs=32`、`rollout_steps=64`（每批 `2,048` 步）、`gamma=0.99`、`gae_lambda=0.95`、`norm_adv=True`、`lr=2.5e-4`（Adam `eps=1e-5`，线性衰减至 `2.5e-5`）、`vf_coef=0.5`、`ent_coef=0.01`、`max_grad_norm=0.5`、每批数据仅更新 **1 次（无 Clip）**。
- **PPO 超参基线（`1-1` 主力 & 消融）**：
  - `num_envs=32`、`rollout_steps=128`（每批 `4,096` 步）、`num_epochs=4`、`num_minibatches=8`（`minibatch_size=512`）
  - `gamma=0.99`、`gae_lambda=0.95`、`norm_adv=True`、`clip_coef=0.15`、`clip_vloss=True`、`vf_coef=0.5`、`ent_coef=0.01`、`max_grad_norm=0.5`、`lr=2.5e-4`（Adam `eps=1e-5`，线性衰减至 `2.5e-5`）
  - 内部诊断全记录：`policy_loss`、`value_loss`、`entropy`、`approx_kl`、`clip_fraction`、`explained_variance`、`grad_norm`。
- **Multi-Stage PPO（`20M` 步，8 关联合训练）**：
  - `num_envs=32`（8 个训练关各固定分配 4 个并行 worker 或按轮转均匀重置，确保每个 rollout batch 均匀涵盖全部 8 关！）、`rollout_steps=128`、`num_epochs=4`、`num_minibatches=8`、`ent_coef=0.015`（略高熵系数防止多关策略过早塌缩）、`lr: 2.5e-4 → 1e-5`。
- **PPO + ICM（稀疏奖励 & 纯好奇心模式）**：
  - 保持与 PPO 一致的 `num_envs=32`、`rollout_steps=128`、`num_epochs=4`、`num_minibatches=8`、`ent_coef=0.015`；
  - 组合奖励：$r_t^{\text{total}} = r_t^{\text{ext}} + \alpha_{\text{int}} \cdot \tilde{r}_t^{i}$（Sparse 模式 $\alpha_{\text{int}} = 0.5$；Pure Curiosity 模式 $r_t^{\text{ext}} \equiv 0.0$ 且 $\alpha_{\text{int}} = 1.0$）；
  - ICM 与 PPO 同步在每个 minibatch 上联合反向传播（或独立 Adam 优化器 `lr=2.5e-4`，推荐独立优化器防止梯度范数裁剪互相干扰！）；记录 `icm/intrinsic_reward_mean`、`icm/forward_loss`、`icm/inverse_loss`、`icm/inverse_acc`。

---

## 6. 完整实验矩阵与标准化评测体系

### 6.1 正式实验矩阵总表（共 26 组独立训练，全部支持断点续训）

| 实验分组 | Run ID 前缀 | 算法 | 骨干 | 关卡 | 奖励模式 | 开局模式 | 单次步数 | 随机种子 | 预计单次耗时 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **G1: `1-1` 主对照** | `main_ddqn` | Double DQN | NatureCNN | `1-1` | `shaped` | Noop(30) | `5M` | `42, 123, 2026` (3) | ~2.0–2.5h（可 2 并行） |
| **G1: `1-1` 主对照** | `main_rainbow` | Rainbow-lite DQN | NatureCNN | `1-1` | `shaped` | Noop(30) | `5M` | `42, 123, 2026` (3) | ~2.2–2.8h（可 2 并行） |
| **G1: `1-1` 主对照** | `main_a2c` | A2C (+GAE) | NatureCNN | `1-1` | `shaped` | Noop(30) | `5M` | `42, 123, 2026` (3) | ~35–45m |
| **G1: `1-1` 主对照** | `main_ppo` | PPO (+GAE) | NatureCNN | `1-1` | `shaped` | Noop(30) | `5M` | `42, 123, 2026` (3) | ~40–50m |
| **G2: 诊断消融 A** | `diag_vanilla_dqn` | Vanilla DQN | NatureCNN | `1-1` | `shaped` | Noop(30) | `5M` | `42, 123` (2) | ~2.0h（可 2 并行） |
| **G2: 诊断消融 B** | `diag_ppo_raw_rew` | PPO | NatureCNN | `1-1` | **`raw`** | Noop(30) | `5M` | `42, 123` (2) | ~45m |
| **G2: 诊断消融 C** | `diag_ppo_fixed` | PPO | NatureCNN | `1-1` | `shaped` | **`Fixed(0)`** | `5M` | `42, 123` (2) | ~45m |
| **G2: 诊断消融 D1** | `diag_ppo_sparse` | PPO | NatureCNN | `1-1` | **`sparse`** | Noop(30) | `5M` | `42, 123` (2) | ~45m |
| **G2: 诊断消融 D2** | `diag_icm_sparse` | PPO + ICM | NatureCNN | `1-1` | **`sparse`** | Noop(30) | `5M` | `42, 123` (2) | ~55m |
| **G2: 诊断消融 D3** | `diag_icm_pure` | PPO + ICM | NatureCNN | `1-1` | **`pure_curiosity`** | Noop(30) | **`8M`** | `42, 123` (2) | ~85m |
| **G3: 多关泛化** | `multi_ppo_impala` | PPO | **IMPALA-ResNet** | **8 关联合** | `shaped` | Noop(30) | **`20M`** | `42` (1) | ~3.0–3.5h |
| **G3: 骨干消融** | `multi_ppo_nature` | PPO | NatureCNN | **8 关联合** | `shaped` | Noop(30) | **`20M`** | `42` (1) | ~2.5–3.0h |

> **总耗时预估**：约 **20–26 小时**（按 Phase 2 → Phase 3 → Phase 4 分批执行，支持任意中断后从 `latest.pt` 精确续训）。实际步数与 ETA 将在 Phase 0 吞吐实测探针后核对确认。

### 6.2 Checkpoint 留存与三档标准化评测协议（`src/eval/evaluate.py`）
- **里程碑存档**：每个训练任务自动保存 `milestone_10pct.pt`、`milestone_30pct.pt`、`milestone_60pct.pt`、`final.pt`、`best_eval.pt` 与可续训 `latest.pt`（含模型、Target/ICM、优化器、scheduler、global_step、RNG 状态）。
- **在线定期评测**：训练期间每 `250k` env steps（多关每 `1M` steps）执行一次轻量评测（`10` 回合 `Standard No-op`），记录客观指标曲线并更新 `best_eval.pt`。
- **离线三档终评（训练结束后统一执行，每档每关 `20` 回合）**：
  1. `Eval-Deterministic`：`max_noop=0, sticky_prob=0.0`（确定性策略上限）
  2. `Eval-Noop`：`max_noop=30, sticky_prob=0.0`（**主汇报口径**）
  3. `Eval-Sticky`：`max_noop=30, sticky_prob=0.15`（抗干扰与防背板压力测试）
- **多关终评**：对 8 个已见训练关（`1-1~1-4, 2-1, 3-1, 4-1, 5-1`）与 4 个未见 Zero-Shot 关（`2-3, 2-4, 6-1, 8-1`）逐关跑 `Eval-Noop` 与 `Eval-Sticky` 各 `20` 回合，输出 12 关完整矩阵。

---

## 7. 报告级可视化、可解释性、视频资产与 Gradio 演示

### 7.1 自动出图清单（`scripts/plot_curves.py`，300 DPI PNG → `report/figures/`）

高频训练指标先在每个种子内按训练步排序，默认对最近 10 次记录取移动平均（`--train-window` 可调整），再跨种子汇总。在线评测曲线保留各评测点的实测值。

1. **`01_main_1_1_comparison.png`**：4 算法（`Double DQN / Rainbow-lite / A2C / PPO`）双横轴对照（左：Env Steps 样本效率；右：Wall-Clock Hours 算力效率），展示 `Flag Clear Rate`、`Max X Position`、`Unshaped Raw Return` 的 **3 种子均值 ± 标准差阴影带**。
2. **`02_diag_dqn_overestimation.png`**：`Vanilla DQN` vs `Double DQN` vs `Rainbow-lite` 的 同轴 **Predicted Mean Q vs Empirical MC Return**、逐评测记录的二者差值与 TD Loss，直观验证 Q 值过估计及其抑制效果。
3. **`03_diag_onpolicy_stability.png`**：`A2C` vs `PPO` 的 2×2 内部诊断仪表盘（`Policy Entropy`、`Explained Variance`、`Approx KL`、`Clip Fraction`）。
4. **`04_world_1_1_death_heatmap.png`**：`World 1-1` 关卡障碍死亡/终止位置分布图（标注关键地标：首个板栗仔 `x≈480`、连续水管 `x≈1100–1600`、深坑 `x≈2200`、阶梯 `x≈2800`、旗杆 `x≈3161`），横向对比早/中/晚期成长轨迹与 `Raw Reward vs Shaped Reward` 卡关瓶颈。
5. **`05_ablation_antimemorization.png`**：`Fixed-Start` vs `Random-Noop` 训练模型在 `Deterministic / No-op / Sticky (p=0.15)` 三档评测下的通关率与推进度柱状对比，定量揭示确定性背板脆弱性。
6. **`06_ablation_icm_curiosity.png`**：`PPO (Sparse)` vs `PPO+ICM (Sparse)` vs `PPO+ICM (Pure Curiosity, r_ext=0)` 的 `Max X Position` 演进曲线 + ICM 内在奖励均值与逆动力学动作预测准确率曲线。
7. **`07_multistage_generalization_matrix.png`**：`IMPALA-ResNet` vs `NatureCNN` 在 **8 个已见关 + 4 个 Zero-Shot 未见关** 上的通关率与平均推进百分比分组热力图/柱状图。
8. **`08_policy_value_timeline.png`**（`src/analysis/value_timeline.py`）：精选一条完整 `1-1` 通关轨迹，顶部拼接 6–8 张关键决策帧（起点、跃过板栗仔、跨高水管、跃深坑、登阶梯、摸旗杆），中部同步绘制 Critic 预测价值曲线 $V(s_t)$，底部绘制 7 动作概率堆积面积图与策略熵曲线！
9. **`09_gradcam_saliency_showcase.png`**（`src/analysis/saliency.py`）：针对 `IMPALA-ResNet` 与 `NatureCNN`，从 `1-1`、`1-3` 和 `1-4` 各选最接近目标地标的实际决策帧并标记关卡与坐标，在关键惊险时刻（踩怪/避怪、高水管起跳、深坑助跑、库巴火棒/摸旗）绘制 **原始帧 | Grad-CAM 热力图 | 叠加可视化** 三联拼图，直观证明 CNN 视觉注意力聚焦于前方障碍与马里奥本体。

### 7.2 高清无头视频与 Git 轻量 GIF（`src/eval/video_recorder.py`）
- **实时 HUD 仪表盘叠加**：支持在原始 `240×256` 帧右侧扩展信息面板，实时绘制当前算法名、关卡、`x_pos` 进度条、实时 $V(s_t)$（或 $\max Q$）折线、7 动作概率水平柱状图（Pure Curiosity 模式额外显示实时内在好奇心脉冲条！）。
- **自动产出视频清单**（高清 `.mp4` 存 `outputs/videos/`，精选 15–25 FPS 轻量 `.gif` `< 5 MB` 存 `report/gifs/`）：
  1. `progression_ppo_1_1`：PPO 在 `10% → 30% → 60% → 100%` 四个里程碑的 2×2 成长对比视频。
  2. `compare_4algos_1_1`：`Double DQN | Rainbow-lite | A2C | PPO` 四算法带 HUD 同屏 2×2 对比视频。
  3. `pure_curiosity_icm_1_1`：`r_ext = 0` 纯好奇心探索高光视频（带实时内在奖励波形）。
  4. `multistage_world1_showcase`：多关 `IMPALA-ResNet PPO` 连续通关 `1-1 → 1-2 → 1-3 → 1-4` 集锦 + 未见关卡 Zero-Shot 实机片段。

### 7.3 轻量 Gradio Web 交互演示（`src/demo/web_demo.py`）
- 启动命令：`python -m src.demo.web_demo --port 7860`
- 功能面板：
  - 下拉选择算法与权重（自动扫描 `checkpoints/` 下全部模型）
  - 下拉选择目标关卡（`1-1 ~ 8-1` 全部 12 关）
  - 交互开关：`Random No-op (0–30)`、`Sticky Actions (p=0.0–0.25)`、`叠加 HUD 仪表盘`、`叠加 Grad-CAM 显著性热力图`、`随机种子`
  - 点击运行后实时无头推演一回合，在网页直接播放生成的 MP4 视频，并展示该回合客观指标卡片（是否通关、最远距离、进度 %、得分、步数）与 $V(s_t)$ 轨迹图。

---

## 8. 推荐代码目录结构（Codex 实现蓝图）

```text
hw4-rl-mario/
├── PLAN.md                             # 本工程规格书
├── README.md                           # 双语开源主页：架构亮点、核心结果总表、GIF 动图展示、复现指南
├── LICENSE                             # MIT License
├── .gitignore                          # 忽略 checkpoints / TB / MP4 / 缓存，保留 figures / gifs / 报告文档
├── requirements.txt                    # 锁定版 Python 依赖清单
├── environment.yml                     # Conda 环境导出文件
├── configs/
│   ├── base_env.yaml                   # 通用环境封装、7 动作、奖励模式与三档评测配置
│   ├── dqn_vanilla.yaml                # Vanilla DQN（Q 过估计诊断基线）
│   ├── dqn_double.yaml                 # Double DQN 主对照配置
│   ├── dqn_rainbow_lite.yaml           # Rainbow-lite（Double + Dueling + 3-step + PER）
│   ├── a2c_1_1.yaml                    # A2C (+GAE) 主对照配置
│   ├── ppo_1_1.yaml                    # PPO (+GAE) 主对照配置
│   ├── ablation_ppo_raw_reward.yaml    # Raw Reward 消融配置
│   ├── ablation_ppo_fixed_start.yaml   # Fixed-Start 背板消融配置
│   ├── ablation_ppo_sparse.yaml        # Sparse Reward 基线配置
│   ├── ablation_icm_sparse.yaml        # PPO + ICM（Sparse Reward）配置
│   ├── ablation_icm_pure_curiosity.yaml# PPO + ICM（Pure Curiosity, r_ext=0）配置
│   ├── multistage_ppo_impala.yaml      # 8 关联合训练 + 4 关 Zero-Shot（IMPALA-ResNet）
│   └── multistage_ppo_nature.yaml      # 8 关联合训练 + 4 关 Zero-Shot（NatureCNN 骨干消融）
├── src/
│   ├── __init__.py
│   ├── envs/
│   │   ├── compat.py                   # gym 0.26 / nes-py 兼容层、自定义 7 动作、零 X11 原始帧、多关切换器
│   │   ├── wrappers.py                 # Noop / SingleLife / Stuck / SkipFrame / Sticky / Reward / GrayResize / FrameStack
│   │   ├── factory.py                  # 基于 YAML 构造单环境与多进程环境工厂函数
│   │   └── vec_env.py                  # 原生 spawn 多进程 SubprocVecEnv + DummyVecEnv（严格区分 terminated/truncated）
│   ├── models/
│   │   ├── cnn.py                      # NatureCNN & ImpalaResNet 共享视觉骨干（原生暴露末层卷积用于 Grad-CAM）
│   │   ├── q_network.py                # Standard QNetwork & DuelingQNetwork
│   │   ├── actor_critic.py             # ActorCriticNet（共享骨干 + 正交初始化 Actor/Critic 头）
│   │   └── icm.py                      # Intrinsic Curiosity Module（逆/前向动力学 + 滑动内在回报归一化）
│   ├── buffers/
│   │   ├── replay_buffer.py            # uint8 环形 ReplayBuffer + NStepAccumulator + SumTree PrioritizedReplayBuffer
│   │   └── rollout_buffer.py           # On-Policy RolloutBuffer + 精确 GAE(λ) 计算
│   ├── agents/
│   │   ├── dqn.py                      # Vanilla / Double / Rainbow-lite DQN 统一核心更新器
│   │   ├── a2c.py                      # A2C 核心策略/价值更新器
│   │   └── ppo.py                      # PPO-Clip 核心更新器（支持可选 ICM 联合更新 + KL/EV/Clip 诊断）
│   ├── training/
│   │   ├── utils.py                    # 随机种子固定、RunningMeanStd、学习率退火、Checkpoint 断点管理
│   │   ├── logger.py                   # JSONL + TensorBoard + 显存/CPU 吞吐实时日志器
│   │   ├── train_dqn.py                # Off-Policy 向量化训练主循环 + 在线评测（含 Predicted Q vs MC Return）
│   │   └── train_onpolicy.py           # On-Policy 统一训练主循环（覆盖 A2C / PPO / PPO+ICM / Multi-Stage）
│   ├── eval/
│   │   ├── evaluate.py                 # 三档标准化评测（Deterministic / No-op / Sticky）与 12 关泛化矩阵评测
│   │   └── video_recorder.py           # 无头 MP4/GIF 录制、实时 HUD 叠加、2×2 同屏对比合成
│   ├── analysis/
│   │   ├── saliency.py                 # Grad-CAM 视觉显著性热力图生成与多帧拼图
│   │   └── value_timeline.py           # 关键帧 + V(s_t) + 7 动作概率 + 策略熵同步长图生成
│   └── demo/
│       └── web_demo.py                 # 轻量 Gradio Web 交互演示界面
├── scripts/
│   ├── smoke_test_env.py               # Phase 0 环境、12 关加载、Blackwell CUDA、32 核吞吐与无头录屏探针
│   ├── count_params.py                 # 精确打印全部模型参数量与模块占比
│   ├── run_smoke_pipeline.py           # Phase 1 全管线 1–2 分钟微型端到端冒烟验收脚本
│   ├── run_phase2_main.sh              # Phase 2: 1-1 主对照 4 强 × 3 种子分批运行入口
│   ├── run_phase3_ablations.sh         # Phase 3: 全部诊断与 ICM 消融运行入口
│   ├── run_phase4_multistage.sh        # Phase 4: 8+4 多关泛化与骨干消融运行入口
│   ├── plot_curves.py                  # 一键读取 JSONL/JSON 生成全部 9 张 300 DPI 报告图
│   ├── generate_videos.py              # 一键生成全部高清 MP4 与轻量 GIF 展示素材
│   └── generate_report_assets.py       # 自动生成 FINAL_METRICS_REPORT.md、CODE_ALGORITHM_MAP.md 与 benchmark_summary.json
├── tests/
│   ├── test_env_wrappers.py            # 兼容层、SingleLife、Stuck、4 种奖励（含 Pure Curiosity 严格零外在奖励）、无溢出、多关切换
│   ├── test_vec_env.py                 # SubprocVecEnv spawn 并发、auto-reset 与 terminal_observation 边界语义
│   ├── test_buffers.py                 # GAE 解析解手算比对、N-step 跨回合零串扰、SumTree PER 采样分布与 IS 权重
│   ├── test_models_and_agents.py       # NatureCNN/IMPALA 前向与 Grad-CAM 钩子、Dueling 恒等式、DQN/DDQN/A2C/PPO/ICM 反向与有限梯度
│   └── test_eval_and_viz.py            # 无头视频编码、Grad-CAM 渲染、Checkpoint 断点续训一致性
├── checkpoints/                        # （Git 忽略）里程碑、最优与可续训权重
├── outputs/                            # JSONL 日志、videos、throughput_probe.json、FINAL_METRICS_REPORT.md、CODE_ALGORITHM_MAP.md
├── report/
│   ├── figures/                        # 自动生成的 9 张 300 DPI PNG 图表（Git 追踪）
│   └── gifs/                           # 精选轻量 GIF 动图（<5 MB，Git 追踪）
```

---

## 9. 分阶段实施路线与强制验收门禁（Gates）

> **⚠️ 首轮执行红线**：Codex 本轮**只执行 Phase 0 与 Phase 1**。完成并验证全部验收门槛后，输出结构化验收汇总并**停止等待人工审批**，经用户确认后再按阶段执行 Phase 2–7！

| 阶段 | 执行范围 | 核心任务 | 强制验收标准（Gate） |
| :--- | :---: | :--- | :--- |
| **Phase 0：基础设施与吞吐探针** | **本轮执行** | 初始化独立 Git 仓库（MIT + `.gitignore`）；新建 `/data/miniconda3/envs/rl-mario`（Python 3.11 + `torch==2.10.0+cu130` + `numpy==1.26.4` + `nes-py`/`gym-super-mario-bros` 等）；运行 `scripts/smoke_test_env.py` 测通 Blackwell CUDA、全部 12 关（含 `-4` 城堡关 `flag_get` 语义核验）、32 路 `SubprocVecEnv` 实测吞吐与无头 MP4/GIF 录制 | CUDA 冒烟通过；`numpy<2`；12 关零报错加载与步进；`outputs/throughput_probe.json` 记录真实 `env steps/s` 与峰值显存（`<4 GB`）；首次规范 commit 完成 |
| **Phase 1：全套模块化代码、单测与全管线微型冒烟** | **本轮执行 → 完成后强制停机汇报** | 完成 `configs/`、`src/`、`scripts/`、`tests/` 全部代码实现；实现 `count_params.py` 与 `CODE_ALGORITHM_MAP.md` 自动化生成器；运行 `ruff check` 与全套 `pytest`；运行 `scripts/run_smoke_pipeline.py` 用微型步数（如每算法 `4k–8k` 步）打通 **DQN/DDQN/Rainbow-lite/A2C/PPO/PPO+ICM(Pure)/Multi-Stage(IMPALA) 训练 → 断点续训 → 三档评测 → 9 张图绘图脚本 → HUD 视频与 Grad-CAM → Gradio 导入校验** 全链路 | `pytest` **100% 通过**（含 GAE 精确值、N-step 边界、PER SumTree、Pure Curiosity 严格零外在奖励、断点续训恢复一致性）；全管线微型冒烟零报错产出样例图/视频；清理临时冒烟垃圾并做规范 commit；**停机向用户汇报代码结构、参数表与实测吞吐 ETA，等待放行长训** |
| **Phase 2：`World 1-1` 主对照长训** | 待审批后 | 执行 `scripts/run_phase2_main.sh`：4 算法（`Double DQN / Rainbow-lite / A2C / PPO`）× `5M` 步 × `3` 种子（DQN 系列允许 2 种子并发）；留存 `10%/30%/60%/100%/best` 权重 | 全程无 NaN/OOM/僵尸进程；PPO 稳定达到高通关率（目标 `≥ 90%` on `Eval-Noop`）；4 算法 12 组日志与权重完整归档 |
| **Phase 3：诊断消融与 ICM 好奇心实验** | 待审批后 | 执行 `scripts/run_phase3_ablations.sh`：`Vanilla DQN`、`Raw Reward`、`Fixed-Start`、`PPO Sparse`、`PPO+ICM Sparse`（`5M×2`）与 `PPO+ICM Pure Curiosity`（`8M×2`） | Q 过估计对比曲线清晰；`Fixed-Start` 在 Sticky 下退化显著；Pure Curiosity 在 `r_ext≡0` 下实现显著正向关卡推进 |
| **Phase 4：8+4 多关泛化与骨干消融** | 待审批后 | 执行 `scripts/run_phase4_multistage.sh`：`IMPALA-ResNet` vs `NatureCNN` 在 8 个训练关各跑 `20M` 步 | 两模型 8 关联合日志齐全；`IMPALA-ResNet` 在 8 关平均通关率与 4 个未见 Zero-Shot 关泛化表现优于 `NatureCNN` |
| **Phase 5：全量三档终评、出图与视频合成** | 待审批后 | 跑全量 `evaluate.py`（含 12 关矩阵与死亡坐标收集）；运行 `plot_curves.py`、`generate_videos.py`、`generate_report_assets.py` | 9 张 300 DPI PNG、4 组高清 HUD/对比 MP4 与轻量 GIF 全部落盘并人工目检清晰美观 |
| **Phase 6：Gradio 演示验收与开源收尾** | 待审批后 | 验收 `src/demo/web_demo.py` 网页交互推演与 Grad-CAM/HUD 叠加；完善双语 `README.md`（嵌入 GIF 与汇总表）；核验仓库洁净无大文件 | Demo 流畅无报错；`FINAL_METRICS_REPORT.md` 与 `CODE_ALGORITHM_MAP.md` 数值 100% 源自真实实验；完成最终提交 |

---

## 10. 最终工程汇报交付标准

Codex 在全部实验结束后自动生成的 `outputs/FINAL_METRICS_REPORT.md`（配套 `outputs/benchmark_summary.json`）与 `outputs/CODE_ALGORITHM_MAP.md` 必须包含以下硬核内容，供课程报告直接引用：

### 10.1 `outputs/FINAL_METRICS_REPORT.md`（5 张核心汇总表）
1. **模型架构参数量与系统吞吐规格表**：`NatureCNN`、`IMPALA-ResNet`、各算法头及 `ICMModule` 的精确参数量、模块占比、实测并行 `env steps/s`、峰值 VRAM（GB）与总训练壁钟耗时。
2. **`World 1-1` 主对照汇总表（3 种子均值 ± 标准差）**：`Double DQN` vs `Rainbow-lite DQN` vs `A2C` vs `PPO` 在 `Eval-Deterministic / Eval-Noop / Eval-Sticky` 三档下的 `Flag Rate (%)`、`Max X`、`Progress (%)`、`Unshaped Raw Return`、`Cleared Steps`、`Score` 与训练耗时。
3. **诊断与消融实验对比表**：
   - Q 过估计表（`Vanilla DQN` vs `Double DQN` vs `Rainbow-lite`：Predicted Mean Q、Empirical MC Return、Overestimation Gap）
   - 奖励塑形表（`PPO Raw` vs `PPO Shaped`）
   - 防背板鲁棒表（`PPO Fixed-Start` vs `PPO Random-Noop` 跨三档评测退化幅度）
   - 探索与好奇心表（`PPO Sparse` vs `PPO+ICM Sparse` vs `PPO+ICM Pure Curiosity` 的 `Max X`、`Progress %`、通关率与逆动力学准确率）。
4. **多关泛化与骨干消融矩阵表（8 已见关 + 4 未见 Zero-Shot 关）**：逐关对比 `IMPALA-ResNet PPO` 与 `NatureCNN PPO` 在 `Eval-Noop` / `Eval-Sticky` 下的通关率与平均推进百分比，及已见/未见宏观均值。
5. **自我评估与局限性分析素材**：自动汇总失败案例统计（各算法最常死亡的 `x_pos` 区间、`death_cause` 占比、Zero-Shot 未见关卡瓶颈如 `2-3` 飞鱼/`8-1` 长坑），为课程报告第 4 部分提供扎实数据支撑。

### 10.2 `outputs/CODE_ALGORITHM_MAP.md`（专供报告第 2 部分截图）
- 自动扫描仓库源码生成结构化对照表，列出每个核心概念（Bellman Double Target / Dueling 聚合 / N-step 截断 / SumTree PER 采样与 IS 权重 / GAE($\lambda$) / A2C Loss / PPO Clipped Objective & Value Clip / ICM 逆前向动力学 / Grad-CAM / 向量化环境 `spawn` 通信）对应的**精确文件路径、类/函数名、起止行号及对应数学公式**。
