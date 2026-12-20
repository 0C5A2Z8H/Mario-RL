# Mario RL · 从像素到按键

**Deep reinforcement learning on the NES with PyTorch**<br>
26 个训练任务 · 130.461 机时 · 8 个训练关和 4 个未见关 · 840 个额外解码诊断回合

[中文学术论文 PDF](report/Mario-RL_HW4_Report.pdf) · [LaTeX 源码](report/latex/main.tex) · [中文课程报告](report/COURSE_REPORT.md) · [Results](outputs/FINAL_METRICS_REPORT.md) · [Code ↔ equations](outputs/CODE_ALGORITHM_MAP.md) · [Decoding audit](outputs/decoding_diagnostics.json) · [Systems benchmark](outputs/optimization_benchmark.json) · [Quick start](#quick-start)

同一条 1-1 赛道上，**Rainbow-lite** 在随机开局下以 **96.67%** 通关，成功局平均只用 **265.67 步**。**PPO** 平均每种子只需 **1.88 小时**训练，执行存在 Sticky 噪声时仍有 **53.33%** 通关率。决定结果的还有一个常被忽略的开关。保持三份 PPO 权重不变，随机开局时按概率采样能通关 **51/60**，改为逐步取最大概率只剩 **2/60**。

This project implements replay, policy gradients, curiosity and vectorized NES control from scratch. Agents see four grayscale frames and choose among seven controller inputs. Rainbow-lite leads on clear rate and speed under random starts. PPO trains about **6.4× faster** on this machine and leads under sticky actions. A paired evaluation shows how the decoding rule alone can turn a trained policy into a repeated button press.

<table>
  <tr>
    <td width="50%"><a href="report/gifs/compare_4algos_1_1.gif"><img width="100%" src="report/gifs/compare_4algos_1_1.gif" alt="Double DQN, Rainbow-lite, A2C and PPO playing World 1-1 side by side"></a><br><b>四算法同屏 · Four algorithms on 1-1</b></td>
    <td width="50%"><a href="report/gifs/progression_ppo_1_1.gif"><img width="100%" src="report/gifs/progression_ppo_1_1.gif" alt="PPO at ten, thirty, sixty and one hundred percent of training"></a><br><b>PPO 学习进程 · 10% / 30% / 60% / Final</b></td>
  </tr>
  <tr>
    <td width="50%"><a href="report/gifs/pure_curiosity_icm_1_1.gif"><img width="100%" src="report/gifs/pure_curiosity_icm_1_1.gif" alt="ICM agent exploring with zero extrinsic reward"></a><br><b>零外奖探索 · Pure ICM curiosity</b></td>
    <td width="50%"><a href="report/gifs/multistage_world1_showcase.gif"><img width="100%" src="report/gifs/multistage_world1_showcase.gif" alt="A multi-stage IMPALA policy on seen and held-out stages"></a><br><b>已见与未见关 · Multi-stage transfer</b></td>
  </tr>
</table>

动图来自真实权重的实机回放。多关视频在每关至多五次尝试中优先选通关或推进最远的一次。表中成绩覆盖全部评测回合。<br>
Clips are selected demonstrations. The tables use every scheduled evaluation episode, including failures.

## 实验结果 / 26 training runs

默认用最终权重 `final.pt`。每个种子、关卡、协议各 20 回合。Deterministic 固定开局，Noop 在开局执行 0–30 个随机空操作帧，Sticky 在 Noop 基础上以 0.15 概率沿用上一实际按键。每个决策最多持续四个 NES 帧。推进度用每局最远横坐标除以该关终点，通关另看碰旗标记。

Each cell uses 20 episodes per training seed, stage and protocol. Environment randomization and action selection are separate. Q agents use greedy actions. Actor–critic agents sample from the policy unless the decoding audit specifies otherwise. The ± terms below are sample standard deviations across training seeds.

### 主对照 / World 1-1 · 12 runs

三个训练种子为 42、123、2026。每组五百万步。成功局步数仅对通关回合统计。<br>
Five million decisions per run. Clear time counts decisions in successful episodes only.

| Model | Noop 通关 / clear | 推进 / progress | 原始回报 / raw return | 通关步数 / steps | Sticky clear | 小时 / h per seed |
|---|---:|---:|---:|---:|---:|---:|
| Double DQN | 30.00 ± 30.00% | 76.96% | 2303.37 | 324.25 | 8.33% | 8.61 |
| Rainbow-lite | **96.67 ± 5.77%** | **98.82%** | **3030.78** | **265.67** | 45.00% | 12.07 |
| A2C | 0.00 ± 0.00% | 25.69% | 735.30 | — | 0.00% | 1.94 |
| PPO | 85.00 ± 18.03% | 95.59% | 2919.28 | 318.79 | **53.33%** | **1.88** |

[主学习曲线 / Learning curves](report/figures/01_main_1_1_comparison.png) · [A2C / PPO stability](report/figures/03_diag_onpolicy_stability.png) · [Value timeline](report/figures/08_policy_value_timeline.png)

### 诊断与消融 / Six ablations · 12 runs

每项运行种子 42、123。比较列复用上面的主实验。除注明外均为 Noop 评测。<br>
Each ablation uses two seeds. Reference scores reuse the main runs and do not add to the count.

| 配置 / Configuration | 指标 / Metric | 结果 / Result | 对照与限制 / Reference and caveat |
|---|---|---:|---|
| [Vanilla DQN](configs/dqn_vanilla.yaml) | Q − discounted MC | +32.06 ± 2.56 | Double +20.15 → Rainbow-lite +0.38 |
| [PPO Raw](configs/ablation_ppo_raw_reward.yaml) | 通关 / clear · progress | 0.00% · 26.75% | Shaped 85.00% · 95.59% |
| [PPO Fixed](configs/ablation_ppo_fixed_start.yaml) | 固定 → Sticky clear | 67.50% → 30.00% | Random starts 85.00% → 53.33% |
| [PPO Sparse](configs/ablation_ppo_sparse.yaml) | 平均最远 / mean max x | 87.38 | 2.76% progress |
| [ICM Sparse](configs/ablation_icm_sparse.yaml) | Mean max x | 492.32 | 15.57% progress |
| [ICM Pure](configs/ablation_icm_pure_curiosity.yaml) | Mean max x | **1042.62** | 32.98% progress · zero extrinsic reward |

纯 ICM 把最远坐标均值推至 Sparse 的 **11.93 倍**，仍未通关。纯 ICM 使用八百万步，另两组各五百万步，预算和奖励权重均影响比较。<br>
Pure ICM explores farther while all three sparse or curiosity settings have zero clears. The 8M versus 5M step budgets preclude attributing the full ratio to curiosity alone.

[Q 估值 / Overestimation](report/figures/02_diag_dqn_overestimation.png) · [失败热图 / Failure locations](report/figures/04_world_1_1_death_heatmap.png) · [防背板 / Random starts](report/figures/05_ablation_antimemorization.png) · [好奇心 / Curiosity](report/figures/06_ablation_icm_curiosity.png)

### 跨关泛化 / Eight training stages and four held-out stages · 2 runs

每个骨干用种子 42 联合训练两千万步。单元格为关卡等权平均的 **通关率 / 推进度**，单位为百分比。<br>
One 20M-step run per encoder. Each cell gives **clear rate / mean progress** in percent, averaged equally across stages.

| PPO encoder | 已见 / Seen Noop | Seen Sticky | 未见 / Zero-shot Noop | Zero-shot Sticky |
|---|---:|---:|---:|---:|
| NatureCNN | **55.00 / 81.10** | **33.12 / 63.78** | 0.00 / 16.72 | 0.00 / 15.99 |
| IMPALA-ResNet | 41.88 / 78.52 | 21.88 / 57.62 | **0.00 / 23.78** | **0.00 / 23.05** |

训练关为 1-1、1-2、1-3、1-4、2-1、3-1、4-1、5-1。留出关为 2-3、2-4、6-1、8-1。IMPALA 的 Noop 未见推进高 **7.06 个百分点**，相对提升 **42.22%**。主要增量来自 6-1。两个模型在已见的 1-3 均只推进约 32%。

IMPALA gains 42.22% in relative held-out progress, driven largely by 6-1. Neither encoder clears a held-out stage. Both still struggle with the airborne platforms of 1-3. [逐关矩阵 / Stage matrix](report/figures/07_multistage_generalization_matrix.png) · [Grad-CAM](report/figures/09_gradcam_saliency_showcase.png)

## 按键死锁 / Greedy vs stochastic decoding

七份 `final.pt` × 三种环境 × 两种解码 × 20 局，均在 1-1。单元格为 **通关率 / 推进度 / 卡死率**，单位为百分比。PPO 和 A2C 每侧各 60 局，多关 IMPALA 每侧 20 局。<br>
Values are **clear / progress / stuck** in percent. Both decoders use the same trial seeds. Fixed starts and greedy actions may yield the same trajectory repeatedly.

| 模型 / Policy | Protocol | Greedy · argmax | Stochastic · sample |
|---|---|---:|---:|
| PPO | Deterministic | 66.67 / 97.40 / 33.33 | 85.00 / 95.79 / 0.00 |
| PPO | Noop | 3.33 / 90.16 / 96.67 | 85.00 / 95.59 / 0.00 |
| PPO | Sticky | 15.00 / 74.50 / 58.33 | 53.33 / 78.68 / 0.00 |
| A2C | Deterministic | 0.00 / 12.81 / 33.33 | 3.33 / 28.35 / 0.00 |
| A2C | Noop | 0.00 / 14.30 / 63.33 | 0.00 / 25.69 / 0.00 |
| A2C | Sticky | 0.00 / 13.79 / 55.00 | 0.00 / 21.58 / 0.00 |
| 多关 IMPALA | Deterministic | 100.00 / 100.00 / 0.00 | 90.00 / 97.20 / 0.00 |
| 多关 IMPALA | Noop | 100.00 / 100.00 / 0.00 | 85.00 / 93.53 / 0.00 |
| 多关 IMPALA | Sticky | 45.00 / 80.74 / 25.00 | 55.00 / 81.94 / 0.00 |

PPO 的 58 次 Noop 贪心卡死中，末 64 步有 36 局始终按住 A，另 22 局始终未按 A。将前 36 局和 A2C 的 38 局长按轨迹逐一重放，只松开一个决策周期的 A 键。全部 74 对的下一份四帧输入逐像素相同，再给相同指令，松键分支全部高出 14 像素。<br>
The policy can hold jump indefinitely or fail to press it at all. In 74 matched replays of held-jump stalls, a one-decision release produced the **same four-frame input** as the control. After the same next action, every release branch was 14 pixels higher. These are short interventions with subsequent commands fixed.

[逐种子对照 / 21 seed pairs](report/COURSE_REPORT.md#seed-pairs) · [卡死坐标 / All stall locations](report/COURSE_REPORT.md#stall-pixels) · [逐局数据 / Individual trials](outputs/decoding_diagnostics.json) · [干预分析 / Analysis](report/COURSE_REPORT.md#diagnosis)

![图 10 · Paired action-decoding audit](report/figures/10_diag_greedy_vs_stochastic_deadlock.png)

## 系统优化 / End-to-end PPO performance

RTX 6000D · 32 NES workers · 128 decisions per worker · 4 epochs × 8 minibatches · PyTorch 2.10.0+cu130

每一档叠加上一档改动。基线采用 spawn、逐步两次价值前向和 FP32。两轮顺序相反，每块先预热两次，再计时八次。整次 PPO 更新包含所有小批。吞吐包含采集、GAE 和更新。峰值只计 PyTorch 分配的张量。<br>
The benchmark synchronizes CUDA at timing boundaries. FP32 tiers preserve the original settings with `highest` matrix multiplication precision and TF32 allowed for cuDNN convolutions. Throughput divides total decisions by elapsed time over 16 measured rollouts per cell. Each speedup and memory reduction uses the baseline of the same backbone. The final tier uses BF16 with compilation disabled.

| Backbone | Cumulative change | env steps/s | PPO update ms | Peak MiB | Speedup | VRAM saved |
|---|---|---:|---:|---:|---:|---:|
| NatureCNN | Baseline | 664.5 | 952.7 | 272.7 | 1.000× | 0.00% |
| NatureCNN | ＋Single-pass GAE | 705.8 | 942.8 | 272.7 | 1.062× | 0.00% |
| NatureCNN | ＋SHM & pooling | 728.4 | 932.1 | 272.7 | 1.096× | 0.00% |
| NatureCNN | ＋BF16 AMP | 755.5 | 888.0 | 218.4 | 1.137× | 19.91% |
| IMPALA | Baseline | 496.3 | 2170.9 | 1198.5 | 1.000× | 0.00% |
| IMPALA | ＋Single-pass GAE | 559.5 | 2175.5 | 1198.5 | 1.127× | 0.00% |
| IMPALA | ＋SHM & pooling | 573.2 | 2164.5 | 1198.5 | 1.155× | 0.00% |
| IMPALA | ＋BF16 AMP | 572.9 | 1694.8 | 744.2 | 1.154× | 37.91% |

![图 11 · Measured PPO throughput, update latency and peak allocation](report/figures/11_systems_throughput_vram_benchmark.png)

IMPALA 在第三、四档的总吞吐基本持平。加入 BF16 后，每批更新平均少用 469.7 ms，采集与 GAE 则多用 473.8 ms，显存峰值下降 454.4 MiB。<br>
For IMPALA, BF16 saved 454.4 MiB versus the shared-memory FP32 tier. Faster updates were offset by longer collection and GAE. These timings cover a short training loop and do not measure learning quality.

常规观测直接从共享区以 NumPy 视图返回，管道发送控制消息和元数据。模拟器的可变屏幕仍需保护可能被下一帧覆盖的候选图像，跳帧池化为此复用原生连续缓冲。<br>
For sparse CUDA timeouts, only the affected workers supply images. A singleton is paired with itself and the small feature maps are padded before the dense layers to preserve the reduction shape. The shared-memory path avoids pickling frame stacks. Workers still write to the shared area, terminal observations are preserved and training batches still move to the GPU. See all [128 timed iterations](outputs/optimization_benchmark.json).

## 结构与参数 / Architecture

| 已训练模型 / Model | 参数量 / Parameters | 模块 / Breakdown |
|---|---:|---|
| NatureCNN · DQN | 1,687,719 | encoder 1,684,128 · Q 3,591 |
| NatureCNN · Dueling | 1,948,840 | encoder 1,684,128 · value 131,585 · advantage 133,127 |
| NatureCNN · Actor–Critic | 1,688,232 | encoder 1,684,128 · actor 3,591 · critic 513 |
| IMPALA · Actor–Critic | 2,084,824 | encoder 2,080,720 · actor 3,591 · critic 513 |
| ICM · auxiliary | 660,295 | encoder 360,992 · inverse 149,511 · forward 149,792 |

模型规模取自[原始评测报告](outputs/FINAL_METRICS_REPORT.md#models-and-compute)。输入是 `uint8 [B,4,84,84]`。策略使用图像，环境坐标用于构造奖励与指标。ICM 是独立辅助网络。<br>
The seven actions are idle, right, right+jump, right+run, right+jump+run, jump and left. Each baseline policy consumes pixels only. The optional action-conditioned model also receives its previous executed action.

| 路径 / Path | 功能 / Responsibility |
|---|---|
| [configs/](configs/) | YAML 继承、训练预算和实验开关 · Presets and ablations |
| [src/envs/](src/envs/) | NES 封装、奖赏、并行与关卡采样 · Wrappers, vector backends and stage selection |
| [src/models/](src/models/) | 视觉骨干、网络头、增强与好奇心 · Encoders, heads, augmentation, ICM and RND |
| [src/buffers/](src/buffers/) | 帧去重回放池、SumTree 与 GAE · Replay and rollout storage |
| [src/agents/](src/agents/) | TD 目标、策略和价值损失 · Objectives and optimizer updates |
| [src/training/](src/training/) | 采样、日志、精度和原子断点 · Collection, precision, logging and resume |
| [src/eval/](src/eval/) · [src/analysis/](src/analysis/) | 多协议评测、HUD、时间轴与 Grad-CAM · Evaluation and interpretation |
| [src/demo/](src/demo/) | 本地 Gradio 演示 · Local episode replay |
| [scripts/](scripts/) · [tests/](tests/) | 批处理、基准、制图和回归测试 · Launchers, benchmarks, figures and regression tests |
| [outputs/](outputs/) · [report/](report/) | 实测表、公式索引、课程报告和演示素材 · Data, source map and media |

<a id="quick-start"></a>
## 环境与快速验收 / Quick start

在 Linux x86-64 上准备 Conda 和 C++ 编译器。`nes-py` 从源码构建。仓库固定 Python 3.11、NumPy 1.26.4 和 PyTorch 2.10.0+cu130。首次安装执行第一行，已有 `rl-mario` 时从激活环境开始。路径按此工作站给出，其他主机可用 `conda env create -f environment.yml` 后按名称激活。

Use Linux, Conda and a C++ toolchain. The setup script targets `/data/miniconda3/envs/rl-mario`. Skip creation for an existing environment. Start Python with an empty `LD_LIBRARY_PATH` so the wheel resolves its bundled CUDA libraries.

```bash
bash scripts/setup_env.sh
source /data/miniconda3/etc/profile.d/conda.sh
conda activate /data/miniconda3/envs/rl-mario
export LD_LIBRARY_PATH=""
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pip check
ruff check .
pytest -q
python scripts/run_smoke_pipeline.py --device cuda
```

冒烟默认在临时目录运行 18 个配置，每个 4096 步，半程保存并恢复。它检查优化器、独立评测、基础九图、四组 GIF/MP4 和 Gradio 界面。无 GPU 时可用 `--device cpu` 验证基本流程。第 10、11 图由以下两项独立实测产生。

The smoke pipeline runs bounded training and restores each configuration halfway in a temporary directory. It removes its artifacts on success. The two Phase 6 figures have separate data-producing commands below. A fresh checkout includes published data and GIFs. Large checkpoints, per-run logs, TensorBoard events and MP4s stay local.

### 复现旧实验 / Reproducing the full study

正式训练耗时较长，使用新的绝对路径保存实验。第 5 阶段会在目标根目录重建报告、视频和图 01–09。勿把归档目录作为重建目标。DQN 批处理会并行运行前两个种子，显存受限时可逐种子使用 `python -m src.training.train_dqn`。

The following commands launch the full 26-run study. Use a fresh root and keep its path for resumption. Phase 5 writes reports and media under that root. For one run, select an individual config and seed.

```bash
exp=$(mktemp -d "$HOME/mario-study.XXXXXXXX")
printf '%s\n' "$exp"
bash scripts/run_phase2_main.sh --root "$exp" --resume
bash scripts/run_phase3_ablations.sh --root "$exp" --resume
bash scripts/run_phase4_multistage.sh --root "$exp" --resume
bash scripts/run_phase5_eval.sh "$exp"
```

`checkpoints/<run_id>_<seed>/latest.pt` 用于恢复，`final.pt` 用于统一评测。每组还有 `best_eval.pt` 和 10%、30%、60% 里程碑。训练日志位于 `outputs/runs/`，TensorBoard 使用 `outputs/tb/`。请仅加载自己信任的本地权重。

Resume with the same config and root. Full checkpoints include optimizer, RNG and current episode state, together with replay or auxiliary state where applicable. Use `final.pt` for comparable results. Load only trusted checkpoints.

### 独立评测与实测复现 / Isolated evaluation and benchmarks

下面的 `exp` 指向已有权重的实验根目录。权重在仓库内时先执行 `exp="$PWD"`。示例把额外评测写到新的工作区。符号链接只供诊断脚本读取权重和历史日志。只需系统基准时，创建 `audit` 目录后可直接运行最后一条命令。

Set `exp` to the absolute path of a study root containing the trained files. The audit writes its two JSON files and figures 10–11 into a new directory. The decoding grid requires the seven final checkpoints. Training context and the frozen gradient probe use the original event logs. The systems benchmark initializes fresh policies and needs no checkpoints.

```bash
audit=$(mktemp -d)
mkdir -p "$audit/outputs"
ln -s "$exp/checkpoints" "$audit/checkpoints"
ln -s "$exp/outputs/runs" "$audit/outputs/runs"

python -m src.eval.evaluate "$exp/checkpoints/main_ppo_42/final.pt" \
  --device cuda --episodes 20 --greedy --output "$audit/greedy.jsonl"
python -m src.eval.evaluate "$exp/checkpoints/main_ppo_42/final.pt" \
  --device cuda --episodes 20 --stochastic --output "$audit/stochastic.jsonl"
python scripts/diagnose_decoding_deadlock.py --root "$audit" --device cuda
python scripts/benchmark_optimizations.py --root "$audit" --progress "$audit/blocks.json"
```

已有实测 JSON 时，可在新的目录重绘图 10、11，不需要权重或重新计时。`--map-only` 只生成源码索引。<br>
To render the published data without a GPU or checkpoints, run these commands from the repository root.

```bash
preview=$(mktemp -d)
mkdir -p "$preview/outputs"
ln -s "$PWD/src" "$preview/src"
ln -s "$PWD/scripts" "$preview/scripts"
cp outputs/decoding_diagnostics.json outputs/optimization_benchmark.json "$preview/outputs/"
python scripts/diagnose_decoding_deadlock.py --root "$preview" --plot-only
python scripts/benchmark_optimizations.py --root "$preview" --plot-only
python scripts/generate_report_assets.py --root "$preview" --map-only
```

## v2 扩展 / Six new configurations

六项扩展只做单测与微型冒烟。暂无正式长训结果，均未计入前述 26 组。<br>
These are implemented hypotheses with bounded tests. They have no full-budget results yet.

| Batch | Config | 检验内容 / Question |
|---|---|---|
| `policy` | [ext_ppo_prev_action](configs/ext_ppo_prev_action.yaml) | 上次实际按键能否缓解长按锁死 · Can action memory reduce greedy stalls? |
| `policy` | [ext_rnd_pure_curiosity](configs/ext_rnd_pure_curiosity.yaml) | 零外奖 RND 对照 ICM · How far does RND explore? |
| `transfer` | [ext_multistage_impala_rad_plr](configs/ext_multistage_impala_rad_plr.yaml) | 随机平移与自适应采样 · Can shifts and adaptive sampling improve 1-3 and transfer? |
| `rainbow` | [ablation_rainbow_no_nstep](configs/ablation_rainbow_no_nstep.yaml) | 只改一步目标 · One-step targets |
| `rainbow` | [ablation_rainbow_no_per](configs/ablation_rainbow_no_per.yaml) | 只改均匀回放 · Uniform replay |
| `rainbow` | [ablation_rainbow_no_dueling](configs/ablation_rainbow_no_dueling.yaml) | 只改单流 Q 头 · Single-stream Q head |

```bash
bash scripts/run_phase6_extensions.sh --dry-run
SEEDS="42 123 2026" bash scripts/run_phase6_extensions.sh --batch policy --dry-run
```

脚本默认种子 42、自动续训。只有明确需要长训时才移除 `--dry-run` 并用 `--root` 指定新目录。<br>
Dry runs print commands only. Removing `--dry-run` starts long training with resume enabled. Use a separate `--root` for future experiments.

| 配置开关 / Setting | 默认值 / Default | 行为 / Behavior |
|---|---|---|
| `backend` | `spawn` | `shm` 使用共享像素区，`dummy` 进程内执行 · shared memory or serial execution |
| `single_pass_gae` | `true` | 复用下一步价值，单独处理截断 · reuse next values, bootstrap real timeout frames |
| `amp_bf16` | `false` | 支持 BF16 的 CUDA 设备可选混合精度 · optional CUDA autocast |
| `compile_model` | `false` | 原位编译并保留权重键名 · in-place `torch.compile` via `Module.compile` |
| `action_conditioning` | `false` | Actor 与 Critic 拼接上一步实际动作 · previous executed action, zero at reset |
| `random_shift_pad` | `0` | 设为 4 启用四帧一致的整数平移 · GPU integer crops aligned across frames |
| `curiosity_type` | 未设置 / unset | `icm` 或 `rnd`，兼容旧 `icm: true` · independent auxiliary optimizer |

开启任一加速开关 `amp_bf16` 或 `compile_model` 会放宽确定性算法限制并启用 cuDNN 自动调优。要复现默认数值路径，保持两者关闭。<br>
Both acceleration switches are opt-in. Enabling either relaxes deterministic algorithms and turns on cuDNN benchmarking. For a separate compiled benchmark use `--compile-model` with a fresh output and progress path.

## 本地演示 / Gradio replay

```bash
python -m src.demo.web_demo --root "$exp" --port 7860
```

打开 [127.0.0.1:7860](http://127.0.0.1:7860)，选择本地权重、关卡和种子。按 `Run episode` 查看 HUD、回合指标和价值曲线，可选 Grad-CAM。复现按键差异时，选 `main_ppo_42/final.pt` 与 1-1，开启随机开局，Sticky 置零，固定同一种子切换 Greedy 与 Stochastic。若下拉列表为空，请确认所选根目录下含 `checkpoints/`。

Choose a checkpoint, stage, seed, random starts, sticky probability and decoding mode. Keep the seed fixed when comparing decoders. The server binds to localhost, writes new uniquely named MP4 files under `outputs/videos/` in the selected root and does not publish a public link.

[MIT](LICENSE) applies to the repository code. Super Mario Bros. and its game assets belong to their respective owners.
