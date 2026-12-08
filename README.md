# Super Mario Bros · 深度强化学习

纯 PyTorch 实现 Vanilla DQN、Double DQN、Rainbow-lite、A2C、PPO 和 ICM。单关基准使用 NatureCNN 与 7 个手柄动作。多关 PPO 在 8 个训练关上比较 NatureCNN 和 IMPALA-ResNet，并保留 4 个未见关。本轮交付为环境、算法和完整流水线的工程验收。正式训练结果待后续实验产生。

This project implements value-based and actor–critic agents from scratch. Training uses stacked grayscale NES frames. Evaluation reports flag clears, horizontal progress, unshaped return, score and clear time under deterministic, random no-op and sticky-action protocols. The phase gates and experiment matrix are in [PLAN.md](PLAN.md).

## 安装与验收 / Setup and verification

在 Linux x86-64 上安装 Conda 和 C++ 编译器，然后从仓库根目录执行下列命令。安装时 nes-py 从源码编译。锁文件固定 Python 3.11、NumPy 1.26.4 与 PyTorch 2.10.0+cu130。激活后将使用环境自带的 CUDA 运行库；该主机的系统 CUDA 13.0 与 wheel 中的 cuBLAS Lt 版本有差异。

```bash
bash scripts/setup_env.sh
source /data/miniconda3/etc/profile.d/conda.sh
conda activate rl-mario
python -m pip check
ruff check .
python -m pytest -q
python scripts/smoke_test_env.py
python scripts/count_params.py --device cuda --json outputs/model_parameters.json
python scripts/run_smoke_pipeline.py --device cuda
```

The 32-worker probe writes its timing method, device measurements and stage checks to [throughput_probe.json](outputs/throughput_probe.json). The micro pipeline trains each configuration for 4,096 environment decisions, resumes it halfway, evaluates held-out stages, and checks plots, video, GIF and reports in a temporary directory. One environment step repeats an action for up to four NES frames.

## 代码与复现 / Code and reproduction

| Directory | Contents |
|---|---|
| `configs/` | Single-stage baselines, reward and start-state ablations, 8+4 transfer settings |
| `src/envs/` | Five-value Gym API, exact reward accounting, frame processing, spawn vector environments |
| `src/models/`, `src/buffers/`, `src/agents/` | Encoders, policy/value heads, curiosity, replay, GAE and optimizers |
| `src/training/` | Rollout collection, logging, evaluation, atomic checkpoints and RNG restoration |
| `src/eval/`, `src/analysis/` | Three-protocol evaluation, HUD video, Grad-CAM and value timelines |
| `src/demo/` | Local Gradio replay of saved policies |
| `scripts/`, `tests/` | Probes, experiment entry points, figures, reports and regression tests |

算法公式、函数与源码位置见 [CODE_ALGORITHM_MAP.md](outputs/CODE_ALGORITHM_MAP.md)。参数与单批前向耗时见 [model_parameters.json](outputs/model_parameters.json)。

Checkpoints use `checkpoints/<run_id>_<seed>/`. Resume the original configuration with the trainer's `--resume` switch. The latest checkpoint includes optimizer state, target networks, replay or curiosity statistics, RNGs and the vector environments' current episodes. JSONL logs live under `outputs/runs/` and TensorBoard under `outputs/tb/`. Given trained weights, `python -m src.eval.evaluate --help` describes offline evaluation and `python -m src.demo.web_demo --port 7860` opens the local replay interface.

MIT applies to repository code. Super Mario Bros and its game assets belong to their respective owners.

## 批量评测 / Batch evaluation

`bash scripts/run_phase5_eval.sh [实验根目录]` 默认评测每个训练目录的 `final.pt`（跳过 `latest.pt` 与已有结果；可用 `EVAL_TARGETS="final.pt best_eval.pt"`、`EVAL_ALL=1`、`FORCE=1` 覆盖），为每个 checkpoint 写入独立的 JSONL，再生成图、视频与报告。默认使用 CUDA 推理，每档评测 20 回合、最多 10 个 NES 子进程。可通过 `DEVICE`、`EVAL_EPISODES`、`EVAL_NUM_ENVS` 调整。报告使用各个种子的 `final.pt` 进行汇总，展示用权重优先选 seed 42。在线评测可在训练配置中设置 `eval_num_envs`。
