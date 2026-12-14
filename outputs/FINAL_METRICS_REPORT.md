# Mario RL evaluation

## Models and compute

| Model | Parameters | Module counts and shares |
|---|---:|---|
| NatureCNN-DQN | 1,687,719 | encoder 1,684,128 (99.8%), head 3,591 (0.2%) |
| NatureCNN-Dueling | 1,948,840 | encoder 1,684,128 (86.4%), value 131,585 (6.8%), advantage 133,127 (6.8%) |
| NatureCNN-AC | 1,688,232 | encoder 1,684,128 (99.8%), actor 3,591 (0.2%), critic 513 (0.0%) |
| IMPALA-AC | 2,084,824 | encoder 2,080,720 (99.8%), actor 3,591 (0.2%), critic 513 (0.0%) |
| ICMModule | 660,295 | encoder 360,992 (54.7%), inverse_model 149,511 (22.6%), forward_model 149,792 (22.7%) |

Accumulated run time across all seeds: 130.461 hours.

Measured throughput and memory (probe JSON)

```json

{
  "versions": {
    "torch": "2.10.0+cu130",
    "numpy": "1.26.4",
    "gym": "0.26.2",
    "nes-py": "8.2.1",
    "gym-super-mario-bros": "7.4.0"
  },
  "stage_endpoints": {
    "1-1": {
      "terminal_x": 3161,
      "flag_get": true,
      "terminated": true,
      "game_mode": 1,
      "area_types": [
        1
      ],
      "frames": 1796
    },
    "1-2": {
      "terminal_x": 3161,
      "flag_get": true,
      "terminated": true,
      "game_mode": 1,
      "area_types": [
        2,
        1
      ],
      "frames": 1609
    },
    "1-3": {
      "terminal_x": 2425,
      "flag_get": true,
      "terminated": true,
      "game_mode": 1,
      "area_types": [
        1
      ],
      "frames": 1119
    },
    "1-4": {
      "terminal_x": 2244,
      "flag_get": true,
      "terminated": true,
      "game_mode": 2,
      "area_types": [
        3
      ],
      "frames": 1273
    },
    "2-1": {
      "terminal_x": 3193,
      "flag_get": true,
      "terminated": true,
      "game_mode": 1,
      "area_types": [
        1
      ],
      "frames": 1814
    },
    "3-1": {
      "terminal_x": 3193,
      "flag_get": true,
      "terminated": true,
      "game_mode": 1,
      "area_types": [
        1
      ],
      "frames": 1814
    },
    "4-1": {
      "terminal_x": 3593,
      "flag_get": true,
      "terminated": true,
      "game_mode": 1,
      "area_types": [
        1
      ],
      "frames": 2043
    },
    "5-1": {
      "terminal_x": 3177,
      "flag_get": true,
      "terminated": true,
      "game_mode": 1,
      "area_types": [
        1
      ],
      "frames": 1805
    },
    "2-3": {
      "terminal_x": 3593,
      "flag_get": true,
      "terminated": true,
      "game_mode": 1,
      "area_types": [
        1
      ],
      "frames": 2043
    },
    "2-4": {
      "terminal_x": 2244,
      "flag_get": true,
      "terminated": true,
      "game_mode": 2,
      "area_types": [
        3
      ],
      "frames": 1273
    },
    "6-1": {
      "terminal_x": 2969,
      "flag_get": true,
      "terminated": true,
      "game_mode": 1,
      "area_types": [
        1
      ],
      "frames": 1686
    },
    "8-1": {
      "terminal_x": 6009,
      "flag_get": true,
      "terminated": true,
      "game_mode": 1,
      "area_types": [
        1
      ],
      "frames": 3423
    }
  },
  "endpoint_protocol": "RAM-assisted traversal; original flagpole/axe collisions; excluded from policy metrics",
  "headless_video": {
    "mp4_frames": 24,
    "gif_frames": 24,
    "mp4_bytes": 16879,
    "gif_bytes": 52335
  },
  "num_envs": 32,
  "frame_skip": 4,
  "warmup_vector_steps": 16,
  "measured_env_steps": 8192,
  "elapsed_seconds": 9.919925442023668,
  "env_steps_per_second": 825.8126583589351,
  "method": "spawn NES + NatureCNN CUDA action sampling, no optimizer",
  "cuda_device": "NVIDIA RTX 6000D",
  "capability": [
    12,
    0
  ],
  "torch_cuda": "13.0",
  "peak_reserved_bytes": 48234496,
  "peak_allocated_bytes": 28163584
}

```

## World 1-1 main comparison

| run_id | protocol | Seeds | flag_pct | max_x_pos | stage_progress_pct | raw_return | cleared_steps | score | hours |
|---|---|---|---|---|---|---|---|---|---|
| main_a2c | deterministic | 3 | 3.33 ± 2.89 | 896.15 ± 135.19 | 28.35 ± 4.28 | 817.87 ± 132.73 | 519.50 ± 38.89 | 188.33 ± 40.72 | 1.94 ± 0.05 |
| main_a2c | noop | 3 | 0.00 ± 0.00 | 811.98 ± 48.65 | 25.69 ± 1.54 | 735.30 ± 48.53 | — | 185.00 ± 80.47 | 1.94 ± 0.05 |
| main_a2c | sticky | 3 | 0.00 ± 0.00 | 682.10 ± 50.50 | 21.58 ± 1.60 | 609.87 ± 49.44 | — | 136.67 ± 27.54 | 1.94 ± 0.05 |
| main_ddqn | deterministic | 3 | 0.00 ± 0.00 | 2726.67 ± 598.59 | 86.26 ± 18.94 | 2528.33 ± 499.54 | — | 566.67 ± 416.33 | 8.61 ± 0.18 |
| main_ddqn | noop | 3 | 30.00 ± 30.00 | 2432.82 ± 176.59 | 76.96 ± 5.59 | 2303.37 ± 190.66 | 324.25 ± 0.59 | 666.67 ± 225.41 | 8.61 ± 0.18 |
| main_ddqn | sticky | 3 | 8.33 ± 7.64 | 1904.95 ± 291.76 | 60.26 ± 9.23 | 1785.35 ± 283.19 | 315.33 ± 17.44 | 465.00 ± 88.46 | 8.61 ± 0.18 |
| main_ppo | deterministic | 3 | 85.00 ± 13.23 | 3027.98 ± 116.40 | 95.79 ± 3.68 | 2925.30 ± 117.31 | 319.44 ± 14.57 | 258.33 ± 109.70 | 1.88 ± 0.01 |
| main_ppo | noop | 3 | 85.00 ± 18.03 | 3021.53 ± 160.53 | 95.59 ± 5.08 | 2919.28 ± 162.43 | 318.79 ± 17.71 | 241.67 ± 108.90 | 1.88 ± 0.01 |
| main_ppo | sticky | 3 | 53.33 ± 7.64 | 2487.20 ± 81.62 | 78.68 ± 2.58 | 2388.12 ± 78.41 | 334.33 ± 9.91 | 240.00 ± 80.47 | 1.88 ± 0.01 |
| main_rainbow | deterministic | 3 | 66.67 ± 57.74 | 2787.33 ± 647.21 | 88.18 ± 20.47 | 2696.33 ± 645.48 | 264.00 ± 0.00 | 1133.33 ± 57.74 | 12.07 ± 0.20 |
| main_rainbow | noop | 3 | 96.67 ± 5.77 | 3123.63 ± 64.72 | 98.82 ± 2.05 | 3030.78 ± 65.02 | 265.67 ± 2.64 | 1318.33 ± 123.52 | 12.07 ± 0.20 |
| main_rainbow | sticky | 3 | 45.00 ± 10.00 | 2378.25 ± 287.23 | 75.24 ± 9.09 | 2281.65 ± 279.11 | 287.66 ± 4.35 | 795.00 ± 73.99 | 12.07 ± 0.20 |

## Q estimates and returns

| run_id | protocol | Seeds | predicted_mean_q | empirical_mc_return | q_gap |
|---|---|---|---|---|---|
| diag_vanilla_dqn | deterministic | 2 | 81.94 ± 46.54 | 18.07 ± 10.05 | 63.87 ± 56.59 |
| diag_vanilla_dqn | noop | 2 | 65.02 ± 6.83 | 32.97 ± 4.27 | 32.06 ± 2.56 |
| diag_vanilla_dqn | sticky | 2 | 71.09 ± 10.13 | 33.57 ± 10.18 | 37.52 ± 0.05 |
| main_ddqn | deterministic | 3 | 55.91 ± 33.86 | 37.76 ± 21.37 | 18.15 ± 12.54 |
| main_ddqn | noop | 3 | 58.62 ± 13.39 | 38.47 ± 9.67 | 20.15 ± 5.95 |
| main_ddqn | sticky | 3 | 60.83 ± 9.50 | 30.84 ± 2.43 | 29.99 ± 11.87 |
| main_rainbow | deterministic | 3 | 86.10 ± 10.89 | 74.30 ± 10.25 | 11.80 ± 21.14 |
| main_rainbow | noop | 3 | 79.85 ± 0.31 | 79.47 ± 1.49 | 0.38 ± 1.56 |
| main_rainbow | sticky | 3 | 75.59 ± 9.62 | 60.38 ± 7.44 | 15.21 ± 2.93 |

## Reward shaping

| run_id | protocol | Seeds | flag_pct | max_x_pos | stage_progress_pct | raw_return | cleared_steps | score | hours |
|---|---|---|---|---|---|---|---|---|---|
| diag_ppo_raw_rew | deterministic | 2 | 0.00 ± 0.00 | 859.62 ± 215.49 | 27.19 ± 6.82 | 783.08 ± 205.38 | — | 77.50 ± 109.60 | 2.33 ± 0.22 |
| diag_ppo_raw_rew | noop | 2 | 0.00 ± 0.00 | 845.65 ± 194.24 | 26.75 ± 6.14 | 769.30 ± 184.98 | — | 80.00 ± 113.14 | 2.33 ± 0.22 |
| diag_ppo_raw_rew | sticky | 2 | 0.00 ± 0.00 | 803.05 ± 132.79 | 25.40 ± 4.20 | 724.70 ± 121.55 | — | 45.00 ± 63.64 | 2.33 ± 0.22 |
| main_ppo | deterministic | 3 | 85.00 ± 13.23 | 3027.98 ± 116.40 | 95.79 ± 3.68 | 2925.30 ± 117.31 | 319.44 ± 14.57 | 258.33 ± 109.70 | 1.88 ± 0.01 |
| main_ppo | noop | 3 | 85.00 ± 18.03 | 3021.53 ± 160.53 | 95.59 ± 5.08 | 2919.28 ± 162.43 | 318.79 ± 17.71 | 241.67 ± 108.90 | 1.88 ± 0.01 |
| main_ppo | sticky | 3 | 53.33 ± 7.64 | 2487.20 ± 81.62 | 78.68 ± 2.58 | 2388.12 ± 78.41 | 334.33 ± 9.91 | 240.00 ± 80.47 | 1.88 ± 0.01 |

## Start randomization

| run_id | protocol | Seeds | flag_pct | max_x_pos | stage_progress_pct | raw_return | cleared_steps | score | hours |
|---|---|---|---|---|---|---|---|---|---|
| diag_ppo_fixed | deterministic | 2 | 67.50 ± 17.68 | 2882.70 ± 198.20 | 91.20 ± 6.27 | 2778.62 ± 196.40 | 319.62 ± 0.10 | 347.50 ± 17.68 | 1.61 ± 0.00 |
| diag_ppo_fixed | noop | 2 | 65.00 ± 14.14 | 2817.03 ± 283.37 | 89.12 ± 8.96 | 2714.75 ± 281.43 | 324.17 ± 6.84 | 297.50 ± 45.96 | 1.61 ± 0.00 |
| diag_ppo_fixed | sticky | 2 | 30.00 ± 28.28 | 2137.25 ± 559.11 | 67.61 ± 17.69 | 2042.00 ± 548.93 | 338.10 ± 16.40 | 282.50 ± 67.18 | 1.61 ± 0.00 |
| main_ppo | deterministic | 3 | 85.00 ± 13.23 | 3027.98 ± 116.40 | 95.79 ± 3.68 | 2925.30 ± 117.31 | 319.44 ± 14.57 | 258.33 ± 109.70 | 1.88 ± 0.01 |
| main_ppo | noop | 3 | 85.00 ± 18.03 | 3021.53 ± 160.53 | 95.59 ± 5.08 | 2919.28 ± 162.43 | 318.79 ± 17.71 | 241.67 ± 108.90 | 1.88 ± 0.01 |
| main_ppo | sticky | 3 | 53.33 ± 7.64 | 2487.20 ± 81.62 | 78.68 ± 2.58 | 2388.12 ± 78.41 | 334.33 ± 9.91 | 240.00 ± 80.47 | 1.88 ± 0.01 |

## Curiosity

| run_id | protocol | Seeds | flag_pct | max_x_pos | stage_progress_pct | inverse_acc |
|---|---|---|---|---|---|---|
| diag_icm_pure | deterministic | 2 | 0.00 ± 0.00 | 1056.92 ± 68.98 | 33.44 ± 2.18 | 0.55 ± 0.01 |
| diag_icm_pure | noop | 2 | 0.00 ± 0.00 | 1042.62 ± 15.59 | 32.98 ± 0.49 | 0.55 ± 0.01 |
| diag_icm_pure | sticky | 2 | 0.00 ± 0.00 | 993.60 ± 61.66 | 31.43 ± 1.95 | 0.55 ± 0.01 |
| diag_icm_sparse | deterministic | 2 | 0.00 ± 0.00 | 505.45 ± 128.48 | 15.99 ± 4.06 | 0.43 ± 0.01 |
| diag_icm_sparse | noop | 2 | 0.00 ± 0.00 | 492.32 ± 37.02 | 15.57 ± 1.17 | 0.43 ± 0.01 |
| diag_icm_sparse | sticky | 2 | 0.00 ± 0.00 | 569.38 ± 13.12 | 18.01 ± 0.41 | 0.43 ± 0.01 |
| diag_ppo_sparse | deterministic | 2 | 0.00 ± 0.00 | 87.57 ± 56.96 | 2.77 ± 1.80 | — |
| diag_ppo_sparse | noop | 2 | 0.00 ± 0.00 | 87.38 ± 56.67 | 2.76 ± 1.79 | — |
| diag_ppo_sparse | sticky | 2 | 0.00 ± 0.00 | 98.43 ± 49.11 | 3.11 ± 1.55 | — |

## Multi-stage comparison by stage

| run_id | protocol | stage | Seeds | flag_pct | stage_progress_pct |
|---|---|---|---|---|---|
| multi_ppo_impala | noop | 1-1 | 1 | 85.00 | 93.53 |
| multi_ppo_impala | noop | 1-2 | 1 | 5.00 | 88.07 |
| multi_ppo_impala | noop | 1-3 | 1 | 0.00 | 32.08 |
| multi_ppo_impala | noop | 1-4 | 1 | 80.00 | 92.37 |
| multi_ppo_impala | noop | 2-1 | 1 | 5.00 | 68.12 |
| multi_ppo_impala | noop | 2-3 | 1 | 0.00 | 28.35 |
| multi_ppo_impala | noop | 2-4 | 1 | 0.00 | 20.37 |
| multi_ppo_impala | noop | 3-1 | 1 | 10.00 | 74.13 |
| multi_ppo_impala | noop | 4-1 | 1 | 90.00 | 96.20 |
| multi_ppo_impala | noop | 5-1 | 1 | 60.00 | 83.65 |
| multi_ppo_impala | noop | 6-1 | 1 | 0.00 | 37.77 |
| multi_ppo_impala | noop | 8-1 | 1 | 0.00 | 8.64 |
| multi_ppo_impala | sticky | 1-1 | 1 | 55.00 | 81.94 |
| multi_ppo_impala | sticky | 1-2 | 1 | 5.00 | 68.47 |
| multi_ppo_impala | sticky | 1-3 | 1 | 0.00 | 31.20 |
| multi_ppo_impala | sticky | 1-4 | 1 | 35.00 | 55.80 |
| multi_ppo_impala | sticky | 2-1 | 1 | 0.00 | 44.39 |
| multi_ppo_impala | sticky | 2-3 | 1 | 0.00 | 27.57 |
| multi_ppo_impala | sticky | 2-4 | 1 | 0.00 | 20.51 |
| multi_ppo_impala | sticky | 3-1 | 1 | 0.00 | 45.66 |
| multi_ppo_impala | sticky | 4-1 | 1 | 65.00 | 79.25 |
| multi_ppo_impala | sticky | 5-1 | 1 | 15.00 | 54.22 |
| multi_ppo_impala | sticky | 6-1 | 1 | 0.00 | 34.58 |
| multi_ppo_impala | sticky | 8-1 | 1 | 0.00 | 9.53 |
| multi_ppo_nature | noop | 1-1 | 1 | 90.00 | 95.14 |
| multi_ppo_nature | noop | 1-2 | 1 | 100.00 | 100.00 |
| multi_ppo_nature | noop | 1-3 | 1 | 0.00 | 32.11 |
| multi_ppo_nature | noop | 1-4 | 1 | 90.00 | 99.94 |
| multi_ppo_nature | noop | 2-1 | 1 | 5.00 | 52.53 |
| multi_ppo_nature | noop | 2-3 | 1 | 0.00 | 29.58 |
| multi_ppo_nature | noop | 2-4 | 1 | 0.00 | 19.24 |
| multi_ppo_nature | noop | 3-1 | 1 | 25.00 | 85.55 |
| multi_ppo_nature | noop | 4-1 | 1 | 100.00 | 100.00 |
| multi_ppo_nature | noop | 5-1 | 1 | 30.00 | 83.52 |
| multi_ppo_nature | noop | 6-1 | 1 | 0.00 | 13.54 |
| multi_ppo_nature | noop | 8-1 | 1 | 0.00 | 4.54 |
| multi_ppo_nature | sticky | 1-1 | 1 | 70.00 | 89.83 |
| multi_ppo_nature | sticky | 1-2 | 1 | 45.00 | 71.67 |
| multi_ppo_nature | sticky | 1-3 | 1 | 0.00 | 30.76 |
| multi_ppo_nature | sticky | 1-4 | 1 | 70.00 | 87.15 |
| multi_ppo_nature | sticky | 2-1 | 1 | 0.00 | 44.30 |
| multi_ppo_nature | sticky | 2-3 | 1 | 0.00 | 29.06 |
| multi_ppo_nature | sticky | 2-4 | 1 | 0.00 | 17.44 |
| multi_ppo_nature | sticky | 3-1 | 1 | 5.00 | 47.10 |
| multi_ppo_nature | sticky | 4-1 | 1 | 65.00 | 80.76 |
| multi_ppo_nature | sticky | 5-1 | 1 | 10.00 | 58.70 |
| multi_ppo_nature | sticky | 6-1 | 1 | 0.00 | 13.48 |
| multi_ppo_nature | sticky | 8-1 | 1 | 0.00 | 3.98 |

## Multi-stage comparison by split

| run_id | protocol | split | Seeds | flag_pct | stage_progress_pct |
|---|---|---|---|---|---|
| multi_ppo_impala | noop | Seen | 1 | 41.88 | 78.52 |
| multi_ppo_impala | noop | Zero-shot | 1 | 0.00 | 23.78 |
| multi_ppo_impala | sticky | Seen | 1 | 21.88 | 57.62 |
| multi_ppo_impala | sticky | Zero-shot | 1 | 0.00 | 23.05 |
| multi_ppo_nature | noop | Seen | 1 | 55.00 | 81.10 |
| multi_ppo_nature | noop | Zero-shot | 1 | 0.00 | 16.72 |
| multi_ppo_nature | sticky | Seen | 1 | 33.12 | 63.78 |
| multi_ppo_nature | sticky | Zero-shot | 1 | 0.00 | 15.99 |

## Failure analysis

| Run | Ending causes | Most common death locations (100 px) |
|---|---|---|
| diag_icm_pure | died 98.3%, stuck 1.7% | 1100–1199: 34, 800–899: 18, 1400–1499: 16 |
| diag_icm_sparse | died 46.7%, stuck 51.7%, timeout 1.7% | 200–299: 26, 700–799: 9, 800–899: 7 |
| diag_ppo_fixed | flag 54.2%, died 45.8% | 2400–2499: 19, 1700–1799: 7, 2700–2799: 5 |
| diag_ppo_raw_rew | died 100.0% | 700–799: 62, 600–699: 13, 1100–1199: 12 |
| diag_ppo_sparse | stuck 100.0% | — |
| diag_vanilla_dqn | died 55.0%, stuck 39.2%, flag 5.8% | 300–399: 28, 1700–1799: 7, 2000–2099: 6 |
| main_a2c | died 98.9%, flag 1.1% | 300–399: 45, 600–699: 37, 700–799: 27 |
| main_ddqn | stuck 43.9%, flag 12.8%, died 43.3% | 2000–2099: 24, 1400–1499: 9, 1700–1799: 8 |
| main_ppo | flag 74.4%, died 25.6% | 2400–2499: 20, 1500–1599: 7, 1700–1799: 6 |
| main_rainbow | flag 69.4%, died 28.3%, stuck 2.2% | 2000–2099: 24, 1700–1799: 7, 2400–2499: 7 |
| multi_ppo_impala | died 72.9%, flag 21.2%, stuck 5.8% | 700–799: 45, 400–499: 40, 500–599: 36 |
| multi_ppo_nature | flag 29.4%, died 70.2%, stuck 0.4% | 300–399: 48, 200–299: 45, 700–799: 40 |
