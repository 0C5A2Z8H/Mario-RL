# Code and algorithm map

| Concept | Formula | Symbol | Source lines |
|---|---|---|---|
| Bellman / Double target | y = R + γⁿ Q_target(s′, argmax Q_online(s′, ·)) | `td_targets` | [src/agents/dqn.py:7–14](../src/agents/dqn.py#L7-L14) |
| Dueling Q | Q = V + A − meanₐ A | `DuelingQNetwork.forward` | [src/models/q_network.py:25–29](../src/models/q_network.py#L25-L29) |
| N-step boundaries | R = Σ γᵏ rₜ₊ₖ; bootstrap = γⁿ (1 − terminated) | `NStepAccumulator.add` | [src/buffers/replay_buffer.py:26–46](../src/buffers/replay_buffer.py#L26-L46) |
| SumTree priority search | P(i) = pᵢ / Σ pⱼ | `SumTree.find` | [src/buffers/replay_buffer.py:81–90](../src/buffers/replay_buffer.py#L81-L90) |
| PER importance weights | wᵢ ∝ (N P(i))⁻ᵝ | `PrioritizedReplayBuffer.sample` | [src/buffers/replay_buffer.py:216–226](../src/buffers/replay_buffer.py#L216-L226) |
| GAE | Aₜ = δₜ + γλ (1 − episode_end) Aₜ₊₁ | `compute_gae` | [src/buffers/rollout_buffer.py:6–17](../src/buffers/rollout_buffer.py#L6-L17) |
| A2C loss | L = −E[log π(a∣s) A] + cᵥ Lᵥ − cₕ H | `a2c_update` | [src/agents/a2c.py:18–63](../src/agents/a2c.py#L18-L63) |
| PPO policy and value clipping | Lπ = −E[min(ρ A, clip(ρ, 1−ε, 1+ε) A)] | `ppo_objective` | [src/agents/ppo.py:10–38](../src/agents/ppo.py#L10-L38) |
| ICM inverse / forward dynamics | rᵢ = η ‖f(φ(s),a) − φ(s′)‖² / 2 | `ICMModule.forward` | [src/models/icm.py:32–40](../src/models/icm.py#L32-L40) |
| ICM auxiliary objective | L = (1−β) CE(a, â) + β L_forward | `ICMModule.loss` | [src/models/icm.py:46–56](../src/models/icm.py#L46-L56) |
| Grad-CAM | Lᵃ = ReLU(Σₖ meanᵢⱼ(∂yᵃ/∂Aᵏᵢⱼ) Aᵏ) | `grad_cam` | [src/analysis/saliency.py:8–24](../src/analysis/saliency.py#L8-L24) |
| Spawn vector sampler | N independent environments; Δsteps = N per vector tick | `SubprocVecEnv.__init__` | [src/envs/vec_env.py:169–185](../src/envs/vec_env.py#L169-L185) |
| Auto-reset terminal observation | Vbootstrap = (1−terminated) V(terminal_obs) | `_transition` | [src/envs/vec_env.py:12–23](../src/envs/vec_env.py#L12-L23) |
