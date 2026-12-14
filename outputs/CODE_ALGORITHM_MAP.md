# Code and algorithm map

| Concept | Formula | Symbol | Source lines |
|---|---|---|---|
| Frame-skip raw reward | Σ clip(Δx − Δclock − 15 death, −15, 15) | `SkipFrameWrapper.step` | [src/envs/wrappers.py:91–113](../src/envs/wrappers.py#L91-L113) |
| Extrinsic reward modes | shaped = clip((Δx − 0.1 Δclock + 50 flag − 15 death + 0.02 Δscore)/10, −5, 10); pure = 0 | `MarioRewardWrapper.step` | [src/envs/wrappers.py:131–175](../src/envs/wrappers.py#L131-L175) |
| Shared Actor-Critic | logits = Wπ h + bπ; V = Wᵥ h + bᵥ | `ActorCriticNet.forward` | [src/models/actor_critic.py:14–16](../src/models/actor_critic.py#L14-L16) |
| Categorical policy | π = softmax(logits); a ∼ π(·∣s) | `ActorCriticNet.get_action_and_value` | [src/models/actor_critic.py:21–26](../src/models/actor_critic.py#L21-L26) |
| Bellman / Double target | y = R + γⁿ Q_target(s′, argmax Q_online(s′, ·)) | `td_targets` | [src/agents/dqn.py:7–14](../src/agents/dqn.py#L7-L14) |
| Dueling Q | Q = V + A − meanₐ A | `DuelingQNetwork.forward` | [src/models/q_network.py:25–29](../src/models/q_network.py#L25-L29) |
| N-step boundaries | R = Σ γᵏ rₜ₊ₖ; bootstrap = γⁿ (1 − terminated) | `NStepAccumulator.add` | [src/buffers/replay_buffer.py:28–48](../src/buffers/replay_buffer.py#L28-L48) |
| SumTree priority search | P(i) = pᵢ / Σ pⱼ | `SumTree.find_many` | [src/buffers/replay_buffer.py:86–101](../src/buffers/replay_buffer.py#L86-L101) |
| PER importance weights | wᵢ ∝ (N P(i))⁻ᵝ | `PrioritizedReplayBuffer.sample` | [src/buffers/replay_buffer.py:299–309](../src/buffers/replay_buffer.py#L299-L309) |
| GAE | Aₜ = δₜ + γλ (1 − episode_end) Aₜ₊₁ | `compute_gae` | [src/buffers/rollout_buffer.py:6–17](../src/buffers/rollout_buffer.py#L6-L17) |
| A2C loss | L = −E[log π(a∣s) A] + cᵥ Lᵥ − cₕ H | `a2c_update` | [src/agents/a2c.py:18–63](../src/agents/a2c.py#L18-L63) |
| PPO policy and value clipping | Lπ = −E[min(ρ A, clip(ρ, 1−ε, 1+ε) A)] | `ppo_objective` | [src/agents/ppo.py:10–38](../src/agents/ppo.py#L10-L38) |
| ICM inverse / forward dynamics | rᵢ = η ‖f(φ(s),a) − φ(s′)‖² / 2 | `ICMModule.forward` | [src/models/icm.py:32–40](../src/models/icm.py#L32-L40) |
| ICM auxiliary objective | L = (1−β) CE(a, â) + β L_forward | `ICMModule.loss` | [src/models/icm.py:46–56](../src/models/icm.py#L46-L56) |
| Grad-CAM | Lᵃ = ReLU(Σₖ meanᵢⱼ(∂yᵃ/∂Aᵏᵢⱼ) Aᵏ) | `grad_cam` | [src/analysis/saliency.py:8–30](../src/analysis/saliency.py#L8-L30) |
| Spawn vector sampler | N independent environments; Δsteps = N per vector tick | `SubprocVecEnv.__init__` | [src/envs/vec_env.py:194–210](../src/envs/vec_env.py#L194-L210) |
| Auto-reset terminal observation | Vbootstrap = (1−terminated) V(terminal_obs) | `_transition` | [src/envs/vec_env.py:12–23](../src/envs/vec_env.py#L12-L23) |
