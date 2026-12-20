# Code and algorithm map

| Concept | Formula | Symbol | Source lines |
|---|---|---|---|
| Action actually executed | aᵉₜ = aᵉₜ₋₁ with probability p, otherwise aₜ | `StickyActionWrapper.step` | [src/envs/wrappers.py:38–44](../src/envs/wrappers.py#L38-L44) |
| Packed NES frame pooling | pool = max(frameₖ₋₁, frameₖ) over the last two actual frames | `SkipFrameWrapper._keep` | [src/envs/wrappers.py:113–126](../src/envs/wrappers.py#L113-L126) |
| Frame-skip raw reward | Σ clip(Δx − Δclock − 15 death, −15, 15) | `SkipFrameWrapper.step` | [src/envs/wrappers.py:128–153](../src/envs/wrappers.py#L128-L153) |
| Extrinsic reward modes | shaped = clip((Δx − 0.1 Δclock + 50 flag − 15 death + 0.02 Δscore)/10, −5, 10), sparse = 5 flag − 1.5 death, pure = 0 | `MarioRewardWrapper.step` | [src/envs/wrappers.py:171–215](../src/envs/wrappers.py#L171-L215) |
| NatureCNN | 4 × 84² → 64 × 7² → 512 | `NatureCNN.__init__` | [src/models/cnn.py:61–73](../src/models/cnn.py#L61-L73) |
| IMPALA-ResNet | 4 × 84² → 32 × 11² → 512, residual block x + F(x) | `ImpalaResNet.__init__` | [src/models/cnn.py:91–108](../src/models/cnn.py#L91-L108) |
| PrevAction conditioning | h = concat(encoder(oₜ), one_hot(aᵉₜ₋₁)), reset → 0 | `ActorCriticNet.features` | [src/models/actor_critic.py:18–33](../src/models/actor_critic.py#L18-L33) |
| Shared Actor-Critic | logits = Wπ h + bπ, V = Wᵥ h + bᵥ | `ActorCriticNet.forward` | [src/models/actor_critic.py:35–37](../src/models/actor_critic.py#L35-L37) |
| Categorical policy | π = softmax(logits), a ∼ π(·∣s) | `ActorCriticNet.get_action_and_value` | [src/models/actor_critic.py:53–60](../src/models/actor_critic.py#L53-L60) |
| Bellman / Double target | y = R + γⁿ Q_target(s′, argmax Q_online(s′, ·)) | `td_targets` | [src/agents/dqn.py:9–16](../src/agents/dqn.py#L9-L16) |
| DQN interaction and replay | ε-greedy action, n-step insertion, TD priority update and periodic target sync | `DQNTrainer.advance` | [src/training/train_dqn.py:40–79](../src/training/train_dqn.py#L40-L79) |
| Replay frame ownership | Share a frame only after byte equality, retain per-frame reference counts | `ReplayBuffer._intern` | [src/buffers/replay_buffer.py:153–172](../src/buffers/replay_buffer.py#L153-L172) |
| Dueling Q | Q = V + A − meanₐ A | `DuelingQNetwork.forward` | [src/models/q_network.py:25–29](../src/models/q_network.py#L25-L29) |
| N-step boundaries | R = Σ γᵏ rₜ₊ₖ, bootstrap = γⁿ (1 − terminated) | `NStepAccumulator.add` | [src/buffers/replay_buffer.py:28–48](../src/buffers/replay_buffer.py#L28-L48) |
| SumTree priority search | P(i) = pᵢ / Σ pⱼ | `SumTree.find_many` | [src/buffers/replay_buffer.py:86–101](../src/buffers/replay_buffer.py#L86-L101) |
| PER importance weights | wᵢ ∝ (N P(i))⁻ᵝ | `PrioritizedReplayBuffer.sample` | [src/buffers/replay_buffer.py:299–309](../src/buffers/replay_buffer.py#L299-L309) |
| Single-Pass GAE collection | T policy batches + 1 final bootstrap + timeout rows only | `PolicyTrainer.collect` | [src/training/train_onpolicy.py:88–143](../src/training/train_onpolicy.py#L88-L143) |
| Timeout values | V(terminal_obs, aᵉₜ) for truncated and not terminated | `PolicyTrainer._bootstrap` | [src/training/train_onpolicy.py:70–85](../src/training/train_onpolicy.py#L70-L85) |
| CUDA sparse timeout features | convolve timeout frames, pad spatial features to the rollout width before projection | `VisualEncoder._timeout_features` | [src/models/cnn.py:20–39](../src/models/cnn.py#L20-L39) |
| Timeout value readout | V = critic(h)[:k] for k timeout slots, with the original dense reduction width | `ActorCriticNet.get_value` | [src/models/actor_critic.py:39–51](../src/models/actor_critic.py#L39-L51) |
| Single-Pass GAE value reuse | V′ₜ ← Vₜ₊₁ inside each episode, keep explicit timeout and tail values | `RolloutBuffer.finish` | [src/buffers/rollout_buffer.py:62–81](../src/buffers/rollout_buffer.py#L62-L81) |
| GAE | Aₜ = δₜ + γλ (1 − episode_end) Aₜ₊₁ | `compute_gae` | [src/buffers/rollout_buffer.py:6–17](../src/buffers/rollout_buffer.py#L6-L17) |
| A2C loss | L = −E[log π(a∣s) A] + cᵥ Lᵥ − cₕ H | `a2c_update` | [src/agents/a2c.py:20–68](../src/agents/a2c.py#L20-L68) |
| PPO policy and value clipping | Lπ = −E[min(ρ A, clip(ρ, 1−ε, 1+ε) A)] | `ppo_objective` | [src/agents/ppo.py:12–40](../src/agents/ppo.py#L12-L40) |
| PPO epochs and auxiliary updates | L = Lπ + cᵥ Lᵥ − cₕ H, optional separate ICM or RND optimizer | `ppo_update` | [src/agents/ppo.py:43–113](../src/agents/ppo.py#L43-L113) |
| ICM inverse / forward dynamics | rᵢ = η ‖f(φ(s),a) − φ(s′)‖² / 2 | `ICMModule.forward` | [src/models/icm.py:32–40](../src/models/icm.py#L32-L40) |
| ICM auxiliary objective | L = (1−β) CE(a, â) + β L_forward | `ICMModule.loss` | [src/models/icm.py:46–56](../src/models/icm.py#L46-L56) |
| Grad-CAM | Lᵃ = ReLU(Σₖ meanᵢⱼ(∂yᵃ/∂Aᵏᵢⱼ) Aᵏ) | `grad_cam` | [src/analysis/saliency.py:8–31](../src/analysis/saliency.py#L8-L31) |
| RandomShiftAug | o′[c,y,x] = o[c,clamp(y+u),clamp(x+v)], u,v ∼ Unif{−p,…,p} | `RandomShiftAug.forward` | [src/models/augmentation.py:14–25](../src/models/augmentation.py#L14-L25) |
| PLR-lite score | dⱼ ← 0.8 dⱼ + 0.1 (1 − clear + 1 − progress) | `MultiStageMarioEnv._update_difficulty` | [src/envs/compat.py:130–137](../src/envs/compat.py#L130-L137) |
| Adaptive stage sampling | pⱼ = 0.8 dⱼ / Σ d + 0.2 / K | `MultiStageMarioEnv.stage_probabilities` | [src/envs/compat.py:123–128](../src/envs/compat.py#L123-L128) |
| RNDModule novelty | rᵢ = mean[(predictor(z′) − sg(target(z′)))²] / 2 | `RNDModule.forward` | [src/models/rnd.py:46–51](../src/models/rnd.py#L46-L51) |
| RND observation statistics | μ′ = μ + w Δ, σ′² = (1−w)σ² + w σ²_batch + w(1−w)Δ² | `RNDModule.update_observation_stats` | [src/models/rnd.py:36–44](../src/models/rnd.py#L36-L44) |
| Intrinsic reward scaling | Gₜ = γ Gₜ₋₁ + rᵢ, reward = rᵢ / √(Var(G) + ε) | `IntrinsicRewardNormalizer.update` | [src/models/icm.py:69–79](../src/models/icm.py#L69-L79) |
| Precision and compilation | deterministic = ¬(amp_bf16 ∨ compile_model) | `configure_acceleration` | [src/training/acceleration.py:8–22](../src/training/acceleration.py#L8-L22) |
| Shared memory pixel dispatch | frames[bank, slot] ← observation before ACK | `_publish` | [src/envs/vec_env.py:57–67](../src/envs/vec_env.py#L57-L67) |
| SharedMemoryVecEnv | view = shared[bank, :, :, :, :], metadata via Pipe | `SharedMemoryVecEnv._receive` | [src/envs/vec_env.py:340–367](../src/envs/vec_env.py#L340-L367) |
| SHM ownership | 3 live batches + 1 scratch batch + 1 terminal batch | `SharedMemoryVecEnv._attach` | [src/envs/vec_env.py:309–324](../src/envs/vec_env.py#L309-L324) |
| Checkpoint lifecycle | latest = policy + training state + environment + RNG + step | `_run` | [src/training/utils.py:185–230](../src/training/utils.py#L185-L230) |
| Adaptive environment restore | replay(seed, actions), then restore d without counting terminal actions twice | `MultiStageMarioEnv.load_state_dict` | [src/envs/compat.py:186–199](../src/envs/compat.py#L186-L199) |
| Seeded action decoding | argmax z or Multinomial(softmax(z), 1) with a per-trial generator | `_select_action` | [src/eval/evaluate.py:123–127](../src/eval/evaluate.py#L123-L127) |
| Executed action in batched evaluation | trial_seed = evaluation seed + trial index, independent of slot | `_batched_trials` | [src/eval/evaluate.py:250–336](../src/eval/evaluate.py#L250-L336) |
| Spawn vector sampler | N independent environments, Δsteps = N per vector tick | `SubprocVecEnv.__init__` | [src/envs/vec_env.py:228–244](../src/envs/vec_env.py#L228-L244) |
| Auto-reset terminal observation | Vbootstrap = (1−terminated) V(terminal_obs) | `_transition` | [src/envs/vec_env.py:14–26](../src/envs/vec_env.py#L14-L26) |
| Deadlock profile | mean π and A-button occupancy over the last 64 decisions | `DecisionTail.summary` | [scripts/diagnose_decoding_deadlock.py:45–54](../scripts/diagnose_decoding_deadlock.py#L45-L54) |
| Paired A-button intervention | toggle A once at T−64, compare oₜ₊₁, Δyₜ₊₂ and Δmax x | `paired_replay` | [scripts/decoding_probes.py:34–93](../scripts/decoding_probes.py#L34-L93) |
| Frozen encoder gradient probe | gπ = ∇(Lπ − cₕH), gᵥ = ∇(cᵥLᵥ) before clipping | `gradient_probe` | [scripts/decoding_probes.py:101–138](../scripts/decoding_probes.py#L101-L138) |
| End-to-end PPO timing | wall time = collection + GAE + all PPO minibatches, CUDA synchronized | `timed_iteration` | [scripts/benchmark_optimizations.py:49–80](../scripts/benchmark_optimizations.py#L49-L80) |
| Aggregate throughput and memory | rate = Σ decisions / Σ seconds, peak = max allocated MiB after warmup | `aggregate` | [scripts/benchmark_optimizations.py:121–151](../scripts/benchmark_optimizations.py#L121-L151) |
