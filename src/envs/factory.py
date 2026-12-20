"""Build the same ordered wrapper stack for training, evaluation and probes."""

from functools import partial

from .compat import (
    ALL_STAGES,
    TEST_STAGES,
    TRAIN_STAGES,
    GymCompatWrapper,
    MarioJoypadWrapper,
    MultiStageMarioEnv,
)
from .vec_env import DummyVecEnv, SharedMemoryVecEnv, SubprocVecEnv
from .wrappers import (
    FrameStackWrapper,
    GrayResizeWrapper,
    MarioRewardWrapper,
    RandomNoopResetWrapper,
    SingleLifeWrapper,
    SkipFrameWrapper,
    StickyActionWrapper,
    StuckTerminationWrapper,
)

__all__ = ["ALL_STAGES", "TEST_STAGES", "TRAIN_STAGES", "make_env", "make_vec_env"]


def _stack(
    stage,
    *,
    max_noop,
    sticky_prob,
    skip,
    max_stuck_steps,
    reward_mode,
    record_rgb,
    max_pool_last_2,
    fast_pool,
    width,
    height,
    num_stack,
):
    env = MarioJoypadWrapper(GymCompatWrapper(stage, record_rgb=record_rgb))
    env = RandomNoopResetWrapper(env, max_noop)
    env = SingleLifeWrapper(env)
    env = StuckTerminationWrapper(env, max_stuck_steps, skip)
    env = SkipFrameWrapper(env, skip, max_pool_last_2, fast_pool)
    env = StickyActionWrapper(env, sticky_prob)
    env = MarioRewardWrapper(env, reward_mode)
    env = GrayResizeWrapper(env, width, height)
    return FrameStackWrapper(env, num_stack)


def make_env(
    stage="1-1",
    *,
    stages=None,
    max_noop=30,
    sticky_prob=0.0,
    skip=4,
    max_stuck_steps=250,
    reward_mode="shaped",
    record_rgb=False,
    max_pool_last_2=True,
    fast_pool=True,
    width=84,
    height=84,
    num_stack=4,
    stage_strategy="round_robin",
    offset=0,
):
    if min(skip, max_stuck_steps, width, height, num_stack) <= 0 or max_noop < 0:
        raise ValueError("invalid observation, skip or reset budget")
    builder = partial(
        _stack,
        max_noop=max_noop,
        sticky_prob=sticky_prob,
        skip=skip,
        max_stuck_steps=max_stuck_steps,
        reward_mode=reward_mode,
        record_rgb=record_rgb,
        max_pool_last_2=max_pool_last_2,
        fast_pool=fast_pool,
        width=width,
        height=height,
        num_stack=num_stack,
    )
    return MultiStageMarioEnv(
        (stage,) if stages is None else stages,
        builder,
        stage_strategy,
        offset,
        width,
        height,
        num_stack,
    )


def make_vec_env(
    num_envs, stages=("1-1",), seed=0, subprocess=True, backend=None, **options
):
    stages = (stages,) if isinstance(stages, str) else tuple(stages)
    if not stages:
        raise ValueError("at least one stage is required")
    strategy = options.pop("stage_strategy", "round_robin")
    fixed = strategy == "fixed_per_worker"
    if fixed and num_envs % len(stages):
        raise ValueError("fixed_per_worker requires a multiple of the stage count")
    makers = []
    for i in range(num_envs):
        # Each static assignment owns one stage, so resets cannot unbalance a rollout.
        assigned = (stages[i % len(stages)],) if fixed else stages
        makers.append(
            partial(
                make_env,
                stages=assigned,
                offset=i,
                stage_strategy="round_robin" if fixed else strategy,
                **options,
            )
        )
    if backend is None:
        backend = "spawn" if subprocess else "dummy"
    backends = {"spawn": SubprocVecEnv, "dummy": DummyVecEnv, "shm": SharedMemoryVecEnv}
    if backend not in backends:
        raise ValueError(f"unknown vector backend {backend!r}")
    return backends[backend](makers, seed=seed)
