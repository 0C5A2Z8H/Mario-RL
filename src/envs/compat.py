"""Gym 0.26 adapter for the legacy NES API and seeded multi-stage selection."""

import warnings
from copy import deepcopy

import numpy as np
from gym.spaces import Box, Discrete

TRAIN_STAGES = ("1-1", "1-2", "1-3", "1-4", "2-1", "3-1", "4-1", "5-1")
TEST_STAGES = ("2-3", "2-4", "6-1", "8-1")
ALL_STAGES = TRAIN_STAGES + TEST_STAGES

# Horizontal coordinates in the NES level's main area, in pixels.
STAGE_MAX_X = dict(
    zip(
        ALL_STAGES,
        (3161, 3161, 2425, 2244, 3193, 3193, 3593, 3177, 3593, 2244, 2969, 6009),
        strict=True,
    )
)


class Wrapper:
    def __init__(self, env):
        self.env = env

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action):
        return self.env.step(action)

    def close(self):
        self.env.close()


class GymCompatWrapper(Wrapper):
    def __init__(self, stage, record_rgb=False):
        from gym_super_mario_bros import SuperMarioBrosEnv

        # Direct construction avoids Gym's five-tuple TimeLimit consuming NES's four-tuple.
        world, level = map(int, stage.split("-"))
        super().__init__(SuperMarioBrosEnv(target=(world, level)))
        self.stage = stage
        self.record_rgb = record_rgb
        self.rgb = None

    def _info(self, obs, info):
        info = {
            k: v.item() if isinstance(v, np.generic) else v for k, v in info.items()
        }
        info.update(stage_id=self.stage, stage_max_x=STAGE_MAX_X[self.stage])
        if self.record_rgb:
            self.rgb = np.ascontiguousarray(obs)
            info["raw_frame"] = self.rgb
        return info

    def get_rgb_frame(self):
        if self.rgb is None:
            raise RuntimeError("record_rgb=True and reset() are required")
        return self.rgb

    def reset(self, seed=None, options=None):
        obs = self.env.reset(seed=seed, options=options)
        return obs, self._info(obs, self.env._get_info())

    def step(self, action):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=RuntimeWarning, module=r"gym_super_mario_bros\."
            )
            obs, reward, done, info = self.env.step(action)
        return obs, reward, bool(done), False, self._info(obs, info)


class MarioJoypadWrapper(Wrapper):
    # NOOP, right, right+A, right+B, right+A+B, A, left.
    buttons = (0x00, 0x80, 0x81, 0x82, 0x83, 0x01, 0x40)
    action_space = Discrete(len(buttons))

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"invalid SIMPLE_MOVEMENT action {action!r}")
        return self.env.step(self.buttons[action])


class MultiStageMarioEnv:
    """Cache per-stage wrapper stacks; checkpoint by replaying this short episode.

    nes-py exposes only an in-process backup slot (used for its reset image).
    Storing the episode seed and actions restores NES CPU/PPU, RNGs and wrapper
    history without serializing native pointers or disturbing the reset image.
    """

    action_space = Discrete(7)

    def __init__(
        self,
        stages,
        builder,
        strategy="round_robin",
        offset=0,
        width=84,
        height=84,
        num_stack=4,
    ):
        if not stages or any(s not in STAGE_MAX_X for s in stages):
            raise ValueError(f"unsupported stages {stages}")
        if strategy not in ("round_robin", "uniform_random", "adaptive_plr"):
            raise ValueError(f"unknown stage strategy {strategy}")
        self.stages, self.builder, self.strategy = tuple(stages), builder, strategy
        self.offset, self.episode = offset, 0
        self.rng = np.random.default_rng()
        self.cache = {}
        self.active = None
        self.observation_space = Box(0, 255, (num_stack, height, width), dtype=np.uint8)
        self.difficulty = np.ones(len(self.stages), dtype=np.float64)

    @property
    def stage_probabilities(self):
        """Worker-local PLR-lite with a uniform fifth to keep revisiting easy stages."""
        total = self.difficulty.sum()
        if total < 1.0e-12:
            return np.full(len(self.stages), 1 / len(self.stages))
        return 0.8 * self.difficulty / total + 0.2 / len(self.stages)

    def _update_difficulty(self, metrics):
        failure = 1.0 - float(metrics["flag_get"])
        residual = 1.0 - float(metrics["stage_progress_pct"]) / 100
        score = (failure + residual) / 2
        i = self.stages.index(self.stage)
        self.difficulty[i] += 0.2 * (score - self.difficulty[i])
        metrics["stage_difficulty"] = float(self.difficulty[i])
        metrics["next_stage_probability"] = float(self.stage_probabilities[i])

    def _start(self, stage, seed, options):
        self.stage, self.seed, self.options = stage, seed, options
        if stage not in self.cache:
            self.cache[stage] = self.builder(stage)
        self.active = self.cache[stage]
        self.actions = []
        return self.active.reset(seed=seed, options=options)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.episode = 0
            self.difficulty.fill(1.0)
        idx = (self.offset + self.episode) % len(self.stages)
        if self.strategy == "uniform_random":
            idx = self.rng.integers(len(self.stages))
        elif self.strategy == "adaptive_plr" and self.episode >= len(self.stages):
            # Give every stage one episode before prioritizing the harder ones.
            idx = self.rng.choice(len(self.stages), p=self.stage_probabilities)
        self.episode += 1
        episode_seed = int(self.rng.integers(2**32))
        return self._start(self.stages[idx], episode_seed, options)

    def step(self, action):
        result = self.active.step(action)
        self.actions.append(int(action))
        if self.strategy == "adaptive_plr" and (result[2] or result[3]):
            self._update_difficulty(result[-1]["episode_metrics"])
        return result

    def get_rgb_frame(self):
        return self.active.get_rgb_frame()

    def state_dict(self):
        state = {
            "stages": self.stages,
            "stage": self.stage,
            "episode": self.episode,
            "rng": deepcopy(self.rng.bit_generator.state),
            "seed": self.seed,
            "options": deepcopy(self.options),
            "actions": self.actions.copy(),
        }
        if self.strategy == "adaptive_plr":
            state["difficulty"] = self.difficulty.tolist()
        return state

    def load_state_dict(self, state):
        if self.stages != tuple(state["stages"]):
            raise ValueError("checkpoint stage set differs from this environment")
        if ("difficulty" in state) != (self.strategy == "adaptive_plr"):
            raise ValueError("checkpoint adaptive stage strategy differs")
        self.episode = state["episode"]
        self.rng.bit_generator.state = state["rng"]
        obs, _ = self._start(state["stage"], state["seed"], state["options"])
        for action in state["actions"]:
            obs, *_ = self.step(action)
        if "difficulty" in state:
            # A terminal action may have been replayed. Never count it twice.
            self.difficulty[:] = state["difficulty"]
        return obs

    def close(self):
        for env in self.cache.values():
            env.close()
        self.cache.clear()
        self.active = None
