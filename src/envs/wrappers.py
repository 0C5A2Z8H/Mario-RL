"""One-life Mario decision process. All RAM field differences use Python integers."""

from collections import deque

import cv2
import numpy as np

from .compat import Wrapper


class RandomNoopResetWrapper(Wrapper):
    def __init__(self, env, max_noop=30):
        super().__init__(env)
        self.max_noop = max_noop

    def reset(self, seed=None, options=None):
        rng = np.random.default_rng(seed)
        obs, info = self.env.reset(seed=seed, options=options)
        for _ in range(rng.integers(self.max_noop + 1)):
            obs, _, term, trunc, info = self.env.step(0)
            if term or trunc:
                obs, info = self.env.reset()
        return obs, info


class StickyActionWrapper(Wrapper):
    def __init__(self, env, sticky_prob=0.0):
        super().__init__(env)
        if not 0 <= sticky_prob <= 1:
            raise ValueError("sticky_prob must be in [0,1]")
        self.prob = sticky_prob

    def reset(self, seed=None, **kwargs):
        self.rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        self.previous = 0
        return self.env.reset(seed=seed, **kwargs)

    def step(self, action):
        if self.prob and self.rng.random() < self.prob:
            action = self.previous
        self.previous = action
        transition = self.env.step(action)
        transition[-1]["executed_action"] = int(action)
        return transition


class SingleLifeWrapper(Wrapper):
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.life = int(info["life"])
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        life = int(info["life"])
        died = not info["flag_get"] and (life < self.life or term)
        self.life = life
        info["died"] = bool(died)
        return obs, reward, bool(term or died), trunc, info


class StuckTerminationWrapper(Wrapper):
    """Convert the decision budget to raw frames inside the frame skip wrapper."""

    def __init__(self, env, max_stuck_steps=250, skip=4):
        super().__init__(env)
        self.budget = max_stuck_steps * skip

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.best, self.idle = int(info["x_pos"]), 0
        return obs, info

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        x = int(info["x_pos"])
        self.idle = 0 if x > self.best else self.idle + 1
        self.best = max(x, self.best)
        info["stuck"] = bool(self.idle >= self.budget and not term)
        return obs, reward, term, bool(trunc or info["stuck"]), info


class SkipFrameWrapper(Wrapper):
    def __init__(self, env, skip=4, max_pool_last_2=True, fast_pool=True):
        super().__init__(env)
        self.skip, self.pool = skip, max_pool_last_2
        self.fast_pool = fast_pool
        self._scratch = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.x, self.time = int(info["x_pos"]), int(info["time"])
        self._screen = obs
        return obs, info

    @staticmethod
    def _native(obs):
        # nes-py on little-endian systems exposes a negative-stride RGB slice
        # of packed BGRx. Pooling all four bytes is equivalent after dropping x.
        h, w = obs.shape[:2]
        base = obs.base
        if (
            obs.strides == (4 * w, 4, -1)
            and isinstance(base, np.ndarray)
            and base.dtype == np.uint8
            and base.flags.c_contiguous
            and base.size == h * w * 4
            and obs.ctypes.data == base.ctypes.data + 2
        ):
            return base.reshape(h, w, 4)
        return obs

    def _keep(self, obs):
        if not self.fast_pool:
            return obs.copy()  # Phase 5 reference for the systems benchmark.
        previous = self._screen
        self._screen = obs
        if not np.shares_memory(previous, obs):
            return obs  # independently owned frames can simply be borrowed
        # An in-place producer can end unexpectedly on *any* next frame.
        # Reuse one packed scratch buffer instead of allocating strided RGB copies.
        frame = self._native(obs)
        if self._scratch is None or self._scratch.shape != frame.shape:
            self._scratch = np.empty_like(frame, subok=False)
        np.copyto(self._scratch, frame)
        return self._scratch

    def step(self, action):
        """Pool true consecutive NES images and sum individually clipped frame rewards."""
        raw_reward = 0.0
        max_x = self.x
        previous = None
        for i in range(self.skip):
            obs, _, term, trunc, info = self.env.step(action)
            x, time = int(info["x_pos"]), int(info["time"])
            dx = x - self.x
            dx = dx if abs(dx) <= 40 else 0
            change = dx - max(0, self.time - time) - 15 * int(info.get("died", False))
            raw_reward += max(-15, min(15, change))
            self.x, self.time = x, time
            max_x = max(max_x, x)
            if term or trunc or i == self.skip - 1:
                if self.pool and previous is not None:
                    if previous.shape != obs.shape:
                        pooled = np.maximum(previous, self._native(obs), out=previous)
                        obs = cv2.cvtColor(pooled, cv2.COLOR_BGRA2RGB)
                    else:
                        obs = np.maximum(previous, obs)
                break
            if self.pool:
                previous = self._keep(obs)
        info.update(raw_reward=raw_reward, frame_max_x=max_x)
        return obs, raw_reward, term, trunc, info


class MarioRewardWrapper(Wrapper):
    def __init__(self, env, mode="shaped"):
        super().__init__(env)
        if mode not in ("raw", "shaped", "sparse", "pure_curiosity"):
            raise ValueError(f"unknown reward mode {mode}")
        self.mode = mode

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.x = self.max_x = int(info["x_pos"])
        self.score, self.time = int(info["score"]), int(info["time"])
        self.raw_sum = self.reward_sum = 0.0
        self.steps = 0
        return obs, info

    def step(self, action):
        obs, raw, term, trunc, info = self.env.step(action)
        x, score, time = map(int, (info["x_pos"], info["score"], info["time"]))
        dx = x - self.x
        dx = dx if abs(dx) <= 40 else 0
        flag, died = int(info["flag_get"]), int(info.get("died", False))
        # Dense r = clip((Δx - 0.1 Δclock + 50 flag - 15 death + 0.02 Δscore)/10).
        dense = dx - 0.1 * max(0, self.time - time) + 50 * flag - 15 * died
        dense += 0.02 * max(0, score - self.score)
        rewards = {
            "shaped": max(-5.0, min(10.0, dense / 10)),
            "raw": raw,
            "sparse": 5.0 * flag - 1.5 * died,
            "pure_curiosity": 0.0,
        }
        reward = rewards[self.mode]
        self.x, self.score, self.time = x, score, time
        self.max_x = max(self.max_x, int(info.get("frame_max_x", x)))
        self.reward_sum += reward
        self.raw_sum += info["raw_reward"]
        self.steps += 1
        if term or trunc:
            cause = "timeout"
            if flag:
                cause = "flag"
            elif died and time > 0:
                cause = "died"
            elif info.get("stuck"):
                cause = "stuck"
            info["episode_metrics"] = {
                "stage_id": info["stage_id"],
                "flag_get": flag,
                "max_x_pos": self.max_x,
                "stage_progress_pct": float(
                    np.clip(100.0 * self.max_x / info["stage_max_x"], 0, 100)
                ),
                "terminal_x_pos": x,
                "death_cause": cause,
                "raw_return": self.raw_sum,
                "shaped_return": self.reward_sum,
                "episode_steps": self.steps,
                "game_score": score,
                "cleared_steps": self.steps if flag else None,
            }
        return obs, reward, term, trunc, info


class GrayResizeWrapper(Wrapper):
    def __init__(self, env, width=84, height=84):
        super().__init__(env)
        self.size = (width, height)

    def _convert(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, self.size, interpolation=cv2.INTER_AREA)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._convert(obs), info

    def step(self, action):
        obs, *rest = self.env.step(action)
        return (self._convert(obs), *rest)


class FrameStackWrapper(Wrapper):
    def __init__(self, env, num_stack=4):
        super().__init__(env)
        self.frames = deque(maxlen=num_stack)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frames.extend([obs] * self.frames.maxlen)
        return np.stack(self.frames), info

    def step(self, action):
        obs, *rest = self.env.step(action)
        self.frames.append(obs)
        return (np.stack(self.frames), *rest)
